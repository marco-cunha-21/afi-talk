"""Genérico, detector de voz fixo, escolha forçada e defeito de instalação
(pré-registro, campos 15 e 22; anexo, seção 6). Sintético, sem modelo.
"""
import math

import numpy as np
import pytest

from src import ponte_whisperx as PW
from src import ponte_escolha_forcada_pytorch as PT
from src.defeito_de_instalacao import DefeitoDeInstalacao, verificar_defeito_de_instalacao
from src.escolha_forcada_calibrada import PontuadorCalibradoPorSilencio
from src import saidas_do_whisper as SW
from src.saidas_do_whisper import COM_DETECTOR, SEM_DETECTOR, contagens_por_participante


def test_generico_em_float32():
    assert PW.TIPO_DE_COMPUTO == "float32"


def test_trechos_sem_detector_inteiro_ate_30s_e_consecutivos_acima():
    assert PW.trechos_sem_detector(16000 * 12) == [(0.0, 12.0)]
    assert PW.trechos_sem_detector(16000 * 30) == [(0.0, 30.0)]
    assert PW.trechos_sem_detector(16000 * 65) == [(0.0, 30.0), (30.0, 60.0), (60.0, 65.0)]
    with pytest.raises(ValueError):
        PW.trechos_sem_detector(0)


class _TranscritorDeVariosTrechos:
    """Falso modelo do WhisperX: devolve os trechos dados, como `transcribe` devolve."""

    def __init__(self, textos):
        self.textos = textos
        self.vad_model = "detector"
        self.options = None

    def transcribe(self, sinal, batch_size=None):
        return {"segments": [{"start": float(i), "end": float(i + 1), "text": t}
                             for i, t in enumerate(self.textos)]}


def test_transcricao_e_o_texto_dos_trechos_unidos_por_um_espaco():
    """Campo 15: "The transcription is the text of all returned segments, joined by a space."
    Com dois trechos, "vem aqui" e "por favor" dão "vem aqui por favor", não "vem aquipor
    favor"; um trecho vazio no fim não deixa espaço sobrando, e o número de trechos é o
    devolvido. Sem o detector, o substituto dele vem do pacote whisperx, que só existe no
    ambiente da ponte; a junção é a mesma linha de código."""
    sinal = np.zeros(16000 * 2, dtype=np.float32)
    modelo = _TranscritorDeVariosTrechos([" vem aqui", " por favor"])
    assert PW.transcrever(modelo, sinal) == ("vem aqui por favor", 2)
    modelo = _TranscritorDeVariosTrechos([" me", " ajuda ", ""])
    assert PW.transcrever(modelo, sinal) == ("me ajuda", 3)
    assert modelo.vad_model == "detector"


def test_texto_inicial_das_frases_com_virgula_e_espaco():
    # campo 23, item 15: ordem alfabética, uma vírgula seguida de um espaço
    assert PW.SEPARADOR_DO_ITEM_15 == ", "
    assert PW.texto_inicial_das_frases(["vem aqui", "me ajuda"]) == "me ajuda, vem aqui"
    with pytest.raises(TypeError):
        PW.texto_inicial_das_frases(["b", "a"], ",")
    for ruins in ([], ["a", ""], ["a", "a"]):
        with pytest.raises(ValueError):
            PW.texto_inicial_das_frases(ruins)


# detector de voz fixado no registro (campo 15): sem detector na principal e no large-v3

def test_versao_da_principal_e_sem_detector_e_a_outra_e_a_sensibilidade():
    assert SW.VERSAO_DA_PRINCIPAL == SEM_DETECTOR
    assert SW.OUTRA_VERSAO == COM_DETECTOR


def test_a_regra_condicional_saiu():
    import importlib.util
    assert importlib.util.find_spec("src.regra_do_detector") is None
    assert not hasattr(SW, "decidir_versao_do_detector")


def test_o_transcrever_simples_pede_a_versao_sem_detector():
    from src.transcritor import TranscritorWhisperX
    pedidos = []

    class _T(TranscritorWhisperX):
        def __init__(self):
            pass

        def transcrever_detalhado(self, sinal, taxa, sem_detector=False, initial_prompt=None):
            pedidos.append(sem_detector)
            return {"texto": "me ajuda", "trechos": 1, "sem_detector": sem_detector}

    assert _T().transcrever(np.zeros(160, np.float32), 16000) == "me ajuda"
    assert pedidos == [True]


def test_contagens_separam_esvaziada_vazia_e_falha():
    c = contagens_por_participante([
        {"pessoa": "P1", "texto": "", "trechos": 0},
        {"pessoa": "P1", "texto": " ... ", "trechos": 1},
        {"pessoa": "P1", "texto": None, "trechos": None},
        {"pessoa": "P1", "texto": "me ajuda", "trechos": 1}])["P1"]
    assert (c["esvaziadas_pelo_detector"], c["transcricoes_vazias"], c["falhas"]) == (1, 1, 1)


# escolha forçada em PyTorch: funções puras

def test_janela_completa_com_zeros_e_corta_acima_de_30s():
    j, cortado = PT.preparar_janela(np.ones(16000, np.float32))
    assert j.size == 480000 and not cortado and j[16000:].sum() == 0
    j, cortado = PT.preparar_janela(np.ones(480001, np.float32))
    assert j.size == 480000 and cortado


def test_parcelas_leem_a_posicao_certa_e_incluem_o_fim_de_texto():
    V = 6
    # prefixo de 4 tokens, texto [2, 3], fim de texto 5: entrada de 6 posições
    logits = np.full((6, V), -5.0)
    logits[3, 2] = 5.0     # a última posição do prefixo prevê o 1º token do texto
    logits[4, 3] = 5.0     # a 1ª posição do texto prevê o 2º token
    logits[5, 5] = 5.0     # a última posição do texto prevê o fim de texto
    p = PT.parcelas_da_sequencia(logits, 4, [2, 3], 5)
    assert len(p) == 3 and all(x > -0.01 for x in p)
    deslocado = PT.parcelas_da_sequencia(np.roll(logits, 1, axis=0), 4, [2, 3], 5)
    assert all(x < -1 for x in deslocado)
    nota = PT.nota_da_sequencia(p)
    assert nota["tokens_pontuados"] == 3
    assert nota["log_verossimilhanca"] == pytest.approx(math.fsum(p))


def test_log_softmax_normaliza_sem_suprimir_token():
    v = PT.log_softmax([1.0, 2.0, 3.0])
    assert np.exp(v).sum() == pytest.approx(1.0)
    assert v[2] - v[0] == pytest.approx(2.0)


class _Falso:
    """Pontuador falso: a nota depende do texto e de o sinal ser silêncio."""

    def __init__(self):
        self.pedidos = []

    def pontuar(self, sinal, taxa, textos):
        self.pedidos.append((np.asarray(sinal).size, tuple(textos)))
        silencio = not np.any(np.asarray(sinal))
        return [{"log_verossimilhanca": (-10.0 if silencio else -1.0) - len(t),
                 "tokens_pontuados": 2} for t in textos]


def test_calibrada_usa_30s_de_silencio_uma_vez_por_sequencia():
    falso = _Falso()
    cal = PontuadorCalibradoPorSilencio(falso)
    for n in (16000, 32000, 8000):
        cal.pontuar(np.ones(n, np.float32), 16000, ["me ajuda", "vem aqui"])
    silencios = [p for p in falso.pedidos if p[0] == 480000]
    # uma única pontuação de silêncio, de 30 s, para as duas sequências
    assert len(silencios) == 1 and silencios[0][1] == ("me ajuda", "vem aqui")
    r = cal.pontuar(np.ones(16000, np.float32), 16000, ["me ajuda"])
    assert r[0]["log_verossimilhanca"] == pytest.approx(9.0)


# defeito de instalação

def _tudo(falhou):
    return {s: list(falhou) for s in ("generico_com_detector", "generico_sem_detector",
                                      "escolha_forcada", "large_v3")}


def test_sistema_com_falha_em_tudo_e_defeito():
    f = _tudo([False, True])
    f["large_v3"] = [True, True]
    with pytest.raises(DefeitoDeInstalacao, match="large_v3"):
        verificar_defeito_de_instalacao(f)


def test_falha_parcial_nao_e_defeito_e_ordem_e_exigida():
    assert verificar_defeito_de_instalacao(_tudo([False, True]))["escolha_forcada"][
        "falhas"] == 1
    with pytest.raises(DefeitoDeInstalacao):
        verificar_defeito_de_instalacao(_tudo([False]), acertos_ja_calculados=True)
    falta = _tudo([False])
    del falta["generico_sem_detector"]
    with pytest.raises(DefeitoDeInstalacao):
        verificar_defeito_de_instalacao(falta)


# top-3 do vizinho mais próximo pela menor distância (campo 15)

def test_top3_do_knn_usa_menos_a_menor_distancia_por_frase():
    from src import evaluate
    from src.classifier import criar_knn
    X = np.array([[0.0], [1.0], [2.0], [3.0], [10.0], [11.0], [30.0], [31.0]])
    y = ["a", "a", "b", "b", "c", "c", "d", "d"]
    classes = ["a", "b", "c", "d"]
    # a gravação em 2,4 é da frase "c": 1º "b" (0,4), 2º "a" (1,4), 3º "c" (7,6), 4º "d"
    r = evaluate.avaliar_treino_teste(criar_knn(1), X, y, np.array([[2.4]]), ["c"])
    assert r["top3"] == 1.0
    r = evaluate.avaliar_treino_teste(criar_knn(1), X, y, np.array([[2.4]]), ["d"])
    assert r["top3"] == 0.0
    # com as probabilidades de votos (um só voto), o empate contaria contra e "c" sairia
    m = criar_knn(1).fit(X, np.array(y, dtype=object))
    p = evaluate._alinhar_probabilidades(classes, m.classes_,
                                         m.predict_proba(np.array([[2.4]]))[0])
    assert evaluate.taxa_topk(["c"], [p], classes, k=3) == 0.0
    notas = evaluate.notas_do_top3(m, np.array([[2.4]]), classes)[0]
    assert np.argsort(-notas).tolist() == [1, 0, 2, 3]


@pytest.mark.parametrize("chave", ["regra_do_detector_de_voz", "generico_tipo_de_computo",
                                   "escolha_forcada_executor", "escolha_forcada_janela"])
def test_as_chaves_do_generico_e_da_escolha_forcada_tem_uma_implementacao(chave):
    """Campo 15: o detector, a precisão do Genérico, o executor e a janela da escolha forçada
    têm uma implementação só; a análise recusa outro valor também no modo exploratório."""
    from apoio_do_programa import carregar
    A = carregar("analise_do_estudo")
    assert A.REGRAS_COM_UMA_IMPLEMENTACAO[chave] == A.CHAVES[chave]
    A.conferir_regras_com_uma_implementacao(dict(A.CHAVES))
    with pytest.raises(ValueError, match=chave):
        A.conferir_regras_com_uma_implementacao(dict(A.CHAVES, **{chave: "outro"}))
