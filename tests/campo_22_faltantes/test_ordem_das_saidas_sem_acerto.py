"""A ordem do campo 22 (pré-registro) na avaliação oficial.

Regra do detector de voz no treino; depois as saídas do Whisper em todas as
gravações de teste (duas versões do detector, escolha forçada, large-v3) sem
acerto; a verificação de defeito de instalação antes de qualquer acerto; e só
então os acertos, a partir das saídas guardadas. A saída oficial grava a outra
versão do detector, o large-v3 e os itens 15 a 18 nos arquivos que a análise lê.

Transcritores e pontuador falsos, áudio sintético (senoides), wav2vec minúsculo:
validam o encanamento, não dizem nada sobre AFI.
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src import avaliacao_estudo, exportar_acertos
from src import saidas_do_whisper as SW
from src.defeito_de_instalacao import DefeitoDeInstalacao
from src.saidas_do_whisper import COM_DETECTOR, SEM_DETECTOR

from tests import lote_sintetico as L

RAIZ = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "analise_ordem_22", RAIZ / "analise" / "analise_do_estudo.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


def _ler_csv(caminho):
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        return list(leitor.fieldnames), list(leitor)


def _sem_coluna(caminho, coluna):
    colunas, linhas = _ler_csv(caminho)
    assert coluna in colunas
    colunas = [c for c in colunas if c != coluna]
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)


# falsos

def _pela_frequencia(sinal, taxa, frequencias):
    espectro = np.abs(np.fft.rfft(sinal))
    freq = np.fft.rfftfreq(len(sinal), d=1 / taxa)[int(np.argmax(espectro))]
    return min(frequencias, key=lambda k: abs(frequencias[k] - freq))


class GenericoFalso:
    """O WhisperX falso: transcreve a frase pela frequência. `esvaziar_primeira`
    esvazia a primeira gravação pedida com o detector; `sem_detector_diz` troca o texto
    da versão sem detector;
    `falhar_sempre` falha em tudo; `falhas_antes_de_responder` falha as primeiras
    chamadas (a nova tentativa do campo 22)."""

    def __init__(self, frequencias, esvaziar_primeira=False, sem_detector_diz=None,
                 falhar_sempre=False, falhas_antes_de_responder=0):
        self.frequencias = frequencias
        self.esvaziar_primeira = esvaziar_primeira
        self.sem_detector_diz = sem_detector_diz
        self.falhar_sempre = falhar_sempre
        self.falhas_restantes = falhas_antes_de_responder
        self.pedidos = []
        self.com_texto_inicial = []

    def transcrever(self, sinal, taxa):
        # como o transcritor do estudo: a versão simples é a sem detector (campo 15)
        return self.transcrever_detalhado(sinal, taxa, sem_detector=True)["texto"]

    def transcrever_detalhado(self, sinal, taxa, sem_detector=False, initial_prompt=None):
        if initial_prompt is None:
            self.pedidos.append(sem_detector)
        else:
            # item 15 do campo 23: o Genérico sem detector, com as frases como texto inicial
            self.com_texto_inicial.append((sem_detector, initial_prompt))
        if self.falhar_sempre:
            raise RuntimeError("ponte fora do ar (falso)")
        if self.falhas_restantes:
            self.falhas_restantes -= 1
            raise RuntimeError("primeira tentativa falhou (falso)")
        if not sem_detector and self.esvaziar_primeira:
            self.esvaziar_primeira = False
            return {"texto": "", "trechos": 0, "sem_detector": False}
        if sem_detector and self.sem_detector_diz is not None:
            return {"texto": self.sem_detector_diz, "trechos": 1, "sem_detector": True}
        return {"texto": _pela_frequencia(sinal, taxa, self.frequencias), "trechos": 1,
                "sem_detector": sem_detector}


class PontuadorFalsoPelaFrequencia:
    """Escolha forçada falsa: a frase ouvida tem nota -1, as outras -5; diante de
    silêncio todas têm -2. Tem o modo livre do item 18."""

    def __init__(self, frequencias):
        self.frequencias = frequencias
        self.silencios = 0

    def pontuar(self, sinal, taxa, textos):
        sinal = np.asarray(sinal)
        if not sinal.any():
            self.silencios += 1
            return [{"log_verossimilhanca": -2.0, "tokens_pontuados": 2} for _ in textos]
        ouvida = _pela_frequencia(sinal, taxa, self.frequencias)
        return [{"log_verossimilhanca": -1.0 if t.rstrip(".").lower() == ouvida else -5.0,
                 "tokens_pontuados": 2} for t in textos]

    def transcrever_livre(self, sinal, taxa):
        return {"texto": _pela_frequencia(sinal, taxa, self.frequencias),
                "cortado_em_30s": False}


# a fase sozinha, num banco em memória

FREQ = {"a": 200.0, "b": 400.0, "c": 800.0}
TAXA = 16000


def _seno(freq, n=4000):
    t = np.arange(n) / TAXA
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _banco_em_memoria():
    """Duas pessoas com AFI e uma típica; 2 de treino e 1 de teste por frase."""
    banco, metas, usados = {}, {}, {}
    for p, grupo in (("P001", "afi"), ("P002", "afi"), ("P003", "tipico")):
        sinais, rotulos, conjuntos, arquivos = [], [], [], []
        for f in FREQ:
            for conjunto in ("treino", "treino", "teste"):
                sinais.append(_seno(FREQ[f], 4000 + len(sinais)))
                rotulos.append(f)
                conjuntos.append(conjunto)
                arquivos.append("{}_{}_{}.wav".format(p, f, len(arquivos)))
        banco[p] = {"grupo": grupo, "sinais": sinais, "rotulos": rotulos,
                    "conjuntos": conjuntos, "arquivos": arquivos}
        metas[p] = {"classes": sorted(FREQ),
                    "divisao": {"treino": [i for i, c in enumerate(conjuntos) if c == "treino"],
                                "teste": [i for i, c in enumerate(conjuntos) if c == "teste"]}}
        usados[p] = {"frases_alvo": {f: f for f in FREQ}}
    return banco, metas, usados


def _config():
    from src.config import carregar_config
    return carregar_config()


def _fase(generico=None, large=None, pontuador=None, pessoas=None):
    banco, metas, usados = _banco_em_memoria()
    sistemas = {"generico": generico or GenericoFalso(FREQ),
                "large_v3": large or GenericoFalso(FREQ),
                "escolha_forcada": pontuador or PontuadorFalsoPelaFrequencia(FREQ)}
    return SW.executar_saidas_brutas(_config(), pessoas or ["P001", "P002", "P003"], banco,
                                     metas, usados, sistemas)


def test_principal_e_large_v3_sem_detector_fixos_e_o_treino_nao_e_transcrito():
    # campo 15: a versão sem detector é fixada no registro; não há regra no treino
    generico, large = GenericoFalso(FREQ), GenericoFalso(FREQ)
    fase = _fase(generico=generico, large=large)
    assert fase["versao_da_principal"] == SEM_DETECTOR
    assert fase["outra_versao"] == COM_DETECTOR
    assert fase["detector_de_voz"]["versao"] == SEM_DETECTOR
    assert "fixada no registro" in fase["detector_de_voz"]["motivo"]
    # só as gravações de teste: 3 pessoas x 3 de teste x 2 versões; nada do treino
    assert len(generico.pedidos) == 18
    assert sorted(generico.pedidos) == [False] * 9 + [True] * 9
    assert set(large.pedidos) == {True} and len(large.pedidos) == 9


def test_esvaziada_no_teste_nao_muda_a_versao_da_principal():
    fase = _fase(generico=GenericoFalso(FREQ, esvaziar_primeira=True))
    assert fase["versao_da_principal"] == SEM_DETECTOR


def test_nova_tentativa_antes_de_contar_falha():
    fase = _fase(generico=GenericoFalso(FREQ, falhas_antes_de_responder=1))
    primeira = fase["por_pessoa"]["P001"]
    # a primeira chamada falhou e a nova tentativa respondeu: nada em falha
    assert not any(r["falha"] for r in primeira["com_detector"] + primeira["sem_detector"])


def test_large_v3_com_falha_em_tudo_e_defeito_de_instalacao():
    with pytest.raises(DefeitoDeInstalacao, match="large_v3"):
        _fase(large=GenericoFalso(FREQ, falhar_sempre=True))


def test_sem_um_executor_registrado_e_defeito():
    banco, metas, usados = _banco_em_memoria()
    with pytest.raises(DefeitoDeInstalacao, match="large_v3"):
        SW.executar_saidas_brutas(_config(), ["P001"], banco, metas, usados,
                                  {"generico": GenericoFalso(FREQ), "large_v3": None,
                                   "escolha_forcada": PontuadorFalsoPelaFrequencia(FREQ)})


def test_ponte_sem_o_numero_de_trechos_e_defeito():
    class SemTrechos(GenericoFalso):
        def transcrever_detalhado(self, sinal, taxa, sem_detector=False,
                                  initial_prompt=None):
            return {"texto": "a", "trechos": None}
    with pytest.raises(DefeitoDeInstalacao, match="trechos"):
        _fase(generico=SemTrechos(FREQ))


def test_silencio_uma_vez_por_sequencia_para_o_lote_inteiro():
    pontuador = PontuadorFalsoPelaFrequencia(FREQ)
    fase = _fase(pontuador=pontuador)
    assert pontuador.silencios == 1
    assert fase["silencio"]["falha"] is False
    # o treino do próprio participante também é pontuado (item 16)
    assert len(fase["por_pessoa"]["P001"]["escolha_forcada_no_treino"]) == 6


def test_gravado_devolve_o_guardado_e_recusa_o_que_nao_foi_guardado():
    sinais = [_seno(200.0), _seno(400.0)]
    gravado = SW.TranscritorGravado(sinais, [{"texto": "a", "trechos": 1, "falha": False},
                                             {"texto": None, "falha": True,
                                              "tipo": "RuntimeError"}])
    assert gravado.transcrever(sinais[0], TAXA) == "a"
    with pytest.raises(RuntimeError, match="nova tentativa"):
        gravado.transcrever(sinais[1], TAXA)
    # sinal que a fase não guardou não é falha contável: para o lote
    with pytest.raises(SW.SaidaNaoGuardada, match="sem saída guardada"):
        gravado.transcrever(_seno(800.0), TAXA)
    assert not issubclass(SW.SaidaNaoGuardada, (RuntimeError, ValueError, OSError))


def test_sinal_diferente_na_avaliacao_para_o_genérico_e_nao_vira_falha():
    from src import evaluate

    sinais = [_seno(FREQ[f]) for f in FREQ]
    respostas = [{"texto": f, "trechos": 1, "falha": False} for f in FREQ]
    gravado = SW.TranscritorGravado(sinais, respostas)
    outros = [s * 0.5 for s in sinais]
    with pytest.raises(SW.SaidaNaoGuardada):
        evaluate.avaliar_transcricao(outros, list(FREQ), {f: f for f in FREQ}, gravado,
                                     TAXA)


def test_silencio_que_falha_e_defeito_de_instalacao():
    class SemSilencio(PontuadorFalsoPelaFrequencia):
        def pontuar(self, sinal, taxa, textos):
            if not np.asarray(sinal).any():
                raise ValueError("silêncio recusado (falso)")
            return super().pontuar(sinal, taxa, textos)
    with pytest.raises(DefeitoDeInstalacao, match="silêncio"):
        _fase(pontuador=SemSilencio(FREQ))


def test_lote_sem_ninguem_com_afi_roda_as_saidas_sem_depender_do_treino():
    # sem regra no treino, o lote só com o grupo típico tem as saídas e a versão fixa
    fase = _fase(pessoas=["P003"])
    assert fase["versao_da_principal"] == SEM_DETECTOR
    assert len(fase["por_pessoa"]["P003"]["sem_detector"]) == 3


def test_falha_em_todas_de_um_sistema_vira_bloco_com_falha_em_tudo():
    sinais = [_seno(FREQ[f]) for f in FREQ]
    respostas = [{"texto": None, "trechos": None, "falha": True, "tipo": "RuntimeError"}
                 for _ in sinais]
    bloco = SW.sistema_de_transcricao_gravada(sinais, list(FREQ), {f: f for f in FREQ},
                                              respostas, TAXA)
    assert bloco["falhas"] == [0, 1, 2] and bloco["acertos"] == [0.0, 0.0, 0.0]
    assert "falha_em_todas" in bloco


# o lote de ponta a ponta, com a saída oficial

@pytest.fixture
def banco_de_ponta_a_ponta(tmp_path):
    from tests.campo_15_sistemas.test_fluxo_do_lote_de_ponta_a_ponta import PESSOAS, _montar
    from tests.apoio_do_banco import FREQUENCIAS
    return _montar(tmp_path), PESSOAS, FREQUENCIAS


def _sistemas(frequencias, **generico):
    return {"generico": GenericoFalso(frequencias, **generico),
            "large_v3": GenericoFalso(frequencias),
            "escolha_forcada": PontuadorFalsoPelaFrequencia(frequencias)}


def test_lote_aplica_a_ordem_e_a_saida_grava_o_que_a_analise_le(banco_de_ponta_a_ponta):
    from tests.apoio_do_banco import fabrica_extrator_minusculo

    config, pessoas, freq = banco_de_ponta_a_ponta
    # a versão sem detector "ouve" sempre "grave": a principal (sem detector, fixada no
    # registro) só acerta "grave"; a outra versão, com detector, tudo
    sistemas = _sistemas(freq, sem_detector_diz="grave")
    lote = avaliacao_estudo.avaliar_estudo_em_lote(
        config, pessoas, fabrica_extrator=fabrica_extrator_minusculo,
        transcritor=sistemas["generico"], sistemas_do_whisper=sistemas)
    ordem = lote["ordem_do_campo_22"]
    assert ordem["aplicada"] and ordem["versao_da_principal"] == SEM_DETECTOR
    assert ordem["item_15"]["executado"] is True
    assert len(ordem["item_15"]["texto_inicial"]) == 1
    pasta = avaliacao_estudo.gravar_avaliacao_oficial(config, lote)["resultados"]

    linhas = A.ler(str(pasta))
    generico = [l for l in linhas if l["condicao"] == "generico"]
    assert generico and all((l["acerto"] == 1.0) == (l["frase"] == "grave")
                            for l in generico)
    personalizado = [l for l in linhas if l["condicao"] == "personalizado"]
    for bloco, nome in exportar_acertos.ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO.items():
        colunas, _ = _ler_csv(pasta / nome)
        assert colunas == list(exportar_acertos.COLUNAS_DE_SISTEMA_POR_GRAVACAO), nome
        lidas = A.ler_sistema_por_gravacao(str(pasta), nome)
        usados, _f, D, fora = A.tabela_contra_o_personalizado(
            personalizado, lidas, set(pessoas), nome)
        assert usados == sorted(pessoas) and fora == {}, nome
    outra = A.ler_sistema_por_gravacao(str(pasta), A.ARQUIVO_DA_OUTRA_VERSAO_DO_VAD)
    assert all(l["acerto"] == 1.0 for l in outra)
    # item 15: o Genérico sem detector com o texto inicial (o falso "ouve" sempre "grave" sem
    # detector), e não a outra versão do detector, que acerta tudo
    quinze = A.ler_sistema_por_gravacao(str(pasta), "generico_com_frases_como_contexto.csv")
    assert quinze and all((l["acerto"] == 1.0) == (l["frase"] == "grave") for l in quinze)
    assert {t for _s, t in sistemas["generico"].com_texto_inicial} and \
        {s for s, _t in sistemas["generico"].com_texto_inicial} == {True}
    documento = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    declarado = documento["metadados"]["ordem_do_campo_22"]
    assert declarado["arquivos"]["generico_large_v3.csv"]["linhas"] == len(generico)
    item_15 = declarado["arquivos"]["generico_com_frases_como_contexto.csv"]
    assert item_15["arquivo"] == "generico_com_frases_como_contexto.csv"
    assert item_15["linhas"] == len(generico)
    # nenhum texto transcrito na pasta pública
    assert "texto" not in json.dumps(declarado["contagens_por_participante"])


def test_defeito_de_instalacao_para_o_lote_antes_de_qualquer_acerto(banco_de_ponta_a_ponta,
                                                                     monkeypatch):
    from tests.apoio_do_banco import fabrica_extrator_minusculo

    config, pessoas, freq = banco_de_ponta_a_ponta
    sistemas = _sistemas(freq)
    sistemas["large_v3"] = GenericoFalso(freq, falhar_sempre=True)
    monkeypatch.setattr(avaliacao_estudo, "avaliar_condicoes_no_teste",
                        lambda *a, **k: pytest.fail("acerto calculado antes da verificação"))
    with pytest.raises(DefeitoDeInstalacao, match="large_v3"):
        avaliacao_estudo.avaliar_estudo_em_lote(
            config, pessoas, fabrica_extrator=fabrica_extrator_minusculo,
            transcritor=sistemas["generico"], sistemas_do_whisper=sistemas)


def test_lote_sem_os_executores_declara_e_nao_grava_os_arquivos(banco_de_ponta_a_ponta):
    from tests.campo_15_sistemas.test_fluxo_do_lote_de_ponta_a_ponta import _TranscritorPelaFrequencia
    from tests.apoio_do_banco import fabrica_extrator_minusculo

    config, pessoas, _freq = banco_de_ponta_a_ponta
    lote = avaliacao_estudo.avaliar_estudo_em_lote(
        config, pessoas, fabrica_extrator=fabrica_extrator_minusculo,
        transcritor=_TranscritorPelaFrequencia())
    assert lote["ordem_do_campo_22"]["aplicada"] is False
    pasta = avaliacao_estudo.gravar_avaliacao_oficial(config, lote)["resultados"]
    for nome in exportar_acertos.ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO.values():
        assert not (pasta / nome).exists()
    documento = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    motivo = documento["metadados"]["ordem_do_campo_22"]["arquivos"][
        "generico_large_v3.csv"]["motivo"]
    assert "sistemas_do_whisper" in motivo


# ida e volta com a análise e mutações, em lote sintético

def _bloco(verdadeiros, acertos_por_indice, falhas=()):
    n = len(verdadeiros)
    return {"verdadeiros": list(verdadeiros),
            "acertos": [0.0 if i in falhas else float(acertos_por_indice(i)) for i in range(n)],
            "empatadas_no_topo": [[] for _ in range(n)], "falhas": list(falhas),
            "esvaziadas": [], "predicoes": [None] * n}


def _gravar_sistemas(pasta, falha_total_em=None):
    """Quatro participantes; o sistema k erra as k primeiras gravações; o
    participante `falha_total_em` falha em todas em todos os sistemas."""
    registros = []
    for k, p in enumerate(("P1", "P2", "P3", "P4")):
        r = L.registro(p, erros_do_personalizado=set())
        v = [a["rotulo"] for a in r["arquivos_teste"]]
        falhas = range(len(v)) if p == falha_total_em else ()
        for bloco in exportar_acertos.ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO:
            r[bloco] = _bloco(v, lambda i, k=k: i >= k + 1, falhas)
        registros.append(r)
    lote = L.lote(registros)
    exportar_acertos.gravar_acertos_csv(lote, {}, pasta)
    for bloco in exportar_acertos.ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO:
        linhas, indisponivel = exportar_acertos.linhas_de_sistema_por_gravacao(lote, bloco)
        assert indisponivel == {}
        exportar_acertos.gravar_sistema_por_gravacao_csv(linhas, pasta, bloco)


def _ganho(k):
    """Personalizado acerta tudo; o sistema erra as k + 1 primeiras gravações
    (frase "a": índices 0 a 2; "b": 3 a 5)."""
    pers = np.ones(12)
    sist = np.ones(12)
    sist[: k + 1] = 0.0
    return float(np.mean([(pers[i:i + 3] - sist[i:i + 3]).mean() for i in range(0, 12, 3)]))


def test_causa_por_gravacao_separa_falha_esvaziada_e_transcricao_vazia():
    """Coluna `causa` dos arquivos por gravação: registro descritivo, que a análise não lê;
    separa a gravação esvaziada pelo detector da transcrição vazia (campo 16) e da falha do
    programa (campo 22)."""
    from src.transcritor import SEM_CORRESPONDENCIA
    r = L.registro("P1", erros_do_personalizado=set())
    v = [a["rotulo"] for a in r["arquivos_teste"]]
    bloco = _bloco(v, lambda i: i == 3, falhas=(0,))
    bloco["esvaziadas"] = [1]
    bloco["predicoes"] = [None, None, SEM_CORRESPONDENCIA] + [None] * (len(v) - 3)
    r["generico_large_v3"] = bloco
    linhas, _ = exportar_acertos.linhas_de_sistema_por_gravacao(L.lote([r]),
                                                                "generico_large_v3")
    assert [l["causa"] for l in linhas[:5]] == [
        "falha_tecnica", "esvaziada_pelo_detector", "sem_saida", "acertou", "predicao_errada"]
    assert [l["falha"] for l in linhas[:3]] == ["1", "0", "0"]


def test_nomes_dos_arquivos_sao_os_que_a_analise_procura():
    nomes = exportar_acertos.ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO
    assert nomes["generico_large_v3"] == A.ARQUIVO_DO_LARGE_V3
    assert nomes["generico_outra_versao_do_vad"] == A.ARQUIVO_DA_OUTRA_VERSAO_DO_VAD
    assert nomes["escolha_forcada_calibrada_no_participante"] == A.ARQUIVOS_DOS_ITENS_15_A_18["16"][0]
    assert nomes["molde_dtw"] == A.ARQUIVOS_DOS_ITENS_15_A_18["17"][0]
    assert nomes["transcricao_livre_no_executor_da_escolha_forcada"] == \
        A.ARQUIVOS_DOS_ITENS_15_A_18["18"][0]


def test_ida_e_volta_large_v3_tira_quem_falhou_em_tudo(tmp_path):
    _gravar_sistemas(tmp_path, falha_total_em="P4")
    linhas = A.ler(str(tmp_path))
    r = A.comparacao_secundaria_large_v3(["P1", "P2", "P3", "P4"], linhas, dict(A.CHAVES),
                                         str(tmp_path))
    assert r["disponivel"] and "p" not in r
    assert "P4" in r["fora_e_por_que"] and r["falhas_por_participante"] == {"P4": 12}
    assert r["ganho_por_participante"] == pytest.approx({p: _ganho(k) for k, p in
                                                        enumerate(("P1", "P2", "P3"))})


def test_mutacao_large_v3_sem_falha_ou_sem_gravacao(tmp_path):
    _gravar_sistemas(tmp_path, falha_total_em="P4")
    linhas = A.ler(str(tmp_path))
    _sem_coluna(tmp_path / A.ARQUIVO_DO_LARGE_V3, "falha")
    r = A.comparacao_secundaria_large_v3(["P1", "P2", "P3", "P4"], linhas, dict(A.CHAVES),
                                         str(tmp_path))
    # sem `falha`, P4 entraria com erro em tudo: o ganho artificial do campo 22
    assert "P4" in r["ganho_por_participante"]
    _sem_coluna(tmp_path / A.ARQUIVO_DO_LARGE_V3, "gravacao")
    r = A.comparacao_secundaria_large_v3(["P1", "P2", "P3", "P4"], linhas, dict(A.CHAVES),
                                         str(tmp_path))
    assert r["disponivel"] is False and "gravacao" in r["motivo"]


def _sensibilidade_2(pasta):
    linhas = A.ler(str(pasta))
    partes = {"1a": {"estado": "sustentada", "teste": {}}, "1b": {"estado": "nao_testada"},
              "1c": {"estado": "nao_testada", "principal": {}}}
    s = A.sensibilidades_da_h1(linhas, str(pasta), ["P1", "P2", "P3"], partes,
                               dict(A.CHAVES), "em_verificacao")
    return s["partes"]["1a"]["linhas"]["2"]


def test_ida_e_volta_outra_versao_do_detector_na_sensibilidade_2(tmp_path):
    _gravar_sistemas(tmp_path)
    item = _sensibilidade_2(tmp_path)
    assert item["executada"] is True and item["n"] == 3
    assert item["ganho_medio"] == pytest.approx(np.mean([_ganho(k) for k in range(3)]))


@pytest.mark.parametrize("coluna", ["acerto", "gravacao", "frase"])
def test_mutacao_outra_versao_sem_coluna_do_contrato(tmp_path, coluna):
    _gravar_sistemas(tmp_path)
    _sem_coluna(tmp_path / A.ARQUIVO_DA_OUTRA_VERSAO_DO_VAD, coluna)
    item = _sensibilidade_2(tmp_path)
    assert item["executada"] is False and coluna in item["motivo"]


def test_ida_e_volta_itens_15_a_18_e_o_15_sem_arquivo_nao_roda(tmp_path):
    _gravar_sistemas(tmp_path)
    linhas = A.ler(str(tmp_path))
    r = A.comparacoes_15_a_18(linhas, str(tmp_path), ["P1", "P2", "P3"], dict(A.CHAVES))
    for item in ("15", "16", "17", "18"):
        assert r[item]["executada"] is True, item
        assert r[item]["ganho_medio"] == pytest.approx(np.mean([_ganho(k) for k in range(3)]))
        assert "p" not in r[item] and r[item]["intervalo_95"]["nivel"] == 0.95
    _sem_coluna(tmp_path / A.ARQUIVOS_DOS_ITENS_15_A_18["17"][0], "acerto")
    r = A.comparacoes_15_a_18(linhas, str(tmp_path), ["P1", "P2", "P3"], dict(A.CHAVES))
    assert r["17"]["executada"] is False and "acerto" in r["17"]["motivo"]
    # sem o arquivo do item 15 (lote sem a ordem do campo 22), o item fica como não executado
    arquivo_15 = tmp_path / A.ARQUIVOS_DOS_ITENS_15_A_18["15"][0]
    arquivo_15.rename(tmp_path / "guardado_fora.csv")
    r = A.comparacoes_15_a_18(linhas, str(tmp_path), ["P1", "P2", "P3"], dict(A.CHAVES))
    assert r["15"]["executada"] is False and "sem generico_com_frases" in r["15"]["motivo"]


# linha de comando e o modo livre da ponte

def test_cli_abre_o_large_v3_com_os_pesos_registrados_e_passa_os_tres(monkeypatch):
    from scripts import avaliar_estudo as cli
    from src.config import carregar_config

    config = carregar_config()
    pedidos = []
    monkeypatch.setattr(cli, "_conferir_divisao_registrada", lambda c, p: None)
    monkeypatch.setattr(cli, "criar_transcritor",
                        lambda c, opcoes=None: pedidos.append(opcoes) or "large")
    sistemas = cli._sistemas_do_campo_22(config, "medio", "pontuador")
    assert sistemas == {"generico": "medio", "large_v3": "large",
                        "escolha_forcada": "pontuador"}
    opcoes = pedidos[0]
    assert opcoes["modelo"] == "large-v3"
    assert opcoes["revisao"] == config["condicoes"]["generico_large_v3"]["revisao"]
    assert opcoes["sha256_dos_arquivos"] == \
        config["condicoes"]["generico_large_v3"]["sha256_dos_arquivos"]
    # o resto (idioma, venv) é o do Genérico: muda só o modelo
    assert opcoes["idioma"] == config["condicoes"]["generico"]["idioma"]


def test_cli_entrega_os_executores_ao_lote_e_fecha_todos(monkeypatch, tmp_path):
    from scripts import avaliar_estudo as cli

    class Aberto:
        def __init__(self):
            self.fechado = False

        def fechar(self):
            self.fechado = True
    medio, large, pontuador = Aberto(), Aberto(), Aberto()
    observado = {}
    monkeypatch.setattr(cli, "_git", lambda *_a: "")
    monkeypatch.setattr(cli, "carregar_config", lambda _c: {"cfg": True})
    monkeypatch.setattr(cli, "conferir_selecao_registrada", lambda _c: [])
    monkeypatch.setattr(cli, "_conferir_divisao_registrada", lambda c, p: None)
    monkeypatch.setattr(cli, "criar_transcritor",
                        lambda _c, opcoes=None: large if opcoes else medio)
    monkeypatch.setattr(cli, "opcoes_do_large_v3", lambda _c: {"modelo": "large-v3"})
    monkeypatch.setattr(cli, "_pontuador_forcado_ou_nada", lambda _c: pontuador)
    monkeypatch.setattr(cli, "_metadados_do_ambiente", lambda: {})
    monkeypatch.setattr(cli, "sti_do_banco", lambda c, p: ({}, {}))
    monkeypatch.setattr(cli, "variacao_do_banco", lambda c, p: ({}, {}))
    monkeypatch.setattr(cli, "inteligibilidade_no_treino", lambda c, p, t: "não pedida")
    monkeypatch.setattr(cli, "_datas_das_sessoes_ou_nada", lambda c, p: None)

    def avaliar(config, participantes, transcritor=None, pontuador_forcado=None,
                sistemas_do_whisper=None):
        observado["sistemas"] = sistemas_do_whisper
        return {"esquema": "avaliacao_oficial"}
    monkeypatch.setattr(cli, "avaliar_estudo_em_lote", avaliar)
    monkeypatch.setattr(cli, "gravar_avaliacao_oficial",
                        lambda *a, **k: {"resultados": tmp_path,
                                         "auditoria_protegida": tmp_path})
    assert cli.main(["P001"]) == 0
    assert observado["sistemas"] == {"generico": medio, "large_v3": large,
                                     "escolha_forcada": pontuador}
    assert medio.fechado and large.fechado and pontuador.fechado


PONTE_FALSA = r'''
import json, sys
print(json.dumps({"pronto": True, "pesos": {"sha256_do_checkpoint": "abc"}}), flush=True)
for linha in sys.stdin:
    p = json.loads(linha)
    if p.get("modo") != "livre":
        print(json.dumps({"id": p["id"], "erro": "esperava o modo livre"}), flush=True)
    elif p["taxa"] != 16000:
        print(json.dumps({"id": p["id"], "erro": "taxa"}), flush=True)
    else:
        print(json.dumps({"id": p["id"], "texto": "me ajuda", "cortado_em_30s": True}),
              flush=True)
'''


def test_modo_livre_do_executor_pytorch_fala_o_protocolo_da_ponte(tmp_path):
    from src.escolha_forcada import PontuadorWhisperPyTorch

    ponte = tmp_path / "ponte_falsa.py"
    ponte.write_text(PONTE_FALSA, encoding="utf-8")
    p = PontuadorWhisperPyTorch("ckpt.pt", "abc", caminho_python=sys.executable)
    p.caminho_ponte = ponte
    try:
        assert p.transcrever_livre(np.zeros(160, np.float32) + 0.1, 16000) == {
            "texto": "me ajuda", "cortado_em_30s": True}
        with pytest.raises(ValueError, match="taxa"):
            p.transcrever_livre(np.zeros(160, np.float32) + 0.1, 8000)
    finally:
        p.fechar()
