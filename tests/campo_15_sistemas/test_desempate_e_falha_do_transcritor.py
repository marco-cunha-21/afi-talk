"""Desempate do kNN pelo vizinho mais próximo e falha do Whisper numa gravação
(= erro do Genérico). Tudo sintético: pontos à mão e transcritores falsos; vale
para o encanamento, não diz nada sobre AFI.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.classifier import (
    DELTA_DO_DESEMPATE,
    KNNDesempatePeloMaisProximo,
    criar_knn,
    criar_regressao_logistica,
)
from src.evaluate import avaliar_loo, avaliar_transcricao, avaliar_treino_teste
from src.transcritor import FALHA_DO_TRANSCRITOR


# O desempate do kNN

X3 = np.array([[0.0], [0.5], [1.0]])
Y3 = ["a", "b", "c"]


def test_empate_de_votos_vai_para_o_vizinho_mais_proximo():
    modelo = KNNDesempatePeloMaisProximo(n_neighbors=3).fit(X3, Y3)
    # 0,45 está mais perto de "b" (0,5); pela ordem alfabética sairia "a"
    assert modelo.predict(np.array([[0.45]]))[0] == "b"
    assert modelo.predict(np.array([[0.95]]))[0] == "c"
    havia, desfeito = modelo.empates_de_votos(np.array([[0.45]]))
    assert havia.tolist() == [True] and desfeito.tolist() == [True]


def test_empate_residual_a_mesma_distancia_fica_empatado_e_vale_1_sobre_t():
    """0,25 está à mesma distância de "a" (0) e de "b" (0,5): não há vizinho
    mais próximo, o vetor fica empatado e cada uma das duas vale 1/2; nada de
    desempate alfabético (que daria 1 a "a" e 0 a "b")."""
    modelo = KNNDesempatePeloMaisProximo(n_neighbors=2).fit(X3[:2], Y3[:2])
    probs = modelo.predict_proba(np.array([[0.25]]))[0]
    assert probs[0] == probs[1]
    r = avaliar_treino_teste(criar_knn(2), X3[:2], Y3[:2],
                             np.array([[0.25], [0.25]]), ["a", "b"])
    bloco = r["desempate_pelo_vizinho"]
    assert bloco["n_empates_de_votos"] == 2
    assert bloco["n_desfeitos_pelo_vizinho"] == 0
    assert bloco["n_residuais"] == 2
    assert bloco["taxa_de_empate_depois"] == pytest.approx(1.0)
    assert "1/t" in bloco["regra"]
    assert r["acertos"] == pytest.approx([0.5, 0.5]), (
        "o residual não valeu 1/2: voltou o alfabético ou o empate = erro")
    assert r["uar"] == pytest.approx(0.5)


def test_o_desempate_so_marca_a_ordem_e_nao_mexe_fora_do_empate():
    rng = np.random.default_rng(20260927)
    X = rng.normal(size=(40, 3))
    y = ["f{}".format(i % 4) for i in range(40)]
    Q = rng.normal(size=(30, 3))
    nosso = KNNDesempatePeloMaisProximo(n_neighbors=3).fit(X, y)
    from sklearn.neighbors import KNeighborsClassifier
    base = KNeighborsClassifier(n_neighbors=3).fit(X, y)
    p_nosso, p_base = nosso.predict_proba(Q), base.predict_proba(Q)
    assert np.allclose(p_nosso.sum(axis=1), 1.0)
    assert np.max(np.abs(p_nosso - p_base)) <= DELTA_DO_DESEMPATE + 1e-15
    havia, _ = nosso.empates_de_votos(Q)
    sem_empate = ~havia
    assert (nosso.predict(Q)[sem_empate] == base.predict(Q)[sem_empate]).all()


def test_taxa_de_empate_antes_e_depois_sai_no_loo():
    X = np.array([[0.0], [0.1], [1.0], [1.1], [2.0], [2.1]])
    y = ["a", "a", "b", "b", "c", "c"]
    r = avaliar_loo(criar_knn(2), X, y)
    bloco = r["desempate_pelo_vizinho"]
    assert bloco["n_empates_de_votos"] >= 1
    assert bloco["taxa_de_empate_antes"] == pytest.approx(
        bloco["n_empates_de_votos"] / 6)
    assert bloco["taxa_de_empate_depois"] == pytest.approx(
        bloco["n_residuais"] / 6)


def test_classificador_sem_knn_nao_ganha_bloco_de_desempate():
    r = avaliar_treino_teste(criar_regressao_logistica(1.0, 200, 0),
                             X3, Y3, X3, Y3)
    assert "desempate_pelo_vizinho" not in r


# Falha do transcritor numa gravação

FRASES = {"a": "vamos conversar", "b": "estou com fome", "c": "vamos brincar"}
SEGREDO = "SEGREDO que a crianca disse"


class _Transcritor:
    """Falso: `falhas[i]` = quantas vezes a gravação i falha antes de dar certo."""

    def __init__(self, textos, falhas, erro=RuntimeError):
        self.textos, self.falhas, self.erro = list(textos), dict(falhas), erro
        self.chamadas = 0

    def transcrever(self, sinal, taxa):
        self.chamadas += 1
        i = int(sinal[0])
        if self.falhas.get(i, 0) > 0:
            self.falhas[i] -= 1
            raise self.erro("ponte caiu. Log: " + SEGREDO)
        return self.textos[i]


def _sinais(n):
    return [np.full(10, float(i)) for i in range(n)]


def test_falha_persistente_numa_gravacao_e_erro_e_o_resto_continua():
    rotulos = ["a", "b", "c"]
    tr = _Transcritor([FRASES[r] for r in rotulos], {1: 99})
    r = avaliar_transcricao(_sinais(3), rotulos, FRASES, tr, 16000)
    assert r["predicoes"][1] == FALHA_DO_TRANSCRITOR
    assert r["acertos"] == [1, 0, 1]
    assert r["acuracia"] == pytest.approx(2 / 3)
    assert r["n_falhas_do_transcritor"] == 1
    assert r["falhas_do_transcritor"][0]["indice"] == 1
    assert r["falhas_do_transcritor"][0]["tentativas"] == 2
    assert SEGREDO not in json.dumps(
        {k: v for k, v in r["falhas_do_transcritor"][0].items()
         if k != "detalhe_protegido"})
    assert r["wer"]["por_gravacao"][1] is None


def test_falha_passageira_e_repetida_e_nao_vira_erro():
    rotulos = ["a", "b", "c"]
    tr = _Transcritor([FRASES[r] for r in rotulos], {1: 1})
    r = avaliar_transcricao(_sinais(3), rotulos, FRASES, tr, 16000)
    assert r["n_falhas_do_transcritor"] == 0
    assert r["acertos"] == [1, 1, 1]
    assert tr.chamadas == 4


def test_falha_em_todas_as_gravacoes_para_alto_sem_vazar_o_log():
    rotulos = ["a", "b", "c"]
    tr = _Transcritor([""] * 3, {0: 99, 1: 99, 2: 99})
    with pytest.raises(RuntimeError, match="todas as 3 gravações") as erro:
        avaliar_transcricao(_sinais(3), rotulos, FRASES, tr, 16000)
    assert SEGREDO not in str(erro.value)
    from src.evaluate import PaneDoTranscritor
    assert isinstance(erro.value, PaneDoTranscritor)


def test_defeito_de_codigo_no_transcritor_nao_vira_erro_do_generico():
    rotulos = ["a", "b", "c"]
    tr = _Transcritor([FRASES[r] for r in rotulos], {1: 99}, erro=TypeError)
    with pytest.raises(TypeError):
        avaliar_transcricao(_sinais(3), rotulos, FRASES, tr, 16000)


def test_detalhe_protegido_nunca_vai_para_a_saida_publica(tmp_path):
    import copy

    from src import avaliacao_estudo
    from src.config import carregar_config
    from conftest import lote_sintetico_sem_escolha_forcada
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    config = copy.deepcopy(carregar_config())
    config["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    config["caminhos"]["store"] = str(tmp_path / "store")
    config["caminhos"]["resultados"] = str(tmp_path / "results")
    lote_sintetico_sem_escolha_forcada(config)
    lote = _lote()
    g = lote["registros"][0]["resultados"]["generico"]
    g["predicoes"][1] = FALHA_DO_TRANSCRITOR
    g["n_falhas_do_transcritor"] = 1
    g["falhas_do_transcritor"] = [{
        "indice": 1, "tentativas": 2, "tipos": ["RuntimeError"] * 2,
        "motivo": "falhou", "detalhe_protegido": [SEGREDO, SEGREDO]}]
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(config, lote)
    for arquivo in saidas["resultados"].iterdir():
        if arquivo.suffix in (".json", ".csv", ".md", ".yaml"):
            assert SEGREDO not in arquivo.read_text(encoding="utf-8"), arquivo.name
    publico = json.loads((saidas["resultados"] / "avaliacao.json").read_text(
        encoding="utf-8"))
    assert publico["registros"][0]["resultados"]["generico"][
        "n_falhas_do_transcritor"] == 1
    protegido = json.loads(open(saidas["auditoria_protegida"],
                                encoding="utf-8").read())
    assert SEGREDO in json.dumps(protegido, ensure_ascii=False)
    tabela = (saidas["resultados"] / "tabela_resumo.md").read_text(encoding="utf-8")
    assert "| P001 | generico | 1 |" in tabela


def test_exportador_marca_falha_tecnica_e_confere_a_contagem(tmp_path):
    from src import exportar_acertos
    from tests.campo_15_sistemas.test_exportador_de_acertos import _lote as lote_exp, _sti

    lote, _ = lote_exp()
    g = lote["registros"][0]["resultados"]["generico"]
    g["predicoes"][3] = FALHA_DO_TRANSCRITOR
    g["acertos"][3] = 0
    g["n_falhas_do_transcritor"] = 1
    caminho = exportar_acertos.gravar_acertos_csv(lote, _sti(), tmp_path)
    import csv
    with open(caminho, encoding="utf-8") as f:
        falhas = [l for l in csv.DictReader(f) if l["causa"] == "falha_tecnica"]
    assert len(falhas) == 1
    assert falhas[0]["acerto"] == "0" and falhas[0]["predito"] == ""
    g["n_falhas_do_transcritor"] = 2
    with pytest.raises(ValueError, match="n_falhas_do_transcritor"):
        exportar_acertos.gravar_acertos_csv(lote, _sti(), tmp_path / "x")


def test_wer_e_cer_somados_por_participante_com_jiwer():
    """Campo 16: erros somados sobre o total de palavras (e de caracteres) das
    frases pedidas, com o jiwer, depois da normalização da associação. A
    falha do transcritor fica fora e contada; transcrição vazia conta todas as
    palavras como remoções."""
    import jiwer
    from src.transcritor import normalizar_texto

    rotulos = ["a", "b", "c", "a"]
    textos = [FRASES["a"], "xyz " + FRASES["b"], "", FRASES["a"]]
    tr = _Transcritor(textos, {3: 99})
    r = avaliar_transcricao(_sinais(4), rotulos, FRASES, tr, 16000)
    ref = [normalizar_texto(FRASES[x]) for x in rotulos[:3]]
    hip = [normalizar_texto(t) for t in textos[:3]]
    erros = sum(len(x.split()) for x in ref[2:3])          # a vazia: todas removidas
    erros += jiwer.process_words(ref[:2], hip[:2]).insertions + \
        jiwer.process_words(ref[:2], hip[:2]).substitutions + \
        jiwer.process_words(ref[:2], hip[:2]).deletions
    total = sum(len(x.split()) for x in ref)
    assert r["wer"]["somada"] == pytest.approx(erros / total)
    assert r["wer"]["contagens"]["gravacoes"] == 3
    assert r["wer"]["falhas_do_transcritor_fora"] == 1
    # campo 16: sem a taxa de erro de caracteres; com a fração igual à frase pedida
    assert "cer_somada" not in r["wer"]
    iguais = sum(1 for a, b in zip(ref, hip) if a == b)
    assert r["wer"]["fracao_igual_a_frase_pedida"] == pytest.approx(iguais / 3)
    # a média por gravação continua, rotulada como não registrada
    assert "não registrada" in r["wer"]["media_papel"]
