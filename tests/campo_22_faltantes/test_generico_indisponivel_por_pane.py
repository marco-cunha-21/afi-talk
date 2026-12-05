"""Pane total do transcritor numa pessoa: o Genérico fica indisponível só para ela.

Quando o transcritor falha em todas as gravações de teste de uma pessoa, nenhuma
tentativa de reconhecimento rodou: o lote segue, a pessoa entra com o Personalizado
e o Entre-pessoas, e o motivo sai no registro e na tabela. Falha em parte das
gravações continua contando como erro. Pane em todos os participantes aponta para
a instalação, e o lote para sem gravar nada.

Áudio sintético (senoides), wav2vec minúsculo aleatório, tudo em tmp_path.
"""
import copy
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src import avaliacao_estudo, evaluate
from src import exportar_acertos as E

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

RAIZ = Path(__file__).resolve().parents[2]
FRASES = {"a": "alfa", "b": "beta", "c": "gama"}


class _Falha:
    """Transcritor que falha `vezes[i]` vezes na gravação i (sinal[0] = i)."""

    def __init__(self, vezes, erro=RuntimeError):
        self.vezes, self.erro = dict(vezes), erro

    def transcrever(self, sinal, taxa):
        i = int(sinal[0])
        if self.vezes.get(i, 0) > 0:
            self.vezes[i] -= 1
            raise self.erro("falhou")
        return FRASES["abc"[i]]


def _sinais(n):
    return [np.full(10, float(i)) for i in range(n)]


SEMPRE = 10 ** 6


def test_pane_so_de_audio_rejeitado_e_valueerror_e_pane():
    with pytest.raises(evaluate.PaneDoTranscritorNoAudio) as erro:
        evaluate.avaliar_transcricao(_sinais(3), list("abc"), FRASES,
                                     _Falha({0: SEMPRE, 1: SEMPRE, 2: SEMPRE}, ValueError),
                                     16000)
    assert isinstance(erro.value, ValueError)
    assert isinstance(erro.value, evaluate.PaneDoTranscritor)


def test_pane_com_falha_de_infraestrutura_e_runtimeerror_e_pane():
    with pytest.raises(evaluate.PaneDoTranscritorNaInfraestrutura) as erro:
        evaluate.avaliar_transcricao(_sinais(3), list("abc"), FRASES,
                                     _Falha({0: SEMPRE, 1: SEMPRE, 2: SEMPRE}), 16000)
    assert isinstance(erro.value, RuntimeError)
    assert not isinstance(erro.value, ValueError)
    assert "todas as 3 gravações" in str(erro.value)


def test_falha_em_parte_das_gravacoes_continua_contando_como_erro():
    r = evaluate.avaliar_transcricao(_sinais(3), list("abc"), FRASES,
                                     _Falha({0: SEMPRE, 1: SEMPRE}), 16000)
    assert r["n_falhas_do_transcritor"] == 2
    assert list(r["acertos"]) == [0, 0, 1]


def _lote_com_pane(tmp_path, monkeypatch, quem_falha, erro=None):
    """Roda o lote real; a chamada k do Genérico (0 = P001, 1 = P002) usa um
    transcritor que falha sempre, ou levanta `erro` se dado."""
    from tests.campo_15_sistemas.test_fluxo_do_lote_de_ponta_a_ponta import (
        PESSOAS, _montar, _TranscritorPelaFrequencia)
    from apoio_do_banco import fabrica_extrator_minusculo

    cfg = _montar(tmp_path)
    real = evaluate.avaliar_transcricao
    chamadas = []

    class _SempreFalha:
        def transcrever(self, sinal, taxa):
            raise RuntimeError("ponte caiu")

    def avaliar(sinais, verdadeiros, frases, transcritor, taxa, **k):
        chamadas.append(len(chamadas))
        if chamadas[-1] in quem_falha:
            if erro is not None:
                raise erro
            transcritor = _SempreFalha()
        return real(sinais, verdadeiros, frases, transcritor, taxa, **k)

    monkeypatch.setattr(evaluate, "avaliar_transcricao", avaliar)
    return cfg, PESSOAS, lambda: avaliacao_estudo.avaliar_estudo_em_lote(
        cfg, PESSOAS, fabrica_extrator=fabrica_extrator_minusculo,
        transcritor=_TranscritorPelaFrequencia())


def test_pane_numa_pessoa_deixa_o_generico_indisponivel_so_para_ela(tmp_path, monkeypatch):
    _cfg, pessoas, rodar = _lote_com_pane(tmp_path, monkeypatch, {0})
    lote = rodar()
    reg = {r["participante"]: r for r in lote["registros"]}
    assert set(reg) == set(pessoas)
    p1, p2 = reg["P001"], reg["P002"]
    assert p1["pane_do_transcritor"] is True and p2["pane_do_transcritor"] is False
    assert "generico" not in p1["resultados"]
    assert set(p1["resultados"]) == {"personalizado", "entre_pessoas"}
    assert "todas as" in p1["indisponiveis"]["generico"]
    assert "principal_personalizado_menos_generico" not in p1["contrastes_uar"]
    assert "interpretavel_personalizado_menos_entre_pessoas" in p1["contrastes_uar"]
    assert "generico" in p2["resultados"]

    linhas = E._linhas(lote, {})
    condicoes = {(l["pessoa"], l["condicao"]) for l in linhas}
    assert ("P001", "generico") not in condicoes
    assert {("P001", "personalizado"), ("P001", "entre_pessoas"),
            ("P002", "generico")} <= condicoes

    tabela = avaliacao_estudo._texto_tabela(lote)
    assert "## Condições indisponíveis" in tabela
    assert "| P001 | generico |" in tabela
    secao = tabela.split("## Condições indisponíveis")[1].split("## Contrastes")[0]
    assert "| P002 | genérico |" not in secao


def test_pane_em_todos_os_participantes_para_o_lote_como_defeito_de_instalacao(
        tmp_path, monkeypatch):
    _cfg, _pessoas, rodar = _lote_com_pane(tmp_path, monkeypatch, {0, 1})
    with pytest.raises(RuntimeError, match="defeito da instalação"):
        rodar()


def test_ausencia_do_generico_por_outro_motivo_ainda_aborta_o_lote(tmp_path, monkeypatch):
    _cfg, _pessoas, rodar = _lote_com_pane(
        tmp_path, monkeypatch, {0}, erro=RuntimeError("modelo não carregou"))
    with pytest.raises(ValueError, match="não pode ser parcial"):
        rodar()


def test_pane_nao_libera_a_falta_de_outra_condicao_da_mesma_pessoa(tmp_path, monkeypatch):
    # A pane só dispensa o Genérico. Se a mesma pessoa também ficar sem o
    # Entre-pessoas, o lote tem de parar como lote parcial, e não seguir com ela
    # só no Personalizado.
    # O Entre-pessoas fica indisponível pelo motivo registrado (sem doador, campo 15); outro
    # erro do Entre-pessoas para a avaliação antes (campo 20).
    from src import entre_pessoas_igualado as EI
    _cfg, _pessoas, rodar = _lote_com_pane(tmp_path, monkeypatch, {0})
    validar = avaliacao_estudo._validar_resultado_comum
    erro_injetado = {"tipo": EI.SemDoadorNaRodada}

    def validar_sem_entre_pessoas_para_o_primeiro(resultado, verdadeiros, classes, condicao):
        if condicao == "entre_pessoas" and resultado.get("alvo") == "P001":
            raise erro_injetado["tipo"]("Entre-pessoas indisponível neste teste")
        return validar(resultado, verdadeiros, classes, condicao)

    monkeypatch.setattr(avaliacao_estudo, "_validar_resultado_comum",
                        validar_sem_entre_pessoas_para_o_primeiro)
    with pytest.raises(ValueError, match="não pode ser parcial") as erro:
        rodar()
    assert "entre_pessoas" in str(erro.value) and "generico" in str(erro.value)
    erro_injetado["tipo"] = ValueError
    with pytest.raises(ValueError, match="Entre-pessoas indisponível neste teste") as erro:
        rodar()
    assert "não pode ser parcial" not in str(erro.value)


def test_exportador_recusa_condicao_ausente_sem_pane(tmp_path, monkeypatch):
    _cfg, _pessoas, rodar = _lote_com_pane(tmp_path, monkeypatch, {0})
    lote = copy.deepcopy(rodar())
    for r in lote["registros"]:
        if r["participante"] == "P001":
            r["pane_do_transcritor"] = False
    with pytest.raises(ValueError, match="só pode faltar"):
        E._linhas(lote, {})
    for r in lote["registros"]:
        if r["participante"] == "P001":
            r["pane_do_transcritor"] = True
            del r["resultados"]["entre_pessoas"]
    with pytest.raises(ValueError, match="entre_pessoas"):
        E._linhas(lote, {})


def _analise_sem_o_generico_de_um_afi(tmp_path):
    """Roda a análise num CSV sintético sem as linhas do Genérico de um AFI,
    que é o que o exportador grava quando o transcritor pane na pessoa."""
    d = tmp_path / "dados"
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(d), "--cenario", "homogeneo"], check=True, capture_output=True)
    linhas = list(csv.DictReader(open(d / "acertos.csv", encoding="utf-8")))
    alvo = sorted({l["pessoa"] for l in linhas if l["grupo"] == "afi"})[0]
    with open(d / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(l for l in linhas
                    if not (l["pessoa"] == alvo and l["condicao"] == "generico"))
    saida = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(RAIZ / "analise" / "analise_do_estudo.py"),
                        str(d), str(saida), "--modo", "em_verificacao"],
                       capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=str(RAIZ)))
    assert r.returncode == 0, r.stderr[-800:]
    import json
    return alvo, json.load(open(saida, encoding="utf-8")), r.stdout


def test_analise_deixa_fora_da_h1a_quem_nao_tem_generico(tmp_path):
    alvo, j, _saida = _analise_sem_o_generico_de_um_afi(tmp_path)
    assert alvo not in j["h1a"]["participantes_usados"]
    assert alvo not in j["elegibilidade"]["elegiveis"]
    assert "sem resultado do Genérico" in j["elegibilidade"]["fora"][alvo]
    assert alvo not in j["h1_registrada"]["partes"]["1a"]["ganho_por_participante"]


def test_sem_generico_a_pessoa_segue_na_h2_entre_participantes_e_sai_do_ganho(tmp_path):
    # Sem o Genérico de uma pessoa, a UAR do Personalizado dela continua
    # medida (pares do secundário) e ela segue na correlação simples; só a
    # parcial, e o índice contra o ganho a deixam de fora, com o motivo. O
    # NaN não pode chegar aos números do grupo.
    alvo, j, saida = _analise_sem_o_generico_de_um_afi(tmp_path)
    dele = j["por_participante"][alvo]
    assert dele["uar"]["personalizado"] is not None
    assert "entre_pessoas" in dele["origem_da_uar_personalizado"]
    outro = next(p for p in j["por_participante"] if p != alvo)
    assert j["por_participante"][outro]["origem_da_uar_personalizado"] == (
        "pares de personalizado_x_generico")
    entre = j["h2"]["entre_participantes"]
    assert entre["rho"] is not None and np.isfinite(entre["rho"])
    assert alvo in entre["pares_por_participante"] and alvo not in entre["fora"]
    assert j["grupo_tipico"]["fora"][alvo] == "sem resultado do Genérico"
    assert alvo not in j["grupo_tipico"]["afi"]["participantes"]
    assert "{}: sem resultado do Genérico".format(alvo) in saida
