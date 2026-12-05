"""Campo 22 e campo 23, item 1: quem tem falha do programa em todas as gravações de teste de
um sistema fica sem a UAR daquele sistema na tabela de acerto absoluto, e a saída diz quantos
saíram e por quê. As falhas não entram como erro.

P1 falha em tudo no molde por alinhamento (item 17); P2 não tem linhas do Genérico (sistema
indisponível); P3 tem o Genérico com falha do programa em todas as gravações. Dados sintéticos.
"""
import csv

import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")

FRASES = ("a", "b", "c", "d")
PESSOAS = ("P1", "P2", "P3")


def _gravacao(p, f, r):
    return "{}_{}_{}".format(p, f, r)


def _linhas():
    linhas = []
    for p in PESSOAS:
        for f in FRASES:
            for r in range(3):
                for cond in ("personalizado", "entre_pessoas", "generico"):
                    if cond == "generico" and p == "P2":
                        continue
                    falha = cond == "generico" and p == "P3"
                    linhas.append({"pessoa": p, "grupo": "afi", "sessao": 5, "frase": f,
                                   "condicao": cond, "acerto": 0.0 if falha else 1.0,
                                   "predito": "" if falha else f, "sti": None,
                                   "causa": "falha_tecnica" if falha else "acertou",
                                   "gravacao": _gravacao(p, f, r)})
    return linhas


def _gravar_molde(caminho):
    linhas = [{"pessoa": p, "frase": f, "sessao": 5, "gravacao": _gravacao(p, f, r),
               "acerto": "0" if p == "P1" or f == "a" else "1",
               "empate": "0", "falha": "1" if p == "P1" else "0"}
              for p in PESSOAS for f in FRASES for r in range(3)]
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def _item_1(tmp_path):
    _gravar_molde(tmp_path / "molde_dtw.csv")
    return A.acerto_absoluto(_linhas(), str(tmp_path), list(PESSOAS),
                             {p: "afi" for p in PESSOAS}, dict(A.CHAVES), {})


def test_quem_falha_em_tudo_num_sistema_sai_da_uar_dele(tmp_path):
    r = _item_1(tmp_path)
    uar = {p: r["por_participante"][p]["uar"] for p in PESSOAS}
    # P1 fica sem a UAR do item 17 (as falhas não viram UAR 0) e com as dos outros sistemas
    assert "item_17" not in uar["P1"]
    assert uar["P1"]["personalizado"]["uar"] == pytest.approx(1.0)
    assert uar["P2"]["item_17"]["uar"] == pytest.approx(0.75)
    assert uar["P3"]["item_17"]["uar"] == pytest.approx(0.75)
    fora = r["fora_da_uar"]["item_17"]
    assert fora["quantos"] == 1
    assert list(fora["motivo_por_participante"]) == ["P1"]
    assert "falha do programa em todas as 12 gravações" in fora["motivo_por_participante"]["P1"]
    alta = r["uar_de_95_ou_mais"]["por_grupo"]["afi"]["item_17"]
    assert alta["com_uar"] == 2
    assert alta["fora_da_uar"] == 1


def test_generico_indisponivel_ou_com_falha_em_tudo_sai_com_o_motivo(tmp_path):
    r = _item_1(tmp_path)
    assert "generico" not in r["por_participante"]["P2"]["uar"]
    assert "generico" not in r["por_participante"]["P3"]["uar"]
    assert r["por_participante"]["P1"]["uar"]["generico"]["uar"] == pytest.approx(1.0)
    fora = r["fora_da_uar"]["generico"]
    assert fora["quantos"] == 2
    motivos = fora["motivo_por_participante"]
    assert "indisponível" in motivos["P2"] and "campo 22" in motivos["P2"]
    assert "falha do programa em todas as 12 gravações" in motivos["P3"]
    alta = r["uar_de_95_ou_mais"]["por_grupo"]["afi"]["generico"]
    assert alta == {"com_uar": 1, "com_uar_de_95_ou_mais": 1, "participantes": ["P1"],
                    "fora_da_uar": 2}
    # quem tem resultado em todos fica fora da lista
    assert set(r["fora_da_uar"]) == {"generico", "item_17"}


def test_a_comparacao_do_item_17_tira_a_mesma_pessoa(tmp_path):
    _gravar_molde(tmp_path / "molde_dtw.csv")
    c = A.comparacoes_15_a_18(_linhas(), str(tmp_path), list(PESSOAS), dict(A.CHAVES))["17"]
    assert list(c["fora_e_por_que"]) == ["P1"]
    assert set(c["uar_e_empates"]["por_participante"]) == {"P2", "P3"}
