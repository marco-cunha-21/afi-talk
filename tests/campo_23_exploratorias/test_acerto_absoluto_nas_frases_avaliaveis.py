"""Campo 23, itens 1 e 15 a 18; campo 17: a UAR de cada sistema na tabela de acerto absoluto
sai das mesmas gravações e frases avaliáveis da 1a.

P1 tem as frases "a" e "b" com três gravações e "c" com duas (não avaliável). O molde por
alinhamento (item 17) acerta só em "c": nas frases avaliáveis, a UAR dele é zero. Dados
sintéticos.
"""
import csv

import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")

GRAVACOES = {"a": 3, "b": 3, "c": 2}
PESSOAS = ("P1", "P2", "P3")


def _linhas():
    linhas = []
    for p in PESSOAS:
        for f, n in GRAVACOES.items():
            for r in range(n):
                for cond in ("personalizado", "entre_pessoas", "generico"):
                    linhas.append({"pessoa": p, "grupo": "afi", "sessao": 5, "frase": f,
                                   "condicao": cond, "acerto": 1.0, "predito": f,
                                   "sti": None, "causa": "acertou",
                                   "gravacao": "{}_{}_{}".format(p, f, r)})
    return linhas


def _gravar(caminho, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def _sistema(acerta_em):
    return [{"pessoa": p, "frase": f, "sessao": 5, "gravacao": "{}_{}_{}".format(p, f, r),
             "acerto": "1" if f == acerta_em else "0", "empate": "0", "falha": "0"}
            for p in PESSOAS for f, n in GRAVACOES.items() for r in range(n)]


def test_a_tabela_do_item_1_usa_so_as_frases_avaliaveis(tmp_path):
    _gravar(tmp_path / "molde_dtw.csv", _sistema("c"))
    linhas = _linhas()
    pp = A.por_participante(linhas, list(PESSOAS), dict(A.CHAVES))
    assert pp["P1"]["frases_fora_da_conta"] == ["c"]
    tabela = A.acerto_absoluto(linhas, str(tmp_path), list(PESSOAS), {p: "afi" for p in PESSOAS},
                               dict(A.CHAVES), {})["por_participante"]["P1"]["uar"]
    assert tabela["personalizado"]["uar"] == pytest.approx(1.0)
    assert tabela["item_17"] == dict(tabela["item_17"], uar=0.0, n=6)
    r = A.comparacoes_15_a_18(linhas, str(tmp_path), list(PESSOAS), dict(A.CHAVES))
    # o ganho ao lado é a diferença das duas UARs da tabela
    assert r["17"]["ganho_por_participante"]["P1"] == pytest.approx(1.0)
    ue = r["17"]["uar_e_empates"]["por_participante"]["P1"]
    assert ue == {"uar": 0.0, "gravacoes": 6, "com_empate_no_topo": 0, "fracao_de_empate": 0.0}
