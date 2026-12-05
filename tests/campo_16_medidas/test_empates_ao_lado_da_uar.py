"""Campo 16: ao lado de cada UAR, por condição, o número e a fração das gravações com empate
na maior nota; e a contagem, no resumo do grupo, das que têm a frase-alvo entre as empatadas.

P1, frase "a": as três gravações do Personalizado empatam ("a|b", a alvo dentro, 1/2); no
Genérico, uma empata sem a alvo ("b|c", 0). Dados sintéticos.
"""
import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def _linhas(com_predito=True):
    linhas = []
    for f in ("a", "b", "c", "d"):
        for r in range(3):
            for cond in ("personalizado", "entre_pessoas", "generico"):
                acerto, predito = 1.0, f
                if f == "a" and cond == "personalizado":
                    acerto, predito = 0.5, "a|b"
                if f == "a" and cond == "generico" and r == 0:
                    acerto, predito = 0.0, "b|c"
                l = {"pessoa": "P1", "grupo": "afi", "sessao": 5, "frase": f,
                     "condicao": cond, "acerto": acerto, "sti": None,
                     "gravacao": "{}_{}".format(f, r), "causa": "acertou"}
                if com_predito:
                    l["predito"] = predito
                linhas.append(l)
    return linhas


def test_empates_por_participante_e_condicao():
    pp = A.por_participante(_linhas(), ["P1"], dict(A.CHAVES))["P1"]
    assert pp["empates"]["personalizado"] == {"gravacoes": 12, "com_empate_no_topo": 3,
                                              "fracao_de_empate": pytest.approx(0.25)}
    assert pp["empates"]["generico"]["com_empate_no_topo"] == 1
    assert pp["empates"]["entre_pessoas"]["com_empate_no_topo"] == 0
    assert pp["empates"]["entre_pessoas"]["fracao_de_empate"] == 0.0


def test_sem_a_coluna_predito_a_contagem_sai_nula():
    pp = A.por_participante(_linhas(com_predito=False), ["P1"], dict(A.CHAVES))["P1"]
    assert pp["empates"]["personalizado"]["com_empate_no_topo"] is None
    assert pp["empates"]["personalizado"]["fracao_de_empate"] is None


def test_resumo_do_grupo_separa_o_empate_com_a_frase_alvo():
    por = A.resumo_do_empate(_linhas(), dict(A.CHAVES))["por_condicao"]
    assert por["personalizado"]["com_empate_no_topo"] == 3
    assert por["personalizado"]["com_a_frase_alvo_no_empate"] == 3
    assert por["generico"]["com_empate_no_topo"] == 1
    assert por["generico"]["com_a_frase_alvo_no_empate"] == 0
