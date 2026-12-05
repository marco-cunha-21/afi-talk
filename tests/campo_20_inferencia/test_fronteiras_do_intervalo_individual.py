"""Protocolo, seção 7: o intervalo individual de Wald estima a variância da frase com divisor
n_f − 1 a partir de dois pares, e o participante com uma frase avaliável só não tem intervalo.
Sintético."""
import numpy as np
import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def _linhas(frases):
    return [{"pessoa": "P1", "grupo": "afi", "sessao": 5, "frase": f,
             "gravacao": "g{}{}".format(f, r), "condicao": c, "acerto": a,
             "causa": "acertou", "predito": f}
            for f in frases for r in range(3)
            for c, a in (("personalizado", float(r > 0)), ("generico", 0.0))]


def test_participante_com_uma_frase_avaliavel_nao_tem_intervalo_e_com_duas_tem():
    um = A.por_participante(_linhas("a"), ["P1"], dict(A.CHAVES))["P1"]
    assert um["personalizado_x_generico"]["ic_por_metodo"]["wald_gl_efetivos"] is None
    dois = A.por_participante(_linhas("ab"), ["P1"], dict(A.CHAVES))["P1"]
    assert dois["personalizado_x_generico"]["ic_por_metodo"]["wald_gl_efetivos"] is not None
    assert A.MIN_FRASES_DO_INTERVALO_INDIVIDUAL == 2


def test_frase_com_dois_pares_tem_variancia_estimada_com_divisor_n_menos_1():
    pares = [(np.array([1.0, 0.0]), np.array([0.0, 0.0])),
             (np.array([1.0, 1.0]), np.array([0.0, 1.0]))]
    d = A._wald_gl_efetivos_detalhe(pares)
    assert d["piso_aplicado"] is False and d["frases_com_um_par"] == 0
    # s² = 0,5 nas duas frases (divisor n_f − 1 = 1), n_f = 2: EP = √(0,25 + 0,25) / 2
    assert d["ep"] == pytest.approx(np.sqrt(0.5) / 2)
    assert d["gl_efetivos"] == pytest.approx(2.0)
