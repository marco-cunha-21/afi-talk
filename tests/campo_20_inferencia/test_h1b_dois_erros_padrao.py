"""Hipótese 1b: o teste usa o maior dos dois erros-padrão (campos 18 e 20).

Os números esperados são refeitos aqui com numpy e scipy, sem chamar as funções do
programa que eles conferem.
"""
import math

import numpy as np
import pytest
from scipy import stats

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")
GANHOS = {"P1": 0.10, "P2": 0.14, "P3": 0.08, "P4": 0.12, "P5": 0.11}


def _ep_nadeau_bengio(ganhos):
    """Variância da média inflada por 1/N + 1/(N − 1) (um participante de fora por rodada)."""
    x = np.array(list(ganhos.values()))
    n = x.size
    return float(x.std(ddof=1) * math.sqrt(1 / n + 1 / (n - 1)))


def _medias_sem_k(centro, desvios):
    return {p: centro + d for p, d in zip(sorted(GANHOS), desvios)}


def test_erro_padrao_do_jackknife_pela_formula():
    """EP² = (N − 1)/N · Σ (g_(−k) − média)²; com 0,1, 0,2 e 0,4: raiz de 2/3 · 0,14/3."""
    ep, detalhe = A.erro_padrao_jackknife({"A": 0.1, "B": 0.2, "C": 0.4})
    assert ep == pytest.approx(math.sqrt((2 / 3) * (0.14 / 3)))
    assert ep == pytest.approx(0.17638342, abs=1e-8)
    assert detalhe["n"] == 3 and detalhe["media_das_rodadas"] == pytest.approx(0.7 / 3)


def test_quando_o_jackknife_e_o_maior_ele_decide():
    """Nadeau e Bengio sozinho rejeitaria; com o erro-padrão do jackknife, não."""
    medias = _medias_sem_k(0.11, (-0.10, 0.10, -0.08, 0.08, 0.0))
    r = A.teste_da_h1b_dois_metodos(GANHOS, medias, alfa=0.04)
    v = np.array([medias[p] for p in sorted(medias)])
    ep_jk = math.sqrt(4 / 5 * np.sum((v - v.mean()) ** 2))
    ep_nb = _ep_nadeau_bengio(GANHOS)
    assert ep_jk > ep_nb
    media = float(np.mean(list(GANHOS.values())))
    assert r["erro_padrao_usado"] == pytest.approx(ep_jk)
    assert r["metodo_do_erro_padrao_usado"] == "jackknife"
    assert r["t"] == pytest.approx(media / ep_jk)
    assert r["p"] == pytest.approx(float(stats.t.sf(media / ep_jk, 4)))
    assert r["rejeita_nadeau_bengio"] is True and r["rejeita_jackknife"] is False
    assert r["passou"] is False


def test_quando_o_de_nadeau_e_bengio_e_o_maior_ele_decide():
    """O jackknife sozinho rejeitaria com folga; o teste usa o erro-padrão maior."""
    medias = _medias_sem_k(0.11, (-0.001, 0.001, -0.002, 0.002, 0.0))
    ganhos = dict(GANHOS, P3=-0.30)
    r = A.teste_da_h1b_dois_metodos(ganhos, medias, alfa=0.04)
    ep_nb = _ep_nadeau_bengio(ganhos)
    media = float(np.mean(list(ganhos.values())))
    assert r["jackknife"]["erro_padrao"] < ep_nb
    assert r["erro_padrao_usado"] == pytest.approx(ep_nb)
    assert r["metodo_do_erro_padrao_usado"] == "nadeau_bengio"
    assert r["t"] == pytest.approx(media / ep_nb)
    assert r["rejeita_jackknife"] is True and r["rejeita_nadeau_bengio"] is False
    assert r["passou"] is False


def test_passa_quando_os_dois_rejeitam():
    medias = _medias_sem_k(0.11, (-0.01, 0.01, -0.02, 0.02, 0.0))
    r = A.teste_da_h1b_dois_metodos(GANHOS, medias, alfa=0.04)
    assert r["rejeita_nadeau_bengio"] and r["rejeita_jackknife"] and r["passou"] is True
    assert r["erro_padrao_usado"] == pytest.approx(
        max(_ep_nadeau_bengio(GANHOS), r["jackknife"]["erro_padrao"]))
    assert r["gl"] == 4 and r["alfa_unilateral"] == 0.04
