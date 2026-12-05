"""Campo 18 e Protocolo, seção 8: ao lado do t da 1a sai só o valor p da permutação de sinais,
exata até vinte participantes, sem decidir. O Wilcoxon saiu."""
import itertools

import numpy as np
import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")

GANHOS = {"P{:03d}".format(i): g for i, g in
          enumerate([0.20, 0.15, 0.30, -0.05, 0.10, 0.25, 0.12, -0.02], 1)}


def _p_exato(d):
    """Fração dos 2^n vetores de sinais com média maior ou igual à observada."""
    obs = np.mean(d)
    medias = [np.mean([s * abs(x) for s, x in zip(sinais, d)])
              for sinais in itertools.product((-1, 1), repeat=len(d))]
    return sum(m >= obs - 1e-14 for m in medias) / len(medias)


def test_so_a_permutacao_de_sinais_sai_ao_lado_com_o_p_exato():
    r = A.testes_ao_lado_da_1a(GANHOS, {"p": 0.01})
    assert "wilcoxon" not in r
    d = [GANHOS[p] for p in sorted(GANHOS)]
    assert r["permutacao_de_sinais"]["p"] == pytest.approx(_p_exato(d))
    assert r["permutacao_de_sinais"]["exato"] is True
    assert r["permutacao_de_sinais"]["p_minimo"] == pytest.approx(1 / 2 ** 8)
    assert r["nao_altera_o_veredito"] is True


def test_a_chave_registra_so_a_permutacao():
    assert A.CHAVES["h1_testes_de_apoio"] == "permutacao_de_sinais_ao_lado_sem_decidir"
    assert "wilcoxon" not in A.CHAVES["h1_testes_de_apoio"]
