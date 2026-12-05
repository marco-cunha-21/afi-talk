"""O t corrigido de Nadeau e Bengio, um dos dois erros-padrão do teste da 1b (campo 18).

Dados sintéticos.
"""
import os
import sys

import numpy as np
import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))

import analise_do_estudo as A  # noqa: E402


def test_correcao_infla_o_erro_padrao_em_relacao_ao_t_comum():
    ganhos = np.array([.03, .04, .02, .05, .01, .04, .03, .06])
    r = A.teste_nadeau_bengio_leave_one_out(ganhos)
    ep_comum = ganhos.std(ddof=1) / np.sqrt(len(ganhos))
    assert r["status"] == "calculado"
    assert r["erro_padrao_corrigido"] > ep_comum
    assert abs(r["fator_numerico_da_variancia"] - (1 / 8 + 1 / 7)) < 1e-12
    lo, hi = r["intervalo_do_teste"]["limites"]
    assert lo < r["ganho_medio"] < hi


def test_o_nivel_padrao_e_o_da_h1_e_o_intervalo_e_de_92():
    r = A.teste_nadeau_bengio_leave_one_out([.03, .04, .02, .05, .01])
    assert r["alfa_unilateral"] == 0.04
    assert abs(r["intervalo_do_teste"]["nivel"] - 0.92) < 1e-12


def test_variancia_zero_nao_vira_evidencia_infinita():
    r = A.teste_nadeau_bengio_leave_one_out([.10] * 8)
    assert r["status"] == "degenerado"
    assert r["p"] is None


def test_fator_divergente_interrompe_a_h1b(tmp_path):
    alteradas = dict(A.CHAVES, h1b_fator_nadeau_bengio="1/N")
    with pytest.raises(ValueError, match="h1b_fator_nadeau_bengio"):
        A.conferir_regras_com_uma_implementacao(alteradas)
    with pytest.raises(ValueError, match="h1b_regra"):
        A.conferir_regras_com_uma_implementacao(dict(A.CHAVES, h1b_regra="so_nadeau_bengio"))


def test_ruido_de_ponto_flutuante_conta_como_variancia_zero():
    # 0,3 e 0,1 + 0,2 diferem em ~5e-17; o teste da 1a chama isso de degenerado
    # (TOLERANCIA_DEGENERADO), e a H1b tem de fazer o mesmo.
    ganhos = [0.3, 0.1 + 0.2] * 4
    r = A.teste_nadeau_bengio_leave_one_out(ganhos)
    assert r["status"] == "degenerado" and r["p"] is None
    assert A.ganho_frases_fixas(np.array(ganhos).reshape(8, 1))["status"] == "degenerado"


def test_correcao_bate_com_a_formula_de_nadeau_e_bengio():
    # var(média) = (1/J + n2/n1) * s^2, com J = N divisões e n2/n1 = 1/(N-1)
    # no deixa-um-participante-de-fora; gl = N - 1, p unilateral.
    from scipy import stats
    ganhos = np.array([.12, -.03, .08, .20, .01, .05, -.02, .15, .09, .04])
    n = len(ganhos)
    ep = ganhos.std(ddof=1) * np.sqrt(1 / n + 1 / (n - 1))
    t = ganhos.mean() / ep
    r = A.teste_nadeau_bengio_leave_one_out(ganhos)
    assert r["gl"] == n - 1
    assert abs(r["t"] - t) < 1e-12
    assert abs(r["p"] - stats.t.sf(t, n - 1)) < 1e-12
    q = stats.t.ppf(0.96, n - 1)
    assert abs(r["intervalo_do_teste"]["limites"][0] - (ganhos.mean() - q * ep)) < 1e-12
