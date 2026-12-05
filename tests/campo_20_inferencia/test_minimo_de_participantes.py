"""Abaixo de 8 participantes, a correlação parcial da H2 sai sem valor p (campo 20):
`h2_dentro_da_pessoa` devolve `p` nulo, com o motivo, e só a descrição. Com 8 ou mais, sai o
valor p unilateral, sem ajuste e sem rótulo de decisão (sem "5 % como referência").

Dados sintéticos: validam engenharia, não dizem nada sobre AFI.
"""
import numpy as np

from analise import analise_do_estudo as an
from tests.campo_18_modelos.test_h2_dentro_da_pessoa import LF, _tabela


def test_o_minimo_e_oito():
    assert an.MINIMO_DE_PARTICIPANTES == 8


def test_h2_com_7_pessoas_sai_sem_valor_p_mesmo_com_efeito_forte():
    """Efeito forte dentro da pessoa: sem a guarda, o teste rodaria e sairia p."""
    cel = _tabela(np.random.default_rng(11), n_pessoas=7, n_frases=10,
                  gravacoes=10, beta=-2.0)
    r = an.h2_dentro_da_pessoa(cel, LF)
    assert "resultado_do_teste" not in r and r["p"] is None
    assert "abaixo do mínimo de 8" in r["motivo"] and "7 participante" in r["motivo"]
    # a descrição continua: a correlação parcial sai, negativa
    assert r["correlacao_parcial"] < 0
    assert r["papel"].startswith("descritivo")


def test_h2_com_8_pessoas_e_o_mesmo_efeito_sai_o_valor_p():
    """O outro lado da fronteira: com 8 o teste roda (e o efeito aparece)."""
    cel = _tabela(np.random.default_rng(11), n_pessoas=8, n_frases=10,
                  gravacoes=10, beta=-2.0)
    r = an.h2_dentro_da_pessoa(cel, LF)
    assert r["p"] is not None
    assert "resultado_do_teste" not in r


def test_quem_nao_tem_celula_nao_completa_o_minimo():
    """8 recrutados, 1 sem nenhuma célula válida (STI ausente): contam 7."""
    cel = _tabela(np.random.default_rng(12), n_pessoas=8, n_frases=10,
                  gravacoes=10, beta=-2.0)
    for c in cel:
        if c["pessoa"] == "P07":
            c["sti"] = None
    r = an.h2_dentro_da_pessoa(cel, LF)
    assert r["participantes"] == 7
    assert "resultado_do_teste" not in r and "abaixo do mínimo de 8" in r["motivo"]


def _por_part(n):
    rng = np.random.default_rng(n)
    return {"P%d" % i: {"ganho_contra_o_generico": float(rng.normal(0.2, 0.1)),
                        "ganho_contra_o_entre_pessoas_completo": float(rng.normal(0.1, 0.1))}
            for i in range(n)}


