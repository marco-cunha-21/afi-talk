"""Regra da hipótese 1 (campos 03 e 20): Holm a 4 % sobre a 1a e a 1b; a 1c a 4 %, pelo maior
dos três valores p, só com a 1a e a 1b sustentadas.

Cada teste fixa um ponto da regra que outra implementação quebraria: a sequência fixa, o
Holm com 4 % no primeiro passo, a 1c sem as duas, a 1c pela média por token, fronteira estrita
em 2 % ou 4 %, e o rótulo para 8 ou mais.
"""
import pytest

from estudo.sequencia_h1 import (
    NAO_SUSTENTADA, NAO_TESTADA, ROTULO_PRELIMINAR, SEM_VEREDITO, SUSTENTADA, VERSOES_DA_1C,
    decidir_a_h1, rotulo_de_amostra,
)


def _t(p, n=8):
    """O teste de uma parte a 4 %: veredito coerente com p."""
    return {"veredito": p <= 0.04, "p": p, "motivo": "", "n": n}


def _sem(motivo="menos de 3 elegíveis", n=2):
    return {"veredito": None, "motivo": motivo, "n": n}


def _c(soma=0.01, media=0.01, calibrada=0.01, n=8):
    return {"p_por_versao": {"soma": soma, "media_por_token": media,
                             "calibrada_silencio": calibrada}, "n": n, "motivo": ""}


def _estados(s):
    return tuple(s[p]["estado"] for p in ("1a", "1b", "1c"))


# Holm sobre a 1a e a 1b

def test_holm_sustenta_a_menor_a_2pct_e_a_outra_a_4pct():
    s = decidir_a_h1(_t(0.015), _t(0.035), _c())
    assert _estados(s) == (SUSTENTADA, SUSTENTADA, SUSTENTADA)
    assert s["1a"]["nivel_do_teste"] == 0.02 and s["1b"]["nivel_do_teste"] == 0.04
    # a mesma regra com os papéis trocados
    s = decidir_a_h1(_t(0.035), _t(0.015), _c())
    assert _estados(s)[:2] == (SUSTENTADA, SUSTENTADA)
    assert s["1b"]["nivel_do_teste"] == 0.02 and s["1a"]["nivel_do_teste"] == 0.04


def test_1a_falha_e_1b_sustentada_a_2pct():
    # na sequência fixa a 1b ficaria sem veredito; no Holm ela é sustentada
    s = decidir_a_h1(_t(0.30), _t(0.012), _c())
    assert _estados(s) == (NAO_SUSTENTADA, SUSTENTADA, NAO_TESTADA)
    assert s["1b"]["nivel_do_teste"] == 0.02
    assert s["1b"]["papel_na_h1"] == "veredito"
    assert s["leitura"]["leitura"] == "sustentada em parte, contra o Entre-pessoas igualado"
    assert s["leitura"]["alcance_da_1c"] is None


def test_1b_falha_e_1a_sustentada_a_2pct():
    s = decidir_a_h1(_t(0.012), _t(0.30), _c())
    assert _estados(s) == (SUSTENTADA, NAO_SUSTENTADA, NAO_TESTADA)
    assert s["leitura"]["leitura"] == "sustentada em parte, contra o Genérico"
    assert "pode vir em parte" in s["leitura"]["alcance_da_1c"]


def test_menor_acima_de_2pct_nenhuma_e_sustentada_mesmo_com_as_duas_abaixo_de_4pct():
    # cada uma passaria sozinha a 4 %; com o Holm, nenhuma
    s = decidir_a_h1(_t(0.03), _t(0.035), _c())
    assert _estados(s) == (NAO_SUSTENTADA, NAO_SUSTENTADA, NAO_TESTADA)
    assert s["leitura"]["leitura"] == "não sustentada"
    assert "passou de 2%" in s["1a"]["motivo"]


def test_menor_ate_2pct_e_a_outra_acima_de_4pct():
    s = decidir_a_h1(_t(0.01), _t(0.041), _c())
    assert _estados(s) == (SUSTENTADA, NAO_SUSTENTADA, NAO_TESTADA)


# fronteiras exatas

def test_fronteira_exata_em_2pct_sustenta():
    s = decidir_a_h1(_t(0.02), _t(0.5), _c())
    assert s["1a"]["estado"] == SUSTENTADA
    s = decidir_a_h1(_t(0.5), _t(0.020000001), _c())
    assert s["1b"]["estado"] == NAO_SUSTENTADA


def test_fronteira_exata_em_4pct_sustenta_a_segunda():
    s = decidir_a_h1(_t(0.001), _t(0.04), _c())
    assert _estados(s)[:2] == (SUSTENTADA, SUSTENTADA)
    s = decidir_a_h1(_t(0.001), _t(0.040000001), _c())
    assert _estados(s)[:2] == (SUSTENTADA, NAO_SUSTENTADA)


def test_fronteira_exata_em_4pct_na_1c():
    assert decidir_a_h1(_t(0.01), _t(0.01), _c(media=0.04))["1c"]["estado"] == SUSTENTADA
    assert decidir_a_h1(_t(0.01), _t(0.01), _c(media=0.040000001))["1c"]["estado"] == \
        NAO_SUSTENTADA


def test_parte_sozinha_quando_a_outra_fica_sem_veredito_e_testada_a_4pct():
    # 1b sem veredito: a 1a vale a 4 %, não a 2 %
    s = decidir_a_h1(_t(0.035), _sem(), _c())
    assert _estados(s) == (SUSTENTADA, SEM_VEREDITO, NAO_TESTADA)
    assert s["1a"]["nivel_do_teste"] == 0.04
    assert s["1b"]["papel_na_h1"] == "descricao"
    s = decidir_a_h1(_sem(), _t(0.035), _c())
    assert _estados(s) == (SEM_VEREDITO, SUSTENTADA, NAO_TESTADA)
    assert s["leitura"]["leitura"] == "sustentada em parte, contra o Entre-pessoas igualado"
    s = decidir_a_h1(_sem(), _t(0.045), _c())
    assert s["1b"]["estado"] == NAO_SUSTENTADA
    assert s["leitura"]["leitura"] == "não sustentada"


def test_as_duas_sem_veredito_deixam_a_h1_sem_veredito():
    s = decidir_a_h1(_sem("a"), _sem("b"), _c())
    assert _estados(s) == (SEM_VEREDITO, SEM_VEREDITO, NAO_TESTADA)
    assert s["leitura"]["leitura"] == "sem veredito"
    assert s["1a"]["motivo"] == "a" and s["1b"]["motivo"] == "b"


# 1c

def test_1c_so_com_as_duas_sustentadas():
    for a, b in ((0.01, 0.5), (0.5, 0.01), (0.5, 0.5)):
        s = decidir_a_h1(_t(a), _t(b), _c(0.001, 0.001, 0.001))
        assert s["1c"]["estado"] == NAO_TESTADA
        assert s["1c"]["papel_na_h1"] == "descricao" and s["1c"]["p_da_parte"] is None
        assert s["1c"]["motivo"].startswith("a 1c só é testada com a 1a e a 1b sustentadas")
        assert "a 1c fica sem veredito (campo 03)" in s["1c"]["motivo"]
    s = decidir_a_h1(_t(0.01), _sem(), _c(0.001, 0.001, 0.001))
    assert s["1c"]["estado"] == NAO_TESTADA and "sem veredito" in s["1c"]["motivo"]


def test_1c_pelo_maior_dos_tres_valores_p():
    # a média por token sozinha sustentaria; a soma acima de 4 % decide
    s = decidir_a_h1(_t(0.01), _t(0.01), _c(soma=0.05, media=0.001, calibrada=0.002))
    assert s["1c"]["estado"] == NAO_SUSTENTADA and s["1c"]["p_da_parte"] == 0.05
    s = decidir_a_h1(_t(0.01), _t(0.01), _c(soma=0.001, media=0.002, calibrada=0.05))
    assert s["1c"]["estado"] == NAO_SUSTENTADA
    s = decidir_a_h1(_t(0.01), _t(0.01), _c(soma=0.039, media=0.001, calibrada=0.03))
    assert s["1c"]["estado"] == SUSTENTADA and s["1c"]["p_da_parte"] == 0.039
    assert s["1c"]["nivel_do_teste"] == 0.04


def test_1c_sem_uma_versao_fica_sem_veredito():
    c = _c()
    c["p_por_versao"]["calibrada_silencio"] = None
    s = decidir_a_h1(_t(0.01), _t(0.01), c)
    assert s["1c"]["estado"] == SEM_VEREDITO and "calibrada_silencio" in s["1c"]["motivo"]
    s = decidir_a_h1(_t(0.01), _t(0.01), _sem("escolha forçada sem resultado"))
    assert s["1c"]["estado"] == SEM_VEREDITO


def test_1c_nao_muda_a_leitura():
    com = decidir_a_h1(_t(0.01), _t(0.01), _c())["leitura"]
    sem = decidir_a_h1(_t(0.01), _t(0.01), _c(soma=0.5))["leitura"]
    assert com["leitura"] == sem["leitura"] == "sustentada"
    assert "se estende" in com["alcance_da_1c"]
    assert "pode vir em parte" in sem["alcance_da_1c"]


def test_versoes_da_1c_sao_as_tres_registradas():
    assert set(VERSOES_DA_1C) == {"soma", "media_por_token", "calibrada_silencio"}


# entradas e rótulo

def test_veredito_e_p_incoerentes_sao_recusados():
    with pytest.raises(ValueError):
        decidir_a_h1({"veredito": False, "p": 0.01, "n": 8}, _t(0.5), _c())
    with pytest.raises(ValueError):
        decidir_a_h1({"veredito": True, "n": 8}, _t(0.5), _c())


def test_sem_veredito_sem_motivo_e_recusado():
    with pytest.raises(ValueError):
        decidir_a_h1({"veredito": None, "motivo": "", "n": 2}, _t(0.01), _c())


def test_rotulo_preliminar_de_3_a_7_e_nenhum_com_8():
    assert rotulo_de_amostra(3, SUSTENTADA) == ROTULO_PRELIMINAR
    assert rotulo_de_amostra(7, NAO_SUSTENTADA) == ROTULO_PRELIMINAR
    assert rotulo_de_amostra(8, SUSTENTADA) is None
    assert rotulo_de_amostra(5, SEM_VEREDITO) is None
    assert rotulo_de_amostra(5, NAO_TESTADA) is None


def test_rotulo_de_uma_parte_vai_para_a_leitura():
    s = decidir_a_h1(_t(0.01, n=8), _t(0.01, n=8), _c(n=5))
    assert s["1a"]["rotulo_de_amostra"] is None
    assert s["1c"]["rotulo_de_amostra"] == ROTULO_PRELIMINAR
    assert s["leitura"]["rotulo_de_amostra"] == ROTULO_PRELIMINAR
    s8 = decidir_a_h1(_t(0.01, n=8), _t(0.01, n=8), _c(n=8))
    assert s8["leitura"]["rotulo_de_amostra"] is None


def test_mesma_decisao_que_a_bateria_do_holm():
    """A decisão confere com a da bateria de simulação do Holm (sorteio de 2.000 trios de
    valores p, inclusive nas fronteiras)."""
    import numpy as np
    rng = np.random.default_rng(20261125)

    def bateria(pa, pb, pcs, alfa=0.04):
        if min(pa, pb) > alfa / 2:
            return False, False, False
        a, b = pa <= alfa, pb <= alfa
        return a, b, bool(a and b and max(pcs) <= alfa)

    fronteiras = [0.02, 0.04, 0.0200001, 0.0400001, 0.019999, 0.039999]
    for _ in range(2000):
        pa, pb = (rng.choice(fronteiras) if rng.random() < 0.3 else rng.uniform(0, 0.08)
                  for _ in range(2))
        pcs = [float(rng.choice(fronteiras)) if rng.random() < 0.3 else rng.uniform(0, 0.08)
               for _ in range(3)]
        s = decidir_a_h1(_t(float(pa)), _t(float(pb)), _c(*pcs))
        esperado = bateria(float(pa), float(pb), pcs)
        assert tuple(s[p]["estado"] == SUSTENTADA for p in ("1a", "1b", "1c")) == esperado


def test_o_motivo_de_cada_parte_traz_o_valor_p_e_o_nivel():
    """Campo 20: o motivo de uma parte sustentada ou não sai ao lado, com o p e o nível."""
    s = decidir_a_h1(_t(0.06), _sem("verificação pendente"), _c())
    assert s["1a"]["motivo"] == ("a 1b ficou sem veredito: a 1a foi testada sozinha a 4%; "
                                 "p = 0.06, acima de 4%")
    s = decidir_a_h1(_t(0.03), _sem("verificação pendente"), _c())
    assert s["1a"]["motivo"].endswith("p = 0.03, até 4%")
    s = decidir_a_h1(_t(0.015), _t(0.05), _c())
    assert s["1b"]["motivo"] == ("a 1a foi sustentada a 2%; a 1b foi testada a 4%, "
                                 "p = 0.05, acima de 4%")
