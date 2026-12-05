"""Campo 20: o bloco `h1a` do resultado leva o veredito da regra registrada (Holm sobre a 1a e a
1b), o nível em que a 1a foi testada, e os testes ao lado comparados a esse nível. Sintético.
"""
import argparse

import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")
P = A.principal

GANHOS = {"P1": .30, "P2": .10, "P3": .20, "P4": .25, "P5": .15}
VERSOES = ("soma", "media_por_token", "calibrada_silencio")


def _rodar(monkeypatch, p1a, p1b):
    h1a = {"participantes_usados": list(GANHOS), "veredito": p1a <= .04, "motivo": "",
           "status": "passou" if p1a <= .04 else "negativo", "n_participantes": 5,
           "frases_no_grupo": ["a"], "ganho_por_participante": dict(GANHOS),
           "teste": {"p": p1a, "alfa": .04}, "fora_e_por_que": {}}
    h1b = {"participantes_usados": list(GANHOS), "ganho_por_participante": dict(GANHOS),
           "teste": {"status": "calculado", "passou": p1b <= .04, "p": p1b}}
    h1c = {"teste_da_parte": {"veredito": True, "n": 5, "motivo": "",
                              "p_por_versao": {v: .001 for v in VERSOES}},
           "por_versao": {v: {"teste": {"p": .001}} for v in VERSOES}}
    monkeypatch.setattr(P, "teste_da_h1a", lambda pp, ch: dict(h1a))
    monkeypatch.setattr(P, "frases_registradas_para_a_1a", lambda c, l, m: (["a"], "teste"))
    monkeypatch.setattr(P, "h1b_na_analise", lambda *a, **k: dict(h1b))
    monkeypatch.setattr(P, "h1c_na_analise", lambda *a, **k: dict(h1c))
    a = argparse.Namespace(modo="em_verificacao", dados="")
    return P._hipotese_1({}, {}, [], {"h1b_verificacao_dos_dois_metodos": "aprovada"}, None,
                         a)


def test_1a_sustentada_a_2pct_e_os_testes_ao_lado_a_2pct(monkeypatch):
    h1a, h1b, h1c, decisao, _f = _rodar(monkeypatch, p1a=.01, p1b=.03)
    assert h1a["estado"] == "sustentada" and h1a["veredito"] is True
    assert h1a["nivel_do_teste"] == pytest.approx(.02)
    assert h1a["testes_ao_lado"]["alfa_unilateral"] == pytest.approx(.02)
    assert h1b["nivel_do_teste"] == pytest.approx(.04) and h1b["veredito"] is True
    assert h1c["estado"] == "sustentada" and h1c["p_da_parte"] == .001


def test_1a_com_p_de_3pct_e_a_1b_sem_ganho_nao_e_sustentada(monkeypatch):
    # sozinha a 4 % passaria; pelo Holm, com a 1b a 50 %, o menor (3 %) passa de 2 %
    h1a, h1b, h1c, decisao, _f = _rodar(monkeypatch, p1a=.03, p1b=.5)
    assert h1a["estado"] == "nao_sustentada" and h1a["veredito"] is False
    assert h1a["resultado"] == "não sustentada"
    ao_lado = h1a["testes_ao_lado"]
    assert ao_lado["alfa_unilateral"] == pytest.approx(.02)
    assert ao_lado["principal_acusa_ganho"] is False
    assert h1c["estado"] == "nao_testada" and h1c["p_da_parte"] is None
    assert "teste_da_parte" not in h1c
