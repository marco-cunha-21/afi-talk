"""Escolha forçada entre as doze frases (campo 15): notas, grafias, empate e recusas, com um
pontuador falso. A leitura dos logits pela ponte está em
`test_generico_e_executor_da_escolha_forcada.py`.
"""

import numpy as np
import pytest

from src.escolha_forcada import (
    FalhaDaEscolhaForcada, avaliar_escolha_forcada,
    conferir_opcoes, escolher, notas_por_frase,
    opcoes_da_escolha_forcada, softmax_alinhado, textos_a_pontuar,
)

FRASES = {"a_curta": "oi", "b_longa": "bom dia a todos", "c_meio": "tudo bem"}


class PontuadorFalso:
    """Devolve a pontuação que o teste quiser para cada texto."""

    def __init__(self, tabela, falhar_em=()):
        self.tabela = tabela
        self.falhar_em = set(falhar_em)
        self.chamadas = 0

    def pontuar(self, sinal, taxa, textos):
        self.chamadas += 1
        if self.chamadas - 1 in self.falhar_em:
            raise ValueError("áudio recusado")
        return [dict(self.tabela[t]) for t in textos]


def _p(soma, tokens):
    return {"log_verossimilhanca": soma, "tokens_pontuados": tokens}


# --- notas, normalização e grafias -------------------------------------------

def test_soma_e_media_por_token_podem_escolher_frases_diferentes():
    """A frase curta vence pela soma e a longa pela média: as duas saem."""
    itens = textos_a_pontuar(FRASES, ["como_escrita"])
    tabela = {"oi": _p(-2.0, 2), "bom dia a todos": _p(-3.0, 6), "tudo bem": _p(-4.0, 3)}
    notas, _ = notas_por_frase(itens, [tabela[t] for _, _, t in itens])
    assert notas["soma"] == {"a_curta": -2.0, "b_longa": -3.0, "c_meio": -4.0}
    assert notas["media_por_token"]["b_longa"] == pytest.approx(-0.5)
    assert notas["media_por_token"]["a_curta"] == pytest.approx(-1.0)
    assert escolher(notas["soma"])[0] == "a_curta"
    assert escolher(notas["media_por_token"])[0] == "b_longa"


def test_cada_frase_fica_com_a_grafia_mais_favoravel():
    itens = textos_a_pontuar(FRASES, ["como_escrita", "maiuscula_e_ponto"])
    textos = [t for _, _, t in itens]
    assert "Oi." in textos and "Bom dia a todos." in textos and "oi" in textos
    tabela = {"oi": _p(-5.0, 2), "Oi.": _p(-1.0, 3),
              "bom dia a todos": _p(-2.0, 5), "Bom dia a todos.": _p(-9.0, 6),
              "tudo bem": _p(-7.0, 3), "Tudo bem.": _p(-6.0, 4)}
    notas, grafia = notas_por_frase(itens, [tabela[t] for t in textos])
    assert notas["soma"] == {"a_curta": -1.0, "b_longa": -2.0, "c_meio": -6.0}
    assert grafia["soma"] == {"a_curta": "maiuscula_e_ponto", "b_longa": "como_escrita",
                              "c_meio": "maiuscula_e_ponto"}


def test_pontuacao_invalida_da_ponte_e_recusada():
    itens = textos_a_pontuar(FRASES, ["como_escrita"])
    with pytest.raises(RuntimeError):
        notas_por_frase(itens, [_p(float("nan"), 3)] * 3)
    with pytest.raises(RuntimeError):
        notas_por_frase(itens, [_p(-1.0, 3)] * 2)


def test_frases_que_viram_o_mesmo_texto_sao_recusadas():
    with pytest.raises(ValueError):
        textos_a_pontuar({"x": "vem aqui", "y": "vem aqui "}, ["como_escrita"])
    with pytest.raises(ValueError):
        textos_a_pontuar({"x": "vem aqui"}, ["como_escrita"])


def test_opcoes_desconhecidas_sao_recusadas():
    assert conferir_opcoes("soma", ["como_escrita"]) == ("soma", ["como_escrita"])
    for normalizacao, grafias in (("media", ["como_escrita"]), ("soma", []),
                                  ("soma", ["caixa_alta"]),
                                  ("soma", ["como_escrita", "como_escrita"])):
        with pytest.raises(ValueError):
            conferir_opcoes(normalizacao, grafias)


def test_config_do_projeto_traz_opcoes_validas_e_ligadas():
    from src.config import carregar_config

    opcoes = opcoes_da_escolha_forcada(carregar_config())
    assert opcoes["ligado"] is True
    assert opcoes["normalizacao"] in ("soma", "media_por_token")
    assert opcoes["grafias"]


# --- avaliação com a régua comum ---------------------------------------------

def test_avaliacao_acerta_e_relata_as_duas_normalizacoes():
    tabela = {"oi": _p(-2.0, 2), "bom dia a todos": _p(-3.0, 6), "tudo bem": _p(-4.0, 3)}
    sinais = [np.zeros(1600, dtype=np.float32)] * 2
    r = avaliar_escolha_forcada(sinais, ["a_curta", "b_longa"], FRASES,
                                PontuadorFalso(tabela), 16000, normalizacao="soma",
                                grafias=["como_escrita"])
    assert r["normalizacao"] == "soma"
    assert r["uar"] == pytest.approx(0.5)
    sens = r["sensibilidade_da_normalizacao"]
    assert sens["normalizacao"] == "media_por_token" and sens["uar"] == pytest.approx(0.5)
    assert r["por_gravacao"][0]["soma"]["predicao"] == "a_curta"
    assert r["por_gravacao"][0]["media_por_token"]["predicao"] == "b_longa"
    assert r["segundos_por_gravacao"]["n"] == 2
    assert r["segundos_por_gravacao"]["textos_por_gravacao"] == 3


def test_empate_de_notas_vale_1_sobre_t():
    """A mesma política das três condições: com t frases empatadas na maior
    nota, a gravação vale 1/t se a verdadeira está entre elas e 0 se não está;
    a predição alfabética não decide nada."""
    tabela = {"oi": _p(-2.0, 2), "bom dia a todos": _p(-2.0, 2), "tudo bem": _p(-9.0, 3)}
    r = avaliar_escolha_forcada([np.zeros(10, np.float32)] * 2, ["a_curta", "c_meio"],
                                FRASES, PontuadorFalso(tabela), 16000,
                                normalizacao="soma", grafias=["como_escrita"])
    empatada = r["por_gravacao"][0]["soma"]
    assert empatada["predicao"] == "a_curta"
    assert empatada["empatados"] == ["a_curta", "b_longa"]
    # a_curta está no empate de 2: 1/2; c_meio está fora: 0
    assert r["acertos"] == pytest.approx([0.5, 0.0])
    assert r["uar"] == pytest.approx(0.25)
    assert r["n_empates"] == 2
    assert r["empatadas_no_topo"] == [["a_curta", "b_longa"], ["a_curta", "b_longa"]]
    # a outra normalização segue a mesma regra
    assert r["sensibilidade_da_normalizacao"]["acertos"] == pytest.approx([0.5, 0.0])


def test_empate_so_com_notas_iguais_e_nao_com_notas_proximas():
    """Campo 20: "Any remaining tie for the highest score is scored 1/k". Empate é igualdade da
    nota; a 1e-6 de distância a maior vence sozinha."""
    assert escolher({"a_curta": -2.0, "b_longa": -2.0 - 1e-6, "c_meio": -5.0}) == (
        "a_curta", ["a_curta"])
    assert escolher({"a_curta": -2.0 - 1e-6, "b_longa": -2.0, "c_meio": -5.0}) == (
        "b_longa", ["b_longa"])
    assert escolher({"a_curta": -2.0, "b_longa": -2.0, "c_meio": -2.0 - 1e-6}) == (
        "a_curta", ["a_curta", "b_longa"])


def test_falha_numa_gravacao_conta_erro_e_em_todas_torna_indisponivel():
    tabela = {"oi": _p(-1.0, 2), "bom dia a todos": _p(-3.0, 6), "tudo bem": _p(-4.0, 3)}
    r = avaliar_escolha_forcada([np.zeros(10, np.float32)] * 3,
                                ["a_curta", "a_curta", "b_longa"], FRASES,
                                PontuadorFalso(tabela, falhar_em=[0]), 16000,
                                normalizacao="soma", grafias=["como_escrita"])
    assert r["falhas"][0]["indice"] == 0
    assert r["por_gravacao"][0] == {"indice": 0, "falhou": True}
    assert r["acuracia"] == pytest.approx(1 / 3)
    with pytest.raises(FalhaDaEscolhaForcada):
        avaliar_escolha_forcada([np.zeros(10, np.float32)] * 2, ["a_curta", "b_longa"],
                                FRASES, PontuadorFalso(tabela, falhar_em=[0, 1]), 16000,
                                normalizacao="soma", grafias=["como_escrita"])


def test_rotulo_sem_frase_e_recusado():
    with pytest.raises(ValueError):
        avaliar_escolha_forcada([np.zeros(10, np.float32)] * 2, ["a_curta", "z"], FRASES,
                                PontuadorFalso({}), 16000, "soma", ["como_escrita"])


def test_softmax_preserva_ordem_e_empate():
    p = softmax_alinhado(["a", "b", "c", "d"], {"a": -1.0, "b": -1.0, "c": -900.0})
    assert p[0] == p[1] > p[2] and p[3] == 0.0
    assert p.sum() == pytest.approx(1.0)
