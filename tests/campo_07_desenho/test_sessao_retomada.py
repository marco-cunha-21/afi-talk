"""Sessão retomada.

Se a página é recarregada no meio da sessão, as respostas da sessão sumiriam da
memória. O resumo devolve as do canal já gravado, para a página preencher.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from src import agenda, io_store
from src.config import carregar_config

TAXA = 16000


def seno(i):
    t = np.arange(8000, dtype=np.float32) / TAXA
    return (0.5 * np.sin(2 * np.pi * (220 + 17 * i) * t)).astype(np.float32)


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"] = {
        "dados": str(tmp_path), "exemplos": str(tmp_path / "exemplos"),
        "store": str(tmp_path / "store"), "resultados": str(tmp_path / "results"),
    }
    cfg["frases_alvo"] = {"a": "frase a", "b": "frase b"}
    cfg["pictogramas"] = {"a": ["A1", "A2"], "b": ["B1"]}
    cfg["coleta"] = {
        # sorteio exige semente registrada; "afi" era o padrão antigo
        "semente_do_sorteio": "afi",
        "sessoes": [
            {"numero": 1, "conjunto": "treino", "repeticoes": 2},
            {"numero": 2, "conjunto": "consistencia", "repeticoes": 3},
        ],
    }
    return cfg


CONDICOES = {"dispositivo": "celular da mae", "ambiente": "sala",
             "posicao": "na mesa", "algo_diferente": "resfriado"}


def grava(config, rotulo, sessao, conjunto, i=0, condicoes=None):
    io_store.salvar_exemplo(config, "ENG001", seno(i), TAXA, rotulo, conjunto,
                            grupo="engenharia", sessao=sessao,
                            condicoes=condicoes if condicoes is not None else CONDICOES)


def test_sem_gravacao_nada_e_retomado(config):
    assert agenda.resumo(config, "ENG001")["condicoes_da_sessao"] is None


def test_sessao_em_andamento_devolve_os_tres_campos_do_canal(config):
    grava(config, "a", 1, "treino")
    r = agenda.resumo(config, "ENG001")
    assert r["proxima"]["sessao"] == 1
    assert r["condicoes_da_sessao"] == {
        "dispositivo": "celular da mae", "ambiente": "sala", "posicao": "na mesa"}


def test_nunca_devolve_o_algo_diferente(config):
    grava(config, "a", 1, "treino")
    retomadas = agenda.resumo(config, "ENG001")["condicoes_da_sessao"]
    assert "algo_diferente" not in retomadas
    assert "resfriado" not in repr(retomadas)


def test_sessao_nova_nao_herda_o_canal_da_anterior(config):
    # sessao 1 completa (2 frases x 2 repeticoes): a proxima é a sessao 2, vazia
    for i, (rot, rep) in enumerate([("a", 0), ("a", 1), ("b", 0), ("b", 1)]):
        grava(config, rot, 1, "treino", i=i)
    r = agenda.resumo(config, "ENG001")
    assert r["proxima"]["sessao"] == 2
    assert r["condicoes_da_sessao"] is None


def test_gravacao_sem_canal_e_pulada_como_no_receptor(config):
    grava(config, "a", 1, "treino", i=0, condicoes={})
    grava(config, "a", 1, "treino", i=1)
    assert agenda.resumo(config, "ENG001")["condicoes_da_sessao"]["ambiente"] == "sala"


def test_o_que_a_pagina_preenche_e_aceito_pelo_receptor(config):
    """O objetivo inteiro: preencher com o devolvido não pode dar 'canal diferente'."""
    grava(config, "a", 1, "treino")
    retomadas = agenda.resumo(config, "ENG001")["condicoes_da_sessao"]
    grava(config, "a", 1, "treino", i=1, condicoes=dict(retomadas))
    assert agenda.resumo(config, "ENG001")["concluidas"] == 2


def test_controle_negativo_responder_diferente_e_recusado(config):
    """Prova que o teste acima mede algo: com outro cômodo, o receptor recusa."""
    grava(config, "a", 1, "treino")
    outras = dict(CONDICOES, ambiente="quarto")
    with pytest.raises(ValueError):
        grava(config, "a", 1, "treino", i=1, condicoes=outras)


# --- palavra sob o pictograma (opcional, desligada por padrão) -------------------

def test_palavra_sob_pictograma_desligada_por_padrao_no_config_real():
    assert carregar_config()["coleta"].get("palavra_sob_pictograma") is False


def test_desligada_a_agenda_nao_manda_palavra(config):
    config["coleta"]["palavra_sob_pictograma"] = False
    proxima = agenda.resumo(config, "ENG001")["proxima"]
    assert proxima["palavra_sob_pictograma"] is False and proxima["palavras"] is None


def test_ligada_manda_uma_palavra_por_pictograma(config):
    config["coleta"]["palavra_sob_pictograma"] = True
    config["palavras_dos_pictogramas"] = {"a": ["quero", "água"], "b": ["dor"]}
    proxima = agenda.resumo(config, "ENG001")["proxima"]
    assert proxima["palavras"] == ["quero", "água"]


def test_ligada_com_lista_de_outro_tamanho_nao_manda_nada(config):
    """A pagina recusa gravar quando `palavras` é None com a opcao ligada."""
    config["coleta"]["palavra_sob_pictograma"] = True
    config["palavras_dos_pictogramas"] = {"a": ["quero"]}
    proxima = agenda.resumo(config, "ENG001")["proxima"]
    assert proxima["palavra_sob_pictograma"] is True and proxima["palavras"] is None


def test_frase_sobre_pictogramas_desligada_por_padrao():
    assert carregar_config()["coleta"].get("frase_sobre_pictogramas") is False


def test_ligada_a_agenda_avisa_e_manda_a_frase(config):
    config["coleta"]["frase_sobre_pictogramas"] = True
    proxima = agenda.resumo(config, "ENG001")["proxima"]
    assert proxima["frase_sobre_pictogramas"] is True and proxima["frase"] == "frase a"
