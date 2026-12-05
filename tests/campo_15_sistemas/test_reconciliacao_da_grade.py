"""Pina o estado atual da grade de seleção no código e no config.

O que este arquivo fixa é fato do código e do config, não decisão:
  1. `condicoes.grade_fixa.ativa` está `true` e a grade tem os 4 pontos
     registrados (pré-registro, campo 15);
  2. a grade desligada é recusada (não há busca fora da lista);
  3. a seleção avalia só os 4 pontos;
  4. sem a chave `minimo_de_pontos`, vale o piso de 5 de `src/selecao.py`, e
     uma lista de 4 configurações é recusada; o config declara o piso 4.

Quando o config ou `src/selecao.py` mudarem, estes testes devem falhar: é o
aviso de que a descrição da grade no pré-registro precisa ser refeita junto.
Não ajuste o teste sem refazer a descrição.

Dados sintéticos (vetores aleatórios, 25 estados, 8 dimensões); nenhum áudio.
"""
import copy

import numpy as np
import pytest

from src import selecao
from src.classifier import criar_classificadores
from src.config import carregar_config
from src.pipeline import avaliar_a_grade

N_ESTADOS_XLSR53 = 25  # 0 = entrada do transformer; 1 a 24 = saídas das camadas


@pytest.fixture
def config():
    return carregar_config()


def _banco_de_uma_pessoa():
    """Uma pessoa, 3 frases, 2 sessões de treino (LOSO roda), 8 dimensões."""
    rng = np.random.default_rng(20260926)
    n = 24
    rotulos = ["f{}".format(i % 3) for i in range(n)]
    return {
        "P01": {
            "estados": rng.normal(size=(n, N_ESTADOS_XLSR53, 8)),
            "rotulos": rotulos,
            "grupo": "afi",
            "divisao": {
                "treino": list(range(12)),
                "teste": list(range(12, 18)),
                "consistencia": list(range(18, 24)),
            },
            "sessoes": [1] * 6 + [2] * 6 + [5] * 6 + [6] * 6,
        }
    }


def _linhas_ok(config):
    cfg = copy.deepcopy(config)
    cfg["condicoes"]["ativas"] = ["personalizado"]
    linhas = avaliar_a_grade(cfg, _banco_de_uma_pessoa(), "P01", checkpoint="fake")
    return [linha for linha in linhas if linha["status"] == "ok"]


def test_a_grade_do_config_esta_ligada_e_tem_os_4_pontos_registrados(config):
    grade = config["condicoes"]["grade_fixa"]
    assert grade["ativa"] is True
    assert grade["minimo_de_pontos"] == 4
    assert [(p["camada"], p["classificador"]) for p in selecao.grade_do_config(config)] == [
        (12, "knn_k1"), (12, "regressao_logistica"),
        (18, "knn_k1"), (18, "regressao_logistica"),
    ]


def test_a_grade_desligada_e_recusada_e_nao_vira_busca_ampla(config):
    """A seleção registrada é sempre sobre a lista; desligar a grade não volta a percorrer
    todas as camadas e classificadores."""
    assert sorted(criar_classificadores(config)) == [
        "knn_k1", "knn_k3", "knn_k5", "regressao_logistica",
    ]
    cfg = copy.deepcopy(config)
    cfg["condicoes"]["grade_fixa"]["ativa"] = False
    with pytest.raises(ValueError, match="grade_fixa.ativa precisa ser true"):
        _linhas_ok(cfg)


def test_ligada_a_varredura_avalia_so_os_4_pontos(config):
    linhas = _linhas_ok(config)
    pares = {(linha["camada"], linha["classificador"]) for linha in linhas}
    esperados = {
        (ponto["camada"], ponto["classificador"])
        for ponto in config["condicoes"]["grade_fixa"]["pontos"]
    }
    assert len(linhas) == 4
    assert pares == esperados


def test_sem_o_piso_declarado_uma_lista_de_4_configuracoes_e_recusada(config):
    cfg = copy.deepcopy(config)
    del cfg["condicoes"]["grade_fixa"]["minimo_de_pontos"]
    cfg["condicoes"]["grade_fixa"]["pontos"] = [
        {"nome": "a", "camada": 12, "classificador": "knn_k3"},
        {"nome": "b", "camada": 18, "classificador": "knn_k3"},
        {"nome": "c", "camada": 12, "classificador": "regressao_logistica"},
        {"nome": "d", "camada": 18, "classificador": "regressao_logistica"},
    ]
    with pytest.raises(ValueError, match="de 5 a 10"):
        selecao.grade_do_config(cfg)
