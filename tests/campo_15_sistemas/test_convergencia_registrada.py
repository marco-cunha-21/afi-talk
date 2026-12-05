"""Aviso de não convergência da regressão logística registrado (campo 15).

Registro, campo 15: "if it does not converge within that limit, the last fit is used, with the
warning recorded". O teste força a não convergência com `max_iter` = 1 (o registrado é 2.000)
e confere: o ajuste segue valendo e o aviso continua saindo; o `varredura.json` registra os
ajustes da seleção; o `modelo.json` registra o ajuste final e o da seleção; o resultado da
avaliação por participante registra os dois e os ajustes feitos na avaliação, e o
`avaliacao.json` leva isso.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from apoio_dos_dados_faltantes import TranscritorPelaFrequencia, lote, montar
from apoio_do_banco import fabrica_extrator_minusculo

from src import avaliacao_estudo as A
from src.classifier import (criar_classificadores, registrar_convergencia,
                            resumo_da_convergencia)
from src.config import carregar_config
from src.pipeline import treinar_para_pessoa

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

# a regressão logística primeiro: é a configuração padrão (doador único, campo 15)
LISTA_COM_A_LOGISTICA_PRIMEIRO = [
    {"nome": "log_c2", "camada": 2, "classificador": "regressao_logistica"},
    {"nome": "knn1_c2", "camada": 2, "classificador": "knn_k1"},
    {"nome": "log_c3", "camada": 3, "classificador": "regressao_logistica"},
    {"nome": "knn1_c3", "camada": 3, "classificador": "knn_k1"},
]


def _dados():
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(c, 1.0, size=(8, 40)) for c in (0.0, 0.5, 1.0)])
    y = np.array(sum([[f] * 8 for f in ("a", "b", "c")], []), dtype=object)
    return X, y


def test_ajuste_sem_convergir_vale_e_o_aviso_fica_registrado():
    config = carregar_config()
    config["classificadores"]["regressao_logistica"]["max_iter"] = 1
    modelo = criar_classificadores(config)["regressao_logistica"]
    X, y = _dados()
    with registrar_convergencia() as eventos:
        with pytest.warns(ConvergenceWarning):
            modelo.fit(X, y)
    estimador = modelo.named_steps["classificador"]
    assert estimador.convergiu_ is False and "max_iter=1" in estimador.aviso_de_convergencia_
    assert modelo.predict(X).shape == (24,)  # o último ajuste é usado
    resumo = resumo_da_convergencia(eventos)
    assert (resumo["ajustes"], resumo["ajustes_sem_convergir"]) == (1, 1)
    assert resumo["avisos"] == [estimador.aviso_de_convergencia_]


def test_ajuste_que_converge_registra_zero_sem_convergir():
    modelo = criar_classificadores(carregar_config())["regressao_logistica"]
    X, y = _dados()
    with registrar_convergencia() as fora:
        with registrar_convergencia() as dentro:
            with warnings.catch_warnings():
                warnings.simplefilter("error", ConvergenceWarning)
                modelo.fit(X, y)
    assert modelo.named_steps["classificador"].convergiu_ is True
    for eventos in (fora, dentro):
        assert resumo_da_convergencia(eventos)["ajustes"] == 1
        assert resumo_da_convergencia(eventos)["ajustes_sem_convergir"] == 0


def test_selecao_treino_e_avaliacao_registram_a_nao_convergencia(tmp_path):
    pessoas = ["P001", "P002"]
    config = montar(tmp_path, pessoas=pessoas)
    config["condicoes"]["grade_fixa"].update(
        ativa=True, pontos=LISTA_COM_A_LOGISTICA_PRIMEIRO, minimo_de_pontos=4)
    config["classificadores"]["regressao_logistica"]["max_iter"] = 1
    for p in pessoas:
        saida = treinar_para_pessoa(config, p, fabrica_extrator=fabrica_extrator_minusculo,
                                    participantes=pessoas,
                                    transcritor=TranscritorPelaFrequencia(), usar_cache=False)
        varredura = json.loads((Path(saida["varredura"]) / "varredura.json").read_text())
        da_selecao = varredura["metadados"]["convergencia_da_regressao_logistica"]
        assert da_selecao["ajustes_sem_convergir"] >= 1 and da_selecao["avisos"]
        gravado = json.loads((saida["pasta_modelo"] / "modelo.json").read_text())
        registro = gravado["convergencia_da_regressao_logistica"]
        assert registro["selecao"] == da_selecao
        do_final = registro["treino_final"]
        if gravado["classificador"] == "regressao_logistica":
            assert (do_final["ajustes"], do_final["ajustes_sem_convergir"]) == (1, 1)
        else:
            assert do_final["ajustes"] == 0

    resultado = lote(config, pessoas)
    saidas = A.gravar_avaliacao_oficial(config, resultado)
    publico = json.loads((saidas["resultados"] / "avaliacao.json").read_text())
    for registro, no_arquivo in zip(resultado["registros"], publico["registros"]):
        bloco = registro["convergencia_da_regressao_logistica"]
        meta = json.loads((Path(config["caminhos"]["store"]) / "modelos"
                           / registro["participante"] / "modelo.json").read_text())
        assert bloco["treino_do_personalizado"] == meta["convergencia_da_regressao_logistica"]
        # o Entre-pessoas de doador único usa a padrão, a regressão logística: ajusta aqui
        avaliacao = bloco["ajustes_desta_avaliacao"]
        assert avaliacao["ajustes_sem_convergir"] >= 1 and avaliacao["avisos"]
        assert no_arquivo["convergencia_da_regressao_logistica"] == bloco
