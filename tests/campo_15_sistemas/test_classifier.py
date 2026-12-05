"""Testes dos classificadores pessoais (src/classifier.py).

Dados sintéticos: dois aglomerados gaussianos bem separados fazem as vezes de
embeddings de duas frases. Rótulos são strings (como as frases reais).
"""
import copy

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.classifier import criar_classificadores, criar_knn, criar_regressao_logistica
from src.config import carregar_config


@pytest.fixture()
def config():
    return copy.deepcopy(carregar_config())


@pytest.fixture()
def dados_separaveis(config):
    """20 pontos em 8 dimensões, duas classes bem separadas (com a seed do projeto)."""
    rng = np.random.default_rng(config["reprodutibilidade"]["seed"])
    a = rng.normal(loc=0.0, scale=0.5, size=(10, 8))
    b = rng.normal(loc=5.0, scale=0.5, size=(10, 8))
    X = np.vstack([a, b]).astype(np.float32)
    y = np.array(["pedir_agua"] * 10 + ["pedir_ajuda"] * 10)
    return X, y


# ----------------------------------------------------------------------------
# Montagem a partir do config
# ----------------------------------------------------------------------------
def test_criar_classificadores_com_o_config_real(config):
    classificadores = criar_classificadores(config)
    esperados = {"knn_k{}".format(k) for k in config["classificadores"]["knn"]["valores_k"]}
    esperados.add("regressao_logistica")
    assert set(classificadores) == esperados


def test_todos_sao_pipelines_com_padronizador_primeiro(config):
    for nome, pipeline in criar_classificadores(config).items():
        assert isinstance(pipeline, Pipeline), nome
        primeiro_passo = pipeline.steps[0]
        assert primeiro_passo[0] == "padronizador"
        assert isinstance(primeiro_passo[1], StandardScaler), (
            "o StandardScaler dentro do pipeline é requisito de desenho "
            "(padronização aprendida SÓ no treino, sem vazamento)"
        )


def test_knn_recebe_o_k_do_config(config):
    classificadores = criar_classificadores(config)
    for k in config["classificadores"]["knn"]["valores_k"]:
        knn = classificadores["knn_k{}".format(k)].named_steps["classificador"]
        assert knn.n_neighbors == k


def test_desativar_knn_remove_todos_os_knn(config):
    config["classificadores"]["knn"]["ativo"] = False
    classificadores = criar_classificadores(config)
    assert set(classificadores) == {"regressao_logistica"}


def test_nenhum_classificador_ativo_e_rejeitado(config):
    config["classificadores"]["knn"]["ativo"] = False
    config["classificadores"]["regressao_logistica"]["ativo"] = False
    with pytest.raises(ValueError, match="ativo"):
        criar_classificadores(config)


def test_k_invalido_e_rejeitado():
    with pytest.raises(ValueError, match="inteiro"):
        criar_knn(0)
    with pytest.raises(ValueError, match="inteiro"):
        criar_knn("3")


# ----------------------------------------------------------------------------
# Comportamento: treinar, prever, confiança
# ----------------------------------------------------------------------------
def test_todos_aprendem_dados_separaveis(config, dados_separaveis):
    X, y = dados_separaveis
    for nome, pipeline in criar_classificadores(config).items():
        pipeline.fit(X, y)
        acuracia = float((pipeline.predict(X) == y).mean())
        assert acuracia == 1.0, "{} deveria acertar aglomerados bem separados".format(nome)


def test_predict_proba_existe_e_soma_um(config, dados_separaveis):
    X, y = dados_separaveis
    for nome, pipeline in criar_classificadores(config).items():
        pipeline.fit(X, y)
        probabilidades = pipeline.predict_proba(X)
        assert probabilidades.shape == (len(X), 2), nome
        assert np.allclose(probabilidades.sum(axis=1), 1.0), nome
        assert set(pipeline.classes_) == {"pedir_agua", "pedir_ajuda"}, (
            "os rótulos de frase são strings e devem ser preservados"
        )


def test_regressao_logistica_e_deterministica(config, dados_separaveis):
    X, y = dados_separaveis
    cfg = config["classificadores"]["regressao_logistica"]
    seed = config["reprodutibilidade"]["seed"]

    a = criar_regressao_logistica(cfg["C"], cfg["max_iter"], seed).fit(X, y)
    b = criar_regressao_logistica(cfg["C"], cfg["max_iter"], seed).fit(X, y)

    coef_a = a.named_steps["classificador"].coef_
    coef_b = b.named_steps["classificador"].coef_
    # com o solver lbfgs o ajuste é determinístico por natureza (o random_state
    # é ignorado); este teste trava o comportamento, não a seed
    assert np.array_equal(coef_a, coef_b), "mesmos dados → mesmo modelo (lbfgs é determinístico)"


def test_padronizacao_faz_diferenca_de_verdade(config, dados_separaveis):
    """Falha com a troca 'esqueci o StandardScaler': com uma dimensão de escala
    gigante e irrelevante, o kNN sem padronização erra; o pipeline acerta."""
    X, y = dados_separaveis
    rng = np.random.default_rng(config["reprodutibilidade"]["seed"])
    ruido_gigante = rng.normal(scale=10_000.0, size=(len(X), 1))
    X_com_ruido = np.hstack([X, ruido_gigante]).astype(np.float32)

    from sklearn.neighbors import KNeighborsClassifier

    sem_padronizacao = KNeighborsClassifier(n_neighbors=3).fit(X_com_ruido, y)
    acuracia_sem = float((sem_padronizacao.predict(X_com_ruido) == y).mean())

    com_pipeline = criar_knn(3).fit(X_com_ruido, y)
    acuracia_com = float((com_pipeline.predict(X_com_ruido) == y).mean())

    assert acuracia_com == 1.0
    assert acuracia_com > acuracia_sem, (
        "se isto falhar, a dimensão ruidosa não dominou a distância, "
        "ajuste o teste, mas não remova o padronizador do pipeline"
    )


def test_regressao_logistica_recebe_hiperparametros_do_config(config):
    """Falha com a troca 'LogisticRegression() com defaults': cada hiperparâmetro
    do config tem que chegar ao estimador."""
    lr = criar_classificadores(config)["regressao_logistica"].named_steps["classificador"]
    cfg = config["classificadores"]["regressao_logistica"]
    assert lr.C == cfg["C"]
    assert lr.max_iter == cfg["max_iter"]
    assert lr.random_state == config["reprodutibilidade"]["seed"]


def test_regime_multiclasse_com_quatro_frases(config):
    """O regime real do projeto é multiclasse (o top-3 só informa com 4+):
    todos os classificadores devem lidar com 4 frases-string."""
    rng = np.random.default_rng(config["reprodutibilidade"]["seed"])
    nomes = ["vamos_conversar", "estou_com_dor", "quero_pausa", "quero_musica"]
    X = np.vstack(
        [rng.normal(c, 0.5, size=(6, 8)) for c in (0.0, 5.0, -5.0, 10.0)]
    ).astype(np.float32)
    y = np.array(sum([[nome] * 6 for nome in nomes], []))

    for nome_clf, pipeline in criar_classificadores(config).items():
        pipeline.fit(X, y)
        probas = pipeline.predict_proba(X)
        assert probas.shape == (24, 4), nome_clf
        assert np.allclose(probas.sum(axis=1), 1.0), nome_clf
        assert set(pipeline.classes_) == set(nomes), nome_clf


def test_fabricas_devolvem_instancias_novas(config):
    """Duas chamadas não podem compartilhar estado (um fit não vaza p/ o outro)."""
    a = criar_knn(3)
    b = criar_knn(3)
    assert a is not b
    assert a.named_steps["classificador"] is not b.named_steps["classificador"]
