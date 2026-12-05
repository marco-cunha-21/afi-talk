"""Grade de 4 configurações e nota do Entre-pessoas, ambas lidas do config.

O config declara a lista de 4 com piso 4 (pré-registro, campo 15); sem a chave
do piso, vale o piso 5 de `src/selecao.py`. A nota do Entre-pessoas continua
atrás da chave do config, com "agrupada" como padrão. Sintético.
"""
import copy

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src import conditions, evaluate, selecao
from src.config import carregar_config


@pytest.fixture
def config():
    return copy.deepcopy(carregar_config())


def _ligar(config, **k):
    g = config["condicoes"]["grade_fixa"]
    g["ativa"] = True
    g.update(k)
    return config


def test_o_config_declara_a_grade_de_4_com_piso_4(config):
    pontos = selecao.grade_do_config(config)
    assert len(pontos) == 4
    assert config["condicoes"]["grade_fixa"]["minimo_de_pontos"] == 4


def test_grade_de_4_so_passa_com_o_piso_declarado(config):
    sem_piso = copy.deepcopy(config)
    del sem_piso["condicoes"]["grade_fixa"]["minimo_de_pontos"]
    with pytest.raises(ValueError, match="de 5 a 10"):
        selecao.grade_do_config(sem_piso)
    pontos = selecao.grade_do_config(config)
    assert [(p["camada"], p["classificador"]) for p in pontos] == [
        (12, "knn_k1"), (12, "regressao_logistica"), (18, "knn_k1"),
        (18, "regressao_logistica")]
    # a posição acompanha a ordem da lista
    assert [p["posicao"] for p in pontos] == [0, 1, 2, 3]


def test_chaves_da_grade_invalidas_param(config):
    with pytest.raises(ValueError, match="usar"):
        selecao.grade_do_config(_ligar(copy.deepcopy(config), usar="outra"))
    with pytest.raises(ValueError, match="minimo_de_pontos"):
        selecao.grade_do_config(_ligar(copy.deepcopy(config), minimo_de_pontos=0))


def test_entre_pessoas_le_a_agregacao_do_config(config):
    config["condicoes"]["ativas"] = ["entre_pessoas"]
    assert conditions.criar_condicoes(config)[0].agregacao_da_selecao == "agrupada"
    config["condicoes"]["agregacao_da_selecao_entre_pessoas"] = "media_por_pessoa"
    assert conditions.criar_condicoes(config)[0].agregacao_da_selecao == "media_por_pessoa"
    with pytest.raises(ValueError, match="agregacao_da_selecao_entre_pessoas"):
        conditions.CondicaoEntrePessoas("errada")


def _dados_desiguais():
    """Três colegas; C tem menos gravações e é mal prevista: as duas notas divergem."""
    rng = np.random.default_rng(0)
    X, y, p = [], [], []
    for pessoa, n, ruido in (("A", 20, 0.3), ("B", 20, 0.3), ("C", 6, 3.0)):
        for i in range(n):
            classe = ["x", "y"][i % 2]
            centro = 0.0 if classe == "x" else 2.0
            X.append([centro + rng.normal(0, ruido), rng.normal(0, 1)])
            y.append(classe)
            p.append(pessoa)
    return np.array(X), y, p


def test_media_por_pessoa_e_a_media_das_uars_de_cada_colega():
    X, y, p = _dados_desiguais()
    clf = KNeighborsClassifier(n_neighbors=1)
    ag = evaluate.avaliar_entre_os_outros(clf, X, y, p)
    md = evaluate.avaliar_entre_os_outros(clf, X, y, p, agregacao="media_por_pessoa")
    assert "uar_por_pessoa" not in ag                   # padrão: sem UAR por pessoa
    assert md["uar_agrupada"] == pytest.approx(ag["uar"])
    assert md["uar"] == pytest.approx(np.mean(list(md["uar_por_pessoa"].values())))
    assert sorted(md["uar_por_pessoa"]) == ["A", "B", "C"]
    assert md["uar"] != pytest.approx(ag["uar"])        # C pesa igual aos outros
    with pytest.raises(ValueError, match="agregação"):
        evaluate.avaliar_entre_os_outros(clf, X, y, p, agregacao="outra")


def _participante(config, deslocamento):
    from apoio_da_divisao import criar_divisao
    rng = np.random.default_rng(42 + int(deslocamento * 100))
    X = np.vstack([rng.normal(loc=c + deslocamento, scale=0.4, size=(8, 8))
                   for c in (0.0, 5.0, -5.0)]).astype(np.float32)
    rotulos = sum([[n] * 8 for n in ("a", "b", "c")], [])
    return {"embeddings": X, "rotulos": rotulos, "grupo": "afi",
            "divisao": criar_divisao(config, rotulos)}


def test_montar_do_entre_pessoas_leva_a_agregacao_escolhida(config):
    banco = {"ENG001": _participante(config, 0.0), "B": _participante(config, 0.3),
             "C": _participante(config, 0.2)}
    padrao = conditions.CondicaoEntrePessoas().montar(banco, "ENG001")
    media = conditions.CondicaoEntrePessoas("media_por_pessoa").montar(banco, "ENG001")
    assert padrao["agregacao"] == "agrupada"
    assert media["agregacao"] == "media_por_pessoa"
    r = evaluate.avaliar_preparo(media, KNeighborsClassifier(n_neighbors=1))
    assert r["agregacao_da_selecao"] == "media_por_pessoa"


def test_preparo_leva_a_agregacao_ate_a_avaliacao():
    X, y, p = _dados_desiguais()
    preparo = {"esquema": "entre_os_outros", "X": X, "y": np.array(y), "pessoas": p,
               "agregacao": "media_por_pessoa", "condicao": "entre_pessoas", "alvo": "Z"}
    r = evaluate.avaliar_preparo(preparo, KNeighborsClassifier(n_neighbors=1))
    assert r["agregacao_da_selecao"] == "media_por_pessoa"
