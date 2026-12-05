"""A seleção do Entre-pessoas usa só os outros participantes.

Selecionar a camada/classificador do Entre-pessoas pela UAR nas gravações de
treino rotuladas do próprio alvo deixaria o controle adaptado à pessoa.

Dados 100 % sintéticos (ids P### e aglomerados gaussianos); nada aqui diz algo
sobre AFI. Três modos de falhar, cada um com a sua sonda:

1. Espião: a função de avaliação que a seleção chama recebe as matrizes; se
   qualquer linha do alvo (embedding marcado com um valor exclusivo) ou o nome
   do alvo aparecer nelas, o teste falha.
2. Alvo plantado: os rótulos do alvo, se usados, mudam a vencedora. Entre os
   outros, só a camada 0 generaliza de uma pessoa para outra; no alvo, só a
   camada 1 casa com o treino. Selecionando sem o alvo, a vencedora do
   Entre-pessoas tem de ser a camada 0 (e o teste confere que selecionar olhando
   o alvo escolheria a 1).
3. Invariância: embaralhar os rótulos do alvo não pode mudar nenhuma linha do
   Entre-pessoas na seleção.
"""
import copy

import numpy as np
import pytest

from src import evaluate
from src.config import carregar_config
from src.conditions import CondicaoEntrePessoas, CondicaoIndisponivel
from src import selecao
from src.pipeline import avaliar_a_grade
from src.selecao import escolher_melhores
from apoio_da_divisao import criar_divisao

CLASSES = ("vamos_conversar", "estou_com_dor", "quero_pausa")
MARCA_DO_ALVO = 777.0  # valor que só as gravações do alvo carregam
ALVO = "P001"
OUTROS = ("P002", "P003", "P004")


@pytest.fixture()
def config():
    cfg = copy.deepcopy(carregar_config())
    cfg["condicoes"]["ativas"] = ["entre_pessoas"]
    cfg["embeddings"]["camadas"] = [0, 1]
    # a lista registrada (quatro configurações, mesma ordem) nas camadas 0 e 1 destes estados
    cfg["condicoes"]["grade_fixa"].update(minimo_de_pontos=4, pontos=[
        {"nome": "knn1_c0", "camada": 0, "classificador": "knn_k1"},
        {"nome": "log_c0", "camada": 0, "classificador": "regressao_logistica"},
        {"nome": "knn1_c1", "camada": 1, "classificador": "knn_k1"},
        {"nome": "log_c1", "camada": 1, "classificador": "regressao_logistica"},
    ])
    return cfg


def _pessoa(config, desvio_camada1, semente, permutar_camada0=False, marca=None,
            n_por_classe=6):
    """Estados (n, 2 camadas, 4 dims). Dims 0 a 2: o centro da frase + ruído;
    dim 3: `marca` (só o alvo) ou 0, constante, para não mexer nas distâncias.

    Camada 0: centros iguais para todo mundo (generaliza entre pessoas), exceto
    no alvo, onde a relação frase → centro é permutada.
    Camada 1: centros deslocados de `desvio_camada1` por pessoa (não generaliza
    entre os outros), e o alvo copia o deslocamento de P002; só olhando o alvo
    a camada 1 parece boa."""
    rng = np.random.default_rng(semente)
    rotulos = [c for c in CLASSES for _ in range(n_por_classe)]
    centros = {"vamos_conversar": 0.0, "estou_com_dor": 6.0, "quero_pausa": -6.0}
    permutados = {"vamos_conversar": 6.0, "estou_com_dor": -6.0, "quero_pausa": 0.0}
    n = len(rotulos)
    estados = np.zeros((n, 2, 4))
    for i, r in enumerate(rotulos):
        c0 = permutados[r] if permutar_camada0 else centros[r]
        estados[i, 0, :3] = rng.normal(c0, 0.3, size=3)
        estados[i, 1, :3] = rng.normal(centros[r] + desvio_camada1, 0.3, size=3)
    estados[:, :, 3] = MARCA_DO_ALVO if marca is not None else 0.0
    return {
        "estados": estados,
        "rotulos": rotulos,
        "divisao": criar_divisao(config, rotulos),
        "grupo": "afi",
    }


def _banco(config):
    banco = {ALVO: _pessoa(config, desvio_camada1=0.0, semente=1,
                           permutar_camada0=True, marca=MARCA_DO_ALVO)}
    for j, pessoa in enumerate(OUTROS):
        banco[pessoa] = _pessoa(config, desvio_camada1=20.0 * j, semente=10 + j)
    return banco


def test_espiao_nenhuma_gravacao_nem_nome_do_alvo_chega_a_selecao(config, monkeypatch):
    """Sonda 1: espiona o que a avaliação da seleção recebe."""
    recebidos = []
    original = evaluate.avaliar_preparo

    def espiao(preparo, classificador=None):
        if preparo.get("condicao") == "entre_pessoas":
            recebidos.append(copy.deepcopy({k: v for k, v in preparo.items()}))
        return original(preparo, classificador)

    monkeypatch.setattr("src.pipeline.avaliar_preparo", espiao)
    linhas = avaliar_a_grade(config, _banco(config), ALVO, checkpoint="fake")

    assert recebidos, "a seleção não avaliou o Entre-pessoas, a sonda não viu nada"
    assert any(l["status"] == "ok" and l["condicao"] == "entre_pessoas" for l in linhas)
    for preparo in recebidos:
        for chave, valor in preparo.items():
            if chave in ("alvo", "condicao", "esquema"):
                continue  # o nome do alvo como rótulo do preparo é permitido
            if isinstance(valor, np.ndarray) and valor.dtype.kind == "f":
                assert not np.any(np.isclose(valor, MARCA_DO_ALVO)), (
                    "gravação do alvo entrou na seleção do Entre-pessoas "
                    "(chave {!r})".format(chave)
                )
            else:
                itens = [str(x) for x in np.ravel(np.asarray(valor, dtype=object))]
                assert ALVO not in itens, (
                    "o alvo aparece na chave {!r} da seleção do Entre-pessoas".format(chave)
                )
        # e a seleção cobre os outros do grupo
        assert sorted(set(preparo["pessoas"])) == list(OUTROS)


def test_alvo_plantado_nao_decide_a_camada_do_entre_pessoas(config):
    """Sonda 2: com os rótulos do alvo, a camada 1 venceria; sem eles, a 0."""
    banco = _banco(config)
    linhas = avaliar_a_grade(config, banco, ALVO, checkpoint="fake")
    vencedora = escolher_melhores(linhas, selecao.grade_do_config(config))["entre_pessoas"]
    assert vencedora["camada"] == 0, (
        "a vencedora do Entre-pessoas foi a camada {}, só os rótulos do alvo "
        "favorecem a camada 1".format(vencedora["camada"])
    )
    assert vencedora["esquema"] == "entre_os_outros"

    # controle da sonda: se a seleção olhasse o alvo (treino nos outros, nota no
    # alvo), a camada 1 venceria. Sem isto, a sonda poderia passar por
    # construção.
    from src.classifier import criar_classificadores

    clf = criar_classificadores(config)[vencedora["classificador"]]

    def nota_no_alvo(camada):
        X_tr = np.vstack([
            banco[p]["estados"][banco[p]["divisao"]["treino"], camada, :] for p in OUTROS
        ])
        y_tr = sum(([banco[p]["rotulos"][i] for i in banco[p]["divisao"]["treino"]]
                    for p in OUTROS), [])
        idx = banco[ALVO]["divisao"]["treino"]
        return evaluate.avaliar_treino_teste(
            clf, X_tr, y_tr, banco[ALVO]["estados"][idx, camada, :],
            [banco[ALVO]["rotulos"][i] for i in idx],
        )["uar"]
    assert nota_no_alvo(1) > nota_no_alvo(0), (
        "a sonda não discrimina: se a seleção olhasse o alvo, a camada 1 teria de vencer"
    )


def test_rotulos_do_alvo_embaralhados_nao_mudam_nenhuma_linha(config):
    """Sonda 3: a seleção do Entre-pessoas é invariante aos rótulos do alvo."""
    banco = _banco(config)
    outro = copy.deepcopy(banco)
    rng = np.random.default_rng(5)
    outro[ALVO]["rotulos"] = list(rng.permutation(outro[ALVO]["rotulos"]))
    outro[ALVO]["estados"] = outro[ALVO]["estados"][::-1].copy()
    assert outro[ALVO]["rotulos"] != banco[ALVO]["rotulos"]

    def resumo(b):
        return sorted(
            (l["camada"], l["classificador"], l["uar"], l["acuracia"], l["n"])
            for l in avaliar_a_grade(config, b, ALVO, checkpoint="fake")
            if l["status"] == "ok" and l["condicao"] == "entre_pessoas"
        )

    a, b = resumo(banco), resumo(outro)
    assert a, "nenhuma linha ok do Entre-pessoas, a sonda não mediu nada"
    assert a == b, "os rótulos/gravações do alvo mudaram a seleção do Entre-pessoas"


def test_com_uma_so_outra_pessoa_fica_indisponivel_com_motivo(config):
    """Sem 2+ outras pessoas, não há seleção sem o alvo: indisponível, com o
    motivo; não volta, sem aviso, a olhar o alvo."""
    banco = _banco(config)
    so_dois = {ALVO: banco[ALVO], "P002": banco["P002"]}
    banco_da_camada = {
        p: {"embeddings": d["estados"][:, 0, :], "rotulos": d["rotulos"],
            "divisao": d["divisao"], "grupo": d["grupo"]}
        for p, d in so_dois.items()
    }
    with pytest.raises(CondicaoIndisponivel, match="sem as gravações do alvo"):
        CondicaoEntrePessoas().montar(banco_da_camada, ALVO)
