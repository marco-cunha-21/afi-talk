"""A divisão das gravações em treino, teste e consistência (src/splits.py): o conjunto de
cada gravação é o rótulo gravado na entrada do banco, lido sem sortear."""
import copy

import pytest

from src.config import carregar_config
from src.splits import CONJUNTOS, montar_divisao, sugerir_conjunto, validar_conjunto

FRACOES = {"treino": 0.6, "teste": 0.2, "consistencia": 0.2}
SEED = 42


@pytest.fixture()
def config():
    return copy.deepcopy(carregar_config())


# ----------------------------------------------------------------------------
# Atribuição fixa: montar_divisao / sugerir_conjunto (a fonte de verdade é o
# rótulo explícito por gravação; ver docstring do módulo)
# ----------------------------------------------------------------------------


def test_montar_divisao_le_e_respeita_sem_sortear():
    conjuntos = ["treino", "teste", "treino", "consistencia", "treino"]
    divisao = montar_divisao(conjuntos)
    assert divisao == {"treino": [0, 2, 4], "teste": [1], "consistencia": [3]}


def test_montar_divisao_e_particao_exata():
    conjuntos = ["teste", "consistencia", "treino", "treino"]
    divisao = montar_divisao(conjuntos)
    todos = sorted(divisao["treino"] + divisao["teste"] + divisao["consistencia"])
    assert todos == list(range(len(conjuntos)))


def test_montar_divisao_rejeita_conjunto_desconhecido():
    with pytest.raises(ValueError, match="validacao"):
        montar_divisao(["treino", "validacao"])
    with pytest.raises(ValueError, match="vazia"):
        montar_divisao([])


def test_validar_conjunto():
    for conjunto in CONJUNTOS:
        assert validar_conjunto(conjunto) == conjunto
    with pytest.raises(ValueError, match="Conjunto inválido"):
        validar_conjunto("Treino")  # até maiúscula errada é rejeitada


def test_sugestao_comeca_no_treino_e_converge_para_60_20_20():
    contagens = {c: 0 for c in CONJUNTOS}
    sequencia = []
    for _ in range(10):
        conjunto = sugerir_conjunto(FRACOES, contagens)
        contagens[conjunto] += 1
        sequencia.append(conjunto)

    assert sequencia[0] == "treino", "não existe classificador sem exemplo de treino"
    assert contagens == {"treino": 6, "teste": 2, "consistencia": 2}
    # determinística e documentável: a mesma sequência, sempre
    assert sequencia == ["treino", "teste", "treino", "consistencia", "treino",
                         "treino", "teste", "treino", "consistencia", "treino"]


def test_sugestao_valida_as_fracoes():
    with pytest.raises(ValueError, match="somar"):
        sugerir_conjunto({"treino": 0.5, "teste": 0.2, "consistencia": 0.2}, {})


def test_sugestao_garante_treino_primeiro_mesmo_com_fracoes_atipicas():
    """A garantia 'primeiro exemplo da classe no TREINO' não depende de o
    treino ter a maior fração, vale para qualquer fração válida."""
    assert sugerir_conjunto({"treino": 0.2, "teste": 0.4, "consistencia": 0.4}, {}) == "treino"
    assert sugerir_conjunto({"treino": 0.0, "teste": 0.5, "consistencia": 0.5}, {}) == "treino"


