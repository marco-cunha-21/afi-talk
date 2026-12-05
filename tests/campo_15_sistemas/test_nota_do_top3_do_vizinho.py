"""Campo 15: no vizinho mais próximo, a nota de cada frase para o top-3 é menos a menor
distância a uma gravação de treino dela; frase sem gravação de treino recebe -inf."""
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src.evaluate import notas_do_top3


def test_a_nota_e_menos_a_menor_distancia_de_cada_frase():
    X = np.array([[0.0], [1.0], [5.0], [9.0]])
    y = ["a", "a", "b", "b"]
    modelo = KNeighborsClassifier(n_neighbors=1).fit(X, y)
    (notas,) = notas_do_top3(modelo, np.array([[2.0]]), ["a", "b", "c"])
    # a: distâncias 2 e 1 (menor 1); b: 3 e 7 (menor 3); c: sem treino
    assert notas[0] == pytest.approx(-1.0)
    assert notas[1] == pytest.approx(-3.0)
    assert notas[2] == -np.inf
