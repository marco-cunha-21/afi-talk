"""Itens 24 e 25 do campo 23 (pré-registro). Sintético (senoides e notas)."""
import numpy as np
import pytest

from src import molde_dtw as M
from src.escolha_forcada_no_participante import avaliar_no_participante, vetor_de_notas


def _tom(f, dur=0.6, taxa=16000, fase=0.0):
    t = np.arange(int(dur * taxa)) / taxa
    return (0.5 * np.sin(2 * np.pi * f * t + fase)).astype(np.float32)


def test_dtw_reconhece_o_molde_do_proprio_som_e_preserva_a_ordem():
    sobe = np.concatenate([_tom(300), _tom(1200)])
    desce = np.concatenate([_tom(1200), _tom(300)])
    treino = [M.caracteristicas(sobe), M.caracteristicas(desce)]
    teste = [M.caracteristicas(np.concatenate([_tom(300, .7, fase=1), _tom(1200, .5)])),
             M.caracteristicas(np.concatenate([_tom(1200, .5, fase=1), _tom(300, .7)]))]
    classes = ["desce", "sobe"]
    notas = M.classificar(treino, ["sobe", "desce"], teste, classes)
    # a média no tempo dos dois seria igual; o DTW distingue pela ordem dos sons
    assert M.acertos(notas, ["sobe", "desce"], classes) == [1.0, 1.0]


def test_dtw_frase_sem_treino_nunca_e_prevista_e_empate_vale_1_sobre_k():
    notas = [np.array([-1.0, -np.inf, -1.0])]
    assert M.acertos(notas, ["b"], ["a", "b", "c"]) == [0.0]
    assert M.acertos(notas, ["a"], ["a", "b", "c"]) == [0.5]


def test_parametros_fixados():
    assert (M.N_MFCC, M.N_FFT, M.PASSO, M.N_MELS, M.LARGURA_DO_DELTA) == (13, 400, 160, 40, 9)
    f = M.caracteristicas(_tom(500))
    assert f.shape[1] == 26
    assert np.allclose(f.mean(axis=0), 0, atol=1e-5)


def test_escolha_forcada_no_participante_usa_a_rl_do_personalizado():
    from src.config import carregar_config
    frases = ["a", "b", "c"]
    rng = np.random.default_rng(0)

    def notas(certa):
        return {f: (-1.0 if f == certa else -3.0) + rng.normal(0, .1) for f in frases}
    y_tr = [f for f in frases for _ in range(6)]
    y_te = [f for f in frases for _ in range(3)]
    r = avaliar_no_participante(carregar_config(), [notas(y) for y in y_tr], y_tr,
                                [notas(y) for y in y_te], y_te, frases)
    assert r["uar"] == 1.0
    with pytest.raises(ValueError):
        vetor_de_notas({"a": 1.0}, frases)
