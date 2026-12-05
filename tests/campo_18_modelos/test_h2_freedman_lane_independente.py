"""Campo 18: a permutação da hipótese 2 é a de Freedman e Lane: os resíduos do modelo
reduzido (participante + frase) são embaralhados dentro de cada participante e somados aos
valores ajustados. Conferido contra uma implementação escrita aqui, com outra álgebra
(pseudoinversa e indicadoras montadas de novo), na mesma sequência de sorteios."""
import numpy as np
import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def _celulas():
    rng = np.random.default_rng(7)
    celulas = []
    for i in range(9):
        for j in range(6):
            if (i + j) % 5 == 0:
                continue                      # tabela incompleta, como na coleta
            sti = 0.3 + 0.1 * j + rng.normal(0, 0.05)
            prob = np.clip(0.4 + 0.08 * j - 0.3 * (sti - 0.5) + rng.normal(0, 0.05), 0, 1)
            n = 6
            celulas.append({"pessoa": "P{:03d}".format(i + 1), "frase": "f{}".format(j),
                            "sti": sti, "acertos": int(round(prob * n)), "gravacoes": n})
    return celulas


def _freedman_lane(celulas, B, semente, covariavel=False):
    pessoas = sorted({c["pessoa"] for c in celulas})
    frases = sorted({c["frase"] for c in celulas})
    X = np.array([[1.0 * (c["pessoa"] == p) for p in pessoas]
                  + [1.0 * (c["frase"] == f) for f in frases]
                  + ([c["covariavel"]] if covariavel else []) for c in celulas])
    H = X @ np.linalg.pinv(X)                           # projeção no modelo reduzido
    y = np.array([c["acertos"] / c["gravacoes"] for c in celulas])
    s = np.array([c["sti"] for c in celulas])
    rs, ajustado = s - H @ s, H @ y
    ry = y - ajustado

    def corr(a, b):
        return (a @ b) / np.sqrt((a @ a) * (b @ b))

    obs = corr(rs, ry)
    rng = np.random.default_rng(semente)
    grupos = [np.array([k for k, c in enumerate(celulas) if c["pessoa"] == p])
              for p in pessoas]
    extremos = 0
    for _ in range(B):
        r = ry.copy()
        for g in grupos:
            if g.size > 1:
                r[g] = ry[g[rng.permutation(g.size)]]
        y_perm = ajustado + r
        if corr(rs, y_perm - H @ y_perm) <= obs + 1e-12:
            extremos += 1
    return obs, (1 + extremos) / (1 + B)


def test_p_igual_ao_de_uma_implementacao_independente():
    celulas = _celulas()
    chaves = {"metodo_da_h2": "freedman_lane_proporcao", "replicas_permutacao_h2": 400}
    r = A.h2_dentro_da_pessoa(celulas, chaves, semente=11)
    obs, p = _freedman_lane(celulas, 400, 11)
    assert r["correlacao_parcial"] == pytest.approx(obs, abs=1e-10)
    assert r["p"] == pytest.approx(p, abs=1e-12)


def test_com_covariavel_o_modelo_reduzido_desconta_a_covariavel_nos_dois_residuos():
    """Campo 18: na sensibilidade, a covariável de célula entra no modelo reduzido, e o STI e o
    acerto são os dois ajustados por participante, frase e covariável."""
    rng = np.random.default_rng(19)
    celulas = [dict(c, covariavel=float(c["sti"] + rng.normal(0, 0.05)))
               for c in _celulas()]
    chaves = {"metodo_da_h2": "freedman_lane_proporcao", "replicas_permutacao_h2": 300}
    r = A.h2_dentro_da_pessoa(celulas, chaves, semente=13, com_covariavel=True)
    obs, p = _freedman_lane(celulas, 300, 13, covariavel=True)
    assert r["correlacao_parcial"] == pytest.approx(obs, abs=1e-10)
    assert r["p"] == pytest.approx(p, abs=1e-12)
    # sem a covariável, o número é outro: o teste distingue os dois modelos
    obs_sem, _ = _freedman_lane(celulas, 1, 13)
    assert abs(obs - obs_sem) > 0.01


def test_empate_com_a_estatistica_observada_conta_como_extremo():
    """Campo 18: b conta as permutações com estatística menor ou igual à observada. Com duas
    células por participante, a permutação identidade sai com frequência e empata."""
    rng = np.random.default_rng(3)
    celulas = []
    for i in range(8):
        for j in (i % 3, (i + 1) % 3):
            sti = 0.4 + 0.1 * j + rng.normal(0, 0.05)
            celulas.append({"pessoa": "P{:03d}".format(i + 1), "frase": "f{}".format(j),
                            "sti": sti, "acertos": int(rng.integers(1, 6)), "gravacoes": 6})
    chaves = {"metodo_da_h2": "freedman_lane_proporcao", "replicas_permutacao_h2": 2000}
    r = A.h2_dentro_da_pessoa(celulas, chaves, semente=5)
    _obs, p = _freedman_lane(celulas, 2000, 5)
    assert r["p"] == pytest.approx(p, abs=1e-12)
