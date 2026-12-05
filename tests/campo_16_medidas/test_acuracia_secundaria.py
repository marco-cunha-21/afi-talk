"""A acurácia bruta como desfecho secundário (pré-registro, campo 16).

Proporção das gravações de teste classificadas corretamente, nas mesmas
gravações pareadas das frases avaliáveis, ao lado da UAR, só descrição. Com
frases de tamanhos diferentes, acurácia e UAR diferem, e o teste pega a troca
de uma pela outra. Dados sintéticos.
"""
import importlib.util
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def an():
    spec = importlib.util.spec_from_file_location(
        "analise_do_estudo", RAIZ / "analise" / "analise_do_estudo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _linhas():
    # f00: 6 gravações (3 por sessão), o Personalizado acerta todas;
    # f01: 2 gravações (1 por sessão), o Personalizado erra as duas;
    # o Genérico acerta só uma de f00.
    saida = []
    for frase, reps in (("f00", 3), ("f01", 1)):
        for sessao in (5, 6):
            for rep in range(reps):
                g = "P1_s{}_{}_{}".format(sessao, frase, rep)
                for cond in ("personalizado", "entre_pessoas", "generico"):
                    if cond == "personalizado":
                        acerto = 1 if frase == "f00" else 0
                    elif cond == "generico":
                        acerto = 1 if (frase == "f00" and sessao == 5 and rep == 0) else 0
                    else:
                        acerto = 0
                    saida.append({"pessoa": "P1", "grupo": "afi", "sessao": sessao,
                                  "frase": frase, "condicao": cond, "acerto": acerto,
                                  "predito": frase if acerto else "f99", "sti": 30.0,
                                  "gravacao": g,
                                  "causa": "acertou" if acerto else "predicao_errada"})
    return saida


def test_acuracia_bruta_por_gravacao_e_nao_a_uar(an):
    chaves = dict(an.CHAVES, n_min_por_frase=1)
    pp = an.por_participante(_linhas(), ["P1"], chaves)
    r = pp["P1"]
    assert r["acuracia"]["personalizado"] == pytest.approx(6 / 8)
    assert r["uar"]["personalizado"] == pytest.approx(0.5)
    assert r["acuracia"]["generico"] == pytest.approx(1 / 8)
    assert r["acuracia"]["entre_pessoas"] == pytest.approx(0.0)
    assert set(r["acuracia"]) == {"personalizado", "entre_pessoas", "generico"}
    assert "campo 16" in an.PAPEL_DA_ACURACIA


def test_resumo_do_grupo_so_descreve(an):
    chaves = dict(an.CHAVES, n_min_por_frase=1)
    pp = an.por_participante(_linhas(), ["P1"], chaves)
    s = an.acuracia_secundaria(pp, ["P1"])
    assert s["media_entre_participantes"]["personalizado"] == {"media": pytest.approx(0.75),
                                                              "n": 1}
    assert "sem teste" in s["papel"]
    assert all(k not in s for k in ("p", "veredito", "t"))
