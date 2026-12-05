"""Ponto e intervalo na tabela por participante, e o rótulo do resultado da hipótese 2.

- o ganho contra o Genérico e contra o Entre-pessoas completo sai dos mesmos pares de
  gravações que o intervalo de Wald, e é o centro dele (campo 18);
- a hipótese 2 devolve o valor p unilateral, sem `veredito` e sem rótulo de decisão a 5 %
  (campo 20).

Dados sintéticos.
"""
import pathlib

import numpy as np

from analise import analise_do_estudo as an

RAIZ = pathlib.Path(__file__).resolve().parents[2]
CONFIG = RAIZ / "config.yaml"


def _participante(lo, hi):
    return {"personalizado_x_generico": {
        "ic": [lo, hi], "ic_por_metodo": {"escore_somado": [lo, hi],
                                          "wald_gl_efetivos": [lo, hi]}}}


# pontos: o ponto é o centro do intervalo que decide

def _linhas_com_uma_gravacao_sem_par(sem_par_em="generico"):
    """Uma pessoa, 2 frases × 2 sessões × 3 gravações, sem coluna `causa`.

    A condição `sem_par_em` (o Genérico, por padrão) perde a gravação `g_f1_5_0` (a única em que o Personalizado acerta em f1).
    Pares: f1 → P 0/5, G 0/5 (Δ = 0); f2 → P 6/6, G 0/6 (Δ = 1). Centro = 0,5.
    Se a UAR do P contasse a gravação sem par, daria f1 = 1/6, dUAR = 0,5833.
    """
    linhas = []
    for frase in ("f1", "f2"):
        for sessao in (5, 6):
            for i in range(3):
                g = "g_{}_{}_{}".format(frase, sessao, i)
                acerta_p = 1 if (frase == "f2" or g == "g_f1_5_0") else 0
                for cond, acerto in (("personalizado", acerta_p),
                                     ("entre_pessoas", 0), ("generico", 0)):
                    if cond == sem_par_em and g == "g_f1_5_0":
                        continue
                    linhas.append({"pessoa": "ENG001", "grupo": "afi",
                                   "sessao": sessao, "frase": frase,
                                   "condicao": cond, "acerto": acerto,
                                   "predito": "", "sti": None, "gravacao": g,
                                   "causa": None})
    return linhas


def test_duar_pg_e_o_centro_do_intervalo_que_decide():
    chaves = dict(an.CHAVES, n_min_por_frase=5)
    res = an.por_participante(_linhas_com_uma_gravacao_sem_par(), ["ENG001"],
                              chaves)["ENG001"]
    lo, hi = res["personalizado_x_generico"]["ic_por_metodo"]["wald_gl_efetivos"]
    assert abs(res["ganho_contra_o_generico"] - 0.5) < 1e-12
    assert abs(res["ganho_contra_o_generico"] - (lo + hi) / 2) < 1e-12
    # a UAR publicada fecha com o dUAR
    assert abs(res["uar"]["personalizado"] - res["uar"]["generico"]
               - res["ganho_contra_o_generico"]) < 1e-12
    assert abs(res["uar"]["personalizado"] - 0.5) < 1e-12


def test_o_secundario_usa_os_pares_dele():
    """No contraste P × E nenhuma gravação ficou sem par: f1 → 1/6, f2 → 1."""
    chaves = dict(an.CHAVES, n_min_por_frase=5)
    res = an.por_participante(_linhas_com_uma_gravacao_sem_par(), ["ENG001"],
                              chaves)["ENG001"]
    lo, hi = res["personalizado_x_entre_pessoas"]["ic_por_metodo"]["wald_gl_efetivos"]
    esperado = (1 / 6 + 1.0) / 2
    assert abs(res["ganho_contra_o_entre_pessoas_completo"] - esperado) < 1e-12
    assert abs(res["ganho_contra_o_entre_pessoas_completo"] - (lo + hi) / 2) < 1e-12
    assert res["uar"]["entre_pessoas"] == 0.0


# rótulos


def test_h2_devolve_o_p_sem_rotulo_de_decisao_e_nunca_veredito():
    rng = np.random.default_rng(4)
    celulas = []
    for i in range(10):
        for j in range(8):
            sti = rng.normal()
            logito = 0.5 - 1.5 * sti
            k = rng.binomial(6, 1 / (1 + np.exp(-logito)))
            celulas.append({"pessoa": "P%02d" % i, "frase": "F%d" % j,
                            "sti": float(sti), "acertos": int(k), "gravacoes": 6})
    lf = dict(an.CHAVES, metodo_da_h2="freedman_lane_proporcao",
              replicas_permutacao_h2=199)
    r = an.h2_dentro_da_pessoa(celulas, lf)
    assert "veredito" not in r
    assert r["p"] < 0.05 and "resultado_do_teste" not in r
    sem_metodo = an.h2_dentro_da_pessoa(celulas, dict(an.CHAVES, metodo_da_h2=None))
    assert "veredito" not in sem_metodo and "resultado_do_teste" not in sem_metodo


# comentários do script


def test_duar_pe_tambem_sai_dos_pares_do_secundario():
    """No Entre-pessoas, o ponto do secundário também sai dos pares e é o centro do intervalo."""
    chaves = dict(an.CHAVES, n_min_por_frase=5)
    res = an.por_participante(_linhas_com_uma_gravacao_sem_par("entre_pessoas"),
                              ["ENG001"], chaves)["ENG001"]
    lo, hi = res["personalizado_x_entre_pessoas"]["ic_por_metodo"]["wald_gl_efetivos"]
    assert abs(res["ganho_contra_o_entre_pessoas_completo"] - 0.5) < 1e-12
    assert abs(res["ganho_contra_o_entre_pessoas_completo"] - (lo + hi) / 2) < 1e-12
