"""A curva de treino na análise (pré-registro, campo 23, item 11), com tabelas
montadas à mão: o ganho é o Personalizado com as sessões 1 e 2 menos o
treinado só com a sessão 1, nas mesmas gravações, com peso igual por frase, com o
intervalo de 95 % e sem valor p (campo 23). Dados sintéticos."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def an():
    spec = importlib.util.spec_from_file_location(
        "analise_do_estudo", RAIZ / "analise" / "analise_do_estudo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cenario(tmp_path, n, ganho_de):
    linhas, so_1 = [], []
    for i in range(n):
        p = "P%03d" % (i + 1)
        for frase in ("f0", "f1"):
            for sessao in (5, 6):
                g = "%s_%s_%d" % (p, frase, sessao)
                linhas.append({"pessoa": p, "grupo": "afi", "sessao": sessao,
                               "frase": frase, "condicao": "personalizado", "acerto": 1.0,
                               "predito": frase, "sti": 1.0, "gravacao": g,
                               "causa": "acertou"})
                acerto_1 = 0 if (frase == "f0" and ganho_de(i)) else 1
                so_1.append({"pessoa": p, "frase": frase, "sessao": sessao,
                             "gravacao": g, "acerto": acerto_1,
                             "configuracao": "12:knn_k1", "gravacoes_de_treino": 24})
    with open(tmp_path / "personalizado_so_sessao_1.csv", "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(so_1[0]))
        w.writeheader()
        w.writerows(so_1)
    pessoas = sorted({l["pessoa"] for l in linhas})
    return linhas, {"participantes_usados": pessoas}


def test_ganho_peso_igual_por_frase_e_sem_p(an, tmp_path):
    linhas, fixas = _cenario(tmp_path, 4, lambda i: i % 2 == 0)
    chaves = dict(an.CHAVES, n_min_por_frase=1)
    c = an.curva_de_treino_na_analise(fixas, linhas, chaves, str(tmp_path))
    assert c["executada"] is True
    # quem perdeu a frase f0 inteira só com a sessão 1: ganho (1 - 0)/2 = 0,5
    assert c["ganho_por_participante"]["P001"] == pytest.approx(0.5)
    assert c["ganho_por_participante"]["P002"] == pytest.approx(0.0)
    assert "p_bilateral" not in c and "motivo_sem_p" not in c
    assert c["intervalo_95"] is not None


def test_com_oito_ou_mais_sai_o_intervalo_de_95_e_nenhum_p(an, tmp_path):
    linhas, fixas = _cenario(tmp_path, 8, lambda i: i % 3 != 0)
    chaves = dict(an.CHAVES, n_min_por_frase=1)
    c = an.curva_de_treino_na_analise(fixas, linhas, chaves, str(tmp_path))
    v = np.array(list(c["ganho_por_participante"].values()))
    from scipy import stats
    ic = stats.t.interval(0.95, len(v) - 1, loc=v.mean(), scale=stats.sem(v))
    assert c["intervalo_95"] == pytest.approx(list(ic))
    assert not any(k == "p" or k.startswith("p_") for k in c)


def test_sem_o_arquivo_nao_executa_com_motivo(an, tmp_path):
    c = an.curva_de_treino_na_analise({"participantes_usados": ["P001"]}, [],
                                      an.CHAVES, str(tmp_path))
    assert c["executada"] is False and "personalizado_so_sessao_1.csv" in c["motivo"]


def test_mutacao_gravacao_sem_par_recusa(an, tmp_path):
    linhas, fixas = _cenario(tmp_path, 3, lambda i: True)
    linhas.append(dict(linhas[0], gravacao="P001_extra"))
    chaves = dict(an.CHAVES, n_min_por_frase=1)
    c = an.curva_de_treino_na_analise(fixas, linhas, chaves, str(tmp_path))
    assert c["executada"] is False and "sem linha" in c["motivo"]
