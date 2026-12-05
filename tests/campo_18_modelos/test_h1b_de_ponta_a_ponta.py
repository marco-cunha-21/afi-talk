"""Campo 18: a 1b de ponta a ponta sobre um `entre_pessoas_igualado.csv` sintético. Na rodada
principal, o ganho de cada participante é a média, entre as frases, do acerto do Personalizado
(ou do reduzido, onde houver) menos a média dos K sorteios do igualado; no jackknife, o
igualado de cada um dos outros é o da rodada refeita sem k. Os valores esperados são contas
feitas aqui, a partir das regras do campo 18."""
import csv
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

from apoio_do_programa import RAIZ, carregar

A = carregar("analise_do_estudo")
K = int(A.CHAVES["h1b_igualado_sorteios"])


def _acerto_do_igualado(i, s, p, sem):
    """Acerto do igualado na gravação i, sorteio s, do alvo p, na rodada `sem`: acerta nos
    primeiros `limite` sorteios, com um limite que muda com o alvo, a rodada e a gravação."""
    limite = (7 * sum(map(ord, p)) + 11 * sum(map(ord, sem)) + i) % (K + 1)
    return 1 if s <= limite else 0


@pytest.fixture(scope="module")
def cenario(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("h1b")
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(pasta), "--cenario", "homogeneo"], check=True, capture_output=True)
    with open(pasta / "acertos.csv", encoding="utf-8", newline="") as f:
        linhas = list(csv.DictReader(f))
    pessoas = sorted({l["pessoa"] for l in linhas if l.get("grupo") == "afi"})[:5]
    linhas_p = A.linhas_do_personalizado_da_1a(linhas, pessoas, A.CHAVES)
    reduzido_de = pessoas[1]                    # um participante com Personalizado reduzido
    saida = []
    for rodada in [""] + pessoas:
        for p in pessoas:
            if p == rodada:
                continue
            dele = [l for l in linhas_p if l["pessoa"] == p]
            for i, l in enumerate(dele):
                for s in range(1, K + 1):
                    base = {"pessoa": p, "sem": rodada, "sorteio": s, "frase": l["frase"],
                            "sessao": l["sessao"], "gravacao": l["gravacao"]}
                    saida.append(dict(base, versao="igualado",
                                      acerto=_acerto_do_igualado(i, s, p, rodada)))
                    if p == reduzido_de:
                        saida.append(dict(base, versao="personalizado_reduzido",
                                          acerto=(i + s) % 2))
    with open(pasta / A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(saida[0]))
        w.writeheader()
        w.writerows(saida)
    return pasta, linhas, pessoas, linhas_p, reduzido_de


def _ganho(linhas_p, p, rodada, reduzido_de):
    """Média entre as frases de (Personalizado ou reduzido) menos a média dos K sorteios."""
    dele = [l for l in linhas_p if l["pessoa"] == p]
    por_frase = {}
    for i, l in enumerate(dele):
        igualado = np.mean([_acerto_do_igualado(i, s, p, rodada) for s in range(1, K + 1)])
        pers = (np.mean([(i + s) % 2 for s in range(1, K + 1)]) if p == reduzido_de
                else float(A.ler_acerto(l["acerto"])))
        por_frase.setdefault(l["frase"], ([], []))
        por_frase[l["frase"]][0].append(pers)
        por_frase[l["frase"]][1].append(igualado)
    return float(np.mean([np.mean(a) - np.mean(b) for a, b in por_frase.values()]))


def test_ganhos_erros_padrao_e_p_da_1b(cenario):
    pasta, linhas, pessoas, linhas_p, reduzido_de = cenario
    r = A.h1b_na_analise(pessoas, linhas, A.CHAVES, str(pasta), modo="em_verificacao")
    assert r["estado"] == "calculada", r.get("motivo")
    ganhos = {p: _ganho(linhas_p, p, "", reduzido_de) for p in pessoas}
    for p in pessoas:
        assert r["ganho_por_participante"][p] == pytest.approx(ganhos[p], abs=1e-12)
    n = len(pessoas)
    x = np.array([ganhos[p] for p in pessoas])
    ep_nb = x.std(ddof=1) * np.sqrt(1 / n + 1 / (n - 1))
    sem_k = {k: np.mean([_ganho(linhas_p, p, k, reduzido_de) for p in pessoas if p != k])
             for k in pessoas}
    v = np.array([sem_k[k] for k in pessoas])
    ep_jk = np.sqrt((n - 1) / n * np.sum((v - v.mean()) ** 2))
    t = r["teste"]
    assert t["nadeau_bengio"]["erro_padrao_corrigido"] == pytest.approx(ep_nb, abs=1e-12)
    assert t["jackknife"]["erro_padrao"] == pytest.approx(ep_jk, abs=1e-12)
    ep = max(ep_nb, ep_jk)
    assert t["p"] == pytest.approx(stats.t.sf(x.mean() / ep, n - 1), abs=1e-12)
