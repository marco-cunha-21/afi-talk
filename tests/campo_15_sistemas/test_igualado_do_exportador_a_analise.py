"""Campos 15 e 18: do registro da avaliação ao `entre_pessoas_igualado.csv` e de volta à
análise. O acerto de cada gravação no igualado é a média dos K sorteios, na rodada principal e
em cada rodada refeita sem k. Sintético."""
import csv

import numpy as np
import pytest

from apoio_do_programa import carregar
from src import exportar_acertos as X

A = carregar("analise_do_estudo")
K = int(A.CHAVES["h1b_igualado_sorteios"])
ARQUIVOS = [{"rotulo": f, "arquivo": "P001_{}_{}".format(f, i), "sessao": 5 + i % 2}
            for f in ("me_ajuda", "vem_aqui") for i in range(3)]


def _acerto(i, s, sem):
    """Acerto da gravação i no sorteio s da rodada `sem`, diferente entre sorteios."""
    return 1 if (3 * i + s + (7 if sem else 0)) % 4 == 0 else 0


def _sorteio(s, sem):
    acertos = [_acerto(i, s, sem) for i in range(len(ARQUIVOS))]
    return {"verdadeiros": [a["rotulo"] for a in ARQUIVOS], "acertos": acertos,
            "empatadas_no_topo": [[a["rotulo"]] if c else ["eu_consigo"]
                                  for a, c in zip(ARQUIVOS, acertos)],
            "doadoras": [("P002", "P002_x")], "doadoras_celulas": [("me_ajuda", 1)]}


def _rodada(sem):
    r = {"sem": sem, "configuracao": {"camada": 12, "classificador": "knn_k1"},
         "semente": [20260921, 1, 2], "origem_da_configuracao": "escolha por saída de um doador",
         "sorteios": [_sorteio(s, sem) for s in range(1, K + 1)]}
    if sem:
        r["completo"] = {"verdadeiros": [a["rotulo"] for a in ARQUIVOS],
                         "acertos": [1] * len(ARQUIVOS),
                         "empatadas_no_topo": [[a["rotulo"]] for a in ARQUIVOS]}
    return r


@pytest.fixture
def lote():
    return {"registros": [{"participante": "P001", "arquivos_teste": ARQUIVOS,
                           "entre_pessoas_igualado": {"K": K,
                                                      "rodadas": [_rodada(""),
                                                                  _rodada("P002")]}}]}


def test_a_analise_le_a_media_dos_k_sorteios_de_cada_rodada(lote, tmp_path):
    linhas, sorteios, indisponivel = X.linhas_do_entre_pessoas_igualado(lote)
    assert indisponivel == {}
    X.gravar_entre_pessoas_igualado_csv(linhas, sorteios, str(tmp_path))
    with open(tmp_path / X.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, encoding="utf-8",
              newline="") as f:
        lidas = A.conferir_entre_pessoas_igualado(list(csv.DictReader(f)), K)
    for sem in ("", "P002"):
        medio = A.acerto_medio_por_gravacao(lidas, "igualado", sem, K)
        for i, a in enumerate(ARQUIVOS):
            esperado = np.mean([_acerto(i, s, sem) for s in range(1, K + 1)])
            assert medio[("P001", a["arquivo"])] == (a["rotulo"], pytest.approx(esperado))
    # o completo entra só nas rodadas sem k, com sorteio 0
    completo = A.acerto_medio_por_gravacao(lidas, "completo", "P002", K)
    assert set(completo) == {("P001", a["arquivo"]) for a in ARQUIVOS}
