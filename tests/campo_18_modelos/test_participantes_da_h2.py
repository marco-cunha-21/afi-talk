"""Hipótese 2: entram os participantes com AFI, elegíveis ou não para a hipótese 1.

Pré-registro, campo 18: a análise da hipótese 2 usa os participantes com AFI que têm pelo
menos quatro células com índice, tenham ou não entrado na hipótese 1. Dados sintéticos.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "analise"))
import analise_do_estudo as A  # noqa: E402

GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
ANALISE = RAIZ / "analise" / "analise_do_estudo.py"


@pytest.fixture(scope="module")
def resultado(tmp_path_factory):
    """Cenário em que o participante P001, do grupo com AFI, não tem a sessão 6."""
    dados = tmp_path_factory.mktemp("uma_sessao_so")
    r = subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "uma_sessao_so"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    saida = dados / "resultado.json"
    r = subprocess.run([sys.executable, str(ANALISE), str(dados), str(saida),
                        "--modo", "em_verificacao"], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(saida.read_text(encoding="utf-8"))


def test_quem_nao_e_elegivel_para_a_h1_continua_na_h2(resultado):
    elegiveis = resultado["elegibilidade"]["elegiveis"]
    assert "P001" in resultado["elegibilidade"]["fora"]
    assert "P001" not in elegiveis, "o cenário deixou de tirar P001 da hipótese 1"
    h2 = resultado["h2"]
    assert h2["participantes_nao_elegiveis_para_a_h1"] == ["P001"]
    com_afi_na_h1 = [p for p in resultado["grupo_confirmatorio"]["participantes"] if p in elegiveis]
    assert h2["principal"]["participantes"] == len(com_afi_na_h1) + 1


def test_a_hipotese_1_nao_muda_com_a_inclusao(resultado):
    assert "P001" not in resultado["h1a"]["participantes_usados"]


def test_so_o_grupo_com_afi_entra():
    linhas = []
    for pessoa, grupo in (("P001", "afi"), ("P002", "afi"), ("P003", "tipico")):
        for condicao in ("personalizado", "generico", "entre_pessoas"):
            for sessao in (5, 6):
                for frase in ("a", "b", "c", "d"):
                    for g in range(3):
                        linhas.append({"pessoa": pessoa, "grupo": grupo, "condicao": condicao,
                                       "frase": frase, "sessao": sessao, "acerto": 1.0,
                                       "gravacao": "{}_{}_{}".format(frase, sessao, g),
                                       "sti": None, "causa": None, "predito": frase})
    grupos = {"P001": "afi", "P002": "afi", "P003": "tipico"}
    dos_elegiveis = A.por_participante(linhas, ["P001"], dict(A.CHAVES))
    tabela, fora_da_h1 = A.participantes_da_h2(linhas, grupos, dos_elegiveis, dict(A.CHAVES))
    assert sorted(tabela) == ["P001", "P002"]
    assert fora_da_h1 == ["P002"]
    assert tabela["P001"] is dos_elegiveis["P001"]
