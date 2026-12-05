"""Semente do estado global do numpy e o que sai no resultado oficial (campo 15).

Registro, campo 15: "Seed 42 applies to the numpy global state and to the classifiers";
Protocolo, seção 3: "Seed 42 applies to the global numpy state and to the scikit-learn
classifiers". O treino e o lote oficial fixam o estado global com a semente do config.

O resultado oficial traz os sistemas do campo 15 com a configuração escolhida no treino; o
registro não prevê repetir a análise com um segundo classificador, e essa repetição não sai.
"""
import csv

import numpy as np
import pytest

from apoio_dos_dados_faltantes import lote, montar

from src import avaliacao_estudo as A
from src.classifier import aplicar_semente_global

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _espiao(monkeypatch):
    chamadas = []
    original = np.random.seed

    def _seed(valor=None):
        chamadas.append(valor)
        return original(valor)

    monkeypatch.setattr(np.random, "seed", _seed)
    return chamadas


def test_aplicar_semente_global_fixa_o_estado_do_numpy(monkeypatch):
    chamadas = _espiao(monkeypatch)
    np.random.seed(7)
    assert aplicar_semente_global({"reprodutibilidade": {"seed": 42}}) == 42
    depois = np.random.random()
    np.random.seed(42)
    assert depois == np.random.random()
    assert chamadas[1] == 42


def test_treino_e_lote_aplicam_a_semente_42(tmp_path, monkeypatch):
    chamadas = _espiao(monkeypatch)
    config = montar(tmp_path)
    assert config["reprodutibilidade"]["seed"] == 42
    # montar treina os três modelos
    assert chamadas.count(42) >= 3
    chamadas.clear()
    resultado = lote(config)
    assert chamadas and chamadas[0] == 42

    for registro in resultado["registros"]:
        assert not any("robustez" in chave for chave in registro)
    saidas = A.gravar_avaliacao_oficial(config, resultado)
    with open(saidas["resultados"] / "metricas.csv", encoding="utf-8", newline="") as f:
        linhas = list(csv.DictReader(f))
    assert {l["papel"] for l in linhas} == {"principal"}
    assert len(linhas) == 9
    texto = (saidas["resultados"] / "avaliacao.json").read_text(encoding="utf-8")
    assert "segundo_classificador" not in texto and "robustez" not in texto
