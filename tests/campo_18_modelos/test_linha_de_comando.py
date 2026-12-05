"""A linha de comando do programa de análise responde, e o programa roda de ponta a ponta em
dados sintéticos (pré-registro, campo 18: o programa é congelado e testado antes da corrida)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
ANALISE = RAIZ / "analise" / "analise_do_estudo.py"


def test_ajuda_abre_sem_erro():
    r = subprocess.run([sys.executable, str(ANALISE), "--help"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-500:]
    assert "--modo" in r.stdout and "análise pré-registrada" in r.stdout
    # a opção que docs/reproduce.md manda usar aparece na ajuda
    assert "--hashes" in r.stdout


def test_demonstracao_roda_e_segue_a_regra_registrada(tmp_path):
    r = subprocess.run([sys.executable, str(RAIZ / "scripts" / "demonstracao.py"), str(tmp_path / "demo")],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, (r.stdout[-800:], r.stderr[-800:])
    resultado = json.loads((tmp_path / "demo" / "resultado.json").read_text(encoding="utf-8"))
    assert resultado["modo"]["modo"] == "em_verificacao"
    assert resultado["modo"]["e_a_analise_do_estudo"] is False
    partes = resultado["h1_registrada"]["partes"]
    assert list(partes) == ["1a", "1b", "1c"]
    assert resultado["chaves"]["h1_multiplicidade"] == (
        "holm_4pct_sobre_1a_e_1b_depois_1c_a_4pct_so_com_as_duas_sustentadas")
    # sem o igualado, a 1b fica sem veredito e a 1a é testada sozinha a 4 %; a 1c, só descrição
    assert partes["1b"]["estado"] == "sem_veredito"
    assert partes["1a"]["nivel_do_teste"] == 0.04
    assert partes["1c"]["estado"] == "nao_testada"
    assert "regra da hipótese 1: Holm" in r.stdout
    assert "testada a 4%" in r.stdout


@pytest.mark.parametrize("script", sorted(p.name for p in (RAIZ / "scripts").glob("*.py")))
def test_todo_script_responde_ao_help_de_fora_da_arvore(script, tmp_path):
    """Cada script acha os módulos do repositório sozinho, rodado de outra pasta e sem
    PYTHONPATH."""
    ambiente = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    r = subprocess.run([sys.executable, str(RAIZ / "scripts" / script), "--help"],
                       cwd=tmp_path, capture_output=True, text=True, timeout=300,
                       env=ambiente)
    assert r.returncode == 0, r.stderr[-600:]
