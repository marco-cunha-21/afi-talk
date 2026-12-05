"""Campo 16 e docs/data_policy.md: as saídas locais com dado por participante não entram no Git,
em qualquer pasta: o JSON da análise, a figura interna do item 13 (cor pelo sistema do
aparelho), o relato da sessão e o sal das impressões. A figura pública fica de fora da regra."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def repo(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("repo")
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
    subprocess.run(["git", "-C", str(pasta), "init", "-q"], check=True, env=env)
    shutil.copy(RAIZ / ".gitignore", pasta / ".gitignore")
    return pasta, env


def _ignorado(repo, caminho):
    pasta, env = repo
    r = subprocess.run(["git", "-C", str(pasta), "check-ignore", "-q", "--no-index", caminho],
                       env=env)
    return r.returncode == 0


@pytest.mark.parametrize("caminho", [
    "resultado.json", "resultado_inteligibilidade.png", "resultado_inteligibilidade_sem_cor.png",
    "saidas/r_inteligibilidade.png", "outra/pasta/x_inteligibilidade.png",
    "saidas/resultado_da_analise.json", "store/P001/relatos_da_sessao.jsonl",
    "copia/sal_das_impressoes", "results/qualquer.csv",
])
def test_saida_local_nao_entra(repo, caminho):
    assert _ignorado(repo, caminho)


@pytest.mark.parametrize("caminho", [
    "src/versao_publica.py", "docs/data_policy.md", "publico/inteligibilidade_sem_cor.png",
    "tests/campo_23_exploratorias/sintetico/ics.csv", "simulacoes/h1/resultados/n12.json",
    "simulacoes/holm_1a_1b/resultados/a3.json",
])
def test_arquivo_do_repositorio_continua(repo, caminho):
    assert not _ignorado(repo, caminho)
