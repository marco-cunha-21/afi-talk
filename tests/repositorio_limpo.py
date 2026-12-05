"""Cópia da análise pré-registrada num repositório Git temporário com um commit.

O modo pré-registrado recusa rodar com a árvore Git suja ou com o estado do Git
desconhecido. Os testes que precisam desse modo rodam a cópia daqui; os que só
precisam do número usam `--modo em_verificacao` sobre o script do repositório.
"""
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ANALISE = RAIZ / "analise" / "analise_do_estudo.py"
CHAVES = RAIZ / "analise" / "chaves.json"


def commitar(pasta):
    """`git init` e um commit de tudo o que está em `pasta`, sem ler a configuração
    Git da máquina (nome, e-mail, ganchos)."""
    env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
               GIT_AUTHOR_NAME="teste", GIT_AUTHOR_EMAIL="teste@exemplo.invalid",
               GIT_COMMITTER_NAME="teste", GIT_COMMITTER_EMAIL="teste@exemplo.invalid")
    for argumentos in (["init", "-q"], ["add", "-A"],
                       ["commit", "-q", "--no-verify", "-m", "estado de teste"]):
        subprocess.run(["git", "-C", str(pasta)] + argumentos,
                       check=True, capture_output=True, env=env)


def copiar_analise(destino, config_yaml=None):
    """Copia a pasta `analise/` (linha de comando, módulos e chaves) e o `.gitignore` da raiz
    para `destino` e, se dado, grava `destino/config.yaml`. Devolve o caminho da linha de
    comando copiada, ainda sem commit.

    O `.gitignore` vai junto porque o Python grava `__pycache__` ao importar os módulos, e sem
    ele a árvore do repositório temporário deixaria de estar limpa.
    """
    pasta = Path(destino) / "analise"
    shutil.copytree(ANALISE.parent, pasta,
                    ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(RAIZ / ".gitignore", Path(destino) / ".gitignore")
    if config_yaml is not None:
        (Path(destino) / "config.yaml").write_text(config_yaml, encoding="utf-8")
    return pasta / ANALISE.name


def analise_num_repositorio_limpo(destino, config_yaml=None):
    """`copiar_analise` seguido de `commitar(destino)`."""
    script = copiar_analise(destino, config_yaml)
    commitar(destino)
    return script


def com_o_commit_da_avaliacao(dados, repositorio, destino=None):
    """Grava em `dados` (ou numa cópia em `destino`) um `avaliacao.json` com o commit de
    `repositorio` e o sha256 do `acertos.csv` presente, que o modo pré-registrado exige (campos 18
    e 22). Devolve a pasta dos dados."""
    if destino is not None:
        shutil.copytree(dados, destino)
        dados = destino
    commit = subprocess.run(["git", "-C", str(repositorio), "rev-parse", "HEAD"],
                            capture_output=True, text=True, check=True).stdout.strip()
    caminho = Path(dados) / "avaliacao.json"
    documento = (json.loads(caminho.read_text(encoding="utf-8"))
                 if caminho.exists() else {})
    documento.setdefault("metadados", {})["git_commit"] = commit
    acertos = Path(dados) / "acertos.csv"
    if acertos.exists():
        # a avaliação oficial grava o sha256 do acertos.csv, e o modo pré-registrado o confere
        documento["metadados"].setdefault("acertos_csv", {})["sha256"] = hashlib.sha256(
            acertos.read_bytes()).hexdigest()
    caminho.write_text(json.dumps(documento), encoding="utf-8")
    return Path(dados)
