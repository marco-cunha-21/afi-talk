"""O modo pré-registrado da análise só roda sobre um commit, e com o avaliacao.json do mesmo commit.

Com arquivo alterado, arquivo novo ou sem como saber o estado do Git, o modo
pré-registrado recusa (código 2) e diz o que fazer. O modo em verificação usa as
mesmas chaves, roda sem commit e não se rotula como a análise pré-registrada.
Dados sintéticos.
"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from insumos_da_avaliacao import gravar_insumos
from repositorio_limpo import (
    analise_num_repositorio_limpo, com_o_commit_da_avaliacao, copiar_analise)

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
sys.path.insert(0, str(RAIZ / "scripts"))
import analise_do_estudo as A  # noqa: E402


@pytest.fixture(scope="module")
def banco(tmp_path_factory):
    d = tmp_path_factory.mktemp("banco")
    r = subprocess.run([sys.executable, str(GERADOR), str(d), "--cenario", "homogeneo"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    return gravar_insumos(d)


def _rodar(script, dados, destino, *extra):
    return subprocess.run([sys.executable, str(script), str(dados), str(destino)]
                          + list(extra), capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=str(RAIZ)))


def _commit(pasta):
    return subprocess.run(["git", "-C", str(pasta), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=True).stdout.strip()


def test_arvore_limpa_roda_no_modo_pre_registrado_e_grava_o_commit(banco, tmp_path):
    repo = tmp_path / "repositorio"
    script = analise_num_repositorio_limpo(repo)
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 0, r.stderr[-800:]
    j = json.load(open(tmp_path / "r.json", encoding="utf-8"))
    assert j["modo"]["modo"] == "pre_registrado"
    # com peças pendentes do congelamento, a execução não sai como a análise do estudo
    assert sorted(j["modo"]["pendencias_do_congelamento"]) == sorted([
        "checkpoint_da_escolha_forcada", "listas_de_tokens", *A.PECAS_SEM_IMPLEMENTACAO])
    assert "verificacao_dos_dois_metodos" not in j["modo"]["pendencias_do_congelamento"]
    assert j["modo"]["rotulo"] == A.ROTULOS_DO_MODO["incompleta"]
    assert j["modo"]["e_a_analise_do_estudo"] is False
    assert "ainda não é a congelada" in r.stdout
    assert j["procedencia"]["git"] == {"commit": _commit(repo), "arvore_limpa": True,
                                       "arquivos_alterados": 0}


@pytest.mark.parametrize("documento", [None, {"metadados": {}}, "ilegível"])
def test_sem_o_commit_da_avaliacao_o_modo_pre_registrado_para(banco, tmp_path, documento):
    """Sem avaliacao.json, sem `metadados.git_commit` ou com o arquivo ilegível, nada liga o
    acertos.csv ao programa que o fez: o modo pré-registrado para (código 3, sem JSON). Sem o
    arquivo ou sem a chave, o modo em verificação segue e grava o motivo."""
    import shutil
    repo = tmp_path / "repositorio"
    script = analise_num_repositorio_limpo(repo)
    dados = tmp_path / "dados"
    shutil.copytree(banco, dados)
    if documento is not None:
        (dados / "avaliacao.json").write_text(
            documento if isinstance(documento, str) else json.dumps(documento),
            encoding="utf-8")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "exige o commit gravado pela avaliação" in r.stderr
    assert not (tmp_path / "r.json").exists()
    if documento == "ilegível":
        return
    r = _rodar(script, dados, tmp_path / "v.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]
    j = json.load(open(tmp_path / "v.json", encoding="utf-8"))
    assert j["procedencia"]["commit_da_avaliacao"]["commit"] is None


def test_arquivo_alterado_depois_do_commit_e_recusado(banco, tmp_path):
    repo = tmp_path / "repositorio"
    script = analise_num_repositorio_limpo(repo)
    with open(script, "a", encoding="utf-8") as f:
        f.write("\n# alteração depois do commit\n")
    r = _rodar(script, banco, tmp_path / "r.json")
    assert r.returncode == 2, (r.returncode, r.stderr[-800:])
    assert "árvore Git limpa" in r.stderr
    assert "1 arquivo(s) alterado(s)" in r.stderr
    assert "commit" in r.stderr and "--modo em_verificacao" in r.stderr
    assert not (tmp_path / "r.json").exists(), "recusou mas escreveu o JSON"


def test_arquivo_novo_sem_commit_tambem_suja_a_arvore(banco, tmp_path):
    repo = tmp_path / "repositorio"
    script = analise_num_repositorio_limpo(repo)
    (repo / "anotacao.txt").write_text("fora do commit\n", encoding="utf-8")
    r = _rodar(script, banco, tmp_path / "r.json")
    assert r.returncode == 2, (r.returncode, r.stderr[-800:])
    assert not (tmp_path / "r.json").exists()


def test_fora_de_um_repositorio_git_o_estado_e_desconhecido_e_recusa(banco, tmp_path):
    script = copiar_analise(tmp_path / "copia")
    r = _rodar(script, banco, tmp_path / "r.json")
    assert r.returncode == 2, (r.returncode, r.stderr[-800:])
    assert "estado do git indisponível" in r.stderr
    assert not (tmp_path / "r.json").exists()


def test_em_verificacao_roda_com_arvore_suja_e_nao_se_chama_pre_registrada(banco, tmp_path):
    repo = tmp_path / "repositorio"
    script = analise_num_repositorio_limpo(repo)
    (repo / "anotacao.txt").write_text("fora do commit\n", encoding="utf-8")
    r = _rodar(script, banco, tmp_path / "r.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]
    j = json.load(open(tmp_path / "r.json", encoding="utf-8"))
    assert j["modo"]["modo"] == "em_verificacao"
    assert j["modo"]["rotulo"] == "análise em verificação"
    assert j["modo"]["e_a_analise_do_estudo"] is False
    assert j["procedencia"]["git"]["arvore_limpa"] is False
    assert "análise em verificação" in r.stdout
    assert "(não é a análise pré-registrada)" in r.stdout


def test_em_verificacao_com_arvore_limpa_continua_em_verificacao(banco, tmp_path):
    script = analise_num_repositorio_limpo(tmp_path / "repositorio")
    r = _rodar(script, banco, tmp_path / "r.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]
    j = json.load(open(tmp_path / "r.json", encoding="utf-8"))
    assert j["modo"]["rotulo"] == "análise em verificação"
    assert j["modo"]["e_a_analise_do_estudo"] is False


def test_em_verificacao_recusa_chave_fora_do_arquivo_congelado(banco, tmp_path):
    script = copiar_analise(tmp_path / "copia")
    r = _rodar(script, banco, tmp_path / "r.json", "--modo", "em_verificacao",
               "--min_frases_no_grupo", "8")
    assert r.returncode == 2, (r.returncode, r.stderr[-800:])
    assert "modo em-verificacao" in r.stderr and "min_frases_no_grupo" in r.stderr
    assert not (tmp_path / "r.json").exists()


def test_rotulo_do_modo_em_verificacao():
    assert A.rotulo_do_modo([], "em_verificacao") == "análise em verificação"
    assert A.rotulo_do_modo([], "pre_registrado") == "análise pré-registrada"
    assert A.rotulo_do_modo(["min_frases_no_grupo"], "em_verificacao") == "análise exploratória"


def _com_avaliacao(banco, destino, commit):
    import shutil
    shutil.copytree(banco, destino)
    caminho = destino / "avaliacao.json"
    documento = json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else {}
    documento.setdefault("metadados", {})["git_commit"] = commit
    documento["metadados"].setdefault("acertos_csv", {})["sha256"] = hashlib.sha256(
        (destino / "acertos.csv").read_bytes()).hexdigest()
    caminho.write_text(json.dumps(documento), encoding="utf-8")
    return destino


def test_avaliacao_de_outro_commit_e_recusada_no_modo_pre_registrado(banco, tmp_path):
    """A avaliação oficial grava o commit em que rodou; no modo pré-registrado a análise para
    (código 3, sem JSON) quando ele difere do commit da análise, e segue quando é o mesmo."""
    repo = tmp_path / "repositorio"
    script = analise_num_repositorio_limpo(repo)
    outro = _com_avaliacao(banco, tmp_path / "outro", "0" * 40)
    r = _rodar(script, outro, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "commit {}".format("0" * 40) in r.stderr and _commit(repo) in r.stderr
    assert not (tmp_path / "r.json").exists()
    mesmo = _com_avaliacao(banco, tmp_path / "mesmo", _commit(repo))
    r = _rodar(script, mesmo, tmp_path / "r.json")
    assert r.returncode == 0, r.stderr[-800:]
    j = json.load(open(tmp_path / "r.json", encoding="utf-8"))
    assert j["procedencia"]["commit_da_avaliacao"]["igual_ao_da_analise"] is True
    r = _rodar(script, outro, tmp_path / "v.json", "--modo", "em_verificacao")
    assert r.returncode == 0 and "Atenção: o avaliacao.json foi gravado" in r.stdout
