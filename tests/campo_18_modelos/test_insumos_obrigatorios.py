"""Campos 18 e 20: no modo pré-registrado, faltar um arquivo que a avaliação oficial grava para a
hipótese 1 (treino por sessão, Entre-pessoas igualado, escolha forçada, large-v3) para a análise
com código 3, sem JSON. Fora desse modo a análise segue, e a parte correspondente sai com o
motivo. Uma recusa de conteúdo das leituras também sai com código 3. Dados sintéticos.
"""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from insumos_da_avaliacao import gravar_insumos
from repositorio_limpo import analise_num_repositorio_limpo, com_o_commit_da_avaliacao

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
sys.path.insert(0, str(RAIZ / "analise"))
import analise_do_estudo as A  # noqa: E402

INSUMOS = [a for a, _papel in A.INSUMOS_OBRIGATORIOS]


@pytest.fixture(scope="module")
def banco(tmp_path_factory):
    d = tmp_path_factory.mktemp("banco")
    r = subprocess.run([sys.executable, str(GERADOR), str(d), "--cenario", "homogeneo"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    return gravar_insumos(d)


@pytest.fixture(scope="module")
def repositorio(tmp_path_factory):
    repo = tmp_path_factory.mktemp("repositorio")
    return repo, analise_num_repositorio_limpo(repo)


def _rodar(script, dados, destino, *extra):
    return subprocess.run([sys.executable, str(script), str(dados), str(destino), *extra],
                          capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=str(RAIZ)))


def test_a_lista_dos_insumos_e_a_dos_arquivos_da_hipotese_1():
    assert INSUMOS == ["treino_por_sessao.csv", "entre_pessoas_igualado.csv",
                       "escolha_forcada.csv", "generico_large_v3.csv"]
    assert set(INSUMOS) <= set(A.arquivos_de_entrada(A.CHAVES))


def test_com_os_quatro_arquivos_o_modo_pre_registrado_roda(banco, repositorio, tmp_path):
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    assert A.insumos_obrigatorios_ausentes(str(dados)) == []
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 0, r.stderr[-800:]


@pytest.mark.parametrize("arquivo", INSUMOS)
def test_sem_um_dos_arquivos_o_modo_pre_registrado_para(banco, repositorio, tmp_path, arquivo):
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    destino = tmp_path / "_fora"
    destino.mkdir()
    shutil.move(str(dados / arquivo), str(destino / arquivo))
    assert [a for a, _p in A.insumos_obrigatorios_ausentes(str(dados))] == [arquivo]
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "falta(m) em <dir_dados>: " + arquivo in r.stderr
    assert "sem veredito" in r.stderr and "campos 18 e 20" in r.stderr
    assert not (tmp_path / "r.json").exists()
    # fora do modo pré-registrado a análise segue
    r = _rodar(script, dados, tmp_path / "v.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]


def test_a_falta_dos_quatro_e_dita_de_uma_vez(banco, repositorio, tmp_path):
    repo, script = repositorio
    dados = tmp_path / "dados"
    dados.mkdir()
    shutil.copy(banco / "acertos.csv", dados / "acertos.csv")
    com_o_commit_da_avaliacao(dados, repo)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    for arquivo in INSUMOS:
        assert arquivo in r.stderr


def test_recusa_de_conteudo_da_leitura_sai_com_codigo_3(banco, tmp_path):
    """Grupo fora de `afi` e `tipico` é recusado pela leitura (`SystemExit` com mensagem): a
    linha de comando sai com 3, como as outras recusas de conteúdo, em qualquer modo."""
    dados = tmp_path / "dados"
    shutil.copytree(banco, dados)
    with open(dados / "acertos.csv", encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = leitor.fieldnames, list(leitor)
    linhas[0]["grupo"] = "outro"
    with open(dados / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)
    r = _rodar(RAIZ / "analise" / "analise_do_estudo.py", dados, tmp_path / "r.json",
               "--modo", "em_verificacao")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert r.stderr.startswith("Erro: ")
    assert not (tmp_path / "r.json").exists()


def _reescrever(caminho, filtro):
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = leitor.fieldnames, [l for l in leitor if filtro(l)]
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


@pytest.mark.parametrize("arquivo", INSUMOS)
def test_arquivo_so_com_o_cabecalho_para_o_modo_pre_registrado(banco, repositorio, tmp_path,
                                                                arquivo):
    """Campo 18: um insumo presente e vazio não deixa uma parte sem veredito em silêncio."""
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    _reescrever(dados / arquivo, lambda _l: False)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert (arquivo + " sem nenhuma linha") in r.stderr or "falta" in r.stderr
    assert not (tmp_path / "r.json").exists()


def test_versao_da_nota_faltando_para_o_modo_pre_registrado(banco, repositorio, tmp_path):
    """Campo 18: a escolha forçada tem de trazer as três versões da nota de cada elegível."""
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    _reescrever(dados / "escolha_forcada.csv", lambda l: l["versao"] != "calibrada_silencio")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "calibrada_silencio" in r.stderr
    # para na conferência das gravações (campo 18), antes de calcular a 1c
    assert "não têm as mesmas gravações de teste" in r.stderr
    assert not (tmp_path / "r.json").exists()


def _primeiro_do_grupo(dados, grupo):
    with open(dados / "acertos.csv", encoding="utf-8", newline="") as f:
        return sorted({l["pessoa"] for l in csv.DictReader(f)
                       if l.get("grupo", "afi") == grupo})[0]


@pytest.mark.parametrize("grupo", ["afi", "tipico"])
def test_participante_fora_do_treino_por_sessao_para_o_modo_pre_registrado(banco, repositorio,
                                                                            tmp_path, grupo):
    """Campo 20: sem a linha do treino, a pessoa sairia da hipótese 1 por sessão não feita. Vale
    também para o grupo típico (campo 18; o item 10 do campo 23 usa o grupo típico)."""
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    primeiro = _primeiro_do_grupo(dados, grupo)
    _reescrever(dados / "treino_por_sessao.csv", lambda l: l["pessoa"] != primeiro)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "treino_por_sessao.csv sem os participantes ['{}']".format(primeiro) in r.stderr
    r = _rodar(script, dados, tmp_path / "v.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]


def test_pasta_com_o_nome_do_insumo_conta_como_ausente(tmp_path):
    for arquivo in INSUMOS:
        (tmp_path / arquivo).mkdir()
    assert [a for a, _p in A.insumos_obrigatorios_ausentes(str(tmp_path))] == INSUMOS


@pytest.mark.parametrize("arquivo", ["escolha_forcada.csv", "generico_large_v3.csv"])
def test_arquivo_invalido_da_1c_ou_da_secundaria_para_o_modo_pre_registrado(
        banco, repositorio, tmp_path, arquivo):
    """Campo 20: um acerto fora da forma não é "escolha forçada sem resultado"; a execução para
    com 3, sem JSON, e fora do modo pré-registrado segue."""
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    primeira = []

    def estragar(l):
        if not primeira:
            primeira.append(1)
            l["acerto"] = "2"
        return True
    _reescrever(dados / arquivo, estragar)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "motivos registrados" in r.stderr
    assert not (tmp_path / "r.json").exists()
    r = _rodar(script, dados, tmp_path / "v.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]


# Campos 18 e 22: o acertos.csv tem de ser o que a avaliação gravou (sha256 no avaliacao.json), e
# o Genérico só falta inteiro para um participante com a pane do transcritor registrada.

def _sem_o_generico(banco, tmp_path, *condicoes):
    """Cópia dos dados sem as linhas de `condicoes` do primeiro participante com AFI, antes de o
    avaliacao.json receber o sha256 (o arquivo é o que a avaliação teria gravado)."""
    destino = tmp_path / "dados"
    shutil.copytree(banco, destino)
    fora = _primeiro_do_grupo(destino, "afi")
    _reescrever(destino / "acertos.csv",
                lambda l: not (l["pessoa"] == fora and l["condicao"] in condicoes))
    return destino, fora


def _registrar_pane(dados, pessoa, pane=True):
    caminho = dados / "avaliacao.json"
    documento = json.loads(caminho.read_text(encoding="utf-8"))
    registros = documento.setdefault("registros", [])
    alvo = [r for r in registros if r.get("participante") == pessoa]
    if not alvo:
        registros.append({"participante": pessoa})
        alvo = registros[-1:]
    alvo[0]["pane_do_transcritor"] = pane
    caminho.write_text(json.dumps(documento), encoding="utf-8")


@pytest.mark.parametrize("condicoes", [("generico",), ("generico", "entre_pessoas")])
def test_generico_ausente_sem_pane_registrada_para_o_modo_pre_registrado(
        banco, repositorio, tmp_path, condicoes):
    repo, script = repositorio
    dados, fora = _sem_o_generico(banco, tmp_path, *condicoes)
    dados = com_o_commit_da_avaliacao(dados, repo)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "sem nenhuma linha do Genérico para ['{}']".format(fora) in r.stderr
    assert "pane do transcritor" in r.stderr
    assert not (tmp_path / "r.json").exists()


def test_generico_ausente_com_pane_registrada_tira_so_o_participante(banco, repositorio,
                                                                      tmp_path):
    repo, script = repositorio
    dados, fora = _sem_o_generico(banco, tmp_path, "generico")
    _registrar_pane(dados, fora)
    dados = com_o_commit_da_avaliacao(dados, repo)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 0, r.stderr[-800:]
    assert "{}: sem resultado do Genérico".format(fora) in r.stdout


def test_pane_registrada_com_linhas_do_generico_para_o_modo_pre_registrado(banco, repositorio,
                                                                            tmp_path):
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    fora = _primeiro_do_grupo(dados, "afi")
    _registrar_pane(dados, fora)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "pane do transcritor registrada" in r.stderr and fora in r.stderr


def test_acertos_alterado_depois_da_avaliacao_para_o_modo_pre_registrado(banco, repositorio,
                                                                          tmp_path):
    """O arquivo truncado depois da avaliação: o sha256 não confere, mesmo com a pane."""
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    fora = _primeiro_do_grupo(dados, "afi")
    _reescrever(dados / "acertos.csv",
                lambda l: not (l["pessoa"] == fora and l["condicao"] == "generico"))
    _registrar_pane(dados, fora)
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "o sha256 do acertos.csv" in r.stderr and "difere do declarado" in r.stderr
    r = _rodar(script, dados, tmp_path / "v.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]


def test_avaliacao_sem_o_sha256_do_acertos_para_o_modo_pre_registrado(banco, repositorio,
                                                                       tmp_path):
    repo, script = repositorio
    dados = com_o_commit_da_avaliacao(banco, repo, tmp_path / "dados")
    caminho = dados / "avaliacao.json"
    documento = json.loads(caminho.read_text(encoding="utf-8"))
    del documento["metadados"]["acertos_csv"]["sha256"]
    caminho.write_text(json.dumps(documento), encoding="utf-8")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "sem o sha256 do acertos.csv" in r.stderr
