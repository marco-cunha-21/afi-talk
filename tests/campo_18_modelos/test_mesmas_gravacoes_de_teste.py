"""Campo 18: no modo pré-registrado, a análise para se os sistemas da hipótese 1
(Personalizado, Genérico, Entre-pessoas igualado e escolha forçada) não usam as mesmas
gravações de teste. O Entre-pessoas completo, exploratório, não para a análise. Dados
sintéticos.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from apoio_do_programa import carregar
from insumos_da_avaliacao import gravar_insumos
from repositorio_limpo import analise_num_repositorio_limpo, com_o_commit_da_avaliacao

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
A = carregar("analise_do_estudo")


def _linhas(sistemas=("personalizado", "entre_pessoas", "generico"), com_gravacao=True):
    saida = []
    for sistema in sistemas:
        for frase in ("a", "b"):
            for sessao in (5, 6):
                for rep in range(3):
                    linha = {"pessoa": "P001", "frase": frase, "sessao": sessao,
                             "condicao": sistema, "acerto": 1.0}
                    if com_gravacao:
                        linha["gravacao"] = "P001_s{}_{}_{}".format(sessao, frase, rep)
                    saida.append(linha)
    return saida


def test_tres_sistemas_com_as_mesmas_gravacoes_nao_tem_diferenca():
    assert A.gravacoes_de_teste_diferentes(_linhas()) == []
    assert A.gravacoes_de_teste_diferentes(_linhas(com_gravacao=False)) == []


def test_gravacao_que_falta_num_sistema_e_apontada_com_o_participante_e_os_sistemas():
    linhas = _linhas()
    linhas = [l for l in linhas
              if not (l["condicao"] == "generico" and l["gravacao"] == "P001_s5_a_0")]
    diferentes = A.gravacoes_de_teste_diferentes(linhas)
    assert {tuple(d["sistemas"]) for d in diferentes} == {("personalizado", "generico")}
    for d in diferentes:
        assert d["pessoa"] == "P001"
        assert (d["so_no_primeiro"], d["so_no_segundo"]) == (1, 0)
    assert "P001" in A.texto_das_gravacoes_diferentes(diferentes)


def test_gravacao_trocada_por_outra_e_apontada_mesmo_com_a_contagem_igual():
    linhas = _linhas()
    for l in linhas:
        if l["condicao"] == "generico" and l["gravacao"] == "P001_s6_b_2":
            l["gravacao"] = "P001_s6_b_9"
    diferentes = A.gravacoes_de_teste_diferentes(linhas)
    assert [(d["so_no_primeiro"], d["so_no_segundo"]) for d in diferentes] == [(1, 1)]


def test_sem_a_coluna_gravacao_a_comparacao_e_pela_contagem_em_cada_frase_e_sessao():
    linhas = _linhas(com_gravacao=False)
    linhas.remove(next(l for l in linhas if l["condicao"] == "generico"))
    assert len(A.gravacoes_de_teste_diferentes(linhas)) == 1


def test_diferenca_so_no_entre_pessoas_completo_nao_conta():
    """O completo é exploratório (campo 23, item 8): gravação a menos, a mais ou trocada nele
    não é diferença da parada do campo 18."""
    linhas = _linhas()
    linhas = [l for l in linhas
              if not (l["condicao"] == "entre_pessoas" and l["gravacao"] == "P001_s5_a_0")]
    for l in linhas:
        if l["condicao"] == "entre_pessoas" and l["gravacao"] == "P001_s6_b_2":
            l["gravacao"] = "P001_s6_b_9"
    linhas.append(dict(linhas[-1], condicao="entre_pessoas", gravacao="P001_s6_b_8"))
    assert A.gravacoes_de_teste_diferentes(linhas) == []
    assert "entre_pessoas" not in A.SISTEMAS


def test_sistema_sem_nenhuma_linha_do_participante_nao_e_diferenca():
    # Campo 22: o sistema indisponível tira o participante da hipótese 1, com o motivo.
    assert A.gravacoes_de_teste_diferentes(_linhas(("personalizado", "entre_pessoas"))) == []


def test_a_gravacao_marcada_ausente_conta_como_linha_do_sistema():
    linhas = _linhas()
    for l in linhas:
        if l["gravacao"] == "P001_s5_a_0":
            l["causa"] = "gravacao_ausente"
    assert A.gravacoes_de_teste_diferentes(linhas) == []


# de ponta a ponta

@pytest.fixture(scope="module")
def dados_sem_seis_do_generico(tmp_path_factory):
    """Dados sintéticos com seis gravações de P001 sem a linha do Genérico."""
    pasta = tmp_path_factory.mktemp("dados")
    r = subprocess.run([sys.executable, str(GERADOR), str(pasta), "--cenario", "homogeneo"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    caminho = pasta / "acertos.csv"
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = leitor.fieldnames, list(leitor)
    fora = [l for l in linhas if l["pessoa"] == "P001" and l["condicao"] == "generico"][:6]
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(l for l in linhas if l not in fora)
    return gravar_insumos(pasta)


def _rodar(script, dados, destino, *extra):
    return subprocess.run([sys.executable, str(script), str(dados), str(destino), *extra],
                          capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=str(RAIZ)))


def test_o_modo_pre_registrado_para_e_nao_grava_resultado(dados_sem_seis_do_generico,
                                                         tmp_path):
    script = analise_num_repositorio_limpo(tmp_path / "repositorio")
    dados = com_o_commit_da_avaliacao(dados_sem_seis_do_generico, tmp_path / "repositorio",
                                      tmp_path / "dados")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "mesmas gravações de teste" in r.stderr and "campo 18" in r.stderr
    assert "P001: personalizado tem 6 gravação(ões) que generico não tem" in r.stderr
    assert not (tmp_path / "r.json").exists()


def test_fora_do_modo_pre_registrado_a_diferenca_sai_no_aviso_e_no_resultado(
        dados_sem_seis_do_generico, tmp_path):
    r = _rodar(RAIZ / "analise" / "analise_do_estudo.py", dados_sem_seis_do_generico,
               tmp_path / "r.json", "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]
    assert "não têm as mesmas gravações de teste" in r.stdout
    j = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    bloco = j["mesmas_gravacoes_de_teste"]
    assert bloco["os_sistemas_tem_as_mesmas"] is False
    assert {d["pessoa"] for d in bloco["diferentes"]} == {"P001"}
    assert j["por_participante"]["P001"]["personalizado_x_generico"]["gravacoes_sem_par"] == 6


def test_o_modo_pre_registrado_nao_para_com_diferenca_so_no_completo(tmp_path):
    dados = tmp_path / "dados"
    subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    caminho = dados / "acertos.csv"
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = leitor.fieldnames, list(leitor)
    fora = [l for l in linhas if l["pessoa"] == "P001" and l["condicao"] == "entre_pessoas"][:6]
    assert len(fora) == 6
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(l for l in linhas if l not in fora)
    gravar_insumos(dados)
    script = analise_num_repositorio_limpo(tmp_path / "repositorio")
    com_o_commit_da_avaliacao(dados, tmp_path / "repositorio")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 0, (r.returncode, r.stderr[-800:])
    j = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert j["mesmas_gravacoes_de_teste"]["os_sistemas_tem_as_mesmas"] is True


def test_com_as_mesmas_gravacoes_o_resultado_diz_que_sao_as_mesmas(tmp_path):
    dados = tmp_path / "dados"
    subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    r = _rodar(RAIZ / "analise" / "analise_do_estudo.py", dados, tmp_path / "r.json",
               "--modo", "em_verificacao")
    assert r.returncode == 0, r.stderr[-800:]
    j = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert j["mesmas_gravacoes_de_teste"] == {
        "os_sistemas_tem_as_mesmas": True, "diferentes": [],
        "fonte": "pré-registro, campo 18"}


# os comparadores fora do acertos.csv: o igualado (1b) e a escolha forçada (1c)

def _escrever(caminho, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def _igualado(gravacoes, sorteios=(1, 2), sem_rodada=()):
    linhas = [{"pessoa": "P001", "versao": "igualado", "sem": "", "sorteio": s,
               "frase": "a", "sessao": 5, "gravacao": g, "acerto": "1"}
              for s in sorteios for g in gravacoes]
    linhas += [{"pessoa": "P001", "versao": "igualado", "sem": "P002", "sorteio": 1,
                "frase": "a", "sessao": 5, "gravacao": g, "acerto": "1"} for g in sem_rodada]
    return linhas


def _forcada(gravacoes, versoes=("soma", "media_por_token", "calibrada_silencio")):
    return [{"pessoa": "P001", "frase": "a", "sessao": 5, "gravacao": g, "versao": v,
             "acerto": "1"} for v in versoes for g in gravacoes]


def _todas():
    return sorted({l["gravacao"] for l in _linhas()})


def _comparadores(pasta, linhas):
    return A.gravacoes_dos_comparadores_diferentes(
        str(pasta), linhas, A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, A.ARQUIVO_DA_ESCOLHA_FORCADA)


def test_comparadores_com_as_mesmas_gravacoes_nao_tem_diferenca(tmp_path):
    assert _comparadores(tmp_path, _linhas()) == []          # arquivos ausentes: campo 22
    _escrever(tmp_path / A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, _igualado(_todas()))
    _escrever(tmp_path / A.ARQUIVO_DA_ESCOLHA_FORCADA, _forcada(_todas()))
    assert _comparadores(tmp_path, _linhas()) == []


def test_gravacao_que_falta_num_sorteio_do_igualado_e_apontada(tmp_path):
    linhas = _igualado(_todas())
    linhas.remove(next(l for l in linhas if l["sorteio"] == 2))
    # a rodada do jackknife (sem != "") não entra na conferência
    linhas += _igualado([], sem_rodada=["P001_s5_a_0"])
    _escrever(tmp_path / A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, linhas)
    d = _comparadores(tmp_path, _linhas())
    assert [(x["pessoa"], x["sistemas"][1], x["so_no_primeiro"], x["so_no_segundo"])
            for x in d] == [("P001", "entre_pessoas_igualado (sorteio 2)", 1, 0)]


def test_gravacao_diferente_em_cada_versao_da_escolha_forcada_e_apontada(tmp_path):
    # as três versões decidem a 1c (campo 20): cada uma é conferida
    _escrever(tmp_path / A.ARQUIVO_DA_ESCOLHA_FORCADA,
              _forcada(_todas() + ["P001_s5_a_9"], versoes=("media_por_token",))
              + _forcada(_todas()[:3], versoes=("soma",))
              + _forcada(_todas(), versoes=("calibrada_silencio",)))
    d = _comparadores(tmp_path, _linhas())
    assert sorted((x["sistemas"][1], x["so_no_primeiro"], x["so_no_segundo"]) for x in d) == [
        ("escolha_forcada (media_por_token)", 0, 1), ("escolha_forcada (soma)", 9, 0)]


def test_gravacao_marcada_ausente_nao_conta_nos_comparadores(tmp_path):
    linhas = _linhas()
    for l in linhas:
        if l["gravacao"] == "P001_s5_a_0":
            l["causa"] = "gravacao_ausente"
    for l in linhas:
        l.setdefault("causa", "acertou")
    sem_a_ausente = [g for g in _todas() if g != "P001_s5_a_0"]
    _escrever(tmp_path / A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, _igualado(sem_a_ausente))
    _escrever(tmp_path / A.ARQUIVO_DA_ESCOLHA_FORCADA, _forcada(_todas()))
    assert _comparadores(tmp_path, linhas) == []


@pytest.mark.parametrize("arquivo", ["igualado", "escolha_forcada"])
def test_o_modo_pre_registrado_para_com_um_comparador_sem_uma_gravacao(arquivo, tmp_path):
    dados = tmp_path / "dados"
    subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    gravar_insumos(dados)
    with open(dados / "acertos.csv", encoding="utf-8", newline="") as f:
        pers = [l for l in csv.DictReader(f) if l["condicao"] == "personalizado"]
    if arquivo == "igualado":
        linhas = [{"pessoa": l["pessoa"], "versao": "igualado", "sem": "", "sorteio": 1,
                   "frase": l["frase"], "sessao": l["sessao"], "gravacao": l["gravacao"],
                   "acerto": l["acerto"]} for l in pers]
        nome = A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO
    else:
        linhas = [{"pessoa": l["pessoa"], "frase": l["frase"], "sessao": l["sessao"],
                   "gravacao": l["gravacao"], "versao": "media_por_token",
                   "acerto": l["acerto"]} for l in pers]
        nome = A.ARQUIVO_DA_ESCOLHA_FORCADA
    linhas.pop(0)
    _escrever(dados / nome, linhas)
    script = analise_num_repositorio_limpo(tmp_path / "repositorio")
    com_o_commit_da_avaliacao(dados, tmp_path / "repositorio")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "mesmas gravações de teste" in r.stderr and "campo 18" in r.stderr
    assert not (tmp_path / "r.json").exists()


def test_participante_elegivel_ausente_de_um_comparador_e_apontado(tmp_path):
    """Arquivo presente sem nenhuma linha de um elegível do grupo com AFI: defeito da
    avaliação, não sistema indisponível (a falha total fica no arquivo com `falha = 1`)."""
    _escrever(tmp_path / A.ARQUIVO_DA_ESCOLHA_FORCADA,
              [dict(l, pessoa="P002") for l in _forcada(_todas())])
    _escrever(tmp_path / A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO,
              [dict(l, pessoa="P002") for l in _igualado(_todas())])
    d = A.gravacoes_dos_comparadores_diferentes(
        str(tmp_path), _linhas(), A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO,
        A.ARQUIVO_DA_ESCOLHA_FORCADA, exigidos=["P001"])
    assert sorted((x["sistemas"][1], x["so_no_primeiro"]) for x in d
                  if x["pessoa"] == "P001") == [
        ("entre_pessoas_igualado", 12), ("escolha_forcada (calibrada_silencio)", 12),
        ("escolha_forcada (media_por_token)", 12), ("escolha_forcada (soma)", 12)]
    # quem não é exigido (fora do grupo com AFI ou não elegível) não é cobrado
    assert not [x for x in A.gravacoes_dos_comparadores_diferentes(
        str(tmp_path), _linhas(), A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO,
        A.ARQUIVO_DA_ESCOLHA_FORCADA) if x["pessoa"] == "P001"]


def test_o_modo_pre_registrado_para_sem_um_participante_na_escolha_forcada(tmp_path):
    dados = tmp_path / "dados"
    subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    gravar_insumos(dados)
    with open(dados / "acertos.csv", encoding="utf-8", newline="") as f:
        pers = [l for l in csv.DictReader(f) if l["condicao"] == "personalizado"]
    primeiro = sorted({l["pessoa"] for l in pers if l.get("grupo") == "afi"})[0]
    _escrever(dados / A.ARQUIVO_DA_ESCOLHA_FORCADA, [
        {"pessoa": l["pessoa"], "frase": l["frase"], "sessao": l["sessao"],
         "gravacao": l["gravacao"], "versao": "media_por_token", "acerto": l["acerto"]}
        for l in pers if l["pessoa"] != primeiro])
    script = analise_num_repositorio_limpo(tmp_path / "repositorio")
    com_o_commit_da_avaliacao(dados, tmp_path / "repositorio")
    r = _rodar(script, dados, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert primeiro in r.stderr and "escolha_forcada" in r.stderr
