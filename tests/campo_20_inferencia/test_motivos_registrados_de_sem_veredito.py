"""Campo 20: só os motivos da lista registrada deixam uma parte da hipótese 1 sem veredito.

Uma parte sem veredito faz a outra ser testada a 4 % em vez de 2 %. Por isso um erro que não está
na lista (arquivo que não passa nas conferências, procedência recusada, erro do programa) não pode
virar "sem veredito": no modo pré-registrado a análise para, sem gravar resultado. O participante
sem o igualado (a avaliação não grava linhas de quem ficou sem classificador num sorteio ou numa
rodada) continua sendo motivo registrado. Dados sintéticos.
"""
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from apoio_do_programa import carregar
from insumos_da_avaliacao import gravar_insumos

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
A = carregar("analise_do_estudo")


@pytest.fixture(scope="module")
def banco(tmp_path_factory):
    d = tmp_path_factory.mktemp("banco")
    subprocess.run([sys.executable, str(GERADOR), str(d), "--cenario", "homogeneo"],
                   check=True, capture_output=True, timeout=300)
    return gravar_insumos(d)


def _copia(banco, tmp_path):
    destino = tmp_path / "dados"
    shutil.copytree(banco, destino)
    return destino


def _afi(dados):
    linhas = A.ler(str(dados))
    pessoas = sorted({l["pessoa"] for l in linhas if l.get("grupo", "afi") == "afi"})
    return linhas, pessoas


def _reescrever(caminho, mudar):
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = leitor.fieldnames, list(leitor)
    linhas = mudar(linhas)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


def test_com_a_procedencia_coerente_a_1b_e_calculada_no_modo_pre_registrado(banco):
    linhas, pessoas = _afi(banco)
    r = A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(banco), modo="pre_registrado")
    assert r["procedencia_dos_sorteios"]["conferida"] is True
    assert r["estado"] == "calculada" and "fora_dos_motivos_registrados" not in r


def test_procedencia_recusada_para_a_analise_no_modo_pre_registrado(banco, tmp_path):
    dados = _copia(banco, tmp_path)
    caminho = dados / "avaliacao.json"
    documento = json.loads(caminho.read_text(encoding="utf-8"))
    documento["registros"][0]["entre_pessoas_igualado"]["minimo_por_celula"] = 1
    caminho.write_text(json.dumps(documento), encoding="utf-8")
    linhas, pessoas = _afi(dados)
    with pytest.raises(SystemExit) as parada:
        A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="pre_registrado")
    assert isinstance(parada.value.code, str)
    assert "hipótese 1b" in parada.value.code and "motivos registrados" in parada.value.code
    # fora do modo pré-registrado a parte sai sem veredito, marcada
    r = A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="em_verificacao")
    assert r["estado"] == "nao_calculavel" and r["fora_dos_motivos_registrados"] is True


def test_arquivo_do_igualado_invalido_para_a_analise(banco, tmp_path):
    dados = _copia(banco, tmp_path)

    def acerto_invalido(linhas):
        linhas[0]["acerto"] = "2"
        return linhas
    _reescrever(dados / "entre_pessoas_igualado.csv", acerto_invalido)
    linhas, pessoas = _afi(dados)
    with pytest.raises(SystemExit):
        A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="pre_registrado")


def _sem_o_igualado(banco, tmp_path, bloco_gravado):
    """Cópia dos dados em que o primeiro participante com AFI não tem o igualado (sem linhas, sem
    rodadas, e sem ele como rodada dos outros) e o `avaliacao.json` grava `bloco_gravado` no
    lugar do bloco dele. Devolve (dados, linhas, pessoas, fora)."""
    dados = _copia(banco, tmp_path)
    linhas, pessoas = _afi(dados)
    fora = pessoas[0]
    _reescrever(dados / "entre_pessoas_igualado.csv",
                lambda ls: [l for l in ls if l["pessoa"] != fora and l["sem"] != fora])
    _reescrever(dados / "entre_pessoas_igualado_sorteios.csv",
                lambda ls: [l for l in ls if l["pessoa"] != fora and l["sem"] != fora])
    caminho = dados / "avaliacao.json"
    documento = json.loads(caminho.read_text(encoding="utf-8"))
    for registro in documento["registros"]:
        bloco = registro["entre_pessoas_igualado"]
        if registro["participante"] == fora:
            registro["entre_pessoas_igualado"] = bloco_gravado
        else:
            bloco["rodadas"] = [r for r in bloco["rodadas"] if r["sem"] != fora]
    meta = documento["metadados"]["entre_pessoas_igualado"]
    meta["sha256"] = hashlib.sha256(
        (dados / "entre_pessoas_igualado.csv").read_bytes()).hexdigest()
    meta["sha256_dos_sorteios"] = hashlib.sha256(
        (dados / "entre_pessoas_igualado_sorteios.csv").read_bytes()).hexdigest()
    caminho.write_text(json.dumps(documento), encoding="utf-8")
    return dados, linhas, pessoas, fora


def test_participante_sem_o_igualado_e_motivo_registrado(banco, tmp_path):
    """A avaliação não grava linhas nem rodadas de quem ficou sem doador numa rodada e grava o
    motivo registrado: a 1b fica sem veredito, com o motivo do campo 22, e a análise não
    para."""
    dados, linhas, pessoas, fora = _sem_o_igualado(banco, tmp_path, {
        "indisponivel": "Entre-pessoas igualado não calculado para esta pessoa: sem doador",
        "motivo_registrado": "sem_doador_na_rodada"})
    r = A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="pre_registrado")
    assert r["estado"] == "nao_calculavel" and r["participantes_sem_igualado"] == [fora]
    assert "sem classificador" in r["motivo"] and "fora_dos_motivos_registrados" not in r


@pytest.mark.parametrize("bloco", [
    {"indisponivel": "Entre-pessoas igualado não calculado para esta pessoa: ValueError: o "
                     "igualado não avaliou as mesmas gravações de teste"},
    {"indisponivel": "sem doador", "motivo_registrado": "outro"},
    None,
])
def test_participante_sem_o_igualado_por_outro_motivo_para_a_analise(banco, tmp_path, bloco):
    """Sem linhas do igualado e sem o motivo registrado gravado pela avaliação (erro do programa
    ou de integridade, motivo diferente, bloco ausente): no modo pré-registrado a análise para,
    porque a 1b sem veredito faria a 1a ser testada a 4 % (campo 20)."""
    dados, linhas, pessoas, fora = _sem_o_igualado(banco, tmp_path, bloco)
    with pytest.raises(SystemExit) as parada:
        A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="pre_registrado")
    assert "hipótese 1b" in parada.value.code and fora in parada.value.code
    r = A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="em_verificacao")
    assert r["estado"] == "nao_calculavel" and r["participantes_sem_igualado"] == [fora]


def test_o_motivo_da_analise_e_o_que_a_avaliacao_grava():
    sys.path.insert(0, str(RAIZ))
    from src import entre_pessoas_igualado as EI
    h1b = sys.modules[A.h1b_na_analise.__module__]
    assert h1b.MOTIVO_REGISTRADO_DO_IGUALADO == EI.MOTIVO_REGISTRADO_SEM_DOADOR
    assert issubclass(EI.SemDoadorNaRodada, ValueError)


@pytest.mark.parametrize("onde,erro", [
    ("teste_da_h1b_dois_metodos", "a regra do maior erro-padrão discordou de 'os dois rejeitam'"),
    ("distribuicao_dos_sorteios", "a média dos ganhos dos 20 sorteios difere do ganho médio"),
])
def test_erro_interno_da_1b_para_a_analise_no_modo_pre_registrado(banco, monkeypatch, onde,
                                                                   erro):
    """As conferências internas da 1b (regra do maior erro-padrão, média dos sorteios) levantam
    RuntimeError; no modo pré-registrado isso para a análise, como qualquer erro fora da lista
    do campo 20, e não vira "sem veredito"."""
    h1b = sys.modules[A.h1b_na_analise.__module__]

    def falha(*_a, **_k):
        raise RuntimeError(erro)
    monkeypatch.setattr(h1b, onde, falha)
    linhas, pessoas = _afi(banco)
    with pytest.raises(SystemExit) as parada:
        A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(banco), modo="pre_registrado")
    assert "hipótese 1b" in parada.value.code and "RuntimeError" in parada.value.code
    r = A.h1b_na_analise(pessoas, linhas, dict(A.CHAVES), str(banco), modo="em_verificacao")
    assert r["estado"] == "nao_calculavel" and r["fora_dos_motivos_registrados"] is True


def test_escolha_forcada_invalida_para_a_analise_no_modo_pre_registrado(banco, tmp_path):
    dados = _copia(banco, tmp_path)

    def acerto_invalido(linhas):
        linhas[0]["acerto"] = "2"
        return linhas
    _reescrever(dados / "escolha_forcada.csv", acerto_invalido)
    linhas, pessoas = _afi(dados)
    with pytest.raises(SystemExit) as parada:
        A.h1c_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="pre_registrado")
    assert "hipótese 1c" in parada.value.code
    r = A.h1c_na_analise(pessoas, linhas, dict(A.CHAVES), str(dados), modo="em_verificacao")
    assert r["teste_da_parte"]["veredito"] is None
    assert r["teste_da_parte"]["fora_dos_motivos_registrados"] is True


def test_large_v3_invalido_para_a_analise_no_modo_pre_registrado(banco, tmp_path):
    dados = _copia(banco, tmp_path)

    def acerto_invalido(linhas):
        linhas[0]["acerto"] = "2"
        return linhas
    _reescrever(dados / "generico_large_v3.csv", acerto_invalido)
    linhas, pessoas = _afi(dados)
    with pytest.raises(SystemExit):
        A.comparacao_secundaria_large_v3(pessoas, linhas, dict(A.CHAVES), str(dados),
                                         modo="pre_registrado")
    r = A.comparacao_secundaria_large_v3(pessoas, linhas, dict(A.CHAVES), str(dados),
                                         modo="em_verificacao")
    assert r["disponivel"] is False and r["fora_dos_motivos_registrados"] is True


def test_a_parada_sai_com_codigo_3_pela_linha_de_comando():
    """`principal.main` trata SystemExit com texto como recusa: código 3, sem JSON."""
    assert issubclass(A.ErroForaDosMotivosRegistrados, SystemExit)
    e = A.ErroForaDosMotivosRegistrados("1b", ValueError("x"))
    assert isinstance(e.code, str) and "hipótese 1b: x (ValueError)" in e.code
