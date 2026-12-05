"""Campos 03, 17 e 20: o que o `acertos.csv` pode trazer.

- Uma linha por pessoa, condição e gravação: a frase avaliável conta gravações, e uma linha
  repetida faria a frase com duas gravações passar por avaliável.
- A linha `gravacao_ausente` não é gravação válida e não conta para as três da frase avaliável.
- Rótulo de frase fora das doze registradas é recusado: o desfecho é sobre as doze frases.

Dados sintéticos.
"""
import csv
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from apoio_do_programa import carregar

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
A = carregar("analise_do_estudo")
COLUNAS = ["pessoa", "grupo", "sessao", "frase", "condicao", "acerto", "predito", "sti",
           "gravacao", "causa"]
DOZE = sorted(yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
              ["frases_alvo"])


def _linha(gravacao, condicao="personalizado", frase="a", causa="acertou"):
    return {"pessoa": "P1", "grupo": "afi", "sessao": "5", "frase": frase,
            "condicao": condicao, "acerto": "1" if causa == "acertou" else "0",
            "predito": frase if causa == "acertou" else "", "sti": "",
            "gravacao": gravacao, "causa": causa}


def _gravar(pasta, linhas):
    with open(pasta / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS)
        w.writeheader()
        w.writerows(linhas)


def test_linha_repetida_da_mesma_gravacao_e_recusada(tmp_path):
    """A sonda: duas gravações distintas da frase e uma delas repetida nas três condições."""
    linhas = [_linha(g, c) for g in ("g0", "g1", "g1")
              for c in ("personalizado", "entre_pessoas", "generico")]
    _gravar(tmp_path, linhas)
    with pytest.raises(SystemExit, match="repetem a gravação 'g1'"):
        A.ler(str(tmp_path))
    _gravar(tmp_path, linhas[:6])
    assert len(A.ler(str(tmp_path))) == 6


def test_a_mesma_gravacao_em_condicoes_diferentes_nao_e_repeticao(tmp_path):
    _gravar(tmp_path, [_linha("g{}".format(i), c) for i in range(3)
                       for c in ("personalizado", "entre_pessoas", "generico")])
    linhas = A.ler(str(tmp_path))
    assert A.frases_avaliaveis(linhas, dict(A.CHAVES)) == {"P1": {"a"}}


def test_gravacao_ausente_nao_conta_para_a_frase_avaliavel():
    chaves = dict(A.CHAVES)
    duas_e_ausente = [_linha("g0"), _linha("g1"), _linha("g2", causa="gravacao_ausente")]
    assert A.frases_avaliaveis(duas_e_ausente, chaves) == {"P1": set()}
    tres = duas_e_ausente[:2] + [_linha("g2")]
    assert A.frases_avaliaveis(tres, chaves) == {"P1": {"a"}}


def test_rotulo_fora_das_doze_e_listado_em_todo_modo():
    config = {"frases_alvo": {f: f for f in DOZE}}
    linhas = [{"frase": f} for f in DOZE[:11]] + [{"frase": "intrusa"}]
    for modo in A.MODOS:
        assert A.rotulos_fora_das_frases_registradas(config, linhas, modo) == ["intrusa"]
    assert A.rotulos_fora_das_frases_registradas(config, linhas[:11], "pre_registrado") == []
    # sem nenhum rótulo da lista: dado sintético fora do modo pré-registrado; nele, recusa
    sinteticas = [{"frase": "f01"}, {"frase": "f02"}]
    assert A.rotulos_fora_das_frases_registradas(config, sinteticas, "em_verificacao") == []
    assert A.rotulos_fora_das_frases_registradas(config, sinteticas, "pre_registrado") == [
        "f01", "f02"]
    assert A.rotulos_fora_das_frases_registradas(None, linhas, "pre_registrado") == []


@pytest.fixture(scope="module")
def dados_com_as_doze(tmp_path_factory):
    """Dados do gerador com os rótulos trocados pelos doze do config.yaml."""
    pasta = tmp_path_factory.mktemp("doze")
    subprocess.run([sys.executable, str(GERADOR), str(pasta), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    with open(pasta / "acertos.csv", encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = leitor.fieldnames, list(leitor)
    de = dict(zip(sorted({l["frase"] for l in linhas}), DOZE))
    for l in linhas:
        l["frase"] = de[l["frase"]]
        l["predito"] = "|".join(de.get(x, x) for x in l["predito"].split("|")) \
            if l["predito"] else ""
    return pasta, colunas, linhas


def _rodar(pasta, colunas, linhas, destino):
    with open(pasta / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)
    return subprocess.run([sys.executable, str(RAIZ / "analise" / "analise_do_estudo.py"),
                           str(pasta), str(destino), "--modo", "em_verificacao"],
                          capture_output=True, text=True, timeout=900,
                          env=dict(os.environ, PYTHONPATH=str(RAIZ)))


def test_a_analise_para_com_uma_frase_fora_das_doze(dados_com_as_doze, tmp_path):
    pasta, colunas, linhas = dados_com_as_doze
    trocada = [dict(l) for l in linhas]
    for l in trocada:
        if l["pessoa"] == trocada[0]["pessoa"] and l["frase"] == "deixa_eu_fazer":
            l["frase"] = "intrusa"
            l["predito"] = "|".join("intrusa" if x == "deixa_eu_fazer" else x
                                    for x in l["predito"].split("|")) if l["predito"] else ""
    r = _rodar(pasta, colunas, trocada, tmp_path / "r.json")
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "fora das doze frases registradas" in r.stderr and "'intrusa'" in r.stderr
    assert not (tmp_path / "r.json").exists()
    r = _rodar(pasta, colunas, linhas, tmp_path / "r.json")
    assert r.returncode == 0, r.stderr[-800:]
