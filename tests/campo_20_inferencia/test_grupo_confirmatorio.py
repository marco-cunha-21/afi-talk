"""As hipóteses 1 e 2 leem só o grupo com AFI.

O grupo típico cumpre o mesmo protocolo como referência descritiva (campo 23, item 10) e
não entra nos testes das hipóteses.

O banco daqui é o sintético da regressão com uma única alteração: os típicos
passam a ter o Personalizado acertando tudo e o Genérico errando tudo. Se um
típico entrar na análise confirmatória, ele vira "ganho" no veredito e empurra
a média da H1a, e os testes abaixo falham.

Sintético. Nenhum dado de participante.
"""
import csv
import json
import os
import pathlib
import subprocess
import sys

import pytest
import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[2]
ANALISE = RAIZ / "analise" / "analise_do_estudo.py"
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
sys.path.insert(0, str(RAIZ / "scripts"))
import analise_do_estudo as A  # noqa: E402


def _ler_csv(caminho):
    with open(caminho, encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        return list(leitor.fieldnames), list(leitor)


def _escrever_csv(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


@pytest.fixture(scope="module")
def banco(tmp_path_factory):
    d = tmp_path_factory.mktemp("banco")
    r = subprocess.run([sys.executable, str(GERADOR), str(d),
                        "--cenario", "heterogeneo_010", "--semente", "20260921"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    colunas, linhas = _ler_csv(d / "acertos.csv")
    for l in linhas:
        if l["grupo"] != "tipico":
            continue
        if l["condicao"] == "personalizado":
            l.update(acerto="1", predito=l["frase"], causa="acertou")
        elif l["condicao"] == "generico":
            outra = "f01" if l["frase"] != "f01" else "f02"
            l.update(acerto="0", predito=outra, causa="predicao_errada")
    _escrever_csv(d / "acertos.csv", colunas, linhas)
    grupos = {l["pessoa"]: l["grupo"] for l in linhas}
    return d, grupos


def _rodar(d, destino):
    env = dict(os.environ, PYTHONPATH=str(RAIZ))
    r = subprocess.run([sys.executable, str(ANALISE), str(d), str(destino),
                        # chaves registradas; o filtro do grupo é o mesmo em todos os modos
                        "--modo", "em_verificacao"],
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-800:]
    with open(destino, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def saida(banco, tmp_path_factory):
    d, _ = banco
    return _rodar(d, tmp_path_factory.mktemp("a3s") / "r.json")


def test_o_banco_tem_os_dois_grupos(banco):
    """Sem típicos no banco, os testes abaixo não conseguiriam falhar."""
    _, grupos = banco
    assert set(grupos.values()) == {"afi", "tipico"}


def test_nenhum_tipico_entra_na_hipotese_1(banco, saida):
    _, grupos = banco
    for onde in (saida["h1a"]["participantes_usados"], saida["elegibilidade"]["elegiveis"],
                 list(saida["h1_registrada"]["partes"]["1a"]["ganho_por_participante"])):
        tipicos = [p for p in onde if grupos[p] != "afi"]
        assert not tipicos, "participante(s) típico(s) na hipótese 1: {}".format(tipicos)


def test_o_grupo_confirmatorio_e_o_grupo_com_afi(banco, saida):
    _, grupos = banco
    afi = sorted(p for p, g in grupos.items() if g == "afi")
    assert saida["grupo_confirmatorio"]["participantes"] == afi
    assert saida["h1a"]["testes_ao_lado"]["n"] <= len(afi)
    assert set(saida["elegibilidade"]["elegiveis"]) | set(saida["elegibilidade"]["fora"]) == set(afi)


def test_o_ganho_forcado_dos_tipicos_nao_chega_a_media_da_h1a(banco, saida):
    """Os típicos têm ganho +1 no banco deste teste. Se entrassem, a média da 1a subiria
    perto de +0,5; só com o grupo com AFI, ela é a do cenário (cerca de +0,1)."""
    media = saida["h1a"]["teste"]["ganho"]
    assert media < 0.4, (
        "média da 1a = {:+.3f}: os típicos com ganho forçado entraram".format(media))


def test_a_h2_so_ve_o_grupo_afi(banco, saida):
    _, grupos = banco
    afi = sum(1 for g in grupos.values() if g == "afi")
    h2 = saida["h2"]
    assert all(grupos[p] == "afi" for p in h2["entre_participantes"]["pares_por_participante"])
    principal = h2["principal"]
    # O banco tem menos de 8 participantes com AFI, e o campo 20 tira o p; o que se exige é
    # que o teste tenha rodado sobre as células e que, sem p, o motivo seja essa regra.
    assert principal.get("participantes") is not None, principal.get("motivo")
    assert principal.get("p") is not None or (
        principal["participantes"] < A.MINIMO_DE_PARTICIPANTES
        and "abaixo do mínimo" in principal["motivo"]), principal.get("motivo")
    assert principal["participantes"] <= afi


@pytest.mark.parametrize("valor", ["", "AFI ", "controle"])
def test_grupo_fora_do_vocabulario_para_o_script(valor):
    linhas = [{"pessoa": "P1", "grupo": "afi"},
              {"pessoa": "P2", "grupo": valor}]
    with pytest.raises(SystemExit, match="grupo inválido"):
        A.grupos_por_pessoa(linhas)


def test_participante_em_dois_grupos_para_o_script():
    linhas = [{"pessoa": "P1", "grupo": "afi"},
              {"pessoa": "P1", "grupo": "tipico"}]
    with pytest.raises(SystemExit, match="dois grupos"):
        A.grupos_por_pessoa(linhas)


def test_so_o_grupo_confirmatorio_preserva_a_ordem():
    grupos = {"P3": "afi", "P1": "tipico", "P2": "afi"}
    assert A.so_o_grupo_confirmatorio(["P3", "P1", "P2"], grupos) == ["P3", "P2"]


def test_item_10_ganho_uar_e_indice_por_grupo_sem_teste(saida):
    """Campo 23, item 10: em cada grupo, o ganho, a UAR do Personalizado e do Genérico e o
    índice de variabilidade, sem teste, com as regras de elegibilidade do grupo com AFI. O item
    10 é só essa descrição: nenhuma comparação da hipótese 1b dentro do grupo típico."""
    bloco = saida["grupo_tipico"]
    assert set(bloco) == {"papel", "fora", "fonte", "afi", "tipico"}
    pp = saida["por_participante"]
    for g in ("afi", "tipico"):
        dele = bloco[g]["participantes"]
        assert dele and bloco[g]["ganho_contra_o_generico"]["n"] == len(dele)
        assert all(pp[p]["n_frases"] >= 4 for p in dele)
        for chave, cond in (("uar_personalizado", "personalizado"),
                            ("uar_generico", "generico")):
            assert bloco[g][chave]["media"] == pytest.approx(
                np.mean([pp[p]["uar"][cond] for p in dele]))
        assert bloco[g]["ganho_contra_o_generico"]["mediana"] == pytest.approx(
            np.median([pp[p]["uar"]["personalizado"] - pp[p]["uar"]["generico"]
                       for p in dele]))
        assert set(bloco[g]["indice_de_variabilidade"]) == {"n", "media", "mediana"}
    assert bloco["afi"]["participantes"] == saida["h1a"]["participantes_usados"]
    assert "sem teste" in bloco["papel"]
