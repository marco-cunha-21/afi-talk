"""Campos 20 e 22: a 1c que a regra não testa sai com a estimativa e o intervalo de 95 % de cada
versão da nota só quando há estimativa; sem ela, sai o motivo ("with the reason stated"). O
motivo de a 1b não ter estimativa fica em `motivo_da_estimativa`, também quando a parte fica
sem veredito por outro motivo. Dados sintéticos.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from apoio_do_programa import carregar

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
ANALISE = RAIZ / "analise" / "analise_do_estudo.py"
A = carregar("analise_do_estudo")

FRASES = ("a", "b", "c", "d")
GANHOS = {"P1": -.10, "P2": .05, "P3": -.20, "P4": .00, "P5": -.05}
SEM_IGUALADO = "sem o arquivo entre_pessoas_igualado.csv: o Entre-pessoas igualado não rodou"
SEM_ESCOLHA = "escolha forçada sem resultado: sem o arquivo escolha_forcada.csv"
COM_ESTIMATIVA = "sai só com a estimativa e o intervalo de 95 %"


def _fixas():
    D = np.array([[g] * len(FRASES) for g in GANHOS.values()])
    teste = A.ganho_frases_fixas(D)
    return {"n_participantes": len(GANHOS), "veredito": False, "motivo": "", "teste": teste,
            "participantes_usados": list(GANHOS), "frases_no_grupo": list(FRASES),
            "ganho_por_participante": GANHOS}


def _sequencia(h1b, h1c, verificacao="aprovada"):
    return A.sequencia_confirmatoria_da_h1(
        _fixas(), h1b, h1c, {"h1b_verificacao_dos_dois_metodos": verificacao},
        list(FRASES), {})


SEM_A_ESCOLHA = {"teste_da_parte": {"veredito": None, "n": 0, "p_por_versao": {},
                                    "motivo": SEM_ESCOLHA}, "por_versao": {}}


def test_sem_o_igualado_e_sem_a_escolha_forcada_cada_parte_diz_por_que_nao_ha_estimativa():
    partes = _sequencia({"estado": "nao_calculavel", "motivo": SEM_IGUALADO},
                        SEM_A_ESCOLHA)["partes"]
    assert partes["1b"]["estado"] == "sem_veredito"
    assert partes["1b"]["motivo_da_estimativa"] == SEM_IGUALADO
    assert partes["1c"]["estado"] == "nao_testada"
    assert COM_ESTIMATIVA not in partes["1c"]["motivo"]
    assert "a 1c sai sem estimativa: " + SEM_ESCOLHA in partes["1c"]["motivo"]
    assert partes["1c"]["motivo_da_estimativa"] == SEM_ESCOLHA


def test_com_a_verificacao_pendente_o_motivo_proprio_da_1b_nao_se_perde():
    partes = _sequencia({"estado": "nao_calculavel", "motivo": SEM_IGUALADO}, SEM_A_ESCOLHA,
                        verificacao="pendente")["partes"]
    assert "verificação" in partes["1b"]["motivo"]
    assert partes["1b"]["motivo_da_estimativa"] == SEM_IGUALADO


def test_com_estimativa_a_1c_nao_testada_sai_com_a_estimativa_e_o_intervalo():
    versoes = A.VERSOES_DA_1C
    h1c = {"teste_da_parte": {"veredito": None, "n": 5, "p_por_versao": {},
                              "motivo": "x"},
           "por_versao": {v: {"estimativa_95": A.estimativa_com_95(GANHOS)} for v in versoes}}
    h1b = {"participantes_usados": list(GANHOS), "ganho_por_participante": GANHOS,
           "teste": A.teste_da_h1b_dois_metodos(
               GANHOS, {p: float(np.mean([g for q, g in GANHOS.items() if q != p]))
                        for p in GANHOS})}
    partes = _sequencia(h1b, h1c)["partes"]
    assert partes["1c"]["estado"] == "nao_testada"
    assert COM_ESTIMATIVA in partes["1c"]["motivo"]
    assert partes["1b"]["motivo_da_estimativa"] is None
    assert partes["1c"]["motivo_da_estimativa"] is None


def test_cenario_nulo_sem_o_igualado_guarda_o_motivo_da_1b_no_resultado(tmp_path):
    """O cenário `nulo` de docs/reproduce.md, seção 3: a 1a não é sustentada e não há
    entre_pessoas_igualado.csv nem escolha_forcada.csv."""
    dados = tmp_path / "dados"
    subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "nulo"],
                   check=True, capture_output=True)
    assert not (dados / "entre_pessoas_igualado.csv").exists()
    r = subprocess.run([sys.executable, str(ANALISE), str(dados), str(tmp_path / "r.json"),
                        "--modo", "em_verificacao"],
                       capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=str(RAIZ)))
    assert r.returncode == 0, r.stderr[-800:]
    j = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    partes = j["h1_registrada"]["partes"]
    assert partes["1a"]["estado"] == "nao_sustentada"
    assert j["h1b"].get("teste") is None
    assert "entre_pessoas_igualado.csv" in j["h1b"]["motivo_da_estimativa"]
    assert "a 1c sai sem estimativa: escolha forçada sem resultado" in partes["1c"]["motivo"]
    assert COM_ESTIMATIVA not in r.stdout


def test_parte_com_veredito_sai_so_com_o_intervalo_de_92():
    """Campo 18: um intervalo por resultado. Com a 1a, a 1b e a 1c sustentadas, nenhuma parte
    traz o intervalo de 95 %, nem a estimativa de 95 % de cada versão da 1c."""
    ganhos = {"P1": .30, "P2": .25, "P3": .35, "P4": .28, "P5": .32}
    D = np.array([[g] * len(FRASES) for g in ganhos.values()])
    t1a = A.ganho_frases_fixas(D)
    fixas = {"n_participantes": 5, "veredito": True, "motivo": "", "teste": t1a,
             "participantes_usados": list(ganhos), "frases_no_grupo": list(FRASES),
             "ganho_por_participante": ganhos}
    medias = {p: float(np.mean([g for q, g in ganhos.items() if q != p])) + .001 * i
              for i, p in enumerate(ganhos)}
    h1b = {"participantes_usados": list(ganhos), "ganho_por_participante": ganhos,
           "teste": A.teste_da_h1b_dois_metodos(ganhos, medias)}
    assert h1b["teste"]["status"] == "calculado" and h1b["teste"]["p"] < .02
    versoes = A.VERSOES_DA_1C
    h1c = {"teste_da_parte": {"n": 5, "motivo": "", "p_por_versao": {v: t1a["p"] for v in versoes}},
           "por_versao": {v: {"teste": dict(t1a), "estimativa_95": A.estimativa_com_95(ganhos)}
                          for v in versoes}}
    partes = A.sequencia_confirmatoria_da_h1(
        fixas, h1b, h1c, {"h1b_verificacao_dos_dois_metodos": "aprovada"}, list(FRASES),
        {})["partes"]
    assert [partes[p]["estado"] for p in ("1a", "1b", "1c")] == ["sustentada"] * 3
    for p in ("1a", "1b"):
        assert "intervalo_95" not in partes[p]["teste"], p
        assert partes[p]["teste"]["intervalo_do_teste"]["nivel"] == .92, p
    assert "intervalo_95" not in partes["1b"]["teste"]["nadeau_bengio"]
    for v in versoes:
        assert "estimativa_95" not in partes["1c"]["por_versao"][v], v
        assert "intervalo_95" not in partes["1c"]["por_versao"][v]["teste"], v
