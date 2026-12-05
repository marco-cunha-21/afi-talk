"""Campo 20: os motivos de "sem veredito" são conferidos antes do teste. A parte sem veredito
sai sem t, sem valor p e sem o intervalo de 92 %; a 1c e a comparação secundária ficam sem
estimativa pelos mesmos motivos. Dados sintéticos.
"""
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from apoio_do_programa import carregar, tem_valor_p
from insumos_da_avaliacao import gravar_insumos
from repositorio_limpo import analise_num_repositorio_limpo, com_o_commit_da_avaliacao

RAIZ = Path(__file__).resolve().parents[2]
GERADOR = RAIZ / "scripts" / "gerar_dados_sinteticos.py"
A = carregar("analise_do_estudo")

FRASES = ("a", "b", "c", "d")


def _teste_com_p(ganhos):
    D = np.array([[g] * len(FRASES) for g in ganhos.values()])
    return A.ganho_frases_fixas(D)


def _entradas(ganhos, veredito=True):
    teste = _teste_com_p(ganhos)
    fixas = {"n_participantes": len(ganhos), "veredito": veredito, "motivo": "",
             "teste": teste, "participantes_usados": list(ganhos),
             "frases_no_grupo": list(FRASES), "ganho_por_participante": ganhos}
    h1b = {"participantes_usados": list(ganhos), "ganho_por_participante": ganhos,
           "teste": A.teste_da_h1b_dois_metodos(
               ganhos, {p: float(np.mean([g for q, g in ganhos.items() if q != p]))
                        for p in ganhos})}
    versoes = ("soma", "media_por_token", "calibrada_silencio")
    h1c = {"teste_da_parte": {"veredito": True, "n": len(ganhos), "motivo": "",
                              "p_por_versao": {v: teste["p"] for v in versoes}},
           "por_versao": {v: {"teste": dict(teste), "veredito": True,
                              "resultado": "sustentada"} for v in versoes}}
    return fixas, h1b, h1c


GANHOS = {"P1": .30, "P2": .10, "P3": .20, "P4": .25, "P5": .15}
SEM_P = ("p", "t", "intervalo_do_teste")


def test_a_1a_sem_veredito_sai_sem_t_sem_p_e_sem_o_intervalo_de_92():
    fixas, h1b, h1c = _entradas(GANHOS)
    assert fixas["teste"]["p"] is not None and fixas["teste"]["status"] == "passou"
    # um motivo só da 1a (o teste dela sem veredito), com o teste t calculado
    fixas.update(veredito=None, motivo="sem veredito: motivo próprio da 1a")
    r = A.sequencia_confirmatoria_da_h1(
        fixas, h1b, h1c, {"h1b_verificacao_dos_dois_metodos": "aprovada"}, list(FRASES), {})
    parte = r["partes"]["1a"]
    assert parte["estado"] == "sem_veredito" and "motivo próprio" in parte["motivo"]
    for campo in SEM_P + ("status",):
        assert campo not in parte["teste"], campo
    assert parte["teste"]["sem_valor_p"] is True
    assert parte["teste"]["ganho"] == pytest.approx(np.mean(list(GANHOS.values())))
    assert parte["teste"]["intervalo_95"]["nivel"] == 0.95
    assert not tem_valor_p(parte)
    # a 1b, sozinha, é testada a 4 % e guarda o p; a 1c, sem a 1a sustentada, fica sem p
    assert r["partes"]["1b"]["estado"] == "sustentada"
    assert r["partes"]["1b"]["nivel_do_teste"] == 0.04
    assert r["partes"]["1b"]["teste"]["p"] == h1b["teste"]["p"]
    assert r["partes"]["1c"]["estado"] == "nao_testada"
    assert not tem_valor_p(r["partes"]["1c"])


def test_a_1b_sem_veredito_pela_verificacao_pendente_sai_sem_p():
    fixas, h1b, h1c = _entradas(GANHOS)
    r = A.sequencia_confirmatoria_da_h1(
        fixas, h1b, h1c, {"h1b_verificacao_dos_dois_metodos": "pendente"}, list(FRASES), {})
    assert r["partes"]["1a"]["estado"] == "sustentada"
    assert r["partes"]["1a"]["teste"]["p"] == fixas["teste"]["p"]
    parte = r["partes"]["1b"]
    assert parte["estado"] == "sem_veredito"
    for campo in SEM_P + ("passou", "rejeita_jackknife", "rejeita_nadeau_bengio"):
        assert campo not in parte["teste"], campo
    assert "p" not in parte["teste"]["jackknife"] and "p" not in parte["teste"]["nadeau_bengio"]
    assert parte["teste"]["intervalo_95"] == h1b["teste"]["intervalo_95"]
    assert r["partes"]["1c"]["estado"] == "nao_testada"
    assert not tem_valor_p(r["partes"]["1c"])


def test_as_tres_com_veredito_mantem_os_valores_p():
    fixas, h1b, h1c = _entradas(GANHOS)
    r = A.sequencia_confirmatoria_da_h1(
        fixas, h1b, h1c, {"h1b_verificacao_dos_dois_metodos": "aprovada"}, list(FRASES), {})
    assert [r["partes"][p]["estado"] for p in ("1a", "1b", "1c")] == ["sustentada"] * 3
    assert r["partes"]["1a"]["teste"]["p"] == fixas["teste"]["p"]
    assert r["partes"]["1b"]["teste"]["p"] == h1b["teste"]["p"]
    for v in ("soma", "media_por_token", "calibrada_silencio"):
        assert r["partes"]["1c"]["por_versao"][v]["teste"]["p"] == fixas["teste"]["p"]
    assert r["partes"]["1c"]["p_da_parte"] == fixas["teste"]["p"]


def test_o_motivo_separa_config_sem_frases_de_rotulos_que_nao_casam():
    linhas = [{"frase": "f00"}]
    _f, sem_config = A.frases_registradas_para_a_1a(None, linhas, "pre_registrado")
    _f, sem_casar = A.frases_registradas_para_a_1a(
        {"frases_alvo": {"a": "x"}}, linhas, "pre_registrado")
    assert "não foi lido ou não tem frases_alvo" in sem_config
    assert "nenhum rótulo de frase do acertos.csv" in sem_casar
    fixas, _b, _c = _entradas(GANHOS)
    for fonte in (sem_config, sem_casar):
        t = A._teste_da_1a(fixas, None, fonte_das_frases=fonte)
        assert t["veredito"] is None and t["motivo"].startswith(fonte)


# 1c e large-v3: mínimo de três e regra das doze frases

def _gravar(caminho, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def _personalizado(pessoas):
    return [{"pessoa": p, "frase": f, "sessao": 5, "gravacao": "{}_{}_{}".format(p, f, r),
             "acerto": "1", "condicao": "personalizado"}
            for p in pessoas for f in FRASES for r in range(3)]


def _arquivos_dos_comparados(pasta, pessoas):
    """Escolha forçada e large-v3 com ganho diferente por participante (há variação)."""
    forcada, large = [], []
    for i, p in enumerate(pessoas):
        for f in FRASES:
            for r in range(3):
                base = {"pessoa": p, "frase": f, "sessao": 5,
                        "gravacao": "{}_{}_{}".format(p, f, r),
                        "acerto": "1" if r < i else "0", "falha": "0"}
                large.append(base)
                for v in ("soma", "media_por_token", "calibrada_silencio"):
                    forcada.append(dict(base, versao=v, empate="0"))
    _gravar(pasta / "escolha_forcada.csv", forcada)
    _gravar(pasta / "generico_large_v3.csv", large)


@pytest.fixture
def com_personalizado(monkeypatch):
    def aplicar(pessoas):
        lp = _personalizado(pessoas)
        monkeypatch.setattr(A.h1, "linhas_do_personalizado_da_1a",
                            lambda linhas, pess, ch: [l for l in lp if l["pessoa"] in pess])
    return aplicar


def test_a_1c_com_dois_participantes_fica_sem_veredito_e_com_tres_tem(tmp_path,
                                                                    com_personalizado):
    # Campo 22: o mínimo de três participantes vale para o conjunto da 1c.
    for pessoas, tem_p in ((["P1", "P2"], False), (["P1", "P2", "P3"], True)):
        _arquivos_dos_comparados(tmp_path, pessoas)
        com_personalizado(pessoas)
        r = A.h1c_na_analise(pessoas, [], {}, str(tmp_path), list(FRASES))
        assert r["teste_da_parte"]["n"] == len(pessoas)
        # o veredito da 1c é de `decidir_a_h1`; aqui sai só o p de cada versão, ou o motivo
        assert "veredito" not in r["teste_da_parte"] or not tem_p
        assert bool(r["teste_da_parte"]["p_por_versao"]) is tem_p, pessoas
        for bloco in r["por_versao"].values():
            if not tem_p:
                assert "menos que 3" in r["teste_da_parte"]["motivo"]
                assert "teste" not in bloco
                assert bloco["estimativa_95"]["intervalo_95"] is None
                assert not tem_valor_p(bloco)
            else:
                assert bloco["teste"]["p"] == r["teste_da_parte"]["p_por_versao"][
                    [v for v, b in r["por_versao"].items() if b is bloco][0]]


def test_frase_avaliavel_para_nenhum_participante_deixa_a_1c_sem_veredito_e_sem_estimativa(
        tmp_path, com_personalizado):
    pessoas = ["P1", "P2", "P3", "P4"]
    _arquivos_dos_comparados(tmp_path, pessoas)
    com_personalizado(pessoas)
    completa = A.h1c_na_analise(pessoas, [], {}, str(tmp_path), list(FRASES))
    assert set(completa["teste_da_parte"]["p_por_versao"]) == set(A.VERSOES_DA_1C)
    for bloco in completa["por_versao"].values():
        assert bloco["teste"]["p"] is not None
        assert bloco["estimativa_95"]["intervalo_95"] is not None
    r = A.h1c_na_analise(pessoas, [], {}, str(tmp_path), list(FRASES) + ["e"])
    assert r["teste_da_parte"]["veredito"] is None
    assert "'e'" in r["teste_da_parte"]["motivo"]
    for bloco in r["por_versao"].values():
        assert bloco["estimativa_95"]["intervalo_95"] is None
        assert bloco["estimativa_95"]["ganho_medio"] is None
        assert not tem_valor_p(bloco)
        # a regra das doze frases tira o veredito de cada versão antes do teste (campo 20)
        assert bloco["veredito"] is None and bloco["status"] == "sem_veredito"
        assert "'e'" in bloco["motivo"]
        # sem estimativa (campo 20): nem o bloco do teste, nem o ganho do grupo
        assert bloco.get("teste") is None and bloco.get("ganho_observado") is None
        assert bloco["ganho_medio"] is None and bloco["ganho_mediano"] is None
        # os ganhos de cada participante continuam descritos
        assert sorted(bloco["ganho_por_participante"]) == pessoas


def test_com_menos_de_tres_a_1c_fica_sem_o_ganho_do_grupo(tmp_path, com_personalizado):
    pessoas = ["P1", "P2"]
    _arquivos_dos_comparados(tmp_path, pessoas)
    com_personalizado(pessoas)
    r = A.h1c_na_analise(pessoas, [], {}, str(tmp_path), list(FRASES))
    for bloco in r["por_versao"].values():
        assert bloco["ganho_medio"] is None and bloco["ganho_mediano"] is None
        assert "ganho_observado" not in bloco and "teste" not in bloco
        assert sorted(bloco["ganho_por_participante"]) == pessoas


def test_uar_e_empates_da_escolha_forcada_e_do_large_v3_por_participante(tmp_path,
                                                                     com_personalizado):
    """Campo 16: ao lado de cada UAR, o número e a fração de gravações com empate no topo.
    A escolha forçada traz a coluna `empate`; o large-v3 sem a coluna sai sem a contagem,
    com o motivo."""
    pessoas = ["P1", "P2", "P3"]
    _arquivos_dos_comparados(tmp_path, pessoas)
    with open(tmp_path / "escolha_forcada.csv", encoding="utf-8", newline="") as f:
        forcada = list(csv.DictReader(f))
    for l in forcada:     # P3, gravação 2 de cada frase: empate de 2 com a alvo fora
        if l["pessoa"] == "P3" and l["gravacao"].endswith("_2"):
            l.update(empate="1", acerto="0")
    _gravar(tmp_path / "escolha_forcada.csv", forcada)
    com_personalizado(pessoas)
    r = A.h1c_na_analise(pessoas, [], {}, str(tmp_path), list(FRASES))
    for v in A.VERSOES_DA_1C:
        ue = r["por_versao"][v]["uar_e_empates"]
        assert ue["motivo_sem_empates"] == ""
        assert ue["por_participante"]["P3"] == {
            "uar": pytest.approx(2 / 3), "gravacoes": 12, "com_empate_no_topo": 4,
            "fracao_de_empate": pytest.approx(1 / 3)}
        assert ue["por_participante"]["P1"]["com_empate_no_topo"] == 0
    large = A.comparacao_secundaria_large_v3(pessoas, [], {}, str(tmp_path), list(FRASES))
    assert large["uar_e_empates"]["por_participante"]["P2"]["uar"] == pytest.approx(1 / 3)
    assert large["uar_e_empates"]["por_participante"]["P2"]["com_empate_no_topo"] is None
    assert "coluna empate" in large["uar_e_empates"]["motivo_sem_empates"]


@pytest.mark.parametrize("empate,acerto", [("1", "1"), ("0", "1/2"), ("2", "0")])
def test_empate_que_nao_bate_com_o_acerto_e_recusado(tmp_path, empate, acerto):
    _gravar(tmp_path / "x.csv", [{"pessoa": "P1", "frase": "a", "sessao": 5,
                                  "gravacao": "g", "acerto": acerto, "empate": empate}])
    with pytest.raises(ValueError, match="empate|fracionário"):
        A.ler_sistema_por_gravacao(str(tmp_path), "x.csv")


def test_frase_avaliavel_para_nenhum_participante_deixa_o_large_v3_sem_estimativa(
        tmp_path, com_personalizado):
    pessoas = ["P1", "P2", "P3"]
    _arquivos_dos_comparados(tmp_path, pessoas)
    com_personalizado(pessoas)
    completa = A.comparacao_secundaria_large_v3(pessoas, [], {}, str(tmp_path), list(FRASES))
    assert completa["intervalo_95"] is not None
    r = A.comparacao_secundaria_large_v3(pessoas, [], {}, str(tmp_path),
                                         list(FRASES) + ["e"])
    assert r["disponivel"] and r["intervalo_95"] is None and r["ganho_medio"] is None
    assert "'e'" in r["motivo"] and "sem estimativa" in r["motivo"]


# de ponta a ponta

def test_modo_pre_registrado_com_a_1a_sem_veredito_nao_imprime_nem_grava_o_p(tmp_path):
    # Sem o config.yaml ao lado, a lista das doze frases fica indisponível e a 1a, sem
    # veredito; o teste t existiria (cinco elegíveis com ganhos diferentes).
    dados = tmp_path / "dados"
    subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    script = analise_num_repositorio_limpo(tmp_path / "repositorio")
    com_o_commit_da_avaliacao(gravar_insumos(dados), tmp_path / "repositorio")
    r = subprocess.run([sys.executable, str(script), str(dados), str(tmp_path / "r.json")],
                       capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=str(RAIZ)))
    assert r.returncode == 0, r.stderr[-800:]
    j = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert j["h1a"]["estado"] == "sem_veredito" and len(j["h1a"]["participantes_usados"]) == 5
    assert "p unilateral" not in r.stdout and "t = " not in r.stdout
    assert "Wilcoxon" not in r.stdout
    for campo in SEM_P:
        assert campo not in j["h1a"]["teste"]
    assert j["h1a"]["teste"]["intervalo_95"] is not None
    assert j["h1a"]["testes_ao_lado"]["calculado"] is False
    assert not tem_valor_p(j["h1a"]) and not tem_valor_p(j["h1_registrada"])
    assert not tem_valor_p(j["h1b"]) and not tem_valor_p(j["h1c"])


def test_a_regra_das_doze_frases_tira_o_veredito_da_1b_tambem():
    # a 1b usa as frases da 1a (campo 20); com o Holm ela é testada mesmo sem a 1a
    fixas, h1b, h1c = _entradas(GANHOS)
    r = A.sequencia_confirmatoria_da_h1(
        fixas, h1b, h1c, {"h1b_verificacao_dos_dois_metodos": "aprovada"},
        list(FRASES) + ["e"], {})
    for parte in ("1a", "1b"):
        assert r["partes"][parte]["estado"] == "sem_veredito"
        assert "'e'" in r["partes"][parte]["motivo"]
        assert not tem_valor_p(r["partes"][parte])
    assert r["leitura"]["leitura"] == "sem veredito"


def test_elegibilidade_nao_verificada_tira_o_veredito_da_1b_tambem():
    fixas, h1b, h1c = _entradas(GANHOS)
    r = A.sequencia_confirmatoria_da_h1(
        fixas, h1b, h1c, {"h1b_verificacao_dos_dois_metodos": "aprovada"}, list(FRASES), {},
        elegibilidade_verificada=False)
    assert r["partes"]["1b"]["estado"] == "sem_veredito"
    assert "elegibilidade não verificada" in r["partes"]["1b"]["motivo"]


def _dados_com_as_frases_do_config(tmp_path, nome):
    """Dados do gerador com os rótulos f00 a f11 trocados pelos das `frases_alvo` do config.yaml
    do repositório, para que a regra das doze frases passe no modo pré-registrado."""
    import yaml
    dados = tmp_path / nome
    subprocess.run([sys.executable, str(GERADOR), str(dados), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    rotulos = list(yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
                   ["frases_alvo"])
    mapa = {"f{:02d}".format(i): r for i, r in enumerate(rotulos)}
    with open(dados / "acertos.csv", encoding="utf-8", newline="") as f:
        linhas = list(csv.DictReader(f))
    for l in linhas:
        l["frase"] = mapa[l["frase"]]
        l["predito"] = mapa.get(l["predito"], l["predito"])
    with open(dados / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    return dados, sorted({l["pessoa"] for l in linhas})


def test_modo_pre_registrado_sem_treino_por_sessao_para_e_com_ele_da_veredito(tmp_path):
    """Campo 20: a elegibilidade exige as sessões de treino feitas. No modo pré-registrado, sem
    o `treino_por_sessao.csv`, a análise para (código 3, campos 18 e 20); com o arquivo (duas
    gravações válidas de uma frase nas sessões 1 e 2), os mesmos dados dão veredito à 1a e à 1b
    (verificação dos dois métodos aprovada nas chaves congeladas). O motivo
    comum à 1a e à 1b de elegibilidade não verificada fica para os outros modos."""
    script = analise_num_repositorio_limpo(
        tmp_path / "repositorio", (RAIZ / "config.yaml").read_text(encoding="utf-8"))
    partes = {}
    for nome in ("sem_treino", "com_treino"):
        dados, pessoas = _dados_com_as_frases_do_config(tmp_path, nome)
        gravar_insumos(dados, sem=("treino_por_sessao.csv",))
        if nome == "com_treino":
            with open(dados / "treino_por_sessao.csv", "w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["pessoa", "frase", "sessao", "validas"])
                w.writerows([p, "me_ajuda", s, 2] for p in pessoas for s in (1, 2))
        saida = tmp_path / (nome + ".json")
        com_o_commit_da_avaliacao(dados, tmp_path / "repositorio")
        r = subprocess.run([sys.executable, str(script), str(dados), str(saida)],
                           capture_output=True, text=True, timeout=900,
                           env=dict(os.environ, PYTHONPATH=str(RAIZ)))
        if nome == "sem_treino":
            assert r.returncode == 3, (r.returncode, r.stderr[-800:])
            assert "treino_por_sessao.csv" in r.stderr and not saida.exists()
            continue
        assert r.returncode == 0, r.stderr[-800:]
        j = json.loads(saida.read_text(encoding="utf-8"))
        assert j["modo"]["modo"] == "pre_registrado"
        partes[nome] = j["h1_registrada"]["partes"]
    assert "elegibilidade não verificada" in A.motivo_comum_a_1a_e_1b(
        {}, None, elegibilidade_verificada=False)
    assert partes["com_treino"]["1a"]["estado"] in ("sustentada", "nao_sustentada")
    assert partes["com_treino"]["1b"]["estado"] in ("sustentada", "nao_sustentada")
