"""Campos 08, 20, 22 e 23: os números que acompanham o veredito e as fronteiras das sensibilidades.

Ganho negativo é estritamente abaixo de zero; a acurácia do Personalizado é lida contra o acaso
(1/12); a sensibilidade 5 atribui as frases ausentes sem tirar ninguém; a lista de discordâncias usa o
lado de zero do limite inferior, com zero do lado positivo; a 1b com menos de três participantes
não tem estimativa; no modo pré-registrado, a 1b exige o registro dos sorteios. Sintético.
"""
import csv

import numpy as np
import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")

FRASES = ["f{:02d}".format(i) for i in range(1, 13)]
# P1 com seis frases avaliáveis, P2 com cinco, os outros com as doze
FRASES_DE = {"P1": FRASES[:6], "P2": FRASES[:5], "P3": FRASES, "P4": FRASES, "P5": FRASES}
REP = 3


def test_ganho_zero_nao_conta_como_ganho_negativo():
    r = A.ganhos_negativos_e_menor({"P1": 0.1, "P2": 0.0, "P3": -0.05})
    assert r["participantes_com_ganho_negativo"] == 1
    assert r["menor_ganho_individual"] == -0.05


def test_acuracia_do_personalizado_contra_o_acaso_desconta_um_doze_avos():
    por_part = {"P1": {"uar": {"personalizado": 0.5, "generico": 0.25}}}
    r = A.acerto_absoluto_da_1a(por_part, ["P1"])
    assert r["acaso"] == pytest.approx(1 / 12)
    assert r["por_participante"]["P1"]["personalizado_menos_acaso"] == pytest.approx(
        0.5 - 1 / 12)
    assert r["media"]["personalizado_menos_acaso"] == pytest.approx(0.5 - 1 / 12)


def test_discordancia_com_o_limite_inferior_da_principal_igual_a_zero():
    principal = {"intervalo": {"limites": [0.0, 0.3]}}
    tabela = {"3": {"executada": True, "intervalo": {"limites": [-0.01, 0.2]}},
              "6a": {"executada": True, "intervalo": {"limites": [0.05, 0.2]}}}
    assert A.lista_de_discordancias(principal, tabela) == ["3"]


def _gravacoes(p):
    return [(f, "{}_{}_{}".format(p, f, r), r) for f in FRASES_DE[p] for r in range(REP)]


def _linhas():
    linhas = []
    for i, p in enumerate(sorted(FRASES_DE)):
        for j, (f, g, r) in enumerate(_gravacoes(p)):
            base = {"pessoa": p, "grupo": "afi", "sessao": 5, "frase": f, "gravacao": g,
                    "causa": "acertou", "predito": f}
            linhas.append(dict(base, condicao="personalizado",
                               acerto=float((r + j) % (i + 2) != 0)))
            linhas.append(dict(base, condicao="generico", acerto=float((r + j) % 3 == 0)))
    return linhas


def _gravar(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


def _acerto_do_igualado(r, j, s, sem, i, rodadas_diferentes=False):
    """Acerto de um sorteio do igualado; com `rodadas_diferentes`, nas rodadas sem P1, sem P3 e
    sem P5 o igualado acerta tudo, e as médias das rodadas do jackknife se espalham."""
    if rodadas_diferentes and sem and sorted(FRASES_DE).index(sem) % 2 == 0:
        return 1
    return (r + j + s + len(sem) + i) % 3 == 0 and 1 or 0


def _pasta(tmp_path, falha_em_tudo=(), rodadas_diferentes=False):
    """`falha_em_tudo`: participantes com falha do programa em todas as gravações na primeira
    versão da nota (nas outras duas, resultado normal). `rodadas_diferentes`: ver
    `_acerto_do_igualado`."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    ef, ep = [], []
    pessoas = sorted(FRASES_DE)
    K = int(A.CHAVES["h1b_igualado_sorteios"])
    for i, p in enumerate(pessoas):
        for j, (f, g, r) in enumerate(_gravacoes(p)):
            for k, v in enumerate(A.VERSOES_DA_1C):
                falha = p in falha_em_tudo and k == 0
                ef.append({"pessoa": p, "frase": f, "sessao": 5, "gravacao": g,
                           "versao": v, "acerto": 0 if falha else (r + j + i + k) % 2,
                           "empate": 0, "falha": int(falha)})
            for sem in [""] + [q for q in pessoas if q != p]:
                for s in range(1, K + 1):
                    ep.append({"pessoa": p, "versao": "igualado", "sem": sem, "sorteio": s,
                               "frase": f, "sessao": 5, "gravacao": g,
                               "acerto": _acerto_do_igualado(r, j, s, sem, i,
                                                             rodadas_diferentes)})
    _gravar(tmp_path / "escolha_forcada.csv", list(ef[0]), ef)
    _gravar(tmp_path / "entre_pessoas_igualado.csv", list(ep[0]), ep)
    return tmp_path


def test_sensibilidade_5_atribui_as_frases_ausentes_sem_tirar_ninguem_nas_tres_partes(tmp_path):
    """Campo 23, item 5: a frase ausente vale o menor ganho observado; ninguém sai por ter
    poucas frases (a versão "seis ou mais frases" saiu)."""
    partes = {"1a": {"estado": "sustentada", "teste": {}}, "1b": {"estado": "sem_veredito"},
              "1c": {"estado": "nao_testada", "por_versao": {}}}
    s = A.sensibilidades_da_h1(_linhas(), str(_pasta(tmp_path)), sorted(FRASES_DE), partes,
                               dict(A.CHAVES), "em_verificacao")["partes"]
    linhas = [("1a", s["1a"]["linhas"]["5"]), ("1b", s["1b"]["linhas"]["5"])] + [
        ("1c " + v, s["1c"]["por_versao"][v]["linhas"]["5"]) for v in A.VERSOES_DA_1C]
    for parte, linha in linhas:
        assert linha["executada"] is True, (parte, linha)
        assert linha["n"] == len(FRASES_DE), (parte, linha)
    assert "5a" not in s["1a"]["linhas"] and "5c" not in s["1a"]["linhas"]


def test_a_1b_com_dois_participantes_nao_tem_estimativa(tmp_path):
    pasta = _pasta(tmp_path)
    r = A.h1b_na_analise(["P3", "P4"], _linhas(), dict(A.CHAVES), str(pasta),
                         modo="em_verificacao")
    assert r["estado"] == "nao_calculavel" and "teste" not in r
    assert "2 participante(s)" in r["motivo"]
    r3 = A.h1b_na_analise(["P3", "P4", "P5"], _linhas(), dict(A.CHAVES), str(pasta),
                          modo="em_verificacao")
    assert r3["teste"]["intervalo_95"] is not None and np.isfinite(r3["teste"]["ganho_medio"])


def test_no_modo_pre_registrado_a_1b_sem_o_registro_dos_sorteios_para_a_analise(tmp_path):
    """Campo 08 e Protocolo, seção 6: com o entre_pessoas_igualado.csv e sem o
    avaliacao.json e o entre_pessoas_igualado_sorteios.csv, os sorteios não podem ser
    conferidos contra a semente. Isso não é motivo registrado de "sem veredito" (campo 20):
    no modo pré-registrado a análise para; nos outros, a falta só é declarada."""
    pasta = _pasta(tmp_path)
    pessoas = ["P3", "P4", "P5"]
    fora = A.h1b_na_analise(pessoas, _linhas(), dict(A.CHAVES), str(pasta),
                            modo="em_verificacao")
    assert fora["teste"]["intervalo_95"] is not None
    assert fora["procedencia_dos_sorteios"]["conferida"] is False
    with pytest.raises(SystemExit) as parada:
        A.h1b_na_analise(pessoas, _linhas(), dict(A.CHAVES), str(pasta),
                         modo="pre_registrado")
    assert "procedência dos sorteios do igualado não conferida" in str(parada.value.code)
    assert "motivos registrados" in str(parada.value.code)


def test_quem_falha_em_tudo_numa_versao_da_nota_sai_das_linhas_da_1c(tmp_path):
    """Campo 22: a falha de qualquer versão da nota em todas as gravações de teste tira o
    participante da 1c; a tabela única das sensibilidades da 1c segue, nas três versões. A
    linha 5 de cada versão repete a conta feita sem esse participante; a 1a não muda."""
    partes = {"1a": {"estado": "sustentada", "teste": {}}, "1b": {"estado": "nao_testada"},
              "1c": {"estado": "nao_testada", "por_versao": {}}}
    pessoas = sorted(FRASES_DE)
    com = A.sensibilidades_da_h1(_linhas(), str(_pasta(tmp_path / "com", ["P3"])), pessoas,
                                 partes, dict(A.CHAVES), "em_verificacao")["partes"]
    sem = A.sensibilidades_da_h1(
        [l for l in _linhas() if l["pessoa"] != "P3"], str(_pasta(tmp_path / "sem")),
        [p for p in pessoas if p != "P3"], partes, dict(A.CHAVES), "em_verificacao")["partes"]
    assert com["1c"]["fora_por_falha_em_tudo"] == ["P3"]
    assert com["1a"]["fora_por_falha_em_tudo"] == []
    for v in A.VERSOES_DA_1C:
        linha = com["1c"]["por_versao"][v]["linhas"]["5"]
        assert linha["executada"] is True and linha["n"] == 4, (v, linha)
        assert linha["ganho_medio"] == pytest.approx(
            sem["1c"]["por_versao"][v]["linhas"]["5"]["ganho_medio"])
    # na 1a, P3 continua (a escolha forçada não tira ninguém da 1a)
    assert com["1a"]["linhas"]["5"]["n"] == 5


def test_quem_falha_em_tudo_na_outra_versao_do_detector_sai_so_do_item_2(tmp_path):
    """Leitura (campo 22, pela regra das versões da nota da escolha forçada): a falha em todas
    as gravações na outra versão do detector tira o participante só da linha do item 2."""
    pasta = _pasta(tmp_path)
    outra = [{"pessoa": p, "frase": f, "sessao": 5, "gravacao": g,
              "acerto": 0 if p == "P3" else (r + j) % 2, "empate": 0,
              "falha": int(p == "P3"), "causa": "falha_tecnica" if p == "P3" else "acertou"}
             for p in sorted(FRASES_DE) for j, (f, g, r) in enumerate(_gravacoes(p))]
    _gravar(pasta / A.ARQUIVO_DA_OUTRA_VERSAO_DO_VAD, list(outra[0]), outra)
    partes = {"1a": {"estado": "sustentada", "teste": {}}, "1b": {"estado": "nao_testada"},
              "1c": {"estado": "nao_testada", "por_versao": {}}}
    s = A.sensibilidades_da_h1(_linhas(), str(pasta), sorted(FRASES_DE), partes,
                               dict(A.CHAVES), "em_verificacao")["partes"]
    assert s["1a"]["linhas"]["2"]["n"] == 4
    assert s["1a"]["linhas"]["5"]["n"] == 5


def _intervalos(ganho, centro):
    return {"ganho": ganho, "ganho_medio": ganho,
            "intervalo_do_teste": {"nivel": 0.92, "limites": [centro - 0.1, centro + 0.1]},
            "intervalo_95": {"nivel": 0.95, "limites": [centro - 0.12, centro + 0.12]}}


def _tabela_esperada_da_1a(pessoas):
    lp = A.linhas_do_personalizado_da_1a(_linhas(), pessoas, dict(A.CHAVES))
    lg = [l for l in _linhas() if l["condicao"] == "generico"]
    _u, _f, D = A.tabela_por_gravacao(lp, lg, set(pessoas))
    return A.ganho_frases_fixas(A._imputada(D))


def test_discordancias_so_na_parte_com_veredito_e_intervalo_pelo_estado_da_parte(tmp_path):
    """Campo 20: a parte com veredito traz o ganho médio e o intervalo de 92 % de cada
    sensibilidade e a lista das que discordam; a parte sem veredito, só o ganho médio e o
    intervalo de 95 %, sem a lista. As principais têm intervalo nos dois casos."""
    pessoas = sorted(FRASES_DE)
    pasta = _pasta(tmp_path)
    esperado = _tabela_esperada_da_1a(pessoas)
    assert esperado["intervalo_do_teste"]["limites"] != esperado["intervalo_95"]["limites"]
    for estado_1a in ("sustentada", "sem_veredito"):
        partes = {"1a": {"estado": estado_1a, "teste": _intervalos(0.1, 0.1)},
                  "1b": {"estado": "sem_veredito", "teste": _intervalos(0.1, -0.5)},
                  "1c": {"estado": "nao_testada",
                         "por_versao": {v: {"teste": _intervalos(0.1, -0.5)}
                                        for v in A.VERSOES_DA_1C}}}
        s = A.sensibilidades_da_h1(_linhas(), str(pasta), pessoas, partes, dict(A.CHAVES),
                                   "em_verificacao")["partes"]
        assert s["1b"]["principal"]["intervalo"]["nivel"] == 0.95
        assert s["1b"]["discordam"] is None
        for v in A.VERSOES_DA_1C:
            assert s["1c"]["por_versao"][v]["principal"]["intervalo"] is not None
            assert s["1c"]["por_versao"][v]["discordam"] is None
        linha = s["1a"]["linhas"]["5"]
        if estado_1a == "sustentada":
            assert isinstance(s["1a"]["discordam"], list)
            iv = esperado["intervalo_do_teste"]
        else:
            assert s["1a"]["discordam"] is None
            iv = esperado["intervalo_95"]
        assert linha["intervalo"]["nivel"] == iv["nivel"]
        assert linha["intervalo"]["limites"] == pytest.approx(list(iv["limites"]))
        assert linha["ganho_medio"] == pytest.approx(esperado["ganho"])


def _igualado_por_gravacao(sem):
    """{(pessoa, gravação): acerto médio dos K sorteios do igualado} na rodada `sem`, lido do
    mesmo arquivo que `_pasta` grava."""
    K = int(A.CHAVES["h1b_igualado_sorteios"])
    pessoas = sorted(FRASES_DE)
    saida = {}
    for i, p in enumerate(pessoas):
        if p == sem:
            continue
        for j, (_f, g, r) in enumerate(_gravacoes(p)):
            saida[(p, g)] = float(np.mean(
                [_acerto_do_igualado(r, j, s, sem, i, True) for s in range(1, K + 1)]))
    return saida


def _ganhos_imputados(lp, igualado, pessoas):
    """Ganho de cada participante com cada frase ausente no menor ganho observado dele, média
    sobre as doze frases (campo 23, item 5), feito aqui sem as funções do programa."""
    por_celula = {}
    for l in lp:
        if l["pessoa"] in pessoas:
            a, b = por_celula.setdefault((l["pessoa"], l["frase"]), ([], []))
            a.append(float(l["acerto"]))
            b.append(igualado[(l["pessoa"], l["gravacao"])])
    ganhos = {}
    for p in pessoas:
        g = [float(np.mean(a) - np.mean(b)) for (q, _f), (a, b) in por_celula.items() if q == p]
        ganhos[p] = float(np.mean(g + [min(g)] * (len(FRASES) - len(g))))
    return ganhos


def test_item_5_da_1b_refaz_cada_rodada_do_jackknife_com_o_igualado_dela(tmp_path):
    """Campo 23, item 5, na 1b: a atribuição é refeita em cada rodada, a principal e as sem k,
    cada uma com o igualado treinado sem k; a regra dos dois métodos usa as médias dessas
    rodadas. No arquivo, as rodadas sem k diferem da principal."""
    pessoas = sorted(FRASES_DE)
    lp = A.linhas_do_personalizado_da_1a(_linhas(), pessoas, dict(A.CHAVES))
    g = _ganhos_imputados(lp, _igualado_por_gravacao(""), pessoas)
    medias = {k: float(np.mean([v for q, v in _ganhos_imputados(
        lp, _igualado_por_gravacao(k), [q for q in pessoas if q != k]).items()]))
        for k in pessoas}
    medias_da_principal = {k: float(np.mean([g[q] for q in pessoas if q != k]))
                           for k in pessoas}
    esperado = A.teste_da_h1b_dois_metodos(g, medias)
    errado = A.teste_da_h1b_dois_metodos(g, medias_da_principal)
    assert esperado["erro_padrao_usado"] != pytest.approx(errado["erro_padrao_usado"])
    partes = {"1a": {"estado": "sustentada", "teste": {}}, "1b": {"estado": "sem_veredito"},
              "1c": {"estado": "nao_testada", "por_versao": {}}}
    s = A.sensibilidades_da_h1(_linhas(), str(_pasta(tmp_path, rodadas_diferentes=True)),
                               pessoas, partes, dict(A.CHAVES), "em_verificacao")["partes"]
    linha = s["1b"]["linhas"]["5"]
    assert linha["n"] == len(pessoas)
    assert linha["ganho_medio"] == pytest.approx(esperado["ganho_medio"])
    assert linha["erro_padrao"] == pytest.approx(esperado["erro_padrao_usado"])
    assert linha["intervalo"]["limites"] == pytest.approx(
        list(esperado["intervalo_95"]["limites"]))
