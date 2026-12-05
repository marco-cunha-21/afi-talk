"""Regras do pré-registro na análise (campos 18, 20 e 22). Sintético.

Cada teste prende uma regra que uma implementação diferente quebraria.
"""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "analise_carregada", RAIZ / "analise" / "analise_do_estudo.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


def _gravar(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


def _personalizado(pessoas, frases=("a", "b", "c", "d"), rep=3, acerto="1"):
    return [{"pessoa": p, "frase": f, "sessao": 5, "gravacao": "{}_{}_{}".format(p, f, r),
             "acerto": acerto, "condicao": "personalizado"}
            for p in pessoas for f in frases for r in range(rep)]


# estado da verificação

@pytest.mark.parametrize("valor,esperado", [
    ("pendente", ("pendente", "")), ("aprovada", ("aprovada", "")),
    ("reprovada: celula N3 acima de 4%", ("reprovada", "celula N3 acima de 4%"))])
def test_estado_da_verificacao(valor, esperado):
    assert A.estado_da_verificacao_dos_dois_metodos(
        {"h1b_verificacao_dos_dois_metodos": valor}) == esperado


def test_reprovada_sem_motivo_e_valor_estranho_sao_recusados():
    for v in ("reprovada", "talvez"):
        with pytest.raises(ValueError):
            A.estado_da_verificacao_dos_dois_metodos({"h1b_verificacao_dos_dois_metodos": v})


# só descrição: sem p, sem t, sem IC 92 %; fica o IC 95 % com o maior EP ─

def test_so_descricao_tira_p_e_o_intervalo_do_teste_e_mantem_o_de_95():
    ganhos = {"P1": .3, "P2": .1, "P3": .2, "P4": .25}
    medias = {"P1": .18, "P2": .25, "P3": .21, "P4": .2}
    t = A.teste_da_h1b_dois_metodos(ganhos, medias)
    assert t["p"] is not None and t["intervalo_do_teste"] is not None
    d = A.so_descricao(t)
    for campo in ("p", "t", "intervalo_do_teste", "passou", "rejeita_jackknife"):
        assert campo not in d
    assert "p" not in d["nadeau_bengio"] and "p" not in d["jackknife"]
    assert d["intervalo_95"] == t["intervalo_95"]
    # o IC 95 % usa o maior dos dois erros-padrão
    ep = max(t["nadeau_bengio"]["erro_padrao_corrigido"], t["jackknife"]["erro_padrao"])
    assert d["erro_padrao_usado"] == pytest.approx(ep)


# tabela contra o Personalizado: falha total tira a pessoa; parcial é erro ─

def _sistema(pessoas, frases=("a", "b", "c", "d"), rep=3, acerto=0.0, falha=False,
             versao=""):
    return [{"pessoa": p, "frase": f, "sessao": 5, "gravacao": "{}_{}_{}".format(p, f, r),
             "acerto": acerto, "falha": falha, "versao": versao}
            for p in pessoas for f in frases for r in range(rep)]


def test_falha_total_tira_o_participante_e_falha_parcial_conta_como_erro():
    lp = _personalizado(["P1", "P2"])
    ls = _sistema(["P1"], falha=True) + _sistema(["P2"])
    # P2: uma gravação com falha (erro) e as outras acertam
    for l in ls:
        if l["pessoa"] == "P2":
            l["acerto"] = 1.0
    ls[-1]["falha"], ls[-1]["acerto"] = True, 0.0
    usados, _f, D, fora = A.tabela_contra_o_personalizado(lp, ls, {"P1", "P2"}, "x")
    assert usados == ["P2"] and "P1" in fora
    # P2: a frase da gravação com falha tem ganho 1/3 (a falha conta como erro)
    assert np.nansum(D[0]) == pytest.approx(1 / 3)


def test_falha_em_todas_menos_uma_ainda_conta_como_erro():
    """Campo 22: só a falha em todas as gravações tira o participante; com uma gravação sem
    falha, ele fica, e as falhas contam como erro."""
    lp = _personalizado(["P1"])
    ls = _sistema(["P1"], falha=True)
    ls[0]["falha"], ls[0]["acerto"] = False, 1.0
    usados, _f, _D, fora = A.tabela_contra_o_personalizado(lp, ls, {"P1"}, "x")
    assert usados == ["P1"] and fora == {}


def test_gravacao_da_1a_sem_linha_do_sistema_e_recusada():
    lp = _personalizado(["P1"])
    ls = _sistema(["P1"])[:-1]
    with pytest.raises(ValueError, match="sem linha"):
        A.tabela_contra_o_personalizado(lp, ls, {"P1"}, "x")


# estimativa sem p

def test_estimativa_com_95_nao_tem_p_e_usa_t_com_n_menos_1():
    e = A.estimativa_com_95({"P1": .1, "P2": .3, "P3": .2})
    assert "p" not in e and e["sem_valor_p"] is True
    from scipy import stats
    q = stats.t.ppf(.975, 2)
    ep = np.std([.1, .3, .2], ddof=1) / np.sqrt(3)
    assert e["intervalo_95"]["limites"][0] == pytest.approx(.2 - q * ep)


# 1a: a regra das doze frases

def test_1a_sem_veredito_com_frase_registrada_sem_nenhum_elegivel():
    fixas = {"n_participantes": 5, "veredito": True, "motivo": "",
             "frases_no_grupo": ["a", "b", "c"]}
    t = A._teste_da_1a(fixas, ["a", "b", "c", "d"])
    assert t["veredito"] is None and "'d'" in t["motivo"]
    assert A._teste_da_1a(fixas, ["a", "b", "c"])["veredito"] is True
    assert A._teste_da_1a(fixas, None)["veredito"] is None
    assert A._teste_da_1a(fixas, ["a", "b", "c"], elegibilidade_verificada=False)[
        "veredito"] is None


def test_frases_registradas_vem_do_config_e_so_caem_para_os_dados_fora_do_pre_registrado():
    cfg = {"frases_alvo": {"a": "x", "b": "y"}}
    linhas = [{"frase": "a"}, {"frase": "b"}]
    assert A.frases_registradas_para_a_1a(cfg, linhas, "pre_registrado")[0] == ["a", "b"]
    sint = [{"frase": "f00"}]
    assert A.frases_registradas_para_a_1a(cfg, sint, "pre_registrado")[0] is None
    assert A.frases_registradas_para_a_1a(cfg, sint, "em_verificacao")[0] == ["f00"]


# 1b: motivos de sem veredito

def test_1b_sem_veredito_com_verificacao_pendente_ou_igualado_faltando():
    h1b = {"participantes_usados": ["P1", "P2", "P3"], "teste": {"status": "calculado",
                                                                 "passou": True}}
    assert A._teste_da_1b(h1b, ["P1", "P2", "P3"], ("aprovada", ""))["veredito"] is True
    assert A._teste_da_1b(h1b, ["P1", "P2", "P3"], ("pendente", ""))["veredito"] is None
    falta = A._teste_da_1b(h1b, ["P1", "P2", "P3", "P4"], ("aprovada", ""))
    assert falta["veredito"] is None and "P4" in falta["motivo"]


# a composição: a 1b sem a 1a sai sem p

VERSOES = ("soma", "media_por_token", "calibrada_silencio")


def _h1c(p=.01, n=4):
    return {"teste_da_parte": {"veredito": p <= .04, "n": n, "motivo": "",
                               "p_por_versao": {v: p for v in VERSOES}},
            "por_versao": {v: {"teste": {"p": p, "t": 3.0, "intervalo_do_teste": {}}}
                           for v in VERSOES}}


def test_composicao_com_a_1a_nao_sustentada_a_1b_tem_veredito_pelo_holm():
    ganhos = {"P1": .3, "P2": .1, "P3": .2, "P4": .25}
    teste = A.teste_da_h1b_dois_metodos(ganhos, {"P1": .18, "P2": .25, "P3": .21,
                                                 "P4": .2})
    fixas = {"n_participantes": 4, "veredito": False, "motivo": "", "teste": {"p": .3},
             "participantes_usados": list(ganhos), "frases_no_grupo": ["a"],
             "ganho_por_participante": ganhos}
    h1b = {"participantes_usados": list(ganhos), "teste": teste,
           "ganho_por_participante": ganhos}
    chaves = {"h1b_verificacao_dos_dois_metodos": "aprovada"}
    r = A.sequencia_confirmatoria_da_h1(fixas, h1b, _h1c(), chaves, ["a"], {})
    esperado = "sustentada" if teste["p"] <= .02 else "nao_sustentada"
    assert r["partes"]["1b"]["estado"] == esperado
    assert r["partes"]["1b"]["papel_na_h1"] == "veredito"
    assert r["partes"]["1b"]["teste"]["p"] == teste["p"]
    assert r["partes"]["1a"]["estado"] == "nao_sustentada"
    assert r["partes"]["1c"]["estado"] == "nao_testada"
    for v in VERSOES:
        assert "p" not in r["partes"]["1c"]["por_versao"][v]["teste"]
    assert r["partes"]["1a"]["participantes_com_ganho_negativo"] == 0
    assert r["partes"]["1a"]["menor_ganho_individual"] == pytest.approx(.1)


def test_composicao_com_1b_reprovada_deixa_a_1b_sem_veredito_e_a_1a_sozinha_a_4pct():
    ganhos = {"P1": .3, "P2": .1, "P3": .2}
    fixas = {"n_participantes": 3, "veredito": True, "motivo": "", "teste": {"p": .03},
             "participantes_usados": list(ganhos), "frases_no_grupo": ["a"],
             "ganho_por_participante": ganhos}
    h1b = {"participantes_usados": list(ganhos), "teste": {"status": "calculado",
                                                           "passou": True, "p": .01}}
    chaves = {"h1b_verificacao_dos_dois_metodos": "reprovada: taxa acima de 5% em N3"}
    r = A.sequencia_confirmatoria_da_h1(fixas, h1b, _h1c(n=3), chaves, ["a"], {})
    assert r["partes"]["1b"]["estado"] == "sem_veredito"
    assert "reprovou" in r["partes"]["1b"]["motivo"]
    assert "p" not in r["partes"]["1b"]["teste"]
    # p = 3 %: sozinha a 4 % a 1a é sustentada (no Holm com as duas, precisaria de 2 %)
    assert r["partes"]["1a"]["estado"] == "sustentada"
    assert r["partes"]["1a"]["nivel_do_teste"] == .04
    assert r["partes"]["1c"]["estado"] == "nao_testada"
    assert r["leitura"]["leitura"] == "sustentada em parte, contra o Genérico"


# 1c pelo arquivo: as três versões da nota, com os mesmos participantes

def _escolha_forcada(tmp_path, pessoas, versoes, acerto_de):
    linhas = []
    for v in versoes:
        for p in pessoas:
            for f in ("a", "b", "c", "d"):
                for r in range(3):
                    a = acerto_de(v, p, f, r)
                    linhas.append({"pessoa": p, "frase": f, "sessao": 5,
                                   "gravacao": "{}_{}_{}".format(p, f, r), "versao": v,
                                   "acerto": a, "empate": "0",
                                   "falha": "1" if a == "F" else "0"})
    for l in linhas:
        if l["acerto"] == "F":
            l["acerto"] = "0"
    _gravar(tmp_path / "escolha_forcada.csv", list(linhas[0]), linhas)


def test_h1c_usa_as_tres_versoes_e_tira_quem_falhou_em_tudo_numa_delas(tmp_path,
                                                                        monkeypatch):
    pessoas = ["P1", "P2", "P3", "P4", "P5"]
    erros = {"P1": 0, "P2": 0, "P3": 1, "P4": 2, "P5": 2}

    def acerto(v, p, f, r):
        if v == "media_por_token" and p == "P4":
            return "F"
        if v == "soma" and p == "P1":
            return "F"
        return "0" if r <= erros[p] + (v == "calibrada_silencio") else "1"
    _escolha_forcada(tmp_path, pessoas, VERSOES, acerto)
    lp = _personalizado(pessoas)
    monkeypatch.setattr(A.h1, "linhas_do_personalizado_da_1a",
                        lambda linhas, pess, ch, vf=None: [l for l in lp if l["pessoa"] in pess])
    r = A.h1c_na_analise(pessoas, [], {}, str(tmp_path))
    # quem falhou em todas as gravações de uma versão sai da 1c inteira (campo 20)
    assert r["participantes_usados"] == ["P2", "P3", "P5"]
    assert "soma" in r["fora_e_por_que"]["P1"] and "media_por_token" in r["fora_e_por_que"]["P4"]
    assert r["teste_da_parte"]["n"] == 3
    for v in VERSOES:
        assert sorted(r["por_versao"][v]["ganho_por_participante"]) == ["P2", "P3", "P5"]
    ps = r["teste_da_parte"]["p_por_versao"]
    assert set(ps) == set(VERSOES)
    assert all(ps[v] == r["por_versao"][v]["teste"]["p"] for v in VERSOES)
    # o veredito é só de `decidir_a_h1` (pelo maior dos três p); o teste da parte não traz um
    assert "veredito" not in r["teste_da_parte"]


def test_h1c_sem_arquivo_fica_sem_veredito_com_motivo(tmp_path):
    r = A.h1c_na_analise(["P1"], [], {}, str(tmp_path))
    assert r["teste_da_parte"]["veredito"] is None
    assert "escolha forçada sem resultado" in r["teste_da_parte"]["motivo"]


def test_large_v3_sai_sem_p(tmp_path, monkeypatch):
    pessoas = ["P1", "P2", "P3"]
    ls = []
    for i, p in enumerate(pessoas):
        for f in ("a", "b", "c", "d"):
            for r in range(3):
                ls.append({"pessoa": p, "frase": f, "sessao": 5,
                           "gravacao": "{}_{}_{}".format(p, f, r),
                           "acerto": "1" if r < i else "0", "falha": "0"})
    _gravar(tmp_path / "generico_large_v3.csv", list(ls[0]), ls)
    lp = _personalizado(pessoas)
    monkeypatch.setattr(A.h1, "linhas_do_personalizado_da_1a",
                        lambda linhas, pess, ch, vf=None: [l for l in lp if l["pessoa"] in pess])
    r = A.comparacao_secundaria_large_v3(pessoas, [], {}, str(tmp_path))
    assert r["disponivel"] and "p" not in r and r["intervalo_95"] is not None
    assert r["ganho_medio"] == pytest.approx(np.mean([1, 2 / 3, 1 / 3]))


# elegibilidade e frase avaliável

def _linha(p, s, f, g, cond="personalizado", causa="acertou"):
    return {"pessoa": p, "grupo": "afi", "sessao": s, "frase": f, "condicao": cond,
            "acerto": 1.0, "gravacao": g, "causa": causa, "predito": f}


def test_elegivel_exige_teste_na_sessao_5_e_na_6_e_treino_feito():
    ch = dict(A.CHAVES)
    linhas = []
    for p, sessoes in (("P1", (5, 6)), ("P2", (5, 5)), ("P3", (5, 6))):
        for k, s in enumerate(sessoes):
            for f in "abcd":
                for r in range(3):
                    for cond in ("personalizado", "generico", "entre_pessoas"):
                        linhas.append(_linha(p, s, f, "{}{}{}{}".format(p, k, f, r), cond))
    treino = {"P1": {1: 4, 2: 4}, "P2": {1: 4, 2: 4}, "P3": {1: 4, 2: 1}}
    prim, _sens, mot = A.elegiveis(linhas, ch, treino)
    assert prim == ["P1"]
    assert "5, 6" in mot["P2"] or "[6]" in mot["P2"]
    assert "[2]" in mot["P3"]


def test_frase_avaliavel_nao_depende_do_treino():
    ch = dict(A.CHAVES)
    linhas = [_linha("P1", 5, "a", "g{}".format(r)) for r in range(3)]
    assert A.frases_avaliaveis(linhas, ch)["P1"] == {"a"}
    # duas gravações de teste não bastam, qualquer que seja o treino
    assert A.frases_avaliaveis(linhas[:2], ch)["P1"] == set()


# tabela das sensibilidades (campos 20 e 23)

def _par(pessoas, frases="abcd", rep=3, acerto_p=1.0, acerto_g=0.0):
    lp, lg = [], []
    for p in pessoas:
        for f in frases:
            for r in range(rep):
                g = "{}_{}_{}".format(p, f, r)
                lp.append({"pessoa": p, "frase": f, "gravacao": g, "acerto": acerto_p})
                lg.append({"pessoa": p, "frase": f, "gravacao": g, "acerto": acerto_g})
    return lp, lg


def test_frase_avaliavel_e_minimo_de_frases_sao_reaplicados_depois_do_filtro():
    lp, lg = _par(["P1", "P2"], frases="abcde")
    fica = lambda l: not (l["pessoa"] == "P2" and l["frase"] in "ab" and
                          l["gravacao"].endswith("_0"))
    u, fr, D = A.tabela_por_gravacao(lp, lg, {"P1", "P2"}, fica=fica)
    # P2 perde a frase a e a b (2 gravações cada < 3) e fica com 3 frases: sai
    assert u == ["P1"]


def test_atribuicao_das_frases_ausentes_sobre_as_doze():
    """Campo 23, item 5: cada frase ausente no menor ganho observado do participante, média
    sobre as doze (a versão com ganho zero saiu)."""
    D = np.array([[0.2, -0.1, np.nan, np.nan]])
    menor = A._imputada(D)
    assert menor.shape[1] == 12
    assert np.mean(menor) == pytest.approx((0.2 - 0.1 + 10 * -0.1) / 12)


def test_lista_de_discordancias_pelo_lado_do_limite_inferior():
    principal = {"intervalo": {"limites": [0.01, 0.3]}}
    tabela = {"3": {"executada": True, "intervalo": {"limites": [-0.02, 0.2]}},
              "5": {"executada": True, "intervalo": {"limites": [0.0, 0.2]}},
              "6": {"executada": False}}
    assert A.lista_de_discordancias(principal, tabela) == ["3"]
    negativo = {"intervalo": {"limites": [-0.05, 0.3]}}
    assert A.lista_de_discordancias(negativo, tabela) == ["5"]


def test_credito_do_acaso_e_um_doze_avos():
    assert A.CREDITO_DO_ACASO == pytest.approx(1 / 12)
    assert A.ler_acerto(A.CREDITO_DO_ACASO) == pytest.approx(1 / 12)


def test_ordem_registrada_das_sensibilidades():
    """Campo 20: as sensibilidades da hipótese 1 são os itens 2 a 7 do campo 23."""
    itens = [i for i, _n in A.ORDEM_DAS_SENSIBILIDADES_DA_H1]
    assert itens == ["2", "3", "4", "5", "6", "7"]


def test_categorias_individuais():
    def bloco(centro, wald, escore, dif):
        return {"personalizado_x_generico": {
            "dif": dif, "ic": escore,
            "ic_por_metodo": {"wald_gl_efetivos": wald, "escore_somado": escore},
            "wald_gl_efetivos_detalhe": {"centro": centro, "ic": wald}}}
    # o escore somado e o dif por gravação apontam o contrário do Wald de
    # propósito: a categoria e o ganho têm de vir do Wald (campo 18)
    pp = {"P1": bloco(.3, [.1, .5], [-.2, .2], -.1),
          "P2": bloco(.1, [-.1, .3], [.05, .4], .2),
          "P3": bloco(-.3, [-.5, -.1], [-.2, .3], .05)}
    c = A.categorias_individuais(pp, ["P1", "P2", "P3"])["por_participante"]
    assert c["P1"]["categoria"] == "vantagem nestas sessões" and not c["P1"]["piora"]
    assert c["P1"]["ganho"] == .3 and c["P1"]["intervalo_95"] == [.1, .5]
    assert c["P2"]["categoria"] == "diferença não estabelecida"
    assert c["P3"]["categoria"] == "desvantagem nestas sessões" and c["P3"]["piora"]


def test_categorias_individuais_sem_wald_fica_sem_intervalo():
    pp = {"P1": {"personalizado_x_generico": {"dif": .3, "ic": [.1, .5],
                                              "ic_por_metodo": {"wald_gl_efetivos": None}}}}
    c = A.categorias_individuais(pp, ["P1"])["por_participante"]
    assert c["P1"]["categoria"] == "sem intervalo" and c["P1"]["ganho"] is None


def test_permutacao_de_sinais_monte_carlo_acima_de_vinte_com_mais_um():
    d = np.linspace(-0.05, 0.3, 21)
    r = A.permutacao_de_sinais(d)
    assert not r["exato"]
    rng = np.random.default_rng(20260921)
    sinais = rng.choice([-1, 1], size=(10000, 21))
    b = int(((sinais * np.abs(d)).mean(axis=1) >= d.mean() - 1e-14).sum())
    assert r["p"] == pytest.approx((1 + b) / 10001)
    # até vinte, exato: fração das 2^N atribuições
    r3 = A.permutacao_de_sinais([0.1, 0.2, 0.3])
    assert r3["exato"] and r3["p"] == pytest.approx(1 / 8)


def test_servico_no_item_14_so_em_agregado_sem_teste_e_sem_extensao(tmp_path):
    """Campo 23, item 14, e campo 16: o serviço entra só com o número de participantes por
    categoria, sem média, sem código de participante, sem estratos e sem teste; a categoria com
    menos de três participantes sai sem n, e a menor das outras também (supressão
    complementar); os vereditos não se estendem a outros serviços
    (campo 03)."""
    _gravar(tmp_path / "servico_por_participante.csv", ["pessoa", "servico"],
            [{"pessoa": p, "servico": s} for p, s in
             (("P1", "S1"), ("P2", "S2"), ("P3", "S2"), ("P4", "S2"))])
    pp = {p: {"ganho_contra_o_generico": g}
          for p, g in (("P1", .1), ("P2", .2), ("P3", .3), ("P4", .4))}
    grupos = {p: "afi" for p in pp}
    r = A.servico_plataforma_e_local(str(tmp_path), list(pp), grupos)
    cat = r["servico"]["por_categoria"]["afi"]
    assert r["servico"]["registrado"] is True
    assert cat["S1"] == {"suprimida": True}
    assert cat["S2"] == {"suprimida": True}
    texto = str(r)
    for p in pp:
        assert "'{}'".format(p) not in texto
    assert "extensao" not in texto and "'por_participante'" not in texto
    sem = A.servico_plataforma_e_local(str(tmp_path / "x"), list(pp), grupos)
    assert sem["servico"]["registrado"] is False


def test_1c_e_secundaria_sem_estimativa_com_menos_de_tres_ou_sem_variacao():
    e = A.sem_estimativa_se_faltar(A.estimativa_com_95({"P1": .1, "P2": .2}), 2)
    assert e["ganho_medio"] is None and e["intervalo_95"] is None
    e = A.sem_estimativa_se_faltar(A.estimativa_com_95({"P1": .1, "P2": .1, "P3": .1}), 3)
    assert e["ganho_medio"] is None and "variação" in e["motivo"]
    e = A.sem_estimativa_se_faltar(A.estimativa_com_95({"P1": .1, "P2": .2, "P3": .4}), 3)
    assert e["ganho_medio"] == pytest.approx(0.7 / 3)


def test_1c_descritiva_nao_diz_sustentada():
    bloco = {"veredito": True, "resultado": "sustentada", "status": "passou",
             "teste": {"p": .01, "intervalo_do_teste": {}, "intervalo_95": {"x": 1}},
             "ganho_por_participante": {"P1": .2}}
    d = A.sem_rotulo_de_veredito(bloco)
    assert "veredito" not in d and "resultado" not in d and "status" not in d
    assert "p" not in d["teste"] and d["teste"]["intervalo_95"] == {"x": 1}
