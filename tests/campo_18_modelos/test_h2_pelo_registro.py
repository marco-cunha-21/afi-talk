"""A H2 exploratória pelo pré-registro (campos 03, 17, 18 e 20).

- só blocos completos (campos 17 e 20): só as células cujo índice usou as doze
  repetições previstas do bloco, com o mínimo de quatro frases reaplicado;
- critérios alternativos de começo da fala (campos 17 e 20): o índice de cada
  célula trocado pelo do critério, lido de um arquivo por célula;
- a tabela única das sensibilidades, na ordem do campo 20;
- a relação entre participantes só descritiva, sem mínimo inventado (campo 18),
  com os pares lado a lado;
- os nomes da época confirmatória fora da saída (campo 03).

Dados sintéticos (ids ENG...): validam engenharia, não dizem nada sobre AFI.
"""
import numpy as np
import pytest

from analise import analise_do_estudo as an

LF = dict(an.CHAVES, metodo_da_h2="freedman_lane_proporcao",
          replicas_permutacao_h2=199, replicas_bootstrap=20)


def _celulas(seed, n_pessoas=10, n_frases=8, gravacoes=6, beta=-1.0):
    rng = np.random.default_rng(seed)
    cel = []
    for i in range(1, n_pessoas + 1):
        for j in range(n_frases):
            sti = rng.normal()
            logito = 0.5 + beta * sti
            k = rng.binomial(gravacoes, 1 / (1 + np.exp(-logito)))
            cel.append({"pessoa": "ENG%03d" % i, "frase": "F%d" % j,
                        "sti": float(sti), "acertos": int(k),
                        "gravacoes": gravacoes})
    return cel


# só blocos completos

def test_completo_e_o_bloco_com_as_doze_repeticoes():
    cel = _celulas(1)
    rep = {(c["pessoa"], c["frase"]): 12 for c in cel}
    rep[("ENG001", "F0")] = 11
    rep[("ENG002", "F1")] = 6
    del rep[("ENG003", "F2")]
    r = an.h2_sensibilidade_so_blocos_completos(cel, LF, rep)
    assert r["executada"] is True
    incompletas = {(c["pessoa"], c["frase"]): c["repeticoes"]
                   for c in r["celulas_incompletas"]}
    assert incompletas == {("ENG001", "F0"): 11, ("ENG002", "F1"): 6}
    assert [(c["pessoa"], c["frase"]) for c in r["celulas_sem_registro"]] == [
        ("ENG003", "F2")]
    assert r["resultado"]["celulas"] == len(cel) - 3
    # a mesma conta direta, só com as completas
    direto = an.h2_dentro_da_pessoa(
        [c for c in cel if rep.get((c["pessoa"], c["frase"])) == 12], LF)
    assert r["resultado"]["correlacao_parcial"] == pytest.approx(
        direto["correlacao_parcial"], abs=1e-12)


def test_completos_reaplicam_o_minimo_de_quatro_frases():
    cel = _celulas(2)
    rep = {(c["pessoa"], c["frase"]): 12 for c in cel}
    for j in range(5):                       # ENG004 fica com 3 frases completas
        rep[("ENG004", "F%d" % j)] = 9
    r = an.h2_sensibilidade_so_blocos_completos(cel, LF, rep)
    assert "ENG004" in r["fora"]
    assert r["resultado"]["participantes"] == 9


def test_completos_sem_arquivo_saem_nao_executados_com_o_motivo():
    r = an.h2_sensibilidade_so_blocos_completos(_celulas(3), LF, None,
                                                "o arquivo 'x' não existe")
    assert r["executada"] is False and "não existe" in r["motivo"]
    assert "resultado" not in r


@pytest.mark.parametrize("valor", ["13", "5", "11.5"])
def test_repeticoes_fora_de_6_a_12_param(tmp_path, valor):
    arq = an.CHAVES["h2_repeticoes_do_bloco"]
    (tmp_path / arq).write_text("pessoa,frase,valor\nENG001,F0,12\n",
                                encoding="utf-8")
    v, motivo = an.carregar_entradas_da_h2(str(tmp_path), an.CHAVES)[
        "repeticoes_do_bloco"]
    assert v == {("ENG001", "F0"): 12.0} and motivo is None
    (tmp_path / arq).write_text("pessoa,frase,valor\nENG001,F0,{}\n".format(valor),
                                encoding="utf-8")
    with pytest.raises(SystemExit, match="fora do domínio"):
        an.carregar_entradas_da_h2(str(tmp_path), an.CHAVES)


# critério do marco de voz para o começo da fala (campos 17 e 20)

def test_indice_alternativo_troca_o_indice_da_celula():
    cel = _celulas(4)
    rng = np.random.default_rng(40)
    alt = {(c["pessoa"], c["frase"]): float(c["sti"] + rng.normal(0, 0.5))
           for c in cel}
    del alt[("ENG005", "F7")]
    s = an.h2_sensibilidades_de_inicio_da_fala(cel, LF, {"marco_de_voz": (alt, None)})
    assert set(s) == {"marco_de_voz"}
    m = s["marco_de_voz"]
    assert m["executada"] is True
    assert [(c["pessoa"], c["frase"]) for c in m["celulas_sem_indice"]] == [
        ("ENG005", "F7")]
    direto = an.h2_dentro_da_pessoa(
        [dict(c, sti=alt[(c["pessoa"], c["frase"])]) for c in cel
         if (c["pessoa"], c["frase"]) in alt], LF)
    assert m["resultado"]["correlacao_parcial"] == pytest.approx(
        direto["correlacao_parcial"], abs=1e-12)
    principal = an.h2_dentro_da_pessoa(cel, LF)
    assert m["resultado"]["correlacao_parcial"] != principal["correlacao_parcial"]
    s = an.h2_sensibilidades_de_inicio_da_fala(
        cel, LF, {"marco_de_voz": (None, "o arquivo 'y' não existe")})
    assert s["marco_de_voz"]["executada"] is False
    assert "não existe" in s["marco_de_voz"]["motivo"]
    assert "campo 17" in s["marco_de_voz"]["motivo"]


def test_carregar_le_o_indice_do_marco_de_voz(tmp_path):
    for criterio, d in an.INDICES_ALTERNATIVOS_DA_H2.items():
        (tmp_path / an.CHAVES[d["chave"]]).write_text(
            "pessoa,frase,valor\nENG001,F0,0.25\n", encoding="utf-8")
    e = an.carregar_entradas_da_h2(str(tmp_path), an.CHAVES)
    assert set(e["indices_alternativos"]) == {"marco_de_voz"}
    v, motivo = e["indices_alternativos"]["marco_de_voz"]
    assert v == {("ENG001", "F0"): 0.25} and motivo is None


# tabela única, na ordem do campo 20

def _linhas_e_por_part(seed, n_pessoas, n_frases=8, gravacoes=6):
    rng = np.random.default_rng(seed)
    linhas, por_part = [], {}
    for i in range(n_pessoas):
        p = "ENG%03d" % (i + 1)
        por_part[p] = {"uar": {"personalizado": float(rng.random()),
                               "generico": float(rng.random())},
                       "ganho_contra_o_generico": float(rng.normal())}
        for j in range(n_frases):
            sti = float(rng.normal())
            for g in range(gravacoes):
                linhas.append({"pessoa": p, "frase": "F%d" % j,
                               "condicao": "personalizado", "sessao": "5",
                               "acerto": int(rng.random() < 0.6), "sti": sti,
                               "causa": None, "gravacao": "%s-%d-%d" % (p, j, g)})
    return linhas, por_part


def test_tabela_na_ordem_do_registro_e_igual_aos_blocos():
    linhas, pp = _linhas_e_por_part(5, 9)
    celulas = {(l["pessoa"], l["frase"]) for l in linhas}
    entradas = {
        "covariaveis": {"sessao_do_bloco": {c: 3.0 + (int(c[1][1:]) % 2) for c in celulas}},
        "ausentes": {},
        "repeticoes_do_bloco": ({c: 12 for c in celulas}, None),
        "indices_alternativos": {"marco_de_voz": (None, "ausente")},
    }
    r = an.h2(linhas, pp, LF, entradas=entradas)
    linhas_t = r["tabela_das_sensibilidades"]["linhas"]
    # campo 20: três sensibilidades, nesta ordem
    assert [l["sensibilidade"] for l in linhas_t] == [
        "covariável: sessão do bloco (3 ou 4)", "só blocos completos",
        "começo da fala: critério do marco de voz"]
    assert "sensibilidades_de_escala_e_minimo" not in r
    por = {l["sensibilidade"]: l for l in linhas_t}
    assert por["só blocos completos"]["p"] == r["so_blocos_completos"]["resultado"]["p"]
    sessao = por["covariável: sessão do bloco (3 ou 4)"]
    assert sessao["executada"] is True
    assert (sessao["correlacao_parcial"] == r["sensibilidades_da_principal"][
        "sessao_do_bloco"]["resultado"]["correlacao_parcial"])
    marco = por["começo da fala: critério do marco de voz"]
    assert marco["executada"] is False and marco["motivo"]
    # todas completas: a sensibilidade coincide com a principal
    assert r["so_blocos_completos"]["resultado"]["correlacao_parcial"] == pytest.approx(
        r["principal"]["correlacao_parcial"], abs=1e-12)


# relação entre participantes e nomes

def test_entre_participantes_sem_minimo_de_quatro_e_com_os_pares():
    linhas, pp = _linhas_e_por_part(6, 3)
    r = an.h2(linhas, pp, LF)["entre_participantes"]
    assert r["n"] == 3 and r["rho"] is not None
    assert set(r["pares_por_participante"]) == set(pp)
    for p, par in r["pares_por_participante"].items():
        assert par["uar_personalizado"] == pp[p]["uar"]["personalizado"]
    assert "sem teste" in r["papel"] and "p" not in r


def test_com_um_participante_os_pares_saem_e_a_correlacao_nao():
    linhas, pp = _linhas_e_por_part(7, 1)
    r = an.h2(linhas, pp, LF)["entre_participantes"]
    assert r["rho"] is None and "menos de dois" in r["motivo"]
    assert list(r["pares_por_participante"]) == ["ENG001"]


def test_a_saida_nao_usa_os_nomes_da_epoca_confirmatoria():
    linhas, pp = _linhas_e_por_part(8, 9)
    r = an.h2(linhas, pp, LF)
    texto = repr(r).lower()
    assert "decisora" not in texto and "persisten" not in texto
    assert "principal" in r and "exploratória" in r["principal"]["papel"]
    assert "não entra nos testes da hipótese 1" in r["principal"]["papel"]


# ponta a ponta: o `main` lê os arquivos por célula

def test_main_le_o_arquivo_por_celula_e_declara_os_ausentes(tmp_path):
    import csv
    import json
    import os
    import pathlib
    import subprocess
    import sys
    raiz = pathlib.Path(__file__).resolve().parents[2]
    d = tmp_path / "banco"
    d.mkdir()
    r = subprocess.run([sys.executable, str(raiz / "scripts" / "gerar_dados_sinteticos.py"),
                        str(d), "--cenario", "heterogeneo_010", "--semente", "20260921"],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    with open(d / "acertos.csv", encoding="utf-8") as f:
        celulas = sorted({(l["pessoa"], l["frase"]) for l in csv.DictReader(f)
                          if (l.get("sti") or "").strip()})
    assert celulas
    with open(d / an.CHAVES["sensibilidade_h2_sessao_do_bloco"], "w", encoding="utf-8") as f:
        f.write("pessoa,frase,valor\n")
        for i, (p, fr) in enumerate(celulas):
            f.write("{},{},{}\n".format(p, fr, 3 + i % 2))
    destino = tmp_path / "r.json"
    env = dict(os.environ, PYTHONPATH=str(raiz))
    r = subprocess.run([sys.executable, str(raiz / "analise" / "analise_do_estudo.py"),
                        str(d), str(destino), "--modo", "exploratorio"],
                       capture_output=True, text=True, timeout=900, env=env)
    assert r.returncode == 0, r.stderr[-800:]
    j = json.load(open(destino, encoding="utf-8"))
    sens = j["h2"]["sensibilidades_da_principal"]
    assert sens["sessao_do_bloco"]["executada"] is True
    assert sens["sessao_do_bloco"]["celulas_com_covariavel"] > 0
    assert set(sens) == {"sessao_do_bloco"}
    assert j["h2"]["so_blocos_completos"]["executada"] is False
    assert "não existe no diretório de dados" in j["h2"]["so_blocos_completos"]["motivo"]
    assert len(j["h2"]["tabela_das_sensibilidades"]["linhas"]) == 3
    assert "decisora" not in json.dumps(j["h2"])


