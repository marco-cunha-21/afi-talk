"""A H1a com as frases fixas: peso igual por frase, t entre participantes, gl = N - 1.

Fixa o comportamento de `analise_do_estudo.ganho_frases_fixas` e `h1a_frases_fixas`:
  · o t, o gl, o p unilateral e o intervalo batem com `scipy.stats`;
  · no grupo, o intervalo do teste é o bilateral de 92% (alfa de 4%, decisão de
  · o ganho de cada participante é a média simples das frases (a diferença de
    UAR), não a média por gravação;
  · unilateral no sentido da hipótese (ganho > 0);
  · menos de 3 elegíveis (N = 0, 1 ou 2) saem "sem veredito", com um status
    só e só a descrição; variância zero e participante sem o contraste saem
    com o motivo, e nenhum deles vira "não sustentada";
  · frase ausente: a média usa as frases que o participante tem, e a ausência é
    listada.

Dados sintéticos (tabelas e acertos plantados, sem áudio): validam engenharia,
não dizem nada sobre AFI.
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

from analise import analise_do_estudo as A

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
import gerador_com_efeito_conhecido as E  # noqa: E402

BLOCO = "personalizado_x_generico"
# o N mínimo para veredito e o nível vêm do script (constantes), não do teste
N_MIN = A.N_MINIMO_DA_H1
ALFA = A.ALFA_DA_H1A


def _tabela(rng, N=7, F=12, efeito=0.06):
    return (efeito + rng.normal(0, 0.08, (N, 1)) + rng.normal(0, 0.05, (1, F))
            + rng.normal(0, 0.15, (N, F)))


def _por_part(deltas, gravacoes=None):
    """{pessoa: bloco do contraste} a partir de {pessoa: {frase: delta}}."""
    saida = {}
    for p, d in deltas.items():
        g = (gravacoes or {}).get(p) or {f: 6 for f in d}
        saida[p] = {BLOCO: {"delta_por_frase": dict(d), "gravacoes_por_frase": dict(g)}}
    return saida


# 1 · O teste bate com o t de uma amostra do scipy

def test_bate_com_ttest_1samp_unilateral_e_gl_n_menos_1():
    rng = np.random.default_rng(11)
    D = _tabela(rng)
    ganhos = D.mean(axis=1)
    ref = stats.ttest_1samp(ganhos, 0.0, alternative="greater")
    r = A.ganho_frases_fixas(D)
    assert r["n_participantes"] == 7
    assert r["gl"] == 6
    assert r["ganho"] == pytest.approx(ganhos.mean(), abs=1e-12)
    assert r["dp"] == pytest.approx(ganhos.std(ddof=1), abs=1e-12)
    assert r["t"] == pytest.approx(ref.statistic, rel=1e-10)
    assert r["p"] == pytest.approx(ref.pvalue, rel=1e-10)
    ep = ganhos.std(ddof=1) / np.sqrt(7)
    assert ALFA == 0.04
    lo, hi = stats.t.interval(0.92, 6, loc=ganhos.mean(), scale=ep)
    it = r["intervalo_do_teste"]
    assert it["nivel"] == pytest.approx(0.92)
    assert it["limites"] == pytest.approx([lo, hi], rel=1e-10)
    # o limite inferior do intervalo de 92% é o limite unilateral de 96%
    assert it["limites"][0] == pytest.approx(
        ganhos.mean() - stats.t.ppf(1 - ALFA, 6) * ep, rel=1e-10)
    assert it["rotulo"] == ("intervalo de 92% (limite inferior unilateral de 96%); relatado "
                            "sem ajuste, não decide")
    # nem o bilateral de 96% nem um limite unilateral à parte; o de 95% sai só
    # como `intervalo_95`, rotulado como não decidindo
    assert "ic95" not in r and "ic_inferior" not in r
    assert set(k for k in r if k.startswith("intervalo")) == {"intervalo_do_teste",
                                                             "intervalo_95"}
    assert r["intervalo_95"]["limites"] == pytest.approx(
        list(stats.t.interval(0.95, 6, loc=ganhos.mean(), scale=ep)), rel=1e-10)
    assert r["status"] == ("passou" if ref.pvalue <= ALFA else "negativo")


def test_o_intervalo_do_teste_e_o_p_concordam():
    # dualidade: o limite inferior do intervalo de 1 - 2·alfa fica acima de
    # zero se, e só se, p <= alfa
    rng = np.random.default_rng(3)
    for _ in range(40):
        r = A.ganho_frases_fixas(_tabela(rng, N=int(rng.integers(3, 13)),
                                         efeito=float(rng.normal(0.02, 0.04))))
        assert (r["intervalo_do_teste"]["limites"][0] > 0) == (r["p"] <= ALFA)


def test_com_p_entre_2_e_4_por_cento_o_intervalo_do_teste_exclui_zero():
    # o caso em que um bilateral de 96% (1 - alfa) conteria zero com a H1a
    # sustentada a 4%
    ganhos = np.array([0.10, -0.02, 0.06, 0.02, 0.08, -0.01, 0.05])
    uni = stats.ttest_1samp(ganhos, 0.0, alternative="greater").pvalue
    assert 0.02 < uni <= 0.04
    r = A.ganho_frases_fixas(np.repeat(ganhos[:, None], 4, axis=1))
    assert r["status"] == "passou"
    assert r["intervalo_do_teste"]["limites"][0] > 0
    lo96 = stats.t.interval(0.96, 6, loc=ganhos.mean(),
                            scale=ganhos.std(ddof=1) / np.sqrt(7))[0]
    assert lo96 < 0


def test_o_nivel_do_intervalo_segue_o_alfa():
    rng = np.random.default_rng(8)
    r = A.ganho_frases_fixas(_tabela(rng), alfa=0.10)
    assert r["intervalo_do_teste"]["nivel"] == pytest.approx(0.80)
    assert "unilateral de 90%" in r["intervalo_do_teste"]["rotulo"]


# 2 · Peso igual por frase, não por gravação

def test_o_ganho_e_a_media_simples_das_frases_e_nao_a_media_por_gravacao():
    # Cada participante tem uma frase com muitas gravações e diferença negativa
    # e duas frases com poucas gravações e diferença positiva. Por frase, o
    # ganho é positivo; por gravação, seria negativo.
    deltas = {"P01": {"a": 0.50, "b": 0.40, "c": -0.20},
              "P02": {"a": 0.45, "b": 0.35, "c": -0.25},
              "P03": {"a": 0.55, "b": 0.30, "c": -0.15},
              "P04": {"a": 0.40, "b": 0.50, "c": -0.30}}
    grav = {p: {"a": 2, "b": 2, "c": 20} for p in deltas}
    r = A.h1a_frases_fixas(_por_part(deltas, grav), n_minimo=3)
    por_frase = {p: float(np.mean(list(d.values()))) for p, d in deltas.items()}
    por_gravacao = {p: sum(d[f] * grav[p][f] for f in d) / sum(grav[p].values())
                    for p, d in deltas.items()}
    assert all(v > 0 for v in por_frase.values())
    assert all(v < 0 for v in por_gravacao.values())
    assert r["ganho_por_participante"] == pytest.approx(por_frase, abs=1e-12)
    ref = stats.ttest_1samp(list(por_frase.values()), 0.0, alternative="greater")
    assert r["teste"]["p"] == pytest.approx(ref.pvalue, rel=1e-10)
    assert r["resultado"] == "sustentada"


def test_frase_ausente_usa_as_frases_que_o_participante_tem_e_e_listada():
    deltas = {"P01": {"a": 0.20, "b": 0.10, "c": 0.30},
              "P02": {"a": 0.10, "b": 0.00},             # sem a frase c
              "P03": {"a": 0.25, "b": 0.15, "c": 0.05},
              "P04": {"a": 0.05, "b": 0.20, "c": 0.20}}
    r = A.h1a_frases_fixas(_por_part(deltas), n_minimo=3)
    assert r["ganho_por_participante"]["P02"] == pytest.approx(0.05)
    assert r["frases_ausentes_por_participante"] == {"P02": ["c"]}
    assert r["frases_no_grupo"] == ["a", "b", "c"]
    assert r["n_participantes"] == 4
    esperados = [0.20, 0.05, 0.15, 0.15]
    ref = stats.ttest_1samp(esperados, 0.0, alternative="greater")
    assert r["teste"]["p"] == pytest.approx(ref.pvalue, rel=1e-10)
    assert "nada é imputado" in r["regra_das_frases_ausentes"]


def test_na_tabela_a_frase_ausente_nao_vira_zero():
    D = np.array([[0.2, 0.2, np.nan], [0.1, 0.3, 0.2], [0.4, 0.0, 0.2]])
    r = A.ganho_frases_fixas(D)
    assert r["ganhos_por_participante"] == pytest.approx([0.2, 0.2, 0.2])
    assert r["frases_por_participante"] == [2, 3, 3]


# 3 · Unilateral, no sentido da hipótese

def test_unilateral_no_sentido_do_ganho_e_nao_bilateral():
    # ganhos escolhidos para o p unilateral ficar abaixo de 4% e o bilateral acima
    ganhos = np.array([0.10, -0.02, 0.06, 0.02, 0.08, -0.01, 0.05])
    bi = stats.ttest_1samp(ganhos, 0.0).pvalue
    uni = stats.ttest_1samp(ganhos, 0.0, alternative="greater").pvalue
    assert uni <= ALFA < bi
    D = np.repeat(ganhos[:, None], 4, axis=1)
    r = A.ganho_frases_fixas(D)
    assert r["p"] == pytest.approx(uni, rel=1e-10)
    assert r["status"] == ("passou" if uni <= ALFA else "negativo")
    # o mesmo tamanho de efeito com o sinal trocado não passa
    r_neg = A.ganho_frases_fixas(-D)
    assert r_neg["p"] == pytest.approx(1 - uni, rel=1e-10)
    assert r_neg["status"] == "negativo"
    assert r_neg["ganho"] < 0


def test_piora_clara_sai_nao_sustentada_com_p_perto_de_1():
    rng = np.random.default_rng(5)
    D = _tabela(rng, N=8, efeito=-0.15)
    r = A.h1a_frases_fixas(_por_part({"P%02d" % i: {"f%02d" % j: float(D[i, j])
                                                    for j in range(12)}
                                      for i in range(8)}))
    assert r["resultado"] == "não sustentada" and r["veredito"] is False
    assert r["teste"]["p"] > 0.95


# 4 · Casos degenerados: nenhum vira "não sustentada"

@pytest.mark.parametrize("D", [np.empty((0, 12)), np.full((1, 12), 0.1),
                               np.array([[0.1, 0.2], [np.nan, np.nan]])])
def test_menos_de_2_participantes_nao_calculavel(D):
    r = A.ganho_frases_fixas(D)
    assert r["status"] == "nao_calculavel"
    assert r["p"] is None and r["t"] is None and r["gl"] is None
    assert "pelo menos 2 participantes" in r["motivo"]


def test_n_abaixo_do_minimo_sem_veredito_e_sem_p():
    # N_MIN - 1 participantes (pelo menos 2): o t existiria, mas não há veredito
    n = N_MIN - 1
    assert n >= 2
    deltas = {"P%02d" % i: {"a": 0.1 + 0.05 * i, "b": 0.3} for i in range(n)}
    r = A.h1a_frases_fixas(_por_part(deltas))
    assert r["status"] == "sem_veredito"
    assert r["veredito"] is None and r["resultado"] == "sem veredito"
    assert "teste" not in r
    assert r["ganho_observado"] == pytest.approx(
        float(np.mean([np.mean(list(d.values())) for d in deltas.values()])))
    assert "{} participante(s)".format(n) in r["motivo"]
    assert r["n_minimo_para_veredito"] == N_MIN


def test_um_participante_so_sem_veredito_com_motivo():
    r = A.h1a_frases_fixas(_por_part({"P01": {"a": 0.2, "b": 0.3}}))
    assert r["status"] == "sem_veredito" and r["veredito"] is None
    assert r["resultado"] == "sem veredito"
    assert "1 participante(s) elegível(is)" in r["motivo"]


def test_variancia_zero_e_degenerado_mesmo_com_ganho_positivo():
    D = np.array([[1.0, 0.0], [0.5, 0.5], [0.8, 0.2], [0.6, 0.4]])  # todos com 0,5
    r = A.ganho_frases_fixas(D)
    assert r["status"] == "degenerado"
    assert r["p"] is None and r["t"] is None
    assert r["ganho"] == pytest.approx(0.5)
    assert "mesmo ganho" in r["motivo"]
    pp = _por_part({"P%d" % i: {"a": float(D[i, 0]), "b": float(D[i, 1])} for i in range(4)})
    rr = A.h1a_frases_fixas(pp, n_minimo=3)
    assert rr["status"] == "degenerado"
    assert rr["veredito"] is None and rr["resultado"] == "sem veredito"


def test_quem_nao_tem_o_contraste_fica_fora_com_o_motivo():
    pp = _por_part({"P01": {"a": 0.2, "b": 0.1}, "P02": {"a": 0.3, "b": 0.0},
                    "P03": {"a": 0.1, "b": 0.3}, "P04": {"a": 0.2, "b": 0.2}})
    pp["P05"] = {BLOCO: {"erro": "sem pares"}}
    pp["P06"] = {}
    r = A.h1a_frases_fixas(pp, n_minimo=3)
    assert r["n_participantes"] == 4
    assert r["participantes_usados"] == ["P01", "P02", "P03", "P04"]
    assert set(r["fora_e_por_que"]) == {"P05", "P06"}
    assert "sem pares" in r["fora_e_por_que"]["P05"]
    assert "sem o contraste" in r["fora_e_por_que"]["P06"]


# 5 · A chave congelada e a saída do script


def _banco(tmp_path, n_afi=6, semente=4):
    linhas, _ = E.gerar(np.random.default_rng(semente), n_afi, "h1_homogenea")
    with open(tmp_path / "acertos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pessoa", "grupo", "sessao", "frase", "condicao",
                    "acerto", "predito", "sti", "gravacao"])
        w.writerows(linhas)
    return str(tmp_path)


# pelo menos o N mínimo, para o teste ter veredito
N_E2E = max(6, N_MIN)


def _rodar(tmp_path, *extra):
    dados = _banco(tmp_path, n_afi=N_E2E)
    saida = tmp_path / "r.json"
    env = dict(os.environ, AFI_DADOS=os.environ.get("AFI_DADOS", str(tmp_path)))
    r = subprocess.run([sys.executable, os.path.join(RAIZ, "analise",
                                                     "analise_do_estudo.py"),
                        dados, str(saida), *extra],
                       capture_output=True, text=True, cwd=RAIZ, env=env, timeout=600)
    return r, (json.load(open(saida, encoding="utf-8")) if r.returncode == 0 else None)


def test_o_modo_pre_registrado_nao_deixa_trocar_o_alcance(tmp_path):
    r, _ = _rodar(tmp_path, "--alcance_da_h1a", "frases_como_amostra")
    assert r.returncode == 2
    assert "alcance_da_h1a" in r.stderr


# 6 · Menos de 3 elegíveis: "sem veredito", um caso só, só descrição

def _deltas(n, rng=None):
    rng = rng or np.random.default_rng(21)
    return {"P%02d" % i: {"f%02d" % j: float(rng.normal(0.1, 0.1)) for j in range(12)}
            for i in range(n)}


@pytest.mark.parametrize("n", [0, 1, 2])
def test_menos_de_3_elegiveis_e_sem_veredito_com_o_mesmo_status_e_so_descricao(n):
    assert N_MIN == 3
    deltas = _deltas(n)
    r = A.h1a_frases_fixas(_por_part(deltas))
    assert r["status"] == "sem_veredito"
    assert r["veredito"] is None and r["resultado"] == "sem veredito"
    assert "teste" not in r and "p" not in r and "intervalo_do_teste" not in r
    assert r["motivo"].startswith(
        "sem veredito: {} participante(s) elegível(is)".format(n))
    assert "menos que 3" in r["motivo"] and "só a descrição" in r["motivo"]
    # a descrição de cada participante sai
    assert set(r["ganho_por_participante"]) == set(deltas)
    if n:
        assert r["ganho_observado"] == pytest.approx(
            np.mean([np.mean(list(d.values())) for d in deltas.values()]))
    else:
        assert r["ganho_observado"] is None


def test_com_3_elegiveis_ha_veredito():
    r = A.h1a_frases_fixas(_por_part(_deltas(3)))
    assert r["veredito"] in (True, False) and "teste" in r
    assert r["teste"]["gl"] == 2


def test_quem_nao_tem_o_contraste_nao_conta_para_o_n_minimo():
    # 4 no grupo, 2 sem o contraste: sobram 2 elegíveis, sem veredito
    pp = _por_part(_deltas(2))
    pp["P08"] = {BLOCO: {"erro": "sem pares"}}
    pp["P09"] = {}
    r = A.h1a_frases_fixas(pp)
    assert r["status"] == "sem_veredito" and r["n_participantes"] == 2
    assert "2 participante(s) elegível(is)" in r["motivo"]
    assert "grupo com AFI" in r["definicao_de_n"] and "campo 20" in r["definicao_de_n"]


def test_n_minimo_abaixo_de_2_nao_vira_nao_sustentada_com_um_participante():
    r = A.h1a_frases_fixas(_por_part(_deltas(1)), n_minimo=1)
    assert r["status"] == "sem_veredito" and r["veredito"] is None


def test_main_com_2_afi_sai_sem_veredito_e_descreve_cada_um(tmp_path):
    dados = _banco(tmp_path, n_afi=2)
    saida = tmp_path / "r.json"
    env = dict(os.environ, AFI_DADOS=os.environ.get("AFI_DADOS", str(tmp_path)))
    r = subprocess.run([sys.executable, os.path.join(RAIZ, "analise",
                                                     "analise_do_estudo.py"),
                        dados, str(saida), "--modo", "em_verificacao"],
                       capture_output=True, text=True, cwd=RAIZ, env=env, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    ff = json.load(open(saida, encoding="utf-8"))["h1a"]
    assert ff["resultado"] == "sem veredito" and ff["status"] == "sem_veredito"
    assert ff["estado"] == "sem_veredito"
    assert "teste" not in ff
    assert len(ff["ganho_por_participante"]) == 2
    assert "sem veredito: 2 participante(s) elegível(is)" in r.stdout


def test_o_limite_da_variancia_zero_e_dez_a_menos_nove():
    """Campo 20: sem veredito com desvio-padrão de até 10⁻⁹. Um desvio de 10⁻⁸ tem teste; um
    de 10⁻¹⁰, não."""
    import numpy as np
    for desvio, degenerado in ((1e-8, False), (1e-10, True)):
        D = np.array([[0.1], [0.1 + desvio], [0.1 - desvio]])
        r = A.ganho_frases_fixas(D)
        assert r["dp"] == pytest.approx(desvio, rel=1e-3)
        assert (r["status"] == "degenerado") is degenerado
