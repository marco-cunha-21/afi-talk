"""Campo 23, item 19, e Protocolo, seção 11: Spearman entre a média da ICS e o acerto.

r_s é a correlação de Pearson dos postos, com postos médios nos empates; o intervalo de 95 % é o
de Bonett e Wright (2000): z = artanh(r_s), erro padrão √((1 + r_s²/2)/(n − 3)), limites
tanh(z ∓ 1,96 × erro padrão); com n de três ou menos, coeficiente sem intervalo. Entram os
elegíveis para a hipótese 1 com média da ICS; sai só o agregado (coeficiente, intervalo e n),
sem valor p. Sem `ics.csv`, o item sai não executado.

Referência: o exemplo da função ci.spear do pacote statpsych, de D. G. Bonett (15 pares; a
documentação imprime 0.87, 0.08241, 0.5841, 0.9638). Os demais dados são sintéticos.
"""
import csv
import json

import numpy as np
import pytest
from scipy import stats

from apoio_do_programa import RAIZ, carregar, tem_valor_p

A = carregar("analise_do_estudo")

# statpsych, ci.spear, exemplo da documentação
Y = [21, 4, 9, 12, 35, 18, 10, 22, 24, 1, 6, 8, 13, 16, 19]
X = [67, 28, 30, 28, 52, 40, 25, 37, 44, 10, 14, 20, 28, 40, 51]


def test_reproduz_o_ci_spear_do_statpsych():
    # com o quantil exato, os sete dígitos da reprodução de ci.spear
    r = A.spearman_com_ic_de_bonett_wright(Y, X, quantil=float(stats.norm.ppf(0.975)))
    assert r["n"] == 15 and r["motivo"] == ""
    assert r["coeficiente"] == pytest.approx(0.8699639, abs=5e-8)
    assert r["intervalo_95"][0] == pytest.approx(0.5840951, abs=5e-8)
    assert r["intervalo_95"][1] == pytest.approx(0.9638297, abs=5e-8)
    # erro padrão na escala de Fisher, (1 + r²/2)/(n − 3), e não 1/(n − 3)
    ep_z = np.sqrt((1 + r["coeficiente"] ** 2 / 2) / 12)
    assert ep_z == pytest.approx(0.33892213918644565, abs=1e-12)
    # com o 1,96 do Protocolo, os quatro dígitos que a documentação imprime
    p = A.spearman_com_ic_de_bonett_wright(Y, X)
    assert A.QUANTIL_DO_IC_DA_ICS == 1.96
    assert round(p["coeficiente"], 2) == 0.87
    assert [round(v, 4) for v in p["intervalo_95"]] == [0.5841, 0.9638]
    # a ordem dos argumentos não muda nada
    assert A.spearman_com_ic_de_bonett_wright(X, Y) == p


def test_postos_medios_nos_empates():
    # x com empate: postos médios 1, 2,5, 2,5, 4; r_s = 4,5 / √(4,5 × 5)
    r = A.spearman_com_ic_de_bonett_wright([1, 2, 2, 3], [1, 3, 2, 4])
    assert r["coeficiente"] == pytest.approx(4.5 / np.sqrt(22.5), abs=1e-12)
    # com postos mínimos (1, 2, 2, 4) o valor seria outro
    assert r["coeficiente"] != pytest.approx(
        np.corrcoef([1, 2, 2, 4], [1, 3, 2, 4])[0, 1], abs=1e-6)
    # e é o de Spearman da scipy, que também usa postos médios
    rng = np.random.default_rng(19)
    x = rng.integers(1, 6, 30) / 1.0
    y = np.round(rng.normal(0.5, 0.2, 30), 1)
    assert A.spearman_com_ic_de_bonett_wright(x, y)["coeficiente"] == pytest.approx(
        stats.spearmanr(x, y).statistic, abs=1e-12)


def test_intervalo_pela_formula_da_secao_11():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [2.0, 1.0, 4.0, 3.0, 6.0, 5.0]
    r = A.spearman_com_ic_de_bonett_wright(x, y)
    rs = r["coeficiente"]
    z, ep = np.arctanh(rs), np.sqrt((1 + rs * rs / 2) / 3)
    assert r["intervalo_95"] == pytest.approx([np.tanh(z - 1.96 * ep), np.tanh(z + 1.96 * ep)],
                                              abs=1e-15)


@pytest.mark.parametrize("n", [2, 3])
def test_com_n_de_tres_ou_menos_sai_o_coeficiente_sem_intervalo(n):
    r = A.spearman_com_ic_de_bonett_wright([1.0, 3.0, 2.0][:n], [0.2, 0.9, 0.4][:n])
    assert r["n"] == n and r["coeficiente"] is not None and r["intervalo_95"] is None
    assert "três ou menos" in r["motivo"]


def test_com_quatro_ja_sai_o_intervalo():
    r = A.spearman_com_ic_de_bonett_wright([1.0, 3.0, 2.0, 4.0], [0.2, 0.9, 0.4, 0.3])
    assert r["n"] == 4 and r["intervalo_95"] is not None


@pytest.mark.parametrize("n", [0, 1])
def test_com_menos_de_dois_nao_ha_coeficiente(n):
    r = A.spearman_com_ic_de_bonett_wright([2.0][:n], [0.5][:n])
    assert r["coeficiente"] is None and r["intervalo_95"] is None and "menos de dois" in r["motivo"]


def test_sem_variacao_o_coeficiente_e_indefinido():
    r = A.spearman_com_ic_de_bonett_wright([3.0] * 5, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert r["coeficiente"] is None and "não varia" in r["motivo"]


@pytest.mark.parametrize("sinal", [1, -1])
def test_r_igual_a_um_sai_sem_intervalo_e_declarado(sinal):
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    y = [sinal * v * v for v in x]
    r = A.spearman_com_ic_de_bonett_wright(x, y)
    assert r["coeficiente"] == float(sinal)
    assert r["intervalo_95"] is None and "|r_s| = 1" in r["motivo"]


# O bloco do item 19 ─────────────────────────────────────────────────────────────────────

def _gravar_ics(pasta, linhas, colunas=("pessoa", "ics_media")):
    with open(pasta / "ics.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(colunas))
        w.writeheader()
        w.writerows(linhas)


def _cenario():
    """Seis elegíveis da 1a (P1 a P6) e P7 fora dela. O ganho da 1a difere de propósito do
    `ganho_contra_o_generico` da tabela, para mostrar que (b) é o da 1a."""
    usados = ["P1", "P2", "P3", "P4", "P5", "P6"]
    g = {"P1": 0.4, "P2": 0.1, "P3": 0.3, "P4": 0.2, "P5": 0.0, "P6": 0.5}
    pp = {p: {"uar": {"generico": 0.1 * i, "personalizado": 0.9 - 0.05 * i},
              "ganho_contra_o_generico": -g.get(p, 0.3)}
          for i, p in enumerate(usados + ["P7"], 1)}
    h1a = {"participantes_usados": usados, "ganho_por_participante": g}
    ics = [{"pessoa": "P1", "ics_media": 1.5}, {"pessoa": "P2", "ics_media": 2.0},
           {"pessoa": "P3", "ics_media": 2.0}, {"pessoa": "P4", "ics_media": ""},
           {"pessoa": "P5", "ics_media": 4.5}, {"pessoa": "P7", "ics_media": 5.0}]
    return pp, h1a, ics


def test_sem_ics_csv_o_item_19_nao_e_executado(tmp_path):
    pp, h1a, _ = _cenario()
    r = A.ics_e_acerto(str(tmp_path), pp, h1a)
    assert r["executado"] is False and r["motivo"] == "não executado: sem ics.csv"
    assert "pré-registro, campo 23, item 19" in r["fonte"]


def test_item_19_com_os_elegiveis_da_h1_que_tem_media(tmp_path):
    pp, h1a, ics = _cenario()
    _gravar_ics(tmp_path, ics)
    r = A.ics_e_acerto(str(tmp_path), pp, h1a)
    assert r["executado"] is True and r["elegiveis_da_h1"] == 6
    # P4 com média vazia (dois ou mais itens sem resposta), P6 fora do arquivo, P7 não elegível
    assert r["fora_sem_media_da_ics"]["media_vazia"] == 1
    assert r["fora_sem_media_da_ics"]["fora_do_arquivo"] == 1
    assert r["fora_sem_media_da_ics"]["total"] == 2
    entram = ["P1", "P2", "P3", "P5"]
    ics_ = [1.5, 2.0, 2.0, 4.5]
    c = r["correlacoes"]
    assert list(c) == ["a_uar_do_generico", "b_ganho_do_personalizado_sobre_o_generico",
                       "c_uar_do_personalizado"]
    esperado = {
        "a_uar_do_generico": [pp[p]["uar"]["generico"] for p in entram],
        "b_ganho_do_personalizado_sobre_o_generico": [h1a["ganho_por_participante"][p]
                                                      for p in entram],
        "c_uar_do_personalizado": [pp[p]["uar"]["personalizado"] for p in entram]}
    for chave, ys in esperado.items():
        ref = A.spearman_com_ic_de_bonett_wright(ics_, ys)
        assert c[chave]["n"] == 4
        assert c[chave]["coeficiente"] == pytest.approx(ref["coeficiente"], abs=1e-12)
        assert c[chave]["intervalo_95"] == pytest.approx(ref["intervalo_95"], abs=1e-12)
    assert c["a_uar_do_generico"]["direcao_esperada"] == "positiva"
    assert c["b_ganho_do_personalizado_sobre_o_generico"]["direcao_esperada"] == "negativa"
    assert c["c_uar_do_personalizado"]["direcao_esperada"] == "não registrada"


def test_item_19_so_agregado_e_sem_valor_p(tmp_path):
    pp, h1a, ics = _cenario()
    _gravar_ics(tmp_path, ics)
    r = A.ics_e_acerto(str(tmp_path), pp, h1a)
    assert not tem_valor_p(r)
    texto = json.dumps(r, ensure_ascii=False)
    for p in ("P1", "P2", "P3", "P4", "P5", "P6", "P7"):
        assert '"{}"'.format(p) not in texto, p
    for valor in ("1.5", "4.5"):
        assert valor not in texto


def test_ics_csv_so_com_codigo_e_media(tmp_path):
    _gravar_ics(tmp_path, [{"pessoa": "P1", "ics_media": 3.0, "nome": "Fulana de Tal"}],
                colunas=("pessoa", "ics_media", "nome"))
    with pytest.raises(SystemExit) as e:
        A.ler_ics(str(tmp_path))
    assert "Fulana" not in str(e.value) and "pessoa, ics_media" in str(e.value)


@pytest.mark.parametrize("valor", ["0.5", "5.5", "tres", "nan"])
def test_media_fora_de_1_a_5_para_sem_mostrar_o_valor(tmp_path, valor):
    _gravar_ics(tmp_path, [{"pessoa": "P1", "ics_media": valor}])
    with pytest.raises(SystemExit) as e:
        A.ler_ics(str(tmp_path))
    assert valor not in str(e.value)


def test_participante_repetido_ou_sem_codigo_para(tmp_path):
    _gravar_ics(tmp_path, [{"pessoa": "P1", "ics_media": 3}, {"pessoa": "P1", "ics_media": 4}])
    with pytest.raises(SystemExit, match="repete"):
        A.ler_ics(str(tmp_path))
    _gravar_ics(tmp_path, [{"pessoa": "", "ics_media": 3}])
    with pytest.raises(SystemExit, match="sem o código"):
        A.ler_ics(str(tmp_path))


def test_o_exemplo_do_repositorio_e_o_gerador_seguem_o_formato(tmp_path):
    pasta = RAIZ / "tests" / "campo_23_exploratorias" / "sintetico"
    lidas = A.ler_ics(str(pasta))
    assert lidas["P003"] is None and lidas["P005"] == pytest.approx(13 / 6, abs=1e-4)
    gerador = carregar("gerar_dados_sinteticos")
    _a, _b, meta = gerador.gerar("homogeneo", 20260921)
    _gravar_ics(tmp_path, meta["ics"])
    lidas = A.ler_ics(str(tmp_path))
    afi = ["P{:03d}".format(i) for i in range(1, 11, 2)]
    assert sorted(lidas) == afi
    # o primeiro tem um item sem resposta (média de seis), o segundo dois (média vazia)
    assert lidas[afi[1]] is None
    assert all(lidas[p] is not None for p in afi if p != afi[1])
    assert round(lidas[afi[0]] * 6) == pytest.approx(lidas[afi[0]] * 6, abs=1e-3)


def test_campo_16_nao_conta_a_media_vazia(tmp_path):
    pp, _h1a, ics = _cenario()
    _gravar_ics(tmp_path, ics)
    grupos = {p: "afi" for p in pp}
    r = A.escala_de_inteligibilidade_em_contexto(str(tmp_path), sorted(pp), grupos)
    assert r["por_grupo"]["afi"]["n"] == 5
    assert r["por_grupo"]["afi"]["media"] == pytest.approx(np.mean([1.5, 2.0, 2.0, 4.5, 5.0]))


def test_medida_constante_em_c_deixa_o_coeficiente_indefinido():
    """Com o Personalizado no teto, a UAR (c) não varia: o coeficiente sai indefinido, com o
    motivo, e não NaN."""
    r = A.spearman_com_ic_de_bonett_wright([1.5, 2.0, 3.0, 4.5, 5.0], [1.0] * 5)
    assert r["coeficiente"] is None and "não varia" in r["motivo"]


def test_campo_16_media_agregada_com_valores_baixos_e_so_do_grupo_com_afi(tmp_path):
    _gravar_ics(tmp_path, [{"pessoa": "P1", "ics_media": 1.0}, {"pessoa": "P2", "ics_media": 1.2},
                           {"pessoa": "P3", "ics_media": 4.0}, {"pessoa": "P9", "ics_media": 5.0}])
    grupos = {"P1": "afi", "P2": "afi", "P3": "afi", "P9": "tipico"}
    r = A.escala_de_inteligibilidade_em_contexto(str(tmp_path), sorted(grupos), grupos)
    assert r["por_grupo"] == {"afi": {"n": 3, "media": pytest.approx((1.0 + 1.2 + 4.0) / 3)}}
    assert r["fora_do_grupo_com_afi"] == 1
