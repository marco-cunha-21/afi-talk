"""O intervalo de cada participante: Wald com graus de liberdade efetivos.

O que este arquivo pina:
  2. com acerto fracionário (empate 1/t), a variância de cada frase é a forma
     geral (soma d^2 - n m^2)/(n - 1), e não a forma que supõe d em {-1, 0, 1};
  3. a variância de cada frase é pelo menos 1/n_f (uma discordância); o quantil é sempre o t
     de Welch-Satterthwaite sobre as variâncias com o piso, também sem variação em nenhuma
     frase e com diferenças constantes fracionárias; dado pior nunca estreita o intervalo;
  4. frase com um só par entra com variância 1 e fica fora dos graus de liberdade;
  5. os limites são truncados em [-1, 1];
  6. o quantil é o t com os graus de liberdade de Welch-Satterthwaite, não o
     normal nem o t com J - 1;
  7. `por_participante` publica esse intervalo e a contagem por participante o lê;
  8. o par com acerto fracionário fica fora só da tabela 2x2 do intervalo de escore, com
     a contagem, e o escore sai "não calculável" com motivo quando não sobra par;
  9. a saída por participante não traz teste nem valor p (campo 20).

Dados sintéticos (acertos plantados, sem áudio): validam engenharia, não dizem
nada sobre AFI.
"""
import os
import sys

import numpy as np
import pytest
from scipy import stats

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))

import analise_do_estudo as A                  # noqa: E402

Z = float(stats.norm.ppf(0.975))


# 2

def test_variancia_geral_com_acerto_fracionario():
    """Frase 1: d = [1/2, 0, 0, 1/3]; frase 2: d = [1, 0, -1/2]. A conta à mão."""
    f1 = (np.array([0.5, 1.0, 0.0, 1 / 3]), np.array([0.0, 1.0, 0.0, 0.0]))
    f2 = (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.5]))
    det = A._wald_gl_efetivos_detalhe([f1, f2])
    d1 = np.array([0.5, 0.0, 0.0, 1 / 3])
    d2 = np.array([1.0, 0.0, -0.5])
    # a frase 1 fica abaixo de uma discordância (1/4) e sobe para o piso
    assert d1.var(ddof=1) < 1 / 4 and d2.var(ddof=1) > 1 / 3
    v = np.array([(1 / 4) / 4, d2.var(ddof=1) / 3])
    gl = v.sum() ** 2 / (v[0] ** 2 / 3 + v[1] ** 2 / 2)
    ep = np.sqrt(v.sum()) / 2
    centro = (d1.mean() + d2.mean()) / 2
    q = stats.t.ppf(0.975, gl)
    assert det["centro"] == pytest.approx(centro, abs=1e-15)
    assert det["ep"] == pytest.approx(ep, abs=1e-15)
    assert det["gl_efetivos"] == pytest.approx(gl, rel=1e-12)
    assert det["ic"][0] == pytest.approx(max(-1.0, centro - q * ep), abs=1e-12)
    assert det["ic"][1] == pytest.approx(min(1.0, centro + q * ep), abs=1e-12)
    # A forma que supõe d em {-1, 0, 1} trocaria soma d^2 por "número de
    # pares discordantes" e daria outra variância:
    errado = (np.sum(d1 != 0) - 4 * d1.mean() ** 2) / 3
    assert abs(errado - d1.var(ddof=1)) > 0.05


# 3

@pytest.mark.parametrize("valor_p, valor_g", [(1.0, 0.0), (1.0, 1.0), (1 / 3, 0.0),
                                              (0.5, 1 / 3)])
def test_sem_variacao_vale_o_piso_com_o_t_de_welch(valor_p, valor_g):
    """Toda frase com o mesmo d dentro dela (inteiro ou fração): piso 1/n_j, e o quantil t com
    os graus de liberdade de Welch-Satterthwaite calculados sobre o piso (Protocolo, seção 7)."""
    ns = np.array([6, 6, 5, 4, 6, 3], dtype=float)
    pares = [(np.full(int(n), valor_p), np.full(int(n), valor_g)) for n in ns]
    det = A._wald_gl_efetivos_detalhe(pares)
    v = (1.0 / ns) / ns
    gl = v.sum() ** 2 / np.sum(v ** 2 / (ns - 1))
    assert det["piso_aplicado"] is True and det["sem_variacao"] is True
    assert det["gl_efetivos"] == pytest.approx(gl, rel=1e-12) and det["gl_no_minimo"] is False
    q = stats.t.ppf(0.975, gl)
    assert det["quantil"] == pytest.approx(q, rel=1e-12) and det["quantil"] > Z
    ep = np.sqrt(v.sum()) / len(ns)
    assert det["ep"] == pytest.approx(ep, rel=1e-12)
    centro = valor_p - valor_g
    assert det["ic"] == pytest.approx([max(-1, centro - q * ep), min(1, centro + q * ep)],
                                      abs=1e-12)


def test_sem_variacao_nao_estabelece_vantagem():
    """Quatro frases com n = (6, 5, 6, 3) e d = (0, 0, +1, 0) constantes: centro 0,25. Com o
    quantil normal o limite inferior seria 0,027 ("advantage"); com o t de Welch-Satterthwaite
    sobre o piso (gl 6,2), -0,026: a vantagem não fica estabelecida."""
    pares = [_w([d] * n) for d, n in zip((0, 0, 1, 0), (6, 5, 6, 3))]
    det = A._wald_gl_efetivos_detalhe(pares)
    assert det["centro"] == pytest.approx(0.25, abs=1e-15)
    assert det["gl_efetivos"] == pytest.approx(6.2, abs=0.05)
    assert det["ic"][0] == pytest.approx(-0.026, abs=0.001) and det["ic"][0] < 0
    assert det["ic"][0] < 0.25 - Z * det["ep"]


def test_sem_frase_com_dois_pares_vale_um_grau_de_liberdade():
    pares = [(np.ones(1), np.zeros(1)), (np.ones(1), np.ones(1))]
    det = A._wald_gl_efetivos_detalhe(pares)
    assert det["gl_no_minimo"] is True and det["gl_efetivos"] == 1.0
    assert det["quantil"] == pytest.approx(stats.t.ppf(0.975, 1.0), rel=1e-12)


def test_uma_frase_com_variacao_nao_tira_o_piso_das_outras():
    pares = [(np.ones(6), np.zeros(6))] * 11 + [(np.r_[np.ones(5), 0.0], np.zeros(6))]
    det = A._wald_gl_efetivos_detalhe(pares)
    assert det["piso_aplicado"] is True and det["sem_variacao"] is False
    assert det["frases_no_piso"] == 11
    # as doze frases com variância 1/6 (onze no piso e uma com uma discordância):
    # gl = (12 v)^2 / (12 v^2 / 5) = 60
    assert det["gl_efetivos"] == pytest.approx(60.0, rel=1e-12)
    assert det["ep"] == pytest.approx(np.sqrt(12 / 36) / 12, rel=1e-12)


def _w(d):
    """Um par (Personalizado, Genérico) por diferença d em {-1, 0, 1}."""
    a = np.array([1.0 if x >= 0 else 0.0 for x in d])
    return a, a - np.array(d, dtype=float)


CASOS_DA_MONOTONIA = {
    "A": [_w([1] * 6)] * 12,
    "B": [_w([1] * 6)] * 11 + [_w([1, 1, 1, 1, 1, 0])],
    "C": [_w([1] * 6)] * 6 + [_w([-1] * 6)] * 5 + [_w([0] * 6)],
    "D": [_w([1] * 6)] * 6 + [_w([-1] * 6)] * 5 + [_w([0, 0, 0, 0, 0, 1])],
}


def test_dado_pior_nao_estreita_o_intervalo():
    """B é A com uma gravação a menos para o Personalizado; D é C com uma frase que passa a
    variar. Variação nova não estreita o intervalo, e o dado pior não sobe o limite inferior."""
    det = {k: A._wald_gl_efetivos_detalhe(v) for k, v in CASOS_DA_MONOTONIA.items()}
    largura = {k: d["ic"][1] - d["ic"][0] for k, d in det.items()}
    assert det["B"]["ep"] >= det["A"]["ep"]
    assert det["B"]["quantil"] >= det["A"]["quantil"]
    assert det["D"]["ep"] >= det["C"]["ep"]
    assert largura["D"] >= largura["C"]
    assert det["B"]["ic"][0] <= det["A"]["ic"][0]
    # todas as frases de C e D no piso ou com uma discordância: o mesmo erro-padrão
    assert det["D"]["ep"] == pytest.approx(det["C"]["ep"], rel=1e-12)


def test_a_variancia_de_cada_frase_e_pelo_menos_a_de_uma_discordancia():
    """Uma frase com variância abaixo de 1/n_f (acerto fracionário) sobe para 1/n_f; uma frase
    acima fica com a sua."""
    pequena = (np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.0]), np.full(6, 0.5))
    grande = (np.r_[np.ones(3), np.zeros(3)], np.zeros(6))
    det = A._wald_gl_efetivos_detalhe([pequena, grande])
    s2_grande = np.var([1, 1, 1, 0, 0, 0], ddof=1)
    v = np.array([1 / 6 / 6, s2_grande / 6])
    assert det["frases_no_piso"] == 1
    assert det["ep"] == pytest.approx(np.sqrt(v.sum()) / 2, rel=1e-12)
    assert det["gl_efetivos"] == pytest.approx(v.sum() ** 2 / np.sum(v ** 2 / 5), rel=1e-12)


# 4

def test_frase_com_um_par_entra_com_variancia_1_e_fora_dos_gl():
    f1 = (np.array([1.0, 0.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0, 0.0]))
    f2 = (np.array([1.0]), np.array([0.0]))
    det = A._wald_gl_efetivos_detalhe([f1, f2])
    d1 = np.array([1.0, 0.0, 1.0, 0.0])
    v1 = d1.var(ddof=1) / 4
    soma = v1 + 1.0
    assert det["frases_com_um_par"] == 1
    assert det["ep"] == pytest.approx(np.sqrt(soma) / 2, rel=1e-12)
    assert det["gl_efetivos"] == pytest.approx(soma ** 2 / (v1 ** 2 / 3), rel=1e-12)
    # sem variação nas frases com mais de um par: piso em todas, e o t de Welch-Satterthwaite
    # com a frase de um par fora dos graus de liberdade
    det2 = A._wald_gl_efetivos_detalhe([(np.ones(4), np.zeros(4)), f2])
    v2 = np.array([1 / 16, 1.0])
    gl2 = v2.sum() ** 2 / (v2[0] ** 2 / 3)
    assert det2["piso_aplicado"] is True and det2["gl_efetivos"] == pytest.approx(gl2)
    assert det2["quantil"] == pytest.approx(stats.t.ppf(0.975, gl2), rel=1e-12)
    assert det2["ep"] == pytest.approx(np.sqrt(1 / 16 + 1.0) / 2, rel=1e-12)


def test_sem_par_nenhum_nao_ha_intervalo():
    assert A._wald_gl_efetivos_detalhe([]) is None


# 5

def test_limites_truncados_em_menos_1_e_1():
    pares = [(np.ones(6), np.zeros(6))] * 12
    lo, hi = A._wald_gl_efetivos_detalhe(pares)["ic"]
    assert hi == 1.0 and lo < 1.0
    lo, hi = A._wald_gl_efetivos_detalhe([(b, a) for a, b in pares])["ic"]
    assert lo == -1.0 and hi > -1.0


# 6

def test_quantil_t_com_gl_efetivos_e_nao_normal_nem_j_menos_1():
    # três frases com variação muito desigual: os gl efetivos ficam perto de 9
    pares = [(np.r_[np.ones(3), np.zeros(3)], np.zeros(6)),
             (np.r_[1.0, np.zeros(5)], np.zeros(6)),
             (np.zeros(6), np.zeros(6))]
    det = A._wald_gl_efetivos_detalhe(pares)
    # a terceira frase, sem variação, entra no piso de uma discordância (1/6)
    v = np.array([np.var([1, 1, 1, 0, 0, 0], ddof=1) / 6,
                  np.var([1, 0, 0, 0, 0, 0], ddof=1) / 6, 1 / 6 / 6])
    gl = v.sum() ** 2 / np.sum(v ** 2 / 5)
    assert det["gl_efetivos"] == pytest.approx(gl, rel=1e-12)
    assert det["quantil"] == pytest.approx(stats.t.ppf(0.975, gl), rel=1e-12)
    assert abs(det["quantil"] - Z) > 0.15
    assert abs(det["quantil"] - stats.t.ppf(0.975, 2)) > 0.5
    ep = np.sqrt(v.sum()) / 3
    centro = (0.5 + 1 / 6 + 0.0) / 3
    assert det["ic"] == pytest.approx(
        [centro - stats.t.ppf(0.975, gl) * ep, centro + stats.t.ppf(0.975, gl) * ep],
        abs=1e-12)


def test_o_nivel_e_o_da_analise():
    assert A.NIVEL_DO_IC == 0.95
    det = A._wald_gl_efetivos_detalhe([(np.ones(6), np.zeros(6))] * 3)
    assert det["nivel"] == A.NIVEL_DO_IC


# 7 e 8

def _linhas(pessoa, acertos_por_frase):
    """acertos_por_frase: {frase: [(acerto P, acerto G), ...]} (Entre-pessoas = G)."""
    linhas = []
    for f, pares in acertos_por_frase.items():
        for i, (ap, ag) in enumerate(pares):
            s = 5 if i % 2 == 0 else 6
            g = "{}_{}_{}".format(pessoa, f, i)
            for cond, a in (("personalizado", ap), ("generico", ag),
                            ("entre_pessoas", ag)):
                linhas.append({"pessoa": pessoa, "condicao": cond, "frase": f,
                               "sessao": s, "gravacao": g, "acerto": a, "causa": None})
    return linhas


def test_par_fracionario_fica_fora_so_da_tabela_do_escore_com_relato():
    fr = {"frase%02d" % j: [(1.0, 0.0), (0.5, 0.0), (1.0, 1.0), (0.0, 1 / 3),
                            (1.0, 0.0), (0.0, 0.0)] for j in range(4)}
    pp = A.por_participante(_linhas("ENG001", fr), ["ENG001"], A.CHAVES)
    bloco = pp["ENG001"]["personalizado_x_generico"]
    assert bloco["n"] == 24
    escore = bloco["escore_somado_detalhe"]
    assert escore["pares_com_fracao_fora_da_tabela"] == 8
    assert escore["pares_na_tabela"] == 16
    assert escore["tabela_2x2"] == {"os_dois_acertaram": 4, "so_o_primeiro_acertou": 8,
                                    "so_o_segundo_acertou": 0, "os_dois_erraram": 4}
    assert bloco["ic_por_metodo"]["escore_somado"][0] is not None
    assert escore["motivo"] is None
    # a diferença usa todos os pares, inclusive os fracionários
    d = np.mean([1.0, 0.5, 0.0, -1 / 3, 1.0, 0.0])
    assert bloco["dif"] == pytest.approx(d, abs=1e-12)
    assert np.mean(bloco["wald_gl_efetivos_detalhe"]["centro"]) == pytest.approx(d)


def test_todo_par_fracionario_nao_derruba_a_analise():
    fr = {"frase%02d" % j: [(0.5, 0.0), (1 / 3, 0.5), (0.5, 1 / 3),
                            (1 / 3, 0.0)] for j in range(3)}
    pp = A.por_participante(_linhas("ENG001", fr), ["ENG001"], A.CHAVES)
    bloco = pp["ENG001"]["personalizado_x_generico"]
    escore = bloco["escore_somado_detalhe"]
    assert escore["pares_com_fracao_fora_da_tabela"] == 12
    assert escore["pares_na_tabela"] == 0
    assert bloco["ic_por_metodo"]["escore_somado"] is None
    assert escore["motivo"].startswith("não calculável")
    lo, hi = bloco["ic_por_metodo"]["wald_gl_efetivos"]
    assert lo < hi


def _chaves_de_teste_ou_p(bloco, onde=""):
    """Caminhos das chaves de um bloco que nomeiam teste ou valor p."""
    achadas = []
    if isinstance(bloco, dict):
        for k, v in bloco.items():
            if k == "p" or k.endswith("_p") or k.startswith("p_") or "mcnemar" in k:
                achadas.append(onde + "." + k)
            achadas += _chaves_de_teste_ou_p(v, onde + "." + str(k))
    return achadas


def test_a_saida_por_participante_nao_tem_teste_nem_valor_p():
    # Campo 20: o nível individual é só descrição (intervalo de 95 % e três categorias).
    fr = {"frase%02d" % j: [(1.0, 0.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)] for j in range(4)}
    pp = A.por_participante(_linhas("ENG001", fr), ["ENG001"], A.CHAVES)
    assert _chaves_de_teste_ou_p(pp) == []
    individual = A.categorias_individuais(pp, ["ENG001"])
    assert _chaves_de_teste_ou_p(individual) == []
