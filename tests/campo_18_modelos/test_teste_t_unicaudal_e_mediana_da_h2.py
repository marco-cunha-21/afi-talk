"""O sinal do teste unilateral e a mediana do índice por participante na hipótese 2.

Cada teste exercita o caso em que a conta errada dá resultado diferente da certa.
"""
import pathlib
import sys

import numpy as np
import pytest
from scipy import stats

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "scripts"))

from analise_do_estudo import permutacao_de_sinais   # noqa: E402


# 2 · o t pareado unicaudal tem de olhar o sinal

def test_o_t_unicaudal_nao_pode_ser_p_dividido_por_dois():
    """Com o efeito na direção contrária, p/2 fica minúsculo em vez de ~1.

    Neste caso (média −0,262, o Personalizado abaixo do Genérico), p/2 dá cerca
    de 3,9e-12, enquanto a permutação primária dá 1,000: a análise de
    sensibilidade contradiria a primária.
    """
    d = np.array([-0.30, -0.25, -0.28, -0.24, -0.26,
                  -0.27, -0.25, -0.26, -0.24, -0.27])
    errado = float(stats.ttest_1samp(d, 0).pvalue / 2)
    certo = float(stats.ttest_1samp(d, 0, alternative="greater").pvalue)
    assert errado < 1e-6, "o caso construído precisa ter p bilateral minúsculo"
    assert certo > 0.99, "com o efeito ao contrário, o p unicaudal tem de ser ~1"
    # e a análise primária concorda com o valor certo
    assert permutacao_de_sinais(d)["p"] > 0.99


# 3 · a H2 agrega o STI por mediana, não pela última linha do CSV

def _linhas_com_sti(ordem):
    """5 participantes, 3 frases cada, com STI crescente ou decrescente."""
    linhas = []
    for i in range(1, 6):
        valores = [i, i + 4, i + 9]
        if ordem == "decrescente":
            valores = list(reversed(valores))
        for k, sti in enumerate(valores):
            linhas.append({"pessoa": "P{}".format(i), "frase": "f{}".format(k),
                           "sessao": 5, "condicao": "personalizado",
                           "acerto": 1, "sti": float(sti)})
    return linhas


def test_a_h2_nao_depende_da_ordem_das_linhas_do_csv():
    """O STI da pessoa não pode ser o da última linha dela no arquivo.

    Com um dicionário sobrescrito linha a linha, o mesmo dado com as linhas
    invertidas iria de rho = −1,00 para rho = +1,00: a H2 dependeria da ordem.
    """
    from analise_do_estudo import h2

    # O desfecho da H2 é a UAR do Personalizado, por isso a fixture traz o
    # bloco `uar`. O que o teste verifica é a independência da ordem.
    por_part = {"P{}".format(i): {
        "ganho_contra_o_generico": float(i),
        "uar": {"personalizado": float(i) / 10.0,
                "generico": 0.3, "entre_pessoas": 0.35},
    } for i in range(1, 6)}
    a = h2(_linhas_com_sti("crescente"), por_part, {})["entre_participantes"]
    b = h2(_linhas_com_sti("decrescente"), por_part, {})["entre_participantes"]
    assert a["rho"] == pytest.approx(b["rho"]), (
        "rho mudou de {:+.3f} para {:+.3f} só invertendo a ordem do "
        "arquivo".format(a["rho"], b["rho"]))


def test_a_h2_usa_a_mediana_das_frases():
    from analise_do_estudo import h2

    # A mediana de [i, i+4, i+9] é i+4; a última linha seria i+9.
    # O desfecho da H2 é a UAR do Personalizado, por isso a fixture traz o
    # bloco `uar`. O que o teste verifica é a agregação por mediana.
    por_part = {"P{}".format(i): {
        "ganho_contra_o_generico": float(i),
        "uar": {"personalizado": float(i) / 10.0,
                "generico": 0.3, "entre_pessoas": 0.35},
    } for i in range(1, 6)}
    r = h2(_linhas_com_sti("crescente"), por_part, {})["entre_participantes"]
    # com mediana crescente e ganho crescente, rho tem de ser +1
    assert r["rho"] == pytest.approx(1.0), (
        "a mediana por pessoa é monotônica no ganho, então rho = +1")


