"""Chaves da análise pré-registrada e testes ligados a elas.

Cobre: o arquivo `analise/chaves.json` igual às chaves do programa; intervalo individual de
largura zero substituído pela reamostragem em dois estágios daquele participante; réplicas
e semente da reamostragem nas chaves, com semente pelo código do participante; e empate
exato na permutação de sinais.

Dados sintéticos (acertos plantados, sem áudio): validam engenharia, não dizem nada sobre AFI.
"""
import csv
import hashlib
import os
import sys

import numpy as np
import pytest

from analise import analise_do_estudo as A

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(RAIZ, "scripts"))
import gerador_com_efeito_conhecido as E  # noqa: E402

GANHO, PIORA, NULO = [0.05, 0.30], [-0.30, -0.05], [-0.10, 0.20]


def _pp(pg, pe):
    """Um participante com os intervalos (o do método congelado e o bootstrap) dos
    dois contrastes e o ganho pontual contra o Entre-pessoas, que a descrição da
    H1b lê."""
    return {"personalizado_x_generico": {"ic_por_metodo": {
                "wald_gl_efetivos": list(pg), "bootstrap_duplo": list(pg)}},
            "personalizado_x_entre_pessoas": {"ic_por_metodo": {
                "wald_gl_efetivos": list(pe), "bootstrap_duplo": list(pe)}},
            "ganho_contra_o_entre_pessoas_completo": sum(pe) / 2}


# 3 · Ponta a ponta: largura zero usa a reamostragem dupla, ninguém sai

def _linhas(n_afi, acerto_por_condicao, semente=7):
    """CSV do gerador do ensaio (3 AFI), com os acertos trocados pelos plantados."""
    linhas, _ = E.gerar(np.random.default_rng(semente), n_afi, "nulo")
    fora = []
    for l in linhas:
        l = list(l)
        acerto = acerto_por_condicao[l[4]]
        l[5] = acerto
        l[6] = l[3] if acerto else ("f00" if l[3] != "f00" else "f01")
        fora.append(l)
    return fora


def _escrever(tmp_path, linhas):
    with open(tmp_path / "acertos.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pessoa", "grupo", "sessao", "frase", "condicao",
                    "acerto", "predito", "sti", "gravacao"])
        w.writerows(linhas)
    return str(tmp_path)


# Hash do arquivo de chaves congeladas. Mudou uma chave, mude o hash e anote a decisão no
# CHANGELOG.
HASH_DAS_CHAVES = "b4ce08f2453349e20f3693a1044cdfe6186fc0e018df46b539dbebe107831e0d"


def test_hash_das_chaves_congeladas():
    bruto = open(A.ARQUIVO_DAS_CHAVES, "rb").read()
    assert hashlib.sha256(bruto).hexdigest() == HASH_DAS_CHAVES, (
        "o arquivo congelado mudou: registre o hash novo com a decisão que o mudou")
    assert A.chaves_congeladas()[1] == HASH_DAS_CHAVES


def test_chaves_mortas_apagadas_e_selecao_por_participante():
    congeladas, _ = A.chaves_congeladas()
    for morta in ("decodificacao_restrita", "entre_pessoas_96"):
        assert morta not in congeladas and morta not in A.CHAVES
    assert congeladas["selecao"] == A.CHAVES["selecao"] == "por_participante"
    # o método da H2 está no arquivo, com a escala principal na proporção
    assert congeladas["metodo_da_h2"] == "freedman_lane_proporcao"


def test_nenhum_codigo_le_as_chaves_mortas():
    for pasta in ("scripts", "src", "inconsistencia"):
        for raiz, _, arquivos in os.walk(os.path.join(RAIZ, pasta)):
            for a in arquivos:
                if a.endswith(".py"):
                    texto = open(os.path.join(raiz, a), encoding="utf-8").read()
                    for morta in ("decodificacao_restrita", "entre_pessoas_96"):
                        assert '["{}"]'.format(morta) not in texto
                        assert "get(\"{}\"".format(morta) not in texto


def test_replicas_e_semente_da_reamostragem_dupla_nas_chaves(tmp_path):
    congeladas, _ = A.chaves_congeladas()
    assert congeladas["replicas_bootstrap_duplo"] == 600
    assert congeladas["semente_bootstrap_duplo"] == 20260925
    dados = _escrever(tmp_path, _linhas(3, {"personalizado": 1, "entre_pessoas": 0,
                                            "generico": 0}))
    linhas = A.ler(dados)
    ch = dict(A.CHAVES, replicas_bootstrap_duplo=50, semente_bootstrap_duplo=11)
    pp = A.por_participante(linhas, ["P001"], ch)
    bloco = pp["P001"]["personalizado_x_generico"]
    assert bloco["B_do_bootstrap"] == 50, "as réplicas não vieram da chave"
    assert bloco["semente_do_bootstrap"] == A.semente_do_participante("P001", 11)


def test_semente_pelo_hash_do_codigo():
    s = A.semente_do_participante
    assert s("ENG001") == s("ENG001")
    h = int.from_bytes(hashlib.sha256(b"ENG001").digest()[:8], "big")
    assert s("ENG001") == [A.SEMENTE_DO_BOOTSTRAP, h]
    # códigos não numéricos diferentes têm sementes diferentes
    assert s("ENGabc") != s("ENGxyz")
    pares = [(np.array([1, 0, 1, 1]), np.array([0, 0, 1, 0])),
             (np.array([1, 1, 0, 1]), np.array([1, 0, 0, 0])),
             (np.array([0, 1, 1, 1]), np.array([0, 1, 0, 0]))]
    a = A._ic_bootstrap_duplo(pares, s("ENGabc"), 200)
    b = A._ic_bootstrap_duplo(pares, s("ENGxyz"), 200)
    assert a != b and a == A._ic_bootstrap_duplo(pares, s("ENGabc"), 200)


# 5 · Empate exato na permutação de sinais

def test_empate_exato_conta():
    """d = [1/4, 5/12, -1/4]: as permutações (+,+,-), (-,+,+) e (+,+,+) têm média
    >= a observada (as duas primeiras iguais a ela) -> p exato = 3/8. Sem a
    tolerância, a ordem da soma em ponto flutuante perderia um empate e daria 1/4."""
    d = [0.25, 5 / 12, -0.25]
    assert A.permutacao_de_sinais(d)["p"] == pytest.approx(3 / 8)
    assert A.permutacao_de_sinais(d, unicaudal=False)["p"] == pytest.approx(6 / 8)


def test_tolerancia_nao_funde_medias_distintas_da_grade_da_uar():
    """Com acerto 0, 1 ou 1/t (t <= 12), até 8 gravações por frase, até 12 frases
    avaliáveis e até 20 participantes, duas médias de permutação distintas se
    afastam de pelo menos 2/(20 * 27720 * 840 * 27720) ~ 1,5e-13; a tolerância
    fica abaixo disso e acima do erro de ponto flutuante medido.
    """
    degrau = 2 / (20 * 27720 * 840 * 27720)
    assert 1e-15 < A.TOLERANCIA_DO_EMPATE < degrau / 10
    # d = [a, -b] com a - b = um degrau da grade: (-,+) fica um degrau abaixo da
    # média observada e não pode contar como empate. Contam só a identidade e
    # (+,+): p = 2/4. Com a tolerância antiga (1e-9), (-,+) contaria e daria 3/4.
    passo = 1 / (27720 * 840 * 27720)
    d = [0.5, -(0.5 - passo)]
    assert A.permutacao_de_sinais(d)["p"] == pytest.approx(2 / 4)


# 6 · N do ensaio = N de participantes AFI

def test_gerar_entrega_n_participantes_afi():
    linhas, verdade = E.gerar(np.random.default_rng(E.SEMENTE), 10, "h1_metade")
    grupos = {l[0]: l[1] for l in linhas}
    assert len(grupos) == 10 and set(grupos.values()) == {"afi"}
    assert verdade["n_afi"] == 10 and verdade["n_tipicos"] == 0
    # a análise recebe os 10 no grupo confirmatório
    pessoas = sorted(grupos)
    assert A.so_o_grupo_confirmatorio(pessoas, grupos) == pessoas


def test_tipicos_a_parte_e_fora_do_confirmatorio():
    linhas, verdade = E.gerar(np.random.default_rng(1), 4, "h1_metade", n_tipicos=3)
    grupos = {l[0]: l[1] for l in linhas}
    assert sum(1 for g in grupos.values() if g == "afi") == 4
    assert sum(1 for g in grupos.values() if g == "tipico") == 3
    assert A.so_o_grupo_confirmatorio(sorted(grupos), grupos) == [
        "P001", "P002", "P003", "P004"]
    # "metade" é metade dos AFI
    assert verdade["ganho_por_pessoa"][:4] == [0.30, 0.30, 0.0, 0.0]


