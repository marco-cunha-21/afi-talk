#!/usr/bin/env python3
"""Tabelas da bateria do Holm sobre a 1a e a 1b (resultados/tabelas.md e resumo.json).

Uso: python tabela.py [pasta dos resultados] [pasta dos resultados de ../sequencia]

Lê os a<N>.json desta bateria (semente 20261125) e, para a comparação, os a<N>.json já
publicados da bateria da sequência (semente 20261006), que não são alterados.
"""
import json
import os
import sys

import numpy as np

AQUI = os.path.dirname(os.path.abspath(__file__))
PASTA = sys.argv[1] if len(sys.argv) > 1 else os.path.join(AQUI, "resultados")
ANTIGA = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
    os.path.dirname(AQUI), "sequencia", "resultados")
NS = (3, 5, 8, 12)
FORMAS = ("S1", "S2")
NULAS = ("G0", "P1", "P2", "P3", "P4", "P5")
EFEITO = ("W10", "W15")


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def pct(x):
    return "{:.2f}".format(100 * x).replace(".", ",")


def com_ic(v):
    return "{} [{}; {}]".format(pct(v["taxa"]), pct(v["wilson95"][0]), pct(v["wilson95"][1]))


def le(pasta):
    js = {}
    for N in NS:
        arq = os.path.join(pasta, "a{}.json".format(N))
        if os.path.exists(arq):
            with open(arq, encoding="utf-8") as fh:
                js[N] = json.load(fh)
    return js


def verdade(d, cel):
    """(1a verdadeira, 1b verdadeira, 1c verdadeira pelas três notas)."""
    combo, hb = d["familias"][cel]
    return (d["theta1"][cel] > 0, hb == "verdadeira", min(d["d2_combos"][combo][1]) > 0)


def maximo(js, chave, celulas, formas=FORMAS, ns=None):
    """A maior taxa entre as células, as formas e os N dados, com a célula onde ocorre."""
    melhor = None
    for N, d in js.items():
        if ns and N not in ns:
            continue
        for f in formas:
            for c in celulas:
                v = d["celulas"][f][c][chave]
                if melhor is None or v["taxa"] > melhor["taxa"]:
                    melhor = {"taxa": v["taxa"], "n": v["n"], "replicas": d["replicas"],
                              "wilson95": v["wilson95"], "forma": f, "celula": c, "N": N}
    return melhor


def da_bateria_antiga(d, f, cel):
    """Sequência fixa (1a, depois 1b, depois 1c, cada uma a 4%) lida das contagens publicadas.

    1a = d1; 1a e 1b = d1_e_b_regra_anterior; as três = d1_e_d2_e_b_regra_anterior (nessa
    bateria a escolha forçada exige as três versões, como a 1c registrada; a regra anterior
    usa só a média por token, que essa bateria não conta em separado).
    Pelo menos uma conclusão falsa: se a 1a é nula, d1; se a 1a é verdadeira e a 1b nula,
    d1_e_b_regra_anterior; se as duas são verdadeiras e a escolha forçada nula, as três.
    """
    x = d["celulas"][f][cel]
    R = d["replicas"]
    va, vb, vc = verdade(d, cel)
    if not va:
        k = x["d1"]["n"]
    elif not vb:
        k = x["d1_e_b_regra_anterior"]["n"]
    elif not vc:
        k = x["d1_e_d2_e_b_regra_anterior"]["n"]
    else:
        k = None
    conta = lambda n: {"n": n, "taxa": n / R, "wilson95": wilson(n, R)}
    return {"a": conta(x["d1"]["n"]), "b": conta(x["d1_e_b_regra_anterior"]["n"]),
            "c": conta(x["d1_e_d2_e_b_regra_anterior"]["n"]),
            "fwer": conta(k) if k is not None else None}


def main():
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
        return
    js, ant = le(PASTA), le(ANTIGA)
    if not js:
        raise SystemExit("nenhum resultado em " + PASTA)
    um = next(iter(js.values()))
    o = ["# Holm sobre a 1a e a 1b, e a 1c depois das duas (dados sintéticos)", "",
         "Gerado por `tabela.py` a partir dos JSON desta pasta. Semente raiz {}; ".format(
             um["semente_raiz"])
         + ", ".join("N = {}: {} réplicas".format(N, d["replicas"]) for N, d in js.items())
         + ". Porcentagens com o intervalo de Wilson de 95%. Regra: " + um["regra"] + ". "
         "Geradores, formas e células da bateria da semente 20261006 (`../sequencia`). "
         "G0: nenhuma das três comparações tem efeito. P1, P2 e P4: a 1a é verdadeira e a 1b é "
         "nula. P3: a 1a e a 1b são verdadeiras e uma versão da escolha forçada não tem efeito. "
         "P5: a 1b é verdadeira e a 1a é nula. W10 e W15: as três são verdadeiras, com ganho de "
         "10 e de 15 pontos na 1a e na escolha forçada. S1: ganho simétrico; S2: o Personalizado "
         "falha em 20% dos participantes. \"Sequência fixa\": 1a a 4%; se sustentada, 1b a 4%; "
         "se sustentada, 1c a 4%, contada nas mesmas réplicas. Em P3, a versão sem efeito é a "
         "calibrada pelo silêncio; pela regra anterior (média por token) a 1c é verdadeira nessa "
         "célula, e por isso não há conclusão falsa possível.", ""]
    for f in FORMAS:
        o += ["## Pelo menos uma conclusão falsa, forma " + f, "",
              "| célula | N | Holm: pelo menos uma falsa | 1a sustentada por engano | "
              "1b sustentada por engano | 1c sustentada por engano | sequência fixa, 1c pela "
              "média por token (regra anterior) | sequência fixa, 1c pelas três notas |",
              "|---|---|---|---|---|---|---|---|"]
        for c in NULAS:
            for N, d in js.items():
                x = d["celulas"][f][c]
                va, vb, vc = verdade(d, c)
                j17 = 1   # média por token, a nota que decidia a 1c na regra anterior
                c17 = d["d2_combos"][d["familias"][c][0]][1][j17] > 0
                o.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    c, N, com_ic(x["fwer"]),
                    "não se aplica" if va else com_ic(x["erro_a"]),
                    "não se aplica" if vb else com_ic(x["erro_b"]),
                    "não se aplica" if vc else com_ic(x["erro_c"]),
                    com_ic(x["seq_fwer_17_11"]) if not (va and vb and c17) else "não se aplica",
                    com_ic(x["seq_fwer_tres"])))
        o.append("")
    for f in FORMAS:
        o += ["## Poder de cada hipótese, forma " + f, "",
              "Só aparecem as hipóteses verdadeiras em cada célula. \"Sozinha\": o teste da "
              "hipótese no nível indicado, sem depender das outras.", "",
              "| célula | N | hipótese | Holm | sequência fixa (1c pelas três notas) | "
              "sequência fixa (1c pela regra anterior) | sozinha a 4% | sozinha a 2% |",
              "|---|---|---|---|---|---|---|---|"]
        for c in ("P1", "P3", "P5") + EFEITO:
            for N, d in js.items():
                x = d["celulas"][f][c]
                va, vb, vc = verdade(d, c)
                linhas = []
                if va:
                    linhas.append(("1a", "a_sust", "seq_a", "seq_a", "a_sozinha_4", "a_sozinha_2"))
                if vb:
                    linhas.append(("1b", "b_sust", "seq_b", "seq_b", "b_sozinha_4", "b_sozinha_2"))
                if va and vb:
                    linhas.append(("1a e 1b", "ab_sust", "seq_b", "seq_b", None, None))
                if va and vb and vc:
                    linhas.append(("1c (as três)", "abc_sust", "seq_abc_tres", "seq_abc_17_11",
                                   "c_sozinha_4", None))
                for nome, k1, k2, k3, k4, k5 in linhas:
                    o.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                        c, N, nome, com_ic(x[k1]), com_ic(x[k2]), com_ic(x[k3]),
                        com_ic(x[k4]) if k4 else "", com_ic(x[k5]) if k5 else ""))
        o.append("")
    if ant:
        o += ["## Comparação com a sequência fixa nos resultados publicados (semente 20261006)", "",
              "Colunas \"publicada\": sequência fixa (1a, depois 1b, depois a escolha forçada "
              "nas três versões, cada uma a 4%), calculada das contagens de "
              "`../sequencia/resultados/a<N>.json` (d1, d1_e_b_regra_anterior e "
              "d1_e_d2_e_b_regra_anterior). Colunas \"Holm\": esta bateria. As duas baterias "
              "têm sementes diferentes, então diferenças de até cerca de 1 ponto entre colunas "
              "são do sorteio.", "",
              "| forma | célula | N | pelo menos uma falsa: publicada | Holm | 1a: publicada | "
              "Holm | 1b: publicada | Holm | 1c: publicada | Holm |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for f in FORMAS:
            for c in NULAS + EFEITO:
                for N, d in js.items():
                    if N not in ant:
                        continue
                    x, y = d["celulas"][f][c], da_bateria_antiga(ant[N], f, c)
                    o.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                        f, c, N, com_ic(y["fwer"]) if y["fwer"] else "não se aplica",
                        com_ic(x["fwer"]) if c in NULAS else "não se aplica",
                        com_ic(y["a"]), com_ic(x["a_sust"]), com_ic(y["b"]), com_ic(x["b_sust"]),
                        com_ic(y["c"]), com_ic(x["c_sust"])))
        o.append("")
    resumo = {
        "semente_raiz": um["semente_raiz"], "replicas": {N: d["replicas"] for N, d in js.items()},
        "a_G0_pelo_menos_uma_falsa": {f: maximo(js, "fwer", ["G0"], [f]) for f in FORMAS},
        "b_1a_verdadeira_1b_nula_1b_por_engano": maximo(js, "erro_b", ["P1", "P2", "P4"]),
        "c_1b_verdadeira_1a_nula_1a_por_engano": {f: maximo(js, "erro_a", ["P5"], [f])
                                                   for f in FORMAS},
        "d_1a_1b_verdadeiras_1c_por_engano": maximo(js, "erro_c", ["P3"]),
        "maior_fwer_em_qualquer_celula": maximo(js, "fwer", NULAS),
        "sem_valor_p": {N: {k: sum(d["celulas"][f][c][k]["n"] for f in FORMAS for c in NULAS + EFEITO)
                            for k in ("a_sem_p", "b_sem_p", "c_sem_p")} for N, d in js.items()},
        "sha256_programa": um["sha256_programa"]}
    o += ["## Máximos citados no texto", "",
          "| o que | valor | onde |", "|---|---|---|"]
    def linha(nome, m):
        o.append("| {} | {} | {}, {}, N = {} |".format(nome, com_ic(m), m["forma"], m["celula"], m["N"]))
    for f in FORMAS:
        linha("sem efeito algum (G0), pelo menos uma conclusão falsa, " + f,
              resumo["a_G0_pelo_menos_uma_falsa"][f])
    linha("1a verdadeira e 1b nula (P1, P2, P4): 1b sustentada por engano",
          resumo["b_1a_verdadeira_1b_nula_1b_por_engano"])
    for f in FORMAS:
        linha("1b verdadeira e 1a nula (P5): 1a sustentada por engano, " + f,
              resumo["c_1b_verdadeira_1a_nula_1a_por_engano"][f])
    linha("1a e 1b verdadeiras, uma versão da escolha forçada nula (P3): 1c por engano",
          resumo["d_1a_1b_verdadeiras_1c_por_engano"])
    linha("maior taxa de pelo menos uma conclusão falsa em qualquer célula",
          resumo["maior_fwer_em_qualquer_celula"])
    o += ["", "sha256 de `analise/analise_do_estudo.py` registrado: " + um["sha256_programa"][:12]]
    with open(os.path.join(PASTA, "tabelas.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(o) + "\n")
    with open(os.path.join(PASTA, "resumo.json"), "w", encoding="utf-8") as fh:
        json.dump(resumo, fh, indent=1, ensure_ascii=False)
    print("gravados tabelas.md e resumo.json em", PASTA)


if __name__ == "__main__":
    main()
