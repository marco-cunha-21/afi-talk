#!/usr/bin/env python3
"""Bateria do procedimento de Holm sobre as hipóteses 1a e 1b, com a 1c depois das duas
(dados sintéticos; Protocolo detalhado, seção 8).

Uso:
  python holm_1a_1b_depois_1c.py A <N> <replicas> <saida.json> <calibracao.json> [retomada.json]

Os geradores, as formas S1 e S2, as células G0, P1 a P5, W10 e W15 e a ligação entre a primeira
comparação e a escolha forçada são os de ../sequencia/sequencia_completa.py (semente 20261006);
a calibração é a de ../sequencia/resultados/calibracao.json. A semente é 20261125 e a regra é a
registrada:

  1. Holm a 4% sobre a 1a e a 1b: o menor dos dois valores p contra 2%; se passar, o outro
     contra 4%. Se o menor não passar de 2%, nenhuma das duas é sustentada.
  2. Se uma das duas não tem valor p (teste degenerado), a outra é testada sozinha a 4% e a
     1c fica sem veredito.
  3. 1c a 4%, só se a 1a e a 1b forem sustentadas, pelo maior dos três valores p unilaterais
     (um por versão da nota da escolha forçada).

Os valores p vêm do programa de análise: _decidir_pelas_frases_fixas (1a e cada versão da
escolha forçada) e teste_da_h1b_dois_metodos (1b, o maior dos dois valores p). A decisão da
família é escrita aqui (decide_holm_1a_1b_depois_1c) e, a cada réplica, conferida contra
decidir_a_h1, a função que o programa de análise aplica ao estudo.

Nas mesmas réplicas é contada também a sequência fixa anterior (1a a 4%; se sustentada, 1b a
4%; se sustentada, 1c a 4%), com a 1c pela nota de média por token e com a 1c pelo maior dos
três valores p. As chaves dessas contagens terminam em _17_11 e _tres.

Mede a taxa de pelo menos uma conclusão falsa sob o nulo global e sob nulos parciais, a taxa
de cada hipótese nula sustentada por engano e o poder de cada hipótese, com 3, 5, 8 e 12
participantes. Não cobre fala apráxica, o Whisper real nem a correlação real entre os testes.

Retomada: com o sexto argumento, o estado (contagens e estado dos geradores) é gravado a cada
1.000 réplicas e uma execução interrompida continua de onde parou, com o mesmo resultado.
"""
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np
import scipy

AQUI = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(AQUI)
RAIZ = os.path.dirname(SIM)
sys.path.insert(0, os.path.join(RAIZ, "analise"))
import analise_do_estudo as A  # noqa: E402

with open(A.__file__, "rb") as _f:
    SHA_PROGRAMA = hashlib.sha256(_f.read()).hexdigest()

sys.path.insert(0, os.path.join(SIM, "h1"))
import a_h1  # noqa: E402
sys.modules.pop("comum", None)
sys.path.remove(os.path.join(SIM, "h1"))
sys.path.insert(0, os.path.join(SIM, "entre_pessoas"))
import gerador as G  # noqa: E402
import sim_jack_ig as SJI  # noqa: E402
assert a_h1.prog is A and SJI.U.prog is A

SEMENTE = 20261125
K = 20
SJI.K = K
FORMAS = ("S1", "S2")
VERSOES = ("soma", "media_por_token", "calibrada_silencio")
VERSAO_DE_17_11 = "media_por_token"
C_LIGA, R_VERS = 0.5, 0.7
ALFA = A.ALFA_DA_H1
TETAS = (0.0, 0.10, 0.15)
D2_COMBOS = {"0_000": (0.0, (0, 0, 0)), "15_000": (0.15, (0, 0, 0)),
             "15_lfc": (0.15, (0.15, 0.15, 0.0)), "15_t15": (0.15, (0.15, 0.15, 0.15)),
             "0_t15": (0.0, (0.15, 0.15, 0.15)), "10_t10": (0.10, (0.10, 0.10, 0.10))}
# célula: (escolha forçada, Entre-pessoas igualado). G0 é o nulo global; P1 a P5, nulos parciais;
# W10 e W15, poder.
FAMILIAS = {"G0": ("0_000", "nula"), "P1": ("15_000", "nula"), "P2": ("15_lfc", "nula"),
            "P3": ("15_lfc", "verdadeira"), "P4": ("15_t15", "nula"),
            "P5": ("0_t15", "verdadeira"), "W10": ("10_t10", "verdadeira"),
            "W15": ("15_t15", "verdadeira")}
THETA1 = {"G0": 0.0, "P1": 0.15, "P2": 0.15, "P3": 0.15, "P4": 0.15, "P5": 0.0,
          "W10": 0.10, "W15": 0.15}
CHAVES = ["a_sust", "b_sust", "c_sust", "ab_sust", "abc_sust",
          "erro_a", "erro_b", "erro_c", "fwer",
          "a_sozinha_4", "a_sozinha_2", "b_sozinha_4", "b_sozinha_2", "c_sozinha_4",
          "seq_a", "seq_b", "seq_c_17_11", "seq_abc_17_11", "seq_fwer_17_11",
          "seq_c_tres", "seq_abc_tres", "seq_fwer_tres",
          "a_sem_p", "b_sem_p", "c_sem_p"]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def p_das_frases_fixas(D):
    """Valor p unilateral do teste do programa; None se o programa não dá veredito."""
    _, dec = A._decidir_pelas_frases_fixas(D)
    if dec["veredito"] is None:
        return None
    return dec["teste"]["p"]


def p_da_1b(teste):
    return teste["p"] if teste.get("status") == "calculado" else None


def decide_holm_1a_1b_depois_1c(pa, pb, pcs, alfa=ALFA):
    """(1a sustentada, 1b sustentada, 1c sustentada) pela regra registrada."""
    if pa is None or pb is None:
        a = pa is not None and pa <= alfa
        b = pb is not None and pb <= alfa
        return a, b, False
    if min(pa, pb) > alfa / 2:
        return False, False, False
    # o menor passou de 2% e está sustentado; o outro é sustentado se não passar de 4%
    a, b = pa <= alfa, pb <= alfa
    pc = None if any(p is None for p in pcs) else max(pcs)
    c = bool(a and b and pc is not None and pc <= alfa)
    return bool(a), bool(b), c


def confere_com_o_programa(pa, pb, a, b):
    """decidir_a_h1, do programa de análise, dá a mesma decisão para a 1a e a 1b."""
    def teste(p):
        return {"veredito": p <= ALFA, "p": p, "motivo": "", "n": 8}
    sem_efeito_na_1c = {"p_por_versao": {v: 0.5 for v in A.VERSOES_DA_1C}, "n": 8, "motivo": ""}
    h = A.decidir_a_h1(teste(pa), teste(pb), sem_efeito_na_1c)
    if (h["1a"]["estado"] == "sustentada", h["1b"]["estado"] == "sustentada") != (a, b):
        raise RuntimeError("Holm diferente do programa: pa={} pb={}".format(pa, pb))


def calibracao(arq):
    with open(arq) as fh:
        return {(k.split("_")[0], float(k.split("_")[1])): v for k, v in json.load(fh).items()}


def mundos_h1b():
    nomes = list(G.MUNDOS)
    par_n, par_v = G.MUNDOS["entre_alta"], G.MUNDOS["entre_media"]
    mu_n = G.centros(np.random.SeedSequence([SEMENTE, 99, nomes.index("entre_alta")]))
    mu_v = G.centros(np.random.SeedSequence([SEMENTE, 99, nomes.index("entre_media")]))
    return par_n, mu_n, par_v, mu_v


def h1b_teste(par, mu, N, rng, desloc):
    Xtr, Xte = G.falantes(par, mu, N, rng)
    d2 = G.distancias(Xtr, Xte).astype(np.float32)
    g = SJI.ganhos(d2, N, rng)
    gm = [SJI.ganhos(d2, N, rng, fora=k) for k in range(N)]
    ganhos = {k: float(v - desloc) for k, v in enumerate(g)}
    medias = {k: float(gm[k].mean() - desloc) for k in range(N)}
    return A.teste_da_h1b_dois_metodos(ganhos, medias, alfa=ALFA)


def piloto_th(par_n, mu_n, N, rng, piloto):
    return float(np.mean([SJI.ganhos(G.distancias(*G.falantes(par_n, mu_n, N, rng))
                                     .astype(np.float32), N, rng).mean()
                          for _ in range(piloto)]))


def grava(obj, arq):
    tmp = arq + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
    os.replace(tmp, arq)


def parte_a(N, R, saida, arq_cal, retomada=None, piloto=1000):
    t0 = time.time()
    cal = calibracao(arq_cal)
    par_n, mu_n, par_v, mu_v = mundos_h1b()
    rng_b = np.random.default_rng(np.random.SeedSequence([SEMENTE, 2, N]))
    rng_a = {f: np.random.default_rng(np.random.SeedSequence([SEMENTE, 3, N, i]))
             for i, f in enumerate(FORMAS)}
    cont = {(f, c, k): 0 for f in FORMAS for c in FAMILIAS for k in CHAVES}
    h1b_deg = {"nula": 0, "verdadeira": 0}
    feito, lote, antes, retomadas = 0, 200, 0.0, 0
    if retomada and os.path.exists(retomada):
        with open(retomada, encoding="utf-8") as fh:
            e = json.load(fh)
        if (e["N"], e["R"], e["semente"], e["sha"]) != (N, R, SEMENTE, SHA_PROGRAMA):
            raise SystemExit("o arquivo de retomada é de outra execução")
        th, feito, antes, retomadas = e["th"], e["feito"], e["segundos"], e["retomadas"] + 1
        h1b_deg = e["h1b_deg"]
        cont = {tuple(k.split("|")): v for k, v in e["cont"].items()}
        rng_b.bit_generator.state = e["rng_b"]
        for f in FORMAS:
            rng_a[f].bit_generator.state = e["rng_a"][f]
        print("retomando em %d/%d" % (feito, R), flush=True)
    else:
        rp = np.random.default_rng(np.random.SeedSequence([SEMENTE, 1, N, 0]))
        th = piloto_th(par_n, mu_n, N, rp, piloto)
    while feito < R:
        r = min(lote, R - feito)
        D1 = {(f, t): a_h1.gera(rng_a[f], r, N, f, cal[(f, t)])[0] for f in FORMAS for t in TETAS}
        Z = {f: [a_h1.gera(rng_a[f], r, N, f, cal[(f, 0.0)])[0] for _ in range(4)]
             for f in FORMAS}
        for i in range(r):
            tb = {"nula": h1b_teste(par_n, mu_n, N, rng_b, th),
                  "verdadeira": h1b_teste(par_v, mu_v, N, rng_b, 0.0)}
            for k, t in tb.items():
                h1b_deg[k] += int(t.get("status") != "calculado")
            pbs = {k: p_da_1b(t) for k, t in tb.items()}
            for f in FORMAS:
                pas = {t: p_das_frases_fixas(D1[(f, t)][i]) for t in TETAS}
                comum = np.sqrt(R_VERS) * Z[f][0][i]
                pcd = {}
                for nome, (t1, mus) in D2_COMBOS.items():
                    base = np.sqrt(C_LIGA) * (D1[(f, t1)][i] - t1)
                    pcd[nome] = [p_das_frases_fixas(m + base + np.sqrt(1 - C_LIGA) * (
                        comum + np.sqrt(1 - R_VERS) * Z[f][1 + j][i]))
                        for j, m in enumerate(mus)]
                for cel, (combo, hb) in FAMILIAS.items():
                    pa, pb, pcs = pas[THETA1[cel]], pbs[hb], pcd[combo]
                    mus = D2_COMBOS[combo][1]
                    nulo_a = THETA1[cel] == 0.0
                    nulo_b = hb == "nula"
                    nulo_c = min(mus) == 0                    # 1c pelas três notas
                    j17 = VERSOES.index(VERSAO_DE_17_11)
                    nulo_c17 = mus[j17] == 0                  # 1c pela média por token
                    a, b, c = decide_holm_1a_1b_depois_1c(pa, pb, pcs)
                    if pa is not None and pb is not None:
                        confere_com_o_programa(pa, pb, a, b)
                    pc = None if any(p is None for p in pcs) else max(pcs)
                    a4 = pa is not None and pa <= ALFA
                    b4 = pb is not None and pb <= ALFA
                    c4 = pc is not None and pc <= ALFA
                    c17 = pcs[j17] is not None and pcs[j17] <= ALFA
                    sa, sb = a4, a4 and b4
                    sc17, sc3 = sb and c17, sb and c4
                    x = lambda k, v: cont.__setitem__((f, cel, k), cont[(f, cel, k)] + int(v))
                    x("a_sust", a); x("b_sust", b); x("c_sust", c)
                    x("ab_sust", a and b); x("abc_sust", a and b and c)
                    x("erro_a", a and nulo_a); x("erro_b", b and nulo_b); x("erro_c", c and nulo_c)
                    x("fwer", (a and nulo_a) or (b and nulo_b) or (c and nulo_c))
                    x("a_sozinha_4", a4); x("b_sozinha_4", b4); x("c_sozinha_4", c4)
                    x("a_sozinha_2", pa is not None and pa <= ALFA / 2)
                    x("b_sozinha_2", pb is not None and pb <= ALFA / 2)
                    x("seq_a", sa); x("seq_b", sb)
                    x("seq_c_17_11", sc17); x("seq_abc_17_11", sc17)
                    x("seq_fwer_17_11", (sa and nulo_a) or (sb and nulo_b) or (sc17 and nulo_c17))
                    x("seq_c_tres", sc3); x("seq_abc_tres", sc3)
                    x("seq_fwer_tres", (sa and nulo_a) or (sb and nulo_b) or (sc3 and nulo_c))
                    x("a_sem_p", pa is None); x("b_sem_p", pb is None); x("c_sem_p", pc is None)
        feito += r
        print("A N=%d %d/%d %.0fs" % (N, feito, R, antes + time.time() - t0), flush=True)
        if retomada and (feito % 1000 == 0 or feito == R):
            grava({"N": N, "R": R, "semente": SEMENTE, "sha": SHA_PROGRAMA, "th": th,
                   "feito": feito, "segundos": antes + time.time() - t0,
                   "retomadas": retomadas, "h1b_deg": h1b_deg,
                   "cont": {"|".join(k): v for k, v in cont.items()},
                   "rng_b": rng_b.bit_generator.state,
                   "rng_a": {f: rng_a[f].bit_generator.state for f in FORMAS}}, retomada)
    celulas = {}
    for (f, c, k), v in cont.items():
        celulas.setdefault(f, {}).setdefault(c, {})[k] = {"n": int(v), "taxa": v / R,
                                                          "wilson95": wilson(int(v), R)}
    out = {"SINTETICO": True, "semente_raiz": SEMENTE, "K": K,
           "regra": ("Holm a 4% sobre a 1a e a 1b (menor p contra 2%, depois o outro contra 4%); "
                     "1c a 4%, pelo maior dos três valores p, só se as duas forem sustentadas"),
           "c_ligacao_1a_escolha_forcada": C_LIGA,
           "r_entre_versoes": R_VERS, "programa": "analise/analise_do_estudo.py",
           "funcoes_do_programa": ["_decidir_pelas_frases_fixas", "teste_da_h1b_dois_metodos",
                                   "decidir_a_h1 (só na conferência)"],
           "sha256_programa": SHA_PROGRAMA, "python": platform.python_version(),
           "numpy": np.__version__, "scipy": scipy.__version__, "parte": "A", "N": N,
           "replicas": R, "piloto": piloto, "ganho_verdadeiro_entre_alta_centrado": th,
           "calibracao_a_h1": {"{}_{}".format(f, t): v for (f, t), v in cal.items()},
           "h1b_sem_teste_calculado": h1b_deg, "celulas": celulas,
           "familias": {k: list(v) for k, v in FAMILIAS.items()}, "theta1": THETA1,
           "d2_combos": {k: [v[0], list(v[1])] for k, v in D2_COMBOS.items()},
           "versao_da_1c_em_17_11": VERSAO_DE_17_11,
           "retomadas": retomadas, "segundos": antes + time.time() - t0}
    grava(out, saida)
    print(saida, "%.0fs" % out["segundos"], flush=True)


def main(argv):
    if argv[1:] in (["-h"], ["--help"]):
        print(__doc__)
        return
    if len(argv) >= 6 and argv[1] == "A":
        parte_a(int(argv[2]), int(argv[3]), argv[4], argv[5], argv[6] if len(argv) > 6 else None)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
