"""Tabela por participante: UAR, acurácia, ganho e intervalos individuais (campos 16, 17,
18 e 20 do pré-registro).
"""
import hashlib
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from .chaves import CAUSAS_SEM_RESPOSTA_DO_GENERICO, CHAVES, NIVEL_DO_IC
from .leitura import (
    _e_gravacao, causa_disponivel, empatadas_do_predito, frases_avaliaveis, gravacoes_ausentes)


def _wilson(k, n, z):
    """Intervalo de Wilson para uma proporção."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    centro = (p + z * z / (2 * n)) / d
    meia = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(centro - meia, 0.0), min(centro + meia, 1.0)


def _ic_newcombe(a, b, c, d, nivel=0.95):
    """(diferença, inferior, superior): intervalo de escore de Newcombe (1998) para a
    diferença de proporções pareadas, com o termo de correlação e sem correção de
    continuidade (Protocolo, seção 7).

    `a`, `b`, `c` e `d` são as células da tabela 2x2 dos pares: os dois acertaram, só o
    primeiro acertou, só o segundo acertou, os dois erraram. Recusa n = 0.
    """
    n = a + b + c + d
    if n <= 0:
        raise ValueError("intervalo pareado sem pares: n = 0")
    delta = (b - c) / n
    z = float(stats.norm.ppf(0.5 + nivel / 2))
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = _wilson(a + b, n, z)
    l2, u2 = _wilson(a + c, n, z)
    # correlação das duas marginais; zero quando uma margem é degenerada
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    phi = ((a * d - b * c) / np.sqrt(denom)) if denom > 0 else 0.0
    phi = float(min(max(phi, -1.0), 1.0))
    termo_lo = (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2
    termo_hi = (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2
    inferior = delta - np.sqrt(max(termo_lo, 0.0))
    superior = delta + np.sqrt(max(termo_hi, 0.0))
    return float(delta), float(max(inferior, -1.0)), float(min(superior, 1.0))

SEMENTE_DO_BOOTSTRAP = CHAVES["semente_bootstrap_duplo"]

B_BOOTSTRAP = CHAVES["replicas_bootstrap_duplo"]


def semente_do_participante(pessoa, semente_base=SEMENTE_DO_BOOTSTRAP):
    """A semente da reamostragem dupla de um participante.

    Regra registrada: ``[semente_base, int(sha256(código UTF-8)[:8 bytes])]``, entregue a
    ``np.random.default_rng`` (que a passa por ``SeedSequence``). Determinística (mesmo código,
    mesmo sorteio), independente da ordem de processamento e de o código ser numérico; derivar
    de `int(pessoa[1:])` daria a mesma semente a todo código não numérico.
    """
    h = hashlib.sha256(str(pessoa).encode("utf-8")).digest()
    return [int(semente_base), int.from_bytes(h[:8], "big")]


def _delta_por_frase(pares_por_frase):
    """A média das diferenças dentro de cada frase, uma por frase."""
    return np.array([float(np.mean(a) - np.mean(b))
                     for a, b in pares_por_frase])

TOLERANCIA_DA_VARIANCIA_NA_FRASE = 1e-12


def _wald_gl_efetivos_detalhe(pares_por_frase, nivel=None):
    """O intervalo de Wald com graus de liberdade efetivos, com as partes da conta.

    Alvo: o ganho do participante com as frases fixas, a média, com peso igual por frase, das
    diferenças de acerto dentro de cada frase (a diferença de UAR sobre os pares). A única
    incerteza é quais gravações saíram de cada frase; as frases não são sorteadas.

    Piso por frase (Protocolo, seção 7): a variância de cada frase é pelo menos 1/n_f, a
    variância amostral de uma discordância em n_f pares. Sem o piso, uma frase sem variação
    entraria com variância zero, e o intervalo estreitaria quando outra frase passa a variar.
    O quantil é sempre o t com os graus de liberdade de Welch e Satterthwaite sobre as
    variâncias com o piso, também quando nenhuma frase varia. Sem frase com dois pares ou mais,
    a fórmula não se define, e vale o mínimo de 1 grau de liberdade (`gl_no_minimo`).
    """
    if nivel is None:
        nivel = NIVEL_DO_IC
    difs = [np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
            for a, b in pares_por_frase]
    difs = [d for d in difs if len(d) > 0]
    J = len(difs)
    if J == 0:
        return None
    n = np.array([len(d) for d in difs], dtype=float)
    m = np.array([float(d.mean()) for d in difs])
    centro = float(m.mean())
    estimavel = n >= 2
    s2 = np.zeros(J)
    for j, d in enumerate(difs):
        if estimavel[j]:
            bruto = (float(np.sum(d ** 2)) - n[j] * m[j] ** 2) / (n[j] - 1)
            s2[j] = 0.0 if bruto <= TOLERANCIA_DA_VARIANCIA_NA_FRASE else bruto
    piso = 1.0 / n
    com_variacao = bool(np.any(s2[estimavel] > 0)) if estimavel.any() else False
    no_piso = ~estimavel | (s2 < piso * (1 - 1e-12))
    s2 = np.maximum(s2, piso)
    v = s2 / n
    soma = float(v.sum())
    ve = v[estimavel]
    denom = float(np.sum(ve ** 2 / (n[estimavel] - 1))) if estimavel.any() else 0.0
    gl_no_minimo = denom <= 0.0
    gl = 1.0 if gl_no_minimo else soma ** 2 / denom
    quantil = float(stats.t.ppf(1 - (1 - nivel) / 2, max(gl, 1.0)))
    piso_aplicado = bool(no_piso.any())
    ep = float(np.sqrt(soma) / J)
    lo = float(np.clip(centro - quantil * ep, -1.0, 1.0))
    hi = float(np.clip(centro + quantil * ep, -1.0, 1.0))
    return {"ic": [lo, hi], "centro": centro, "ep": ep,
            "gl_efetivos": float(gl), "gl_no_minimo": bool(gl_no_minimo),
            "quantil": quantil, "piso_aplicado": piso_aplicado,
            "frases_no_piso": int(no_piso.sum()), "sem_variacao": not com_variacao,
            "frases": J, "frases_com_um_par": int((~estimavel).sum()),
            "nivel": nivel}

MIN_FRASES_DO_INTERVALO_INDIVIDUAL = 2


def _ic_bootstrap_duplo(pares_por_frase, semente, replicas=None):
    """Reamostra frases e, dentro de cada uma, as gravações.

    As duas camadas existem porque há duas fontes de variação: quais frases entraram no banco e
    quais gravações saíram daquela frase. Reamostrar só as frases ignora a segunda; só as
    gravações ignora a primeira.
    """
    k = len(pares_por_frase)
    if k < 2:
        return None, None
    B = int(replicas) if replicas else B_BOOTSTRAP
    rng = np.random.default_rng(semente)
    diffs = [np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
             for a, b in pares_por_frase]
    m = B * k
    # médias internas: uma matriz (k, m), com m sorteios independentes por frase
    internas = np.empty((k, m), dtype=float)
    for f, d in enumerate(diffs):
        n = len(d)
        if n == 0:
            internas[f, :] = np.nan
            continue
        idx = rng.integers(0, n, size=(m, n))
        internas[f, :] = d[idx].mean(axis=1)
    if not np.all(np.isfinite(internas)):
        return None, None
    escolhidas = rng.integers(0, k, size=(B, k))
    posicoes = np.arange(B * k).reshape(B, k)
    amostras = internas[escolhidas, posicoes].mean(axis=1)
    return float(np.percentile(amostras, 2.5)), float(np.percentile(amostras, 97.5))


def _pares_por_frase(chaves_comuns, a, b):
    """{frase: (acertos do alvo, acertos da referência)} -> lista de pares."""
    por = defaultdict(lambda: ([], []))
    for k in chaves_comuns:
        frase = k[0]
        por[frase][0].append(a[k])
        por[frase][1].append(b[k])
    return [(np.array(va), np.array(vb)) for _, (va, vb) in sorted(por.items())]


def _acertos_por_chave_do_par(linhas_da_cond, tem_coluna):
    """({chave do par: acerto}, {(frase, sessão): número de linhas}) de uma condição.

    Com a coluna `gravacao`, a chave é (frase, sessão, gravação): o par é o mesmo áudio nas
    duas condições. Sem ela, a chave é a posição dentro de (frase, sessão), e quem chama exige
    a mesma contagem nas duas condições.
    """
    acertos, contador = {}, defaultdict(int)
    for l in linhas_da_cond:
        g = (l["frase"], l["sessao"])
        chave = (g[0], g[1], l["gravacao"]) if tem_coluna else (g[0], g[1], contador[g])
        acertos[chave] = l["acerto"]
        contador[g] += 1
    return acertos, dict(contador)


def _pares_do_contraste(pessoa, alvo, ref, linhas_alvo, linhas_ref):
    """(a, b, erro): os acertos das duas condições por chave do par, ou o motivo de não haver par.

    Sem linhas da referência, o sistema está indisponível para o participante (campo 22) e o
    bloco sai com `condicao_ausente`.
    """
    if linhas_alvo and not linhas_ref:
        return None, None, {"erro": "sem pares", "condicao_ausente": ref}
    com = sum(1 for l in linhas_alvo + linhas_ref if l.get("gravacao"))
    total = len(linhas_alvo) + len(linhas_ref)
    if 0 < com < total:
        return None, None, {"erro": (
            "no participante {}, {} de {} linhas de {} e {} têm a coluna `gravacao` e as "
            "outras não; o par se forma pela gravação em todas as linhas ou em "
            "nenhuma.".format(pessoa, com, total, alvo, ref))}
    tem_coluna = com > 0
    a, cont_a = _acertos_por_chave_do_par(linhas_alvo, tem_coluna)
    b, cont_b = _acertos_por_chave_do_par(linhas_ref, tem_coluna)
    desiguais = [] if tem_coluna else sorted(
        g for g in set(cont_a) | set(cont_b) if cont_a.get(g, 0) != cont_b.get(g, 0))
    if desiguais:
        f0, s0 = desiguais[0]
        return None, None, {"erro": (
            "contagem de gravações diferente entre {} e {} em {} grupo(s) (frase, sessão) "
            "do participante {}. O primeiro é frase {!r}, sessão {}: {} contra {}. Sem a "
            "coluna `gravacao` não se sabe qual gravação falta, e o par não se "
            "forma.".format(alvo, ref, len(desiguais), pessoa, f0, s0,
                            cont_a.get((f0, s0), 0), cont_b.get((f0, s0), 0)))}
    return a, b, None


def _tabela_2x2_e_newcombe(va, vb):
    """Tabela 2x2 dos pares e o intervalo de escore de Newcombe (Protocolo, seção 7).

    A tabela só existe com acerto 0 ou 1; o par com acerto 1/k (empate na maior nota) fica
    fora dela e é contado.
    """
    inteiros = ((va == 0) | (va == 1)) & ((vb == 0) | (vb == 1))
    va0, vb0 = va[inteiros], vb[inteiros]
    tabela = {"os_dois_acertaram": int(np.sum((va0 == 1) & (vb0 == 1))),
              "so_o_primeiro_acertou": int(np.sum((va0 == 1) & (vb0 == 0))),
              "so_o_segundo_acertou": int(np.sum((va0 == 0) & (vb0 == 1))),
              "os_dois_erraram": int(np.sum((va0 == 0) & (vb0 == 0)))}
    if len(va0) == 0:
        return {"ic": None, "tabela_2x2": tabela, "pares_na_tabela": 0,
                "pares_com_fracao_fora_da_tabela": int(np.sum(~inteiros)),
                "motivo": ("não calculável: os {} pares têm acerto fracionário (empate na "
                           "maior nota) em pelo menos uma das condições, e a tabela 2x2 só "
                           "existe com acertos 0 ou 1".format(len(va)))}
    _dif, lo, hi = _ic_newcombe(*tabela.values(), NIVEL_DO_IC)
    return {"ic": [lo, hi], "tabela_2x2": tabela, "pares_na_tabela": int(len(va0)),
            "pares_com_fracao_fora_da_tabela": int(np.sum(~inteiros)), "motivo": None}


def _contraste(pessoa, alvo, ref, por_cond, tem_causa, chaves):
    """(bloco, uar, acurácia) de um contraste do participante sobre os pares de gravações.

    `uar` e `acurácia` são pares (alvo, referência) medidos nos mesmos pares do intervalo, ou
    None quando o contraste não forma par.
    """
    a, b, erro = _pares_do_contraste(pessoa, alvo, ref, por_cond[alvo], por_cond[ref])
    if erro:
        return erro, None, None
    chaves_comuns = sorted(set(a) & set(b))
    if not chaves_comuns:
        return {"erro": "sem pares"}, None, None
    va = np.array([a[k] for k in chaves_comuns])
    vb = np.array([b[k] for k in chaves_comuns])
    uar = (_uar([{"frase": k[0], "acerto": a[k]} for k in chaves_comuns]),
           _uar([{"frase": k[0], "acerto": b[k]} for k in chaves_comuns]))
    acuracia = (float(np.mean(va)), float(np.mean(vb)))
    escore = _tabela_2x2_e_newcombe(va, vb)
    pares_f = _pares_por_frase(chaves_comuns, a, b)
    det_w = _wald_gl_efetivos_detalhe(pares_f)
    semente_dele = semente_do_participante(
        pessoa, chaves.get("semente_bootstrap_duplo", SEMENTE_DO_BOOTSTRAP))
    b_dele = chaves.get("replicas_bootstrap_duplo", B_BOOTSTRAP)
    lo_b, hi_b = _ic_bootstrap_duplo(pares_f, semente_dele, b_dele)
    frases = sorted({k[0] for k in chaves_comuns})
    sem_resposta = Counter(l["causa"] for l in por_cond[alvo] + por_cond[ref]
                           if l["causa"] in CAUSAS_SEM_RESPOSTA_DO_GENERICO) if tem_causa else None
    bloco = {
        "n": len(va), "dif": float(va.mean() - vb.mean()),
        "ic_por_metodo": {
            "wald_gl_efetivos": (
                list(det_w["ic"]) if det_w is not None
                and det_w["frases"] >= MIN_FRASES_DO_INTERVALO_INDIVIDUAL else None),
            "bootstrap_duplo": [lo_b, hi_b] if lo_b is not None else None,
            "escore_somado": escore["ic"]},
        "wald_gl_efetivos_detalhe": det_w,
        "escore_somado_detalhe": {k: v for k, v in escore.items() if k != "ic"},
        "frases_no_ic_por_frase": len(pares_f),
        "delta_por_frase": dict(zip(frases, [float(x) for x in _delta_por_frase(pares_f)])),
        "gravacoes_por_frase": dict(zip(frases, [int(len(pa)) for pa, _pb in pares_f])),
        "B_do_bootstrap": b_dele,
        "semente_do_bootstrap": semente_dele,
        "gravacoes_sem_par": len(set(a) ^ set(b)),
        "causa_no_csv": tem_causa,
        "contadas_como_erro_por_causa": dict(sem_resposta) if tem_causa else None}
    return bloco, uar, acuracia


def _ganho_por_sessao(dele):
    """{sessão: UAR do Personalizado menos a do Genérico nas gravações daquela sessão}."""
    por_sessao = {}
    for sessao in sorted({l["sessao"] for l in dele}):
        pc = defaultdict(list)
        for l in dele:
            if l["sessao"] == sessao:
                pc[l["condicao"]].append(l)
        por_sessao[str(sessao)] = (_uar(pc["personalizado"]) - _uar(pc["generico"])
                                   if pc["generico"] else None)
    return por_sessao


def generico_falhou_em_tudo(linhas_do_generico, tem_causa):
    """O número de gravações quando o Genérico tem falha do programa (`falha_tecnica`) em todas
    as gravações de teste do participante; senão 0. Sem a coluna `causa`, a falha não se lê, e
    a resposta é 0.
    """
    if not (tem_causa and linhas_do_generico):
        return 0
    if all(l["causa"] == "falha_tecnica" for l in linhas_do_generico):
        return len(linhas_do_generico)
    return 0


def por_participante(linhas, pessoas, chaves):
    """A tabela por participante: frases avaliáveis, UAR e acurácia de cada condição, ganho
    contra o Genérico (no total e por sessão de teste) e os intervalos individuais.

    O intervalo do campo 18 é o de Wald com graus de liberdade de Welch-Satterthwaite
    (`ic_por_metodo["wald_gl_efetivos"]`). A reamostragem em dois estágios e o intervalo
    de escore de Newcombe são sensibilidades descritivas (Protocolo, seção 7). Nenhum teste é
    feito por participante (campo 20).
    """
    saida = {}
    avaliaveis = frases_avaliaveis(linhas, chaves)
    tem_causa = causa_disponivel(linhas)
    ausentes = gravacoes_ausentes(linhas) if tem_causa else set()
    tem_predito = bool(linhas) and "predito" in linhas[0]
    nan = (float("nan"), float("nan"))
    for pessoa in pessoas:
        dele = [l for l in linhas
                if l["pessoa"] == pessoa and l["frase"] in avaliaveis[pessoa]
                and _e_gravacao(l)
                and (l["pessoa"], l.get("gravacao")) not in ausentes]
        por_cond = defaultdict(list)
        for l in dele:
            por_cond[l["condicao"]].append(l)
        gravadas = {l["frase"] for l in linhas
                    if l["pessoa"] == pessoa and l["condicao"] == "personalizado"}
        # Sem a coluna `causa`, as contagens por causa saem None: não se sabe.
        res = {"n_frases": len(avaliaveis[pessoa]),
               "frases_fora_da_conta": sorted(gravadas - avaliaveis[pessoa]),
               "piso_de_gravacoes_por_frase": chaves["n_min_por_frase"],
               "causa_no_csv": tem_causa,
               "causas": Counter(l["causa"] for l in dele) if tem_causa else None,
               "gravacoes_marcadas_ausentes": (
                   len([g for (pp, g) in ausentes if pp == pessoa]) if tem_causa else None)}
        # Campo 22: falha do programa em todas as gravações de teste do Genérico deixa o sistema
        # indisponível para o participante, como a ausência das linhas; as falhas não contam
        # como erro e o participante sai da hipótese 1 (`h1a_frases_fixas`).
        falhas_g = generico_falhou_em_tudo(por_cond["generico"], tem_causa)
        res["generico_falhou_em_todas_as_gravacoes"] = falhas_g
        if falhas_g:
            por_cond["generico"] = []
            dele = [l for l in dele if l["condicao"] != "generico"]
        uar, acuracia = {}, {}
        for ref in ("generico", "entre_pessoas"):
            bloco, u, ac = _contraste(pessoa, "personalizado", ref, por_cond, tem_causa, chaves)
            if ref == "generico" and falhas_g:
                bloco = dict(bloco, falha_em_todas_as_gravacoes=falhas_g)
            res["personalizado_x_" + ref] = bloco
            uar[ref], acuracia[ref] = u or nan, ac or nan
        pg, pe = uar["generico"], uar["entre_pessoas"]
        ag, ae = acuracia["generico"], acuracia["entre_pessoas"]
        # Sem o Genérico, a UAR do Personalizado sai dos pares com o Entre-pessoas, com a
        # origem declarada.
        com_generico = bool(np.isfinite(pg[0]))
        usa_o_outro = not com_generico and bool(np.isfinite(pe[0]))
        res["uar"] = {"personalizado": pe[0] if usa_o_outro else pg[0],
                      "entre_pessoas": pe[1], "generico": pg[1]}
        res["empates"] = _empates_por_condicao(por_cond, tem_predito)
        res["acuracia"] = {"personalizado": ag[0] if np.isfinite(ag[0]) else ae[0],
                           "entre_pessoas": ae[1], "generico": ag[1]}
        res["origem_da_uar_personalizado"] = (
            "pares de personalizado_x_entre_pessoas: o Genérico não formou par com o "
            "Personalizado" if usa_o_outro else "pares de personalizado_x_generico")
        res["ganho_contra_o_generico"] = pg[0] - pg[1]
        res["ganho_contra_o_entre_pessoas_completo"] = pe[0] - pe[1]
        res["ganho_contra_o_generico_por_sessao"] = _ganho_por_sessao(dele)
        # Sinais opostos nas sessões 5 e 6 (campo 20): só marca.
        valores = [v for v in res["ganho_contra_o_generico_por_sessao"].values()
                   if v is not None]
        res["sessoes_divergem_em_sinal"] = (
            len(valores) == 2 and valores[0] * valores[1] < 0)
        saida[pessoa] = res
    return saida

def _empates_por_condicao(por_cond, tem_predito):
    """Campo 16: ao lado de cada UAR, por condição, o número e a fração das gravações das frases
    avaliáveis com empate na maior nota (`predito` com as frases empatadas). Sem a coluna
    `predito`, não se sabe: None."""
    saida = {}
    for cond in ("personalizado", "generico", "entre_pessoas"):
        dela = por_cond.get(cond) or []
        k = (sum(1 for l in dela if empatadas_do_predito(l.get("predito")))
             if tem_predito else None)
        saida[cond] = {"gravacoes": len(dela), "com_empate_no_topo": k,
                       "fracao_de_empate": (k / len(dela)) if dela and k is not None
                       else None}
    return saida

# Textos que valem para todos os participantes: saem uma vez, no bloco `legenda` do resultado.
LEGENDA_POR_PARTICIPANTE = {
    "uar": ("UAR nos pares do contraste: personalizado e genérico nos pares de "
            "personalizado_x_generico; entre_pessoas nos de personalizado_x_entre_pessoas"),
    "ic_por_metodo": ("wald_gl_efetivos é o intervalo do campo 18; bootstrap_duplo e "
                      "escore_somado são sensibilidades descritivas (Protocolo, seção 7)"),
    "empates": ("campo 16: por condição, gravações das frases avaliáveis e quantas empataram "
                "na maior nota; a escolha forçada, o large-v3 e os itens 13 e 23 a 26 trazem "
                "o mesmo em uar_e_empates"),
    "gravacoes_sem_par": ("gravação que só um dos dois sistemas tem; no modo pré-registrado "
                          "a análise para antes (campo 18)"),
    "generico_falhou_em_todas_as_gravacoes": (
        "número de gravações de teste quando o Genérico tem falha do programa em todas; 0 "
        "nos demais. Com falha em todas, o Genérico fica indisponível para o participante, "
        "as falhas não contam como erro e ele sai da hipótese 1 (campo 22)"),
}

PAPEL_DA_ACURACIA = (
    "desfecho secundário, descritivo (pré-registro, campo 16): proporção das "
    "gravações de teste classificadas corretamente, empate valendo 1/t, nas "
    "mesmas gravações pareadas das frases avaliáveis; sem teste e sem veredito")


def acuracia_secundaria(por_part, pessoas):
    """O desfecho secundário do campo 16 no grupo: a acurácia bruta de cada sistema por
    participante e a média entre eles, só descrição.
    """
    sistemas = ("personalizado", "generico", "entre_pessoas")
    linhas = {}
    for p in pessoas:
        ac = (por_part.get(p) or {}).get("acuracia") or {}
        linhas[p] = {s: (ac.get(s) if ac.get(s) is not None
                         and np.isfinite(ac.get(s)) else None) for s in sistemas}
    medias = {}
    for s in sistemas:
        v = [l[s] for l in linhas.values() if l[s] is not None]
        medias[s] = {"media": float(np.mean(v)) if v else None, "n": len(v)}
    return {"papel": PAPEL_DA_ACURACIA, "por_participante": linhas,
            "media_entre_participantes": medias,
            "nota": ("o Entre-pessoas daqui é o completo do acertos.csv; o igualado "
                     "tem os sorteios no arquivo próprio")}


def _uar(linhas):
    """UAR: a média, entre as frases, da proporção de acertos de cada frase (campo 17)."""
    if not linhas:
        return float("nan")
    por_frase = defaultdict(list)
    for l in linhas:
        por_frase[l["frase"]].append(l["acerto"])
    return float(np.mean([np.mean(v) for v in por_frase.values()]))

CONTRASTES_DA_H1 = {
    "H1a": {"bloco": "personalizado_x_generico",
            "nome": "1a (Personalizado x Genérico)",
            "referencia": "o Genérico"},
}


def sinais_opostos_entre_sessoes(por_part):
    """Quem tem o ganho contra o Genérico com sinais opostos nas sessões 5 e 6 (campo 20).
    Só marca; não entra em nenhum veredito.
    """
    marcados = sorted(p for p, r in por_part.items()
                      if r.get("sessoes_divergem_em_sinal"))
    return {"papel": ("marca descritiva: não altera o veredito"),
            "contraste": "personalizado_x_generico (dUAR por sessão)",
            "limiar": "produto dos dois ganhos < 0 (zero não conta)",
            "participantes": marcados,
            "n_marcados": len(marcados),
            "n_com_duas_sessoes": sum(
                1 for r in por_part.values()
                if len([v for v in (r.get("ganho_contra_o_generico_por_sessao") or {}).values()
                        if v is not None]) == 2)}


def categorias_individuais(por_part, pessoas, metodo=None):
    """Nível individual, só descrição (campo 20): vantagem nestas sessões (limite inferior do IC 95
    % acima de zero), diferença não estabelecida (contém zero) ou desvantagem nestas sessões
    (limite superior abaixo de zero), com a piora destacada e os sinais opostos nas sessões 5 e
    6 marcados.
    """
    if metodo is None:
        metodo = CHAVES["metodo_do_intervalo"]
    opostos = sinais_opostos_entre_sessoes(por_part)
    marcados = set((opostos or {}).get("participantes") or []) if isinstance(opostos, dict) \
        else set()
    saida = {}
    for p in pessoas:
        b = (por_part.get(p) or {}).get(CONTRASTES_DA_H1["H1a"]["bloco"]) or {}
        lim = (b.get("ic_por_metodo") or {}).get(metodo)
        det = b.get("{}_detalhe".format(metodo)) or {}
        ganho = det.get("centro") if lim else None
        if not lim or lim[0] is None:
            cat = "sem intervalo"
        elif lim[0] > 0:
            cat = "vantagem nestas sessões"
        elif lim[1] < 0:
            cat = "desvantagem nestas sessões"
        else:
            cat = "diferença não estabelecida"
        saida[p] = {"ganho": ganho, "intervalo_95": lim, "categoria": cat,
                    "piora": bool(ganho is not None and ganho < 0),
                    "sinais_opostos_nas_sessoes_5_e_6": p in marcados}
    return {"papel": "descritivo: não se declara equivalência por participante",
            "por_participante": saida}
