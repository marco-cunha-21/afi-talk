"""Regra de multiplicidade anterior ao pré-registro, usada só por esta simulação.

O pré-registro compara duas regras para a hipótese 1 (Protocolo detalhado, seção 8): o
procedimento de Holm sobre a escolha forçada e a hipótese 1b, que o commit de referência
(ad973ae) aplicava, e a hipótese 1b testada a 4% depois da 1a, que é a regra registrada. O
programa de análise implementa só a regra registrada (`analise/estudo/sequencia_h1.py`). As funções
abaixo são a regra anterior, copiadas do programa de análise do commit de referência, para
que `sequencia_completa.py` continue reproduzindo os resultados publicados em `resultados/`.
Nada aqui é usado pela análise do estudo.
"""
import numpy as np
from scipy import stats

ALFA_DA_H1 = 0.04
# Os valores que estas chaves tinham no commit de referência.
CHAVES = {
    "h1_multiplicidade": "degrau_1_a_4pct_depois_holm_4pct_degrau_2_e_h1b",
    "h1_p_do_degrau_2_na_familia": "maior_dos_tres_p_unilaterais",
    "h1_p_da_h1b_na_familia": "maior_entre_nadeau_bengio_e_jackknife",
    "h1_intervalo_no_nivel_de_holm": "degrau_2_e_h1b_no_limiar_efetivamente_usado",
    "h1_rotulo_de_n_pequeno": "preliminar_nesta_amostra_de_3_a_7_plena_com_8",
    "degrau_2_comparadores": "soma,media_por_token,calibrada_silencio",
    "degrau_2_regra": "vencer_todos"
}
REGRAS_DA_FAMILIA = {k: CHAVES[k] for k in (
    "h1_multiplicidade", "h1_p_do_degrau_2_na_familia", "h1_p_da_h1b_na_familia",
    "h1_intervalo_no_nivel_de_holm", "h1_rotulo_de_n_pequeno")}


ERRO_DA_FAMILIA_DA_H1 = (
    "a H1a e' decidida pelo degrau 1 a 4%; so' se ele passar, o degrau 2 e a H1b formam "
    "uma familia testada por Holm a 4% (o menor p tem de ser <= 2%; se for, o outro "
    "e' testado a 4%; se nao for, nenhum dos dois passa). Com p validos, a chance de "
    "pelo menos uma conclusao falsa na sequencia inteira nao passa de 4%, qualquer que "
    "seja a dependencia entre os testes")


FAMILIA_DEPOIS_DO_DEGRAU_1 = ("degrau_2", "h1b")


REGRAS_DO_DEGRAU_2 = ("vencer_todos",)


def comparadores_do_degrau_2(chaves):
    """As versões da escolha forçada que o degrau 2 exige, na ordem das chaves."""
    versoes = [v.strip() for v in str(chaves["degrau_2_comparadores"]).split(",")
               if v.strip()]
    if not versoes or len(set(versoes)) != len(versoes):
        raise ValueError("degrau_2_comparadores = {!r}: precisa de pelo menos uma "
                         "versão, sem repetição".format(chaves["degrau_2_comparadores"]))
    if chaves["degrau_2_regra"] not in REGRAS_DO_DEGRAU_2:
        raise ValueError("degrau_2_regra = {!r}; vale uma de {}".format(
            chaves["degrau_2_regra"], ", ".join(REGRAS_DO_DEGRAU_2)))
    return versoes


def holm(ps, modo="simetrico", alfa=0.05):
    """(rejeitadas, limiares) de Holm, nos modos simétrico e hierárquico."""
    nomes = list(ps)
    if modo == "hierarquico":
        rej, limiar = {}, {}
        passou = True
        for nome in nomes:
            limiar[nome] = alfa
            rej[nome] = passou and ps[nome] is not None and ps[nome] < alfa
            passou = rej[nome]
        return rej, limiar
    ordem = sorted(nomes, key=lambda k: (ps[k] is None, ps[k]))
    rej, limiar = {}, {}
    passou = True
    for i, nome in enumerate(ordem):
        limiar[nome] = alfa / (len(ordem) - i)
        desta = ps[nome] is not None and ps[nome] < limiar[nome]
        rej[nome] = passou and desta
        passou = rej[nome]
    return rej, limiar


def p_do_degrau_2_na_familia(testes, versoes):
    """O p do degrau 2 que entra no Holm: o MAIOR dos três p unilaterais."""
    ps = {v: (testes.get(v) or {}).get("p") for v in versoes}
    presentes = {v: float(p) for v, p in ps.items() if p is not None}
    faltam = sorted(v for v in versoes if ps.get(v) is None)
    base = {"regra": ("maior dos tres p unilaterais (intersecao-uniao: o degrau passa "
                      "a um nivel a so' se as tres versoes passarem a a)"),
            "p_por_versao": ps, "completo": not faltam, "sem_p": faltam}
    if not presentes:
        return dict(base, p=None, versao_do_maior_p=None,
                    motivo="nenhuma versao com p: {}".format(", ".join(faltam)))
    v_max = max(presentes, key=lambda v: (presentes[v], versoes.index(v)))
    if faltam and presentes[v_max] <= ALFA_DA_H1:
        return dict(base, p=None, versao_do_maior_p=None,
                    motivo=("sem p em {}: o degrau 2 nao pode ser dado como vencido "
                            "sem as tres versoes".format(", ".join(faltam))))
    return dict(base, p=presentes[v_max], versao_do_maior_p=v_max,
                motivo=("" if not faltam else
                        "sem p em {}; a versao {} ja' passa de {:.0%}, e o degrau nao "
                        "passaria a nivel nenhum da familia".format(
                            ", ".join(faltam), v_max, ALFA_DA_H1)))


def p_da_h1b_na_familia(teste):
    """O p da H1b que entra no Holm: o MAIOR entre o de Nadeau e Bengio e o do jackknife."""
    teste = teste or {}
    p_nb = (teste.get("nadeau_bengio") or {}).get("p")
    p_jk = (teste.get("jackknife") or {}).get("p")
    base = {"regra": ("maior entre o p de Nadeau e Bengio e o do jackknife por "
                      "participante (os dois metodos tem de rejeitar)"),
            "p_nadeau_bengio": p_nb, "p_jackknife": p_jk}
    if teste.get("status") != "calculado" or p_nb is None or p_jk is None:
        return dict(base, p=None, metodo_do_maior_p=None,
                    motivo=teste.get("motivo") or "teste da H1b sem p")
    p = max(float(p_nb), float(p_jk))
    media = teste.get("ganho_medio")
    if (media is not None and media > 0 and teste.get("p") is not None
            and not np.isclose(p, float(teste["p"]), rtol=1e-9, atol=1e-12)):
        raise RuntimeError("o p do maior erro-padrao ({}) difere do maior dos dois p "
                           "({})".format(teste["p"], p))
    return dict(base, p=p, metodo_do_maior_p=("jackknife" if float(p_jk) >= float(p_nb)
                                              else "nadeau_bengio"), motivo="")


def holm_da_familia(ps, alfa=ALFA_DA_H1):
    """Holm a `alfa` sobre a família {degrau 2, H1b}, aberta só depois do degrau 1."""
    nomes = [n for n in FAMILIA_DEPOIS_DO_DEGRAU_1 if n in ps]
    if sorted(nomes) != sorted(ps):
        raise ValueError("a familia depois do degrau 1 e' {}; veio {}".format(
            FAMILIA_DEPOIS_DO_DEGRAU_1, sorted(ps)))
    ordem = sorted(nomes, key=lambda n: (ps[n] is None,
                                         ps[n] if ps[n] is not None else 0.0,
                                         FAMILIA_DEPOIS_DO_DEGRAU_1.index(n)))
    m = len(ordem)
    saida, continua = {}, True
    for i, nome in enumerate(ordem):
        limiar = alfa / (m - i)
        p = ps[nome]
        if continua:
            rej = p is not None and p <= limiar
            saida[nome] = {"p": p, "posicao": i + 1, "limiar": limiar, "alcancado": True,
                           "rejeitada": bool(rej), "nivel_efetivo": limiar}
            continua = bool(rej)
        else:
            saida[nome] = {"p": p, "posicao": i + 1, "limiar": limiar, "alcancado": False,
                           "rejeitada": False, "nivel_efetivo": alfa / m}
    return saida


def intervalo_no_nivel_de_holm(media, ep, gl, nivel_unilateral):
    """O intervalo bilateral de 1 - 2·limiar, com o limiar efetivamente usado no Holm (96% para 2%, 92% para 4%)."""
    if media is None or ep is None or gl is None or not np.isfinite(ep) or gl < 1:
        return None
    q = float(stats.t.ppf(1 - nivel_unilateral, gl))
    return {"nivel": round(1 - 2 * nivel_unilateral, 10),
            "limites": [float(media - q * ep), float(media + q * ep)],
            "limiar_unilateral": float(nivel_unilateral),
            "rotulo": ("intervalo no nivel ajustado de Holm efetivamente usado ({:.0f}%, "
                       "limiar unilateral de {:.0%}); os de 92% e 95% continuam "
                       "relatados ao lado".format(100 * (1 - 2 * nivel_unilateral),
                                                  nivel_unilateral))}


def aplicar_holm_da_familia(degrau_2, h1b, chaves, alfa=ALFA_DA_H1):
    """Aplica a família {degrau 2, H1b} depois do degrau 1 sustentado."""
    for k, v in ((k, REGRAS_DA_FAMILIA[k]) for k in REGRAS_DA_FAMILIA):
        if chaves.get(k) != v:
            raise ValueError("{} = {!r}: o programa so' implementa {!r}".format(
                k, chaves.get(k), v))
    base = {"regra": chaves["h1_multiplicidade"], "alfa_da_familia": alfa,
            "membros": list(FAMILIA_DEPOIS_DO_DEGRAU_1), "descricao": ERRO_DA_FAMILIA_DA_H1,
            "fonte": "regra do commit de referência"}
    if degrau_2.get("estado") == "nao_testado":
        return dict(base, aberta=False,
                    motivo="o degrau 1 nao passou: a familia nao e' aberta, o degrau 2 "
                           "e' so' descricao e a H1b e' exploratoria")
    v2 = degrau_2.get("veredito") or {}
    versoes = list(v2.get("comparadores") or comparadores_do_degrau_2(chaves))
    if degrau_2.get("estado") == "nao_calculavel" and not v2.get("testes"):
        p2 = {"p": None, "motivo": degrau_2.get("motivo"), "p_por_versao": {},
              "completo": False, "regra": "degrau 2 nao calculavel"}
    else:
        p2 = p_do_degrau_2_na_familia(v2.get("testes") or {}, versoes)
    if h1b.get("papel") != "confirmatoria":
        raise ValueError("familia aberta com a H1b nao confirmatoria: o degrau 1 passou "
                         "e a H1b deveria ser confirmatoria")
    pb = p_da_h1b_na_familia(h1b.get("teste"))
    holm = holm_da_familia({"degrau_2": p2["p"], "h1b": pb["p"]}, alfa=alfa)
    r2 = holm["degrau_2"]
    degrau_2["sem_a_familia"] = {"estado": degrau_2.get("estado"),
                                 "veredito": v2.get("veredito"),
                                 "nota": "cada versao a {:.0%}, sem a familia; nao "
                                         "decide".format(alfa)}
    if r2["rejeitada"]:
        estado2, ver2, res2, mot2, falharam = "passou", True, "sustentada", "", []
    elif p2["p"] is None and not v2.get("falharam"):
        estado2, ver2, res2 = "nao_calculavel", None, "sem veredito"
        mot2, falharam = (p2.get("motivo") or degrau_2.get("motivo")), []
    else:
        estado2, ver2, res2 = "nao_passou", False, "nao sustentada"
        lim = r2["limiar"] if r2["alcancado"] else None
        falharam = ([v for v in versoes if (p2["p_por_versao"].get(v) is None
                                            or p2["p_por_versao"][v] > lim)]
                    if lim is not None else [])
        if lim is not None and p2["p"] is not None:
            mot2 = ("não venceu: {} (p do degrau 2, o maior dos tres, = {:.4g} > limiar "
                    "de Holm {:.0%})".format(", ".join(falharam), p2["p"], lim))
        elif not r2["alcancado"]:
            mot2 = ("o menor p da familia nao passou de {:.0%}: a familia parou e o "
                    "degrau 2 nao foi alcancado (p do degrau 2 = {})".format(
                        alfa / 2, "{:.4g}".format(p2["p"]) if p2["p"] is not None
                        else "sem p"))
        else:
            mot2 = str(p2.get("motivo"))
    degrau_2["estado"] = estado2
    degrau_2["motivo"] = mot2 or None
    if isinstance(degrau_2.get("veredito"), dict):
        degrau_2["veredito"].update(veredito=ver2, resultado=res2, falharam=falharam,
                                    motivo=mot2 or "")
    degrau_2["familia"] = dict(r2, p_da_familia=p2)
    for v in versoes:
        t = (v2.get("testes") or {}).get(v)
        if t is None:
            continue
        r = ((v2.get("por_versao") or {}).get(v) or {}).get("teste") or {}
        t["intervalo_no_nivel_de_holm"] = intervalo_no_nivel_de_holm(
            r.get("ganho"), r.get("ep"), r.get("gl"), r2["nivel_efetivo"])
        if r2["alcancado"]:
            t["passa_no_limiar_de_holm"] = bool(t.get("p") is not None
                                                and t["p"] <= r2["limiar"])
        t["nota_da_familia"] = ("`status` e `veredito` deste teste sao a {:.0%}, sem a "
                                "familia; quem decide e' o Holm (`degrau_2.familia`)"
                                .format(alfa))
    rb = holm["h1b"]
    h1b["sem_a_familia"] = {"estado": h1b.get("estado"), "veredito": h1b.get("veredito"),
                            "nota": "os dois metodos a {:.0%}, sem a familia; nao "
                                    "decide".format(alfa)}
    tb = h1b.get("teste") or {}
    if tb.get("status") == "calculado":
        tb["nota_da_familia"] = ("`passou`, `rejeita_nadeau_bengio` e `rejeita_jackknife` "
                                 "sao a {:.0%}, sem a familia; quem decide e' o Holm "
                                 "(`h1b.familia`)".format(alfa))
        tb["intervalo_no_nivel_de_holm"] = intervalo_no_nivel_de_holm(
            tb.get("ganho_medio"), tb.get("erro_padrao_usado"), tb.get("gl"),
            rb["nivel_efetivo"])
    if h1b.get("estado") in ("passou", "nao_passou"):
        passou = rb["rejeitada"]
        h1b.update(estado="passou" if passou else "nao_passou", veredito=passou,
                   resultado="sustentada" if passou else "nao sustentada",
                   motivo=("" if passou else
                           "p da H1b (maior entre Nadeau e Bengio e jackknife) = {:.4g} "
                           "> limiar de Holm {:.0%}".format(pb["p"], rb["limiar"])
                           if rb["alcancado"] else
                           "o menor p da familia nao passou de {:.0%}: a familia parou e "
                           "a H1b nao foi alcancada (p = {:.4g})".format(alfa / 2, pb["p"])))
    h1b["familia"] = dict(rb, p_da_familia=pb)
    return dict(base, aberta=True, holm=holm, p_do_degrau_2=p2, p_da_h1b=pb)
