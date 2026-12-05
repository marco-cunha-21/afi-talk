"""Hipótese 1a: teste t sobre os ganhos dos elegíveis, com a permutação de sinais ao lado
(campos 18 e 20 do pré-registro).
"""
import numpy as np
from scipy import stats

from .chaves import ALFA_DA_H1, ALFA_DA_H1A, N_MINIMO_DA_H1, SEMENTE, TOLERANCIA_DEGENERADO
from .intervalos import CONTRASTES_DA_H1


def participantes_no_grupo(por_part, minimo):
    """(dentro, fora) pelo mínimo de frases avaliáveis da elegibilidade (campo 20).

    `dentro` é a lista, em ordem, de quem tem pelo menos `minimo` frases avaliáveis;
    `fora` é {pessoa: {n_frases, motivo}}. Quem fica fora continua descrito em
    `por_participante`.
    """
    if not (isinstance(minimo, int) and minimo >= 1):
        raise ValueError("o mínimo de frases do grupo tem de ser inteiro >= 1; "
                         "veio {!r}".format(minimo))
    dentro, fora = [], {}
    for pessoa in sorted(por_part):
        n = int(por_part[pessoa]["n_frases"])
        if n >= minimo:
            dentro.append(pessoa)
        else:
            fora[pessoa] = {
                "n_frases": n,
                "motivo": ("{} frase(s) avaliavel(is), abaixo do mínimo de {} "
                           "para entrar no resultado do grupo; continua "
                           "descrito individualmente".format(n, minimo))}
    return dentro, fora

TOLERANCIA_DO_EMPATE = 1e-14   # ver `permutacao_de_sinais`


def permutacao_de_sinais(d, unicaudal=True, replicas=0, semente=SEMENTE):
    """Teste de permutação de sinais sobre os ganhos, unilateral por padrão.

    Exato até vinte participantes; acima disso, Monte Carlo com 10.000 vetores de sinais
    e p = (1 + b)/(1 + 10.000) (Protocolo, seção 3). O menor p possível é 1/2^n.
    """
    d = np.asarray([x for x in d if np.isfinite(x)])
    n = len(d)
    if n == 0:
        return {"n": 0, "p": None, "erro": "sem observações"}
    obs = float(np.mean(d))
    if n <= 20 and not replicas:
        sinais = np.array(np.meshgrid(*[[-1, 1]] * n)).T.reshape(-1, n)
        medias = (sinais * np.abs(d)).mean(axis=1)
        exato = True
    else:
        rng = np.random.default_rng(semente)
        r = replicas or 10000
        sinais = rng.choice([-1, 1], size=(r, n))
        medias = (sinais * np.abs(d)).mean(axis=1)
        exato = False
    # Empate exato com tolerância.
    tol = TOLERANCIA_DO_EMPATE
    acima = (medias >= obs - tol) if unicaudal else (np.abs(medias) >= abs(obs) - tol)
    if exato:
        p = float(np.mean(acima))
    else:
        # pré-registro, anexo, seção 3: acima de vinte participantes, p = (1 + b)/(1 + 10.000),
        # com b os vetores de média maior ou igual
        p = float((1 + int(acima.sum())) / (1 + len(medias)))
    return {"n": n, "media": obs, "p": p, "exato": exato,
            "p_minimo": 1.0 / 2 ** n if exato else 1.0 / len(medias)}

PAPEL_DOS_TESTES_DE_APOIO = (
    "relatado ao lado, sem decidir: o veredito da 1a sai só do teste t. O valor p da "
    "permutação de sinais usa os mesmos ganhos e não muda o veredito (campos 18 e 20)")

SUPOSICAO_DA_PERMUTACAO = (
    "teste da hipótese nula de ganhos simétricos em torno de zero, sem leitura sobre a média "
    "(campo 20); não supõe que a média dos ganhos tenha distribuição aproximadamente normal, "
    "como o teste t, e não decide")


def testes_ao_lado_da_1a(ganho_por_participante, teste_principal, alfa=ALFA_DA_H1):
    """A permutação de sinais sobre os ganhos da 1a, ao lado do teste t, sem decidir (campos 18
    e 20).

    `teste_principal` é o bloco `teste` da 1a. Com menos de `N_MINIMO_DA_H1` ganhos ou sem o
    teste principal, nada é calculado e o motivo sai.
    """
    d = [float(g) for _p, g in sorted(ganho_por_participante.items())
         if g is not None and np.isfinite(g)]
    p_principal = (teste_principal or {}).get("p")
    base = {"papel": PAPEL_DOS_TESTES_DE_APOIO, "n": len(d), "alfa_unilateral": alfa,
            "p_do_teste_principal": p_principal}
    if p_principal is None or len(d) < N_MINIMO_DA_H1:
        return dict(base, calculado=False, motivo=(
            "sem o teste t da 1a (ou com menos de {} ganhos): nada a calcular".format(
                N_MINIMO_DA_H1)))
    principal_acusa = bool(float(p_principal) <= alfa)
    perm = permutacao_de_sinais(d)
    p = float(perm["p"])
    acusa = bool(p <= alfa)
    return dict(base, calculado=True, principal_acusa_ganho=principal_acusa,
                permutacao_de_sinais={
                    "papel": SUPOSICAO_DA_PERMUTACAO, "p": p,
                    "acusaria_ganho_a_este_nivel": acusa,
                    "concorda_com_o_principal": bool(acusa == principal_acusa),
                    "leitura": ("concorda com o teste principal" if acusa == principal_acusa
                                else "diverge do teste principal ({} aqui, {} no principal); "
                                     "o veredito continua o do teste principal".format(
                                         "acusaria" if acusa else "não acusaria",
                                         "acusa" if principal_acusa else "não acusa")),
                    "exato": perm.get("exato"), "p_minimo": perm.get("p_minimo")},
                nao_altera_o_veredito=True)

ALCANCE_DAS_FRASES_FIXAS = (
    "estas frases: a conclusão vale para as frases do banco, com o mesmo peso "
    "para cada uma, nesta tarefa, nesta população")

LIMITACAO_DAS_FRASES_FIXAS = (
    "as frases são tratadas como fixas: a incerteza é só a de quais participantes; os "
    "vereditos não se estendem a outras frases (campo 03)")


def ganho_frases_fixas(D, alfa=ALFA_DA_H1A):
    """t de uma amostra, unilateral (ganho > 0), sobre o ganho de cada participante.

    `D`: matriz participante x frase das diferenças de acerto (proporções), NaN onde a frase
    falta. O ganho de cada participante é a média simples das frases que ele tem; participante
    sem frase nenhuma sai da conta. Devolve dict com `status` ∈ {"passou", "negativo",
    "nao_calculavel", "degenerado"}, `ganho` (média dos ganhos), `dp`, `ep`, `t`, `gl` (= N -
    1), `p` (unilateral), `intervalo_do_teste`, `ganhos_por_participante`,
    `frases_por_participante`, `n_participantes`, `alfa` e `motivo`.
    """
    D = np.asarray(D, dtype=float)
    if D.ndim != 2:
        raise ValueError("a tabela das diferenças tem de ser participante x frase")
    presente = np.isfinite(D)
    com_dado = presente.any(axis=1)
    # média simples por participante: cada frase presente pesa 1/F_i
    ganhos = np.array([float(D[i, presente[i]].mean())
                       for i in range(D.shape[0]) if com_dado[i]])
    frases = [int(presente[i].sum()) for i in range(D.shape[0]) if com_dado[i]]
    N = len(ganhos)
    base = {"n_participantes": N, "gl": None, "ganho": None, "dp": None, "ep": None,
            "t": None, "p": None, "intervalo_do_teste": None, "intervalo_95": None,
            "alfa": alfa,
            "ganhos_por_participante": [float(g) for g in ganhos],
            "frases_por_participante": frases,
            "sem_frase_nenhuma": int((~com_dado).sum())}
    if N < 2:
        return dict(base, status="nao_calculavel",
                    ganho=float(ganhos[0]) if N == 1 else None,
                    motivo="não calculável: o teste entre participantes exige pelo "
                           "menos 2 participantes com dado (havia {})".format(N))
    gl = N - 1
    media = float(ganhos.mean())
    dp = float(ganhos.std(ddof=1))
    base.update(ganho=media, dp=dp, gl=gl)
    if dp <= TOLERANCIA_DEGENERADO:
        return dict(base, status="degenerado",
                    motivo="degenerado: os {} participantes têm o mesmo ganho ({:+.4f}); "
                           "sem variação entre participantes o t não existe".format(
                               N, media))
    ep = dp / np.sqrt(N)
    t = media / ep
    p = float(stats.t.sf(t, gl))
    q = float(stats.t.ppf(1 - alfa, gl))
    return dict(base, status="passou" if p <= alfa else "negativo", ep=float(ep),
                t=float(t), p=p, intervalo_do_teste=_intervalo_do_teste(media, ep, q, alfa),
                intervalo_95=_intervalo_de_95(media, ep, gl), motivo="")


def _intervalo_do_teste(media, ep, q, alfa):
    """O intervalo bilateral de nível 1 - 2·alfa, com o rótulo que diz o papel dele.

    Campo 20: relatado ao lado, sem ajuste, e não decide; quem decide é o valor p, pelo
    procedimento de Holm.
    """
    return {"nivel": round(1 - 2 * alfa, 10),
            "limites": [media - q * ep, media + q * ep],
            "rotulo": "intervalo de {:.0f}% (limite inferior unilateral de {:.0f}%); relatado "
                      "sem ajuste, não decide".format(100 * (1 - 2 * alfa), 100 * (1 - alfa))}

NIVEL_DO_INTERVALO_DE_95 = 0.95


def _intervalo_de_95(media, ep, gl):
    """O intervalo bilateral de 95%, com o mesmo erro-padrão e os mesmos graus de liberdade.

    É o intervalo de uma parte sem veredito e das descrições (campos 18 e 20); uma parte com
    veredito sai só com o de 92% (`sem_o_intervalo_de_95`).
    """
    q = float(stats.t.ppf(1 - (1 - NIVEL_DO_INTERVALO_DE_95) / 2, gl))
    return {"nivel": NIVEL_DO_INTERVALO_DE_95,
            "limites": [media - q * ep, media + q * ep],
            "rotulo": "intervalo de 95% (descrição; não decide)"}


def h1a_frases_fixas(por_part, n_minimo=N_MINIMO_DA_H1, alfa=ALFA_DA_H1A):
    """O bloco da 1a: o teste t sobre os ganhos de quem está em `por_part`.

    Lê `delta_por_frase` do contraste Personalizado x Genérico de cada participante.
    Quem não tem esse contraste (sem resultado do Genérico) sai, com o motivo. Devolve
    `veredito` (True, False ou None), `resultado`, o `teste` (`ganho_frases_fixas`),
    quem ficou fora e as frases ausentes de cada participante.
    """
    bloco = CONTRASTES_DA_H1["H1a"]["bloco"]
    pessoas, frases, D = _tabela_do_contraste(por_part, bloco)
    # O mínimo de frases avaliáveis é aplicado antes, em `teste_da_h1a`; aqui entra quem tem
    # pelo menos uma frase com par.
    fora = {}
    for p in sorted(set(por_part) - set(pessoas)):
        b = por_part[p].get(bloco)
        fora[p] = ("sem resultado do Genérico: falha do programa em todas as {} gravações "
                   "de teste, defeito na entrada e não desempenho; o Genérico fica "
                   "indisponível, o participante deixa de ser elegível para a hipótese 1 (1a, "
                   "1b e 1c) e continua nas outras análises (campo 22)".format(
                       b["falha_em_todas_as_gravacoes"])
                   if isinstance(b, dict) and b.get("falha_em_todas_as_gravacoes")
                   else "sem resultado do Genérico (campos 20 e 22)"
                   if isinstance(b, dict) and b.get("condicao_ausente") == "generico"
                   else "sem o contraste {}: {}".format(bloco, b["erro"])
                   if isinstance(b, dict) and b.get("erro")
                   else "sem o contraste {} (nenhuma frase com par)".format(bloco))
    ausentes = {p: sorted(set(frases) - set(por_part[p][bloco]["delta_por_frase"]))
                for p in pessoas}
    r, decisao = _decidir_pelas_frases_fixas(D, n_minimo=n_minimo, alfa=alfa)
    saida = {"procedimento": "frases_fixas_peso_igual",
             "hipotese": CONTRASTES_DA_H1["H1a"]["nome"],
             "contraste": bloco,
             "alcance": ALCANCE_DAS_FRASES_FIXAS,
             "limitacao": LIMITACAO_DAS_FRASES_FIXAS,
             "alfa_unilateral": alfa,
             "n_minimo_para_veredito": n_minimo,
             "n_participantes": r["n_participantes"],
             "definicao_de_n": (
                 "participantes elegíveis: os do grupo com AFI com o mínimo de frases "
                 "avaliáveis (campo 20) e com resultado do Genérico (pelo menos uma "
                 "frase com par nas duas condições)"),
             "participantes_usados": pessoas,
             "fora_e_por_que": fora,
             "frases_no_grupo": frases,
             "frases_ausentes_por_participante": {p: f for p, f in ausentes.items() if f},
             "regra_das_frases_ausentes": (
                 "o ganho de cada participante é a média das frases que ele tem, "
                 "com o mesmo peso para cada uma; nada é imputado"),
             "ganho_por_participante": dict(zip(pessoas, r["ganhos_por_participante"]))}
    return dict(saida, **decisao)


def _decidir_pelas_frases_fixas(D, n_minimo=N_MINIMO_DA_H1, alfa=ALFA_DA_H1A):
    """(teste, decisão) do teste das frases fixas sobre a tabela participante x frase."""
    r = ganho_frases_fixas(D, alfa=alfa)
    # Menos de `n_minimo` elegíveis: um caso só, qualquer que seja o N (0, 1 ou 2 com o mínimo
    # de 3). Sai a descrição (ganho observado e ganho de cada participante); nem teste, nem p,
    # nem intervalo, mesmo quando o t existiria (N = 2).
    if r["n_participantes"] < n_minimo or r["status"] == "nao_calculavel":
        n = r["n_participantes"]
        return r, dict(status="sem_veredito", veredito=None,
                       resultado="sem veredito", ganho_observado=r["ganho"],
                       motivo="sem veredito: {} participante(s) elegível(is) na análise, "
                              "menos que {}; sai só a descrição (ganho observado e ganho "
                              "de cada participante), sem teste, sem valor p e sem "
                              "intervalo".format(n, max(n_minimo, 2)))
    if r["status"] == "degenerado":
        return r, dict(status="degenerado", veredito=None,
                       resultado="sem veredito", ganho_observado=r["ganho"], teste=r,
                       motivo="sem veredito: " + r["motivo"])
    veredito = r["status"] == "passou"
    return r, dict(status=r["status"], veredito=veredito,
                   resultado="sustentada" if veredito else "não sustentada",
                   teste=r, motivo="")


def _tabela_do_contraste(por_part, bloco):
    """(pessoas, frases, D com NaN nas frases que a pessoa não tem)."""
    pessoas = sorted(p for p, r in por_part.items()
                     if isinstance(r.get(bloco), dict) and r[bloco].get("delta_por_frase"))
    frases = sorted({f for p in pessoas for f in por_part[p][bloco]["delta_por_frase"]})
    D = np.full((len(pessoas), len(frases)), np.nan)
    for i, p in enumerate(pessoas):
        for j, f in enumerate(frases):
            v = por_part[p][bloco]["delta_por_frase"].get(f)
            if v is not None:
                D[i, j] = v
    return pessoas, frases, D


def teste_da_h1a(por_part_do_grupo, chaves):
    """O teste da 1a sobre os elegíveis (campos 18 e 20).

    Aplica o mínimo de quatro frases avaliáveis e chama `h1a_frases_fixas`, que deixa de fora
    quem não tem resultado do Genérico. Devolve o bloco do teste, com cada participante que saiu
    e o motivo em `fora_e_por_que`.
    """
    dentro, fora = participantes_no_grupo(por_part_do_grupo, chaves["min_frases_no_grupo"])
    bloco = h1a_frases_fixas({p: por_part_do_grupo[p] for p in dentro})
    for p, f in fora.items():
        bloco["fora_e_por_que"].setdefault(p, f["motivo"])
    return bloco
