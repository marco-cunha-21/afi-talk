"""Decisão das três partes da hipótese 1 (pré-registro, campos 03 e 20).

  1a  Personalizado contra o Genérico em transcrição livre;
  1b  Personalizado contra o Entre-pessoas igualado;
  1c  Personalizado contra o Whisper em escolha forçada, nas três versões da nota.

1a e 1b: procedimento de Holm a 4 % unilateral (Holm, 1979). O menor dos dois valores p é
comparado com 2 %. Se não passar de 2 %, a parte dele é sustentada, e a outra é sustentada se
o seu valor p não passar de 4 %. Se o menor passar de 2 %, nenhuma das duas é sustentada. Se
uma das duas fica sem veredito, a outra é testada sozinha a 4 %.

1c: recebe veredito só com a 1a e a 1b sustentadas. O valor p dela é o maior dos três valores
p unilaterais, um por versão da nota, e ela é sustentada se esse valor não passar de 4 %. Sem
as duas sustentadas, a 1c sai só como descrição, sem valor p.

Este módulo não calcula teste nenhum. Recebe, para cada parte, o valor p unilateral do teste
dela (ou None com o motivo de "sem veredito") e o número de participantes, e devolve o estado
de cada parte, o nível em que ela foi testada, o papel do resultado dela (veredito ou só
descrição) e a leitura da hipótese 1.

Estados de uma parte:
  sustentada · nao_sustentada · sem_veredito (com o motivo) ·
  nao_testada (só a 1c, quando a 1a e a 1b não são as duas sustentadas: a 1c fica sem
  veredito, como diz o campo 03, e sai só descrição; o estado separa esse motivo dos de
  sem_veredito do campo 20)

Rótulo de amostra pequena: com 3 a 7 elegíveis numa parte, o veredito dela e a leitura levam
"preliminar, nesta amostra" (campo 20). O rótulo não muda teste, nível ou veredito.
"""
from __future__ import annotations

SUSTENTADA = "sustentada"
NAO_SUSTENTADA = "nao_sustentada"
SEM_VEREDITO = "sem_veredito"
NAO_TESTADA = "nao_testada"

ROTULO_PRELIMINAR = "preliminar, nesta amostra"
N_MINIMO = 3
N_MAXIMO_PRELIMINAR = 7

PARTES = ("1a", "1b", "1c")

# Nível da família (campos 03 e 20): Holm a 4 % sobre a 1a e a 1b; 1c a 4 %.
ALFA_DA_FAMILIA = 0.04
VERSOES_DA_1C = ("soma", "media_por_token", "calibrada_silencio")

REGRA = ("Holm a 4% unilateral sobre a 1a e a 1b (o menor valor p contra 2%, o outro contra "
         "4%; uma parte sem veredito deixa a outra sozinha a 4%); 1c a 4% pelo maior dos três "
         "valores p unilaterais, só com a 1a e a 1b sustentadas")


class ErroForaDosMotivosRegistrados(SystemExit):
    """Erro no cálculo de uma parte da hipótese 1 que não é motivo registrado de "sem veredito".

    O campo 20 dá a lista fechada dos motivos (menos de três elegíveis, variância nula, frase sem
    elegível, sorteio ou rodada sem classificador do igualado, escolha forçada sem resultado,
    verificação dos dois métodos reprovada). Qualquer outro erro, como um arquivo de entrada que
    não passa nas conferências ou um erro do programa, não tira a parte: no modo pré-registrado
    a análise para sem gravar resultado (código 3, como as demais recusas), porque uma parte sem
    veredito muda o nível em que a outra é testada.
    """

    def __init__(self, parte, erro):
        super().__init__(
            "hipótese {}: {} ({}). Não é um dos motivos registrados de \"sem veredito\" "
            "(campo 20); no modo pré-registrado a análise para sem gravar resultado".format(
                parte, erro, type(erro).__name__))


def rotulo_de_amostra(n, estado):
    """'preliminar, nesta amostra' para veredito com 3 a 7 elegíveis; senão None."""
    if estado not in (SUSTENTADA, NAO_SUSTENTADA) or n is None:
        return None
    return ROTULO_PRELIMINAR if N_MINIMO <= int(n) <= N_MAXIMO_PRELIMINAR else None


def _motivo_obrigatorio(teste):
    motivo = str(teste.get("motivo") or "").strip()
    if not motivo:
        raise ValueError("parte sem veredito precisa do motivo")
    return motivo


def _valor_p(teste, alfa):
    """O valor p de uma parte com teste, ou None com o motivo de 'sem veredito'.

    `teste` = {"veredito": True/False/None, "p": float, "motivo": str, "n": int}. `veredito`
    é o do teste da parte a 4 % e só serve para conferir a coerência com `p`: um teste que não
    rejeita a 4 % com p de até 4 % é recusado.
    """
    if not isinstance(teste, dict):
        raise ValueError("a parte testada tem de ser um dicionário com 'veredito' e 'p'")
    v = teste.get("veredito")
    if v is None:
        return None, _motivo_obrigatorio(teste)
    if v not in (True, False):
        raise ValueError("veredito tem de ser True, False ou None; veio {!r}".format(v))
    p = teste.get("p")
    if p is None:
        raise ValueError("parte com veredito precisa do valor p unilateral")
    p = float(p)
    if not 0.0 <= p <= 1.0:
        raise ValueError("valor p fora de [0, 1]: {!r}".format(p))
    if (p <= alfa) != v:
        raise ValueError("valor p {} e veredito {} do teste a {} discordam".format(p, v, alfa))
    return p, ""


def _p_da_1c(teste, alfa):
    """(p, motivo) da 1c: o maior dos três valores p, ou None com o motivo."""
    if not isinstance(teste, dict):
        raise ValueError("a 1c tem de ser um dicionário com 'p_por_versao'")
    if teste.get("veredito", True) is None:
        return None, _motivo_obrigatorio(teste)
    por_versao = teste.get("p_por_versao") or {}
    faltam = [v for v in VERSOES_DA_1C if por_versao.get(v) is None]
    if faltam:
        motivo = str(teste.get("motivo") or "").strip()
        return None, motivo or "sem valor p nas versões {} da nota".format(faltam)
    ps = [float(por_versao[v]) for v in VERSOES_DA_1C]
    if any(not 0.0 <= p <= 1.0 for p in ps):
        raise ValueError("valor p fora de [0, 1] na 1c: {!r}".format(por_versao))
    return max(ps), ""


def decidir_a_h1(teste_1a, teste_1b, teste_1c, alfa=ALFA_DA_FAMILIA):
    """Aplica a regra registrada e devolve {parte: estado, papel, nível, p, motivo, n, rótulo}.

    `teste_1a` e `teste_1b` = {"veredito": True/False/None, "p": float, "motivo": str, "n": int},
    o que o teste daquela parte deu a 4 %. `teste_1c` = {"p_por_versao": {versão: p}, "n": int,
    "veredito": None e "motivo" quando a escolha forçada não tem resultado}. A 1b e a 1c levam
    `sem_estimativa` (o motivo) quando não têm estimativa nem intervalo de 95 %. Os testes das três
    partes são sempre calculados; esta função decide em que nível cada um vale e se a 1c vale
    como veredito ou só como descrição.
    """
    p1a, m1a = _valor_p(teste_1a, alfa)
    p1b, m1b = _valor_p(teste_1b, alfa)
    saida = {"1a": {"p_da_parte": p1a}, "1b": {"p_da_parte": p1b}}
    if p1a is None or p1b is None:
        for nome, p, m in (("1a", p1a, m1a), ("1b", p1b, m1b)):
            if p is None:
                saida[nome].update(estado=SEM_VEREDITO, motivo=m, nivel_do_teste=None)
            else:
                outra = "1b" if nome == "1a" else "1a"
                saida[nome].update(
                    estado=SUSTENTADA if p <= alfa else NAO_SUSTENTADA, nivel_do_teste=alfa,
                    motivo=("a {} ficou sem veredito: a {} foi testada sozinha a {}; {}"
                            .format(outra, nome, _pct(alfa), _p_contra(p, alfa))))
    else:
        menor, maior = sorted((("1a", p1a), ("1b", p1b)), key=lambda x: (x[1], x[0]))
        if menor[1] <= alfa / 2:
            saida[menor[0]].update(estado=SUSTENTADA, nivel_do_teste=alfa / 2,
                                   motivo="menor valor p da família, até {}".format(
                                       _pct(alfa / 2)))
            saida[maior[0]].update(
                estado=SUSTENTADA if maior[1] <= alfa else NAO_SUSTENTADA,
                nivel_do_teste=alfa,
                motivo=("a {} foi sustentada a {}; a {} foi testada a {}, {}".format(
                    menor[0], _pct(alfa / 2), maior[0], _pct(alfa),
                    _p_contra(maior[1], alfa))))
        else:
            for nome, _p in (menor, maior):
                saida[nome].update(
                    estado=NAO_SUSTENTADA, nivel_do_teste=alfa / 2,
                    motivo=("o menor valor p da 1a e da 1b ({:.4g}) passou de {}: nenhuma das "
                            "duas é sustentada".format(menor[1], _pct(alfa / 2))))
    for nome in ("1a", "1b"):
        saida[nome]["papel_na_h1"] = ("veredito" if saida[nome]["estado"] != SEM_VEREDITO
                                      else "descricao")

    p1c, m1c = _p_da_1c(teste_1c, alfa)
    duas = saida["1a"]["estado"] == SUSTENTADA and saida["1b"]["estado"] == SUSTENTADA
    if not duas:
        saida["1c"] = {"estado": NAO_TESTADA, "papel_na_h1": "descricao", "nivel_do_teste": None,
                       "p_da_parte": None,
                       "motivo": _por_que_a_1c_nao_foi_testada(saida)
                       + _o_que_sai_da_1c(teste_1c)}
    elif p1c is None:
        saida["1c"] = {"estado": SEM_VEREDITO, "papel_na_h1": "descricao",
                       "nivel_do_teste": None, "p_da_parte": None, "motivo": m1c}
    else:
        saida["1c"] = {"estado": SUSTENTADA if p1c <= alfa else NAO_SUSTENTADA,
                       "papel_na_h1": "veredito", "nivel_do_teste": alfa, "p_da_parte": p1c,
                       "motivo": "maior dos três valores p unilaterais, a {}".format(_pct(alfa))}

    for nome, teste in (("1a", teste_1a), ("1b", teste_1b), ("1c", teste_1c)):
        n = (teste or {}).get("n")
        saida[nome]["n"] = n
        saida[nome]["rotulo_de_amostra"] = rotulo_de_amostra(n, saida[nome]["estado"])
        if nome != "1a":
            saida[nome]["motivo_da_estimativa"] = _sem_estimativa(teste) or None
    saida["leitura"] = leitura_da_h1(saida)
    return saida


def _pct(x):
    return "{:g}%".format(round(100 * x, 10))


def _p_contra(p, nivel):
    """'p = x, até o nível' ou 'p = x, acima de nível' (campo 20: o motivo sai ao lado)."""
    return "p = {:.4g}, {} {}".format(p, "até" if p <= nivel else "acima de", _pct(nivel))


def _sem_estimativa(teste):
    """O motivo de a parte não ter estimativa (chave `sem_estimativa` do teste), ou ""."""
    return str((teste or {}).get("sem_estimativa") or "").strip()


def _o_que_sai_da_1c(teste):
    """O que a 1c não testada traz: a estimativa com o intervalo de 95 % de cada versão da nota,
    ou o motivo de não haver estimativa (campo 20: "with the reason stated")."""
    sem = _sem_estimativa(teste)
    if sem:
        return "; a 1c sai sem estimativa: {}".format(sem)
    return ("; a 1c sai só com a estimativa e o intervalo de 95 % de cada versão da nota, sem "
            "valor p")


def _por_que_a_1c_nao_foi_testada(partes):
    faltam = ["a {} ficou {}".format(p, _nome(partes[p]["estado"])) for p in ("1a", "1b")
              if partes[p]["estado"] != SUSTENTADA]
    return ("a 1c só é testada com a 1a e a 1b sustentadas, e " + " e ".join(faltam)
            + "; a 1c fica sem veredito (campo 03)")


def _nome(estado):
    return {SUSTENTADA: "sustentada", NAO_SUSTENTADA: "não sustentada",
            SEM_VEREDITO: "sem veredito", NAO_TESTADA: "não testada"}[estado]


def leitura_da_h1(partes):
    """A leitura registrada da hipótese 1 (campos 03 e 20).

    sustentada: 1a e 1b sustentadas; sustentada em parte, contra o Genérico: 1a sustentada e 1b
    não sustentada ou sem veredito; sustentada em parte, contra o Entre-pessoas igualado: 1b
    sustentada e 1a não sustentada ou sem veredito; não sustentada: nenhuma das duas sustentada
    e alguma com veredito; sem veredito: nenhuma das duas com veredito. A 1c não muda a leitura;
    ela só acrescenta a frase do alcance.
    """
    e1a, e1b, e1c = (partes[p]["estado"] for p in PARTES)
    if e1a == SUSTENTADA and e1b == SUSTENTADA:
        leitura, texto = "sustentada", ("o Personalizado acertou mais que o Genérico (1a) e "
                                        "que o Entre-pessoas igualado (1b)")
    elif e1a == SUSTENTADA:
        leitura = "sustentada em parte, contra o Genérico"
        texto = ("o Personalizado acertou mais que o Genérico (1a); a 1b ficou {} ({}): o "
                 "estudo não mostra que a vantagem vem das gravações do próprio "
                 "adolescente".format(_nome(e1b), partes["1b"]["motivo"]))
    elif e1b == SUSTENTADA:
        leitura = "sustentada em parte, contra o Entre-pessoas igualado"
        texto = ("com o mesmo classificador e a mesma quantidade de fala, as gravações do "
                 "próprio adolescente valeram mais que as de outros adolescentes (1b); a 1a "
                 "ficou {} ({}): o estudo não mostra vantagem sobre o Genérico nestas doze "
                 "frases".format(_nome(e1a), partes["1a"]["motivo"]))
    elif e1a == SEM_VEREDITO and e1b == SEM_VEREDITO:
        leitura, texto = "sem veredito", "a 1a e a 1b ficaram sem veredito ({}; {})".format(
            partes["1a"]["motivo"], partes["1b"]["motivo"])
    else:
        leitura, texto = "não sustentada", "nem a 1a nem a 1b foram sustentadas ({}; {})".format(
            partes["1a"]["motivo"], partes["1b"]["motivo"])
    alcance_1c = None
    if e1a == SUSTENTADA:
        if e1c == SUSTENTADA:
            alcance_1c = ("a 1c foi sustentada: a vantagem se estende ao Whisper restrito às "
                          "doze frases")
        else:
            alcance_1c = ("a 1c ficou {}: a vantagem sobre o Genérico fica demonstrada contra a "
                          "transcrição livre, e pode vir em parte de o Personalizado conhecer "
                          "o conjunto de respostas".format(_nome(e1c)))
    rotulos = [partes[p].get("rotulo_de_amostra") for p in PARTES]
    rotulo = ROTULO_PRELIMINAR if ROTULO_PRELIMINAR in rotulos else None
    return {"leitura": leitura, "texto": texto, "alcance_da_1c": alcance_1c,
            "rotulo_de_amostra": rotulo,
            "aviso": ("nenhum resultado não sustentado ou sem veredito é lido como ausência "
                      "de vantagem, e nenhuma sensibilidade muda um veredito")}
