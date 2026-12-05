"""Tabela única das sensibilidades da hipótese 1 (campo 20; campo 23, itens 2 a 7 do
pré-registro).
"""
from collections import Counter, defaultdict

import numpy as np

from .chaves import CAUSAS_SEM_RESPOSTA_DO_GENERICO, CHAVES, N_FRASES
from .leitura import _e_gravacao, _ler_csv_opcional, ler_acerto, linhas_do_personalizado_da_1a
from .h1a import ganho_frases_fixas
from .h1b import (
    ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, _ganhos_da_h1b, _medias_sem_cada_um,
    acerto_medio_por_gravacao, conferir_entre_pessoas_igualado, ganhos_da_tabela,
    tabela_contra_o_entre_pessoas, teste_da_h1b_dois_metodos)
from .h1 import (
    ARQUIVO_DA_ESCOLHA_FORCADA, com_veredito as parte_com_veredito, ler_sistema_por_gravacao)
from .sequencia_h1 import VERSOES_DA_1C


ARQUIVO_DA_CONFIGURACAO_PADRAO = "personalizado_configuracao_padrao.csv"

COLUNAS_DA_CONFIGURACAO_PADRAO = ("pessoa", "frase", "sessao", "gravacao", "acerto",
                                  "configuracao", "igual_a_selecionada")

ORDEM_DAS_SENSIBILIDADES_DA_H1 = (
    ("2", "Genérico com o detector de voz padrão do WhisperX"),
    ("3", "gravações sem resposta do Genérico valendo 1/12"),
    ("4", "configuração padrão para todos"),
    ("5", "frase ausente com o menor ganho observado do participante"),
    ("6", "sem as gravações marcadas: barulho marcado pela família, fala cortada ou incerta "
          "na escuta"),
    ("7", "sem as gravações com começo a menos de 300 ms do fim da frase-modelo"),
)

ARQUIVO_DAS_MARCAS_POR_GRAVACAO = "marcas_por_gravacao.csv"

# Campo 23, item 7: gravados pela avaliação oficial. A gravação de começo antecipado (começo real
# a menos de 300 ms do fim da frase-modelo) sai do treino, na avaliação, e do teste, aqui.
ARQUIVO_DO_COMECO_DAS_GRAVACOES = "comeco_das_gravacoes.csv"
ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO = "personalizado_sem_comeco_antecipado.csv"
ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO = "entre_pessoas_igualado_sem_comeco_antecipado.csv"
LIMIAR_DO_COMECO_ANTECIPADO_MS = 300.0

ARQUIVO_DA_OUTRA_VERSAO_DO_VAD = "generico_outra_versao_do_vad.csv"

CREDITO_DO_ACASO = 1.0 / N_FRASES


def ler_marcas_por_gravacao(diretorio):
    """{(pessoa, gravação): {"barulho", "fala_cortada", "incerta"}} de `marcas_por_gravacao.csv`
    (colunas pessoa, gravação, barulho, fala_cortada, incerta, cada uma "0"/"1"). None se o
    arquivo não existe.
    """
    brutas = _ler_csv_opcional(diretorio, ARQUIVO_DAS_MARCAS_POR_GRAVACAO)
    if brutas is None:
        return None
    saida = {}
    for i, l in enumerate(brutas, 2):
        marcas = {}
        for c in ("barulho", "fala_cortada", "incerta"):
            v = str(l.get(c, "")).strip()
            if v not in ("0", "1"):
                raise ValueError("linha {} de {}: {} = {!r} tem de ser 0 ou 1".format(
                    i, ARQUIVO_DAS_MARCAS_POR_GRAVACAO, c, l.get(c)))
            marcas[c] = v == "1"
        saida[(l["pessoa"], l["gravacao"])] = marcas
    return saida


def ler_comeco_das_gravacoes(diretorio):
    """{(pessoa, gravação): (antecipada, tem_medida)} das gravações de teste do
    `comeco_das_gravacoes.csv` (campo 23, item 7). None se o arquivo não existe. Recusa a linha
    em que a marca `antecipada` discorda do intervalo (menos de 300 ms) ou que tem marca sem
    medida: gravação sem a medida fica (leitura declarada)."""
    brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_COMECO_DAS_GRAVACOES)
    if brutas is None:
        return None
    saida = {}
    for i, l in enumerate(brutas, 2):
        onde = "linha {} de {}".format(i, ARQUIVO_DO_COMECO_DAS_GRAVACOES)
        marca = str(l.get("antecipada", "")).strip()
        if marca not in ("0", "1"):
            raise ValueError("{}: antecipada = {!r} tem de ser 0 ou 1".format(
                onde, l.get("antecipada")))
        texto = str(l.get("intervalo_ms", "") or "").strip()
        try:
            intervalo = float(texto) if texto else None
        except ValueError:
            raise ValueError("{}: intervalo_ms = {!r} não é número".format(onde, texto))
        esperado = intervalo is not None and intervalo < LIMIAR_DO_COMECO_ANTECIPADO_MS
        if (marca == "1") != esperado:
            raise ValueError("{}: antecipada = {} e intervalo_ms = {!r} discordam (limiar de "
                             "{:g} ms; sem a medida, a gravação fica)".format(
                                 onde, marca, texto, LIMIAR_DO_COMECO_ANTECIPADO_MS))
        if str(l.get("conjunto", "")).strip() == "teste":
            saida[(l["pessoa"], l["gravacao"])] = (marca == "1", intervalo is not None)
    return saida


def _comeco_de(comeco, pessoa, gravacao):
    par = comeco.get((pessoa, gravacao))
    if par is None:
        raise ValueError("a gravação de teste {} de {} não está no {}".format(
            gravacao, pessoa, ARQUIVO_DO_COMECO_DAS_GRAVACOES))
    return par


def sem_comeco_antecipado(comeco):
    """Item 7: a gravação de teste fica se o começo real não foi antecipado (ou não foi
    medido)."""
    def fica(l):
        return not _comeco_de(comeco, l["pessoa"], l["gravacao"])[0]
    return fica


def contagem_do_comeco(linhas_p, pessoas, comeco):
    """Quantas gravações de teste da parte saíram por começo antecipado e quantas ficaram sem a
    medida (item 7)."""
    pares = [_comeco_de(comeco, l["pessoa"], l["gravacao"]) for l in linhas_p
             if l["pessoa"] in pessoas]
    return {"gravacoes_de_teste_tiradas": sum(1 for a, _m in pares if a),
            "gravacoes_de_teste_sem_medida": sum(1 for _a, m in pares if not m)}


def _personalizado_de_arquivo(lp, diretorio, arquivo, tirar_ausentes=False):
    """As linhas do Personalizado da 1a com o acerto de uma variante gravada pela avaliação
    oficial em `arquivo`, gravação a gravação. Gravação sem linha nele é recusada.

    Com `tirar_ausentes` (item 7), o participante sem nenhuma linha no arquivo (a avaliação não
    grava linhas de quem ficou sem a variante) sai só desta linha: devolve (linhas, fora). Quem
    tem linhas e perde uma gravação continua recusado."""
    brutas = _ler_csv_opcional(diretorio, arquivo)
    if brutas is None:
        raise ValueError("sem {}".format(arquivo))
    variante = {(l["pessoa"], l["gravacao"]): (l["frase"], l["acerto"]) for l in brutas}
    fora = set()
    if tirar_ausentes:
        com_linha = {p for p, _g in variante}
        fora = {l["pessoa"] for l in lp} - com_linha
        lp = [l for l in lp if l["pessoa"] not in fora]
    saida = []
    for l in lp:
        par = variante.get((l["pessoa"], l["gravacao"]))
        if par is None or par[0] != l["frase"]:
            raise ValueError("a gravação {} de {} não está no {}".format(
                l["gravacao"], l["pessoa"], arquivo))
        saida.append(dict(l, acerto=par[1]))
    return (saida, fora) if tirar_ausentes else saida


def _fora_do_item_7(fora):
    """Quem ficou fora só da linha 7 por não ter o Personalizado refeito, com o número."""
    return {"fora_sem_o_personalizado_refeito": sorted(fora),
            "n_fora_sem_o_personalizado_refeito": len(fora)}


def gravacoes_que_ficam(linhas_p, fica=None):
    """As linhas do Personalizado de uma sensibilidade que tira gravações (`fica(l)`), com as
    definições do campo 20 reaplicadas ao que sobra: frase avaliável com pelo menos três
    gravações de teste e participante com pelo menos quatro frases avaliáveis.

    O registro não diz se as definições são reaplicadas depois do filtro; esta é a leitura
    usada nas três partes.
    """
    ficam = [l for l in linhas_p if fica is None or fica(l)]
    conta = Counter((l["pessoa"], l["frase"]) for l in ficam)
    avaliaveis = defaultdict(set)
    for (p, f), n in conta.items():
        if n >= int(CHAVES["n_min_por_frase"]):
            avaliaveis[p].add(f)
    pessoas = {p for p, fs in avaliaveis.items()
               if len(fs) >= int(CHAVES["min_frases_no_grupo"])}
    return [l for l in ficam if l["pessoa"] in pessoas and l["frase"] in avaliaveis[l["pessoa"]]]


def sem_resposta_do_generico_por_participante(linhas_p, linhas_g):
    """Campo 23, item 3, por participante: a fração de gravações de teste sem resposta do
    Genérico (média, entre as frases avaliáveis, da fração em cada frase), a diferença entre
    as duas versões da comparação (um doze avos dessa fração), o número de gravações em cada
    causa sem resposta e a acurácia do Personalizado (média entre as frases da fração de
    acerto em cada frase) ao lado do acaso, 1/12.

    O `acertos.csv` junta numa só causa (`sem_saida`) a gravação esvaziada pelo detector de voz
    e a transcrição vazia; as duas não se separam aqui.
    Devolve None se o acertos.csv não traz a coluna `causa`.
    """
    if not linhas_g or any(l.get("causa") is None for l in linhas_g):
        return None
    da_1a = {(l["pessoa"], l["gravacao"]) for l in linhas_p}
    por_frase = defaultdict(list)
    contagem = defaultdict(Counter)
    for l in linhas_g:
        if (l["pessoa"], l["gravacao"]) in da_1a:
            sem_resposta = l["causa"] in CAUSAS_SEM_RESPOSTA_DO_GENERICO
            por_frase[(l["pessoa"], l["frase"])].append(sem_resposta)
            if sem_resposta:
                contagem[l["pessoa"]][l["causa"]] += 1
    acerto_p = defaultdict(list)
    for l in linhas_p:
        acerto_p[(l["pessoa"], l["frase"])].append(ler_acerto(l["acerto"]))
    fracoes, acuracias = defaultdict(list), defaultdict(list)
    for (p, f), v in por_frase.items():
        fracoes[p].append(float(np.mean(v)))
        acuracias[p].append(float(np.mean(acerto_p[(p, f)])))
    return {p: {"fracao_sem_resposta_do_generico": float(np.mean(v)),
                "diferenca_entre_as_versoes": float(np.mean(v)) * CREDITO_DO_ACASO,
                "gravacoes_por_causa": {c: contagem[p][c]
                                        for c in CAUSAS_SEM_RESPOSTA_DO_GENERICO},
                "acuracia_do_personalizado": float(np.mean(acuracias[p])),
                "acaso": CREDITO_DO_ACASO}
            for p, v in sorted(fracoes.items())}


def falha_em_tudo(linhas_p, linhas_sist):
    """Participantes com falha do programa em todas as gravações da 1a no sistema comparado.

    Campo 22: a falha de uma versão da nota em todas as gravações de teste tira o participante
    da 1c; falha total indica defeito na entrada.
    """
    da_1a = {(l["pessoa"], l["gravacao"]) for l in linhas_p}
    total, falhas = Counter(), Counter()
    for l in linhas_sist:
        if (l["pessoa"], l["gravacao"]) in da_1a:
            total[l["pessoa"]] += 1
            falhas[l["pessoa"]] += bool(l.get("falha"))
    return {p for p in total if falhas[p] == total[p]}


def tabela_por_gravacao(linhas_a, linhas_b, pessoas, fica=None):
    """(usados, frases, D): Personalizado (`linhas_a`) menos o comparado (`linhas_b`), pareados por
    (pessoa, gravação), nas gravações de `gravacoes_que_ficam`; `fica(l)` filtra gravações.
    Gravação do Personalizado sem par é recusada.
    """
    de_b = {(l["pessoa"], l["gravacao"]): l for l in linhas_b}
    pares = defaultdict(lambda: ([], []))
    for l in gravacoes_que_ficam([l for l in linhas_a if l["pessoa"] in pessoas], fica):
        par = de_b.get((l["pessoa"], l["gravacao"]))
        if par is None:
            raise ValueError("gravação {} de {} sem par no comparado".format(
                l["gravacao"], l["pessoa"]))
        a, b = pares[(l["pessoa"], l["frase"])]
        a.append(ler_acerto(l["acerto"]))
        b.append(ler_acerto(par["acerto"]))
    usados = sorted({p for p, _f in pares})
    frases = sorted({f for _p, f in pares})
    D = np.full((len(usados), len(frases)), np.nan)
    for i, p in enumerate(usados):
        for j, f in enumerate(frases):
            if (p, f) in pares:
                a, b = pares[(p, f)]
                D[i, j] = float(np.mean(a) - np.mean(b))
    return usados, frases, D


def resumo_da_sensibilidade(D, com_veredito, h1b=False, medias_sem_k=None, usados=None):
    """Ganho médio e intervalo da sensibilidade: 92 % numa parte com veredito (na 1b, com o maior
    erro-padrão), 95 % numa parte sem veredito; sem p.
    """
    if h1b:
        ganhos = ganhos_da_tabela(usados, D)
        t = teste_da_h1b_dois_metodos(ganhos, medias_sem_k)
        if t.get("status") != "calculado":
            return {"executada": True, "ganho_medio": t.get("ganho_medio"), "n": len(ganhos),
                    "intervalo": None, "motivo": t.get("motivo")}
        iv = t["intervalo_do_teste"] if com_veredito else t["intervalo_95"]
        return {"executada": True, "ganho_medio": t["ganho_medio"], "n": len(ganhos),
                "intervalo": {"nivel": iv["nivel"], "limites": list(iv["limites"])},
                "erro_padrao": t["erro_padrao_usado"]}
    r = ganho_frases_fixas(D)
    if r.get("ep") is None:
        return {"executada": True, "ganho_medio": r.get("ganho"), "n": r["n_participantes"],
                "intervalo": None, "motivo": r.get("motivo")}
    iv = r["intervalo_do_teste"] if com_veredito else r["intervalo_95"]
    return {"executada": True, "ganho_medio": r["ganho"], "n": r["n_participantes"],
            "intervalo": {"nivel": iv["nivel"], "limites": list(iv["limites"])}}


def _imputada(D):
    """Item 5: média sobre as doze frases, com cada frase ausente no menor ganho observado do
    participante.
    """
    D2 = np.array(D, dtype=float)
    if D2.shape[1] < N_FRASES:
        D2 = np.hstack([D2, np.full((D2.shape[0], N_FRASES - D2.shape[1]), np.nan)])
    for i in range(D2.shape[0]):
        faltam = ~np.isfinite(D2[i])
        D2[i, faltam] = np.nanmin(D2[i])
    return D2


def sem_marca(marcas):
    """Item 6: a gravação fica se não tem nenhuma das três marcas (barulho, fala cortada,
    incerta)."""
    def fica(l):
        m = (marcas or {}).get((l["pessoa"], l["gravacao"])) or {}
        return not (m.get("barulho") or m.get("fala_cortada") or m.get("incerta"))
    return fica


def lista_de_discordancias(principal, tabela):
    """As sensibilidades com o limite inferior do intervalo do outro lado de zero em relação ao da
    principal (campo 20), sem seleção, na ordem registrada.
    """
    li = ((principal or {}).get("intervalo") or {}).get("limites")
    if not li:
        return None
    lado = li[0] >= 0
    return [k for k, v in tabela.items()
            if v.get("executada") and v.get("intervalo")
            and (v["intervalo"]["limites"][0] >= 0) != lado]


def sensibilidades_da_h1(linhas, diretorio, pessoas, partes, chaves, modo):
    """A tabela única das sensibilidades da hipótese 1 (campos 20 e 23).

    `partes` é `h1_registrada["partes"]`. Devolve {parte: {"principal", "linhas": {item:
    resumo}, "discordam"}}; a 1c, decidida pelas três versões da nota, tem uma tabela por
    versão ({"por_versao": {versão: {...}}}). Item sem dado ou não implementado sai
    "executada": False com o motivo.
    """
    com_veredito = {p: parte_com_veredito(partes[p]["estado"]) for p in ("1a", "1b", "1c")}
    pess = set(pessoas)
    lp = linhas_do_personalizado_da_1a(linhas, list(pessoas), chaves)
    lg = [l for l in linhas if l["condicao"] == "generico" and l["pessoa"] in pess
          and _e_gravacao(l)]
    try:
        marcas = ler_marcas_por_gravacao(diretorio)
    except ValueError as e:
        marcas, erro_marcas = None, str(e)
    else:
        erro_marcas = None
    try:
        ef = ler_sistema_por_gravacao(diretorio, ARQUIVO_DA_ESCOLHA_FORCADA) or []
    except ValueError:
        ef = []
    ef_por_versao = {v: [l for l in ef if l["versao"] == v] for v in VERSOES_DA_1C}
    nao = lambda motivo: {"executada": False, "motivo": motivo}  # noqa: E731
    try:
        comeco = ler_comeco_das_gravacoes(diretorio)
    except ValueError as e:
        comeco, erro_comeco = None, str(e)
    else:
        erro_comeco = None
    filtros = {"6": sem_marca(marcas)}
    if comeco is not None:
        filtros["7"] = sem_comeco_antecipado(comeco)
    # campo 22: a falha de qualquer versão da nota em todas as gravações tira o participante
    # da 1c, e também das linhas da 1c (nas três versões)
    fora_da_parte = {"1a": set(), "1b": set(),
                     "1c": set().union(*(falha_em_tudo(lp, ef_por_versao[v])
                                         for v in VERSOES_DA_1C))}

    def _linha(parte, item, comparado):
        pess = pessoas_da_parte[parte]
        if item == "6" and marcas is None:
            return nao(erro_marcas or "sem {}: as marcas por gravação não chegaram à "
                       "análise".format(ARQUIVO_DAS_MARCAS_POR_GRAVACAO))
        if item == "7":
            if comeco is None:
                return nao(erro_comeco or "sem {}: o começo das gravações não chegou à "
                           "análise".format(ARQUIVO_DO_COMECO_DAS_GRAVACOES))
            if parte == "1b":
                return None
            if not comparado:
                return nao("sem o arquivo do comparado desta parte")
            try:
                lp7, fora7 = _personalizado_de_arquivo(
                    lp, diretorio, ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO,
                    tirar_ausentes=True)
                u, _f, D = tabela_por_gravacao(lp7, comparado, pess - fora7,
                                               fica=filtros["7"])
                contagem = contagem_do_comeco(lp, pess, comeco)
            except ValueError as e:
                return nao(str(e))
            return dict(resumo_da_sensibilidade(D, com_veredito[parte]), **contagem,
                        **_fora_do_item_7(fora7))
        if item == "4":
            if parte == "1b":
                return None
            if not comparado:
                return nao("sem o arquivo do comparado desta parte")
            try:
                u, _f, D = tabela_por_gravacao(
                    _personalizado_na_configuracao_padrao(lp, diretorio), comparado, pess)
            except ValueError as e:
                return nao(str(e))
            return resumo_da_sensibilidade(D, com_veredito[parte])
        if parte == "1b":
            return None
        if item == "2" and parte != "1a":
            return nao("o item 2 refaz só a comparação principal (1a)")
        if item == "3" and parte != "1a":
            return nao("o item 3 refaz só a comparação principal (1a)")
        if not comparado:
            return nao("sem o arquivo do comparado desta parte")
        try:
            if item == "2":
                outra = ler_sistema_por_gravacao(diretorio, ARQUIVO_DA_OUTRA_VERSAO_DO_VAD)
                if outra is None:
                    return nao("sem {}".format(ARQUIVO_DA_OUTRA_VERSAO_DO_VAD))
                # leitura: a falha em tudo da outra versão do detector tira o participante
                # só desta linha, como a de uma nota da escolha forçada (campo 22)
                u, _f, D = tabela_por_gravacao(lp, outra, pess - falha_em_tudo(lp, outra))
            elif item == "3":
                credito = [dict(l, acerto=CREDITO_DO_ACASO) if l.get("causa") in
                           CAUSAS_SEM_RESPOSTA_DO_GENERICO else l for l in comparado]
                u, _f, D = tabela_por_gravacao(lp, credito, pess)
            elif item == "5":
                u, _f, D = tabela_por_gravacao(lp, comparado, pess)
                D = _imputada(D)
            else:
                u, _f, D = tabela_por_gravacao(lp, comparado, pess, fica=filtros[item])
        except ValueError as e:
            return nao(str(e))
        return resumo_da_sensibilidade(D, com_veredito[parte])

    pessoas_da_parte = {parte: pess - fora for parte, fora in fora_da_parte.items()}
    saida = {"1c": {"por_versao": {}, "fora_por_falha_em_tudo": sorted(fora_da_parte["1c"])}}
    for parte, comparado, versao in ((("1a", lg, None), ("1b", None, None))
                                     + tuple(("1c", ef_por_versao[v], v)
                                             for v in VERSOES_DA_1C)):
        tabela = {}
        for item, nome in ORDEM_DAS_SENSIBILIDADES_DA_H1:
            r = _linha(parte, item, comparado)
            if r is None and parte == "1b":
                r = _sensibilidade_da_1b(item, lp, diretorio, pessoas, chaves, filtros,
                                         com_veredito["1b"])
                if item == "7" and r.get("executada"):
                    r = dict(r, **contagem_do_comeco(lp, pess, comeco))
            tabela[item] = dict(r, nome=nome)
            if item == "3" and parte == "1a" and r.get("executada"):
                tabela[item]["por_participante"] = sem_resposta_do_generico_por_participante(
                    lp, lg)
        bloco = (partes[parte] if versao is None
                 else (partes[parte].get("por_versao") or {}).get(versao) or {})
        principal = _principal_da_parte(bloco, com_veredito[parte])
        resumo = {"principal": principal, "linhas": tabela,
                  "discordam": (lista_de_discordancias(principal, tabela)
                                if com_veredito[parte] else None)}
        if versao is None:
            saida[parte] = dict(resumo, fora_por_falha_em_tudo=sorted(fora_da_parte[parte]))
        else:
            saida[parte]["por_versao"][versao] = resumo
    return {"papel": ("sensibilidades da hipótese 1, na ordem registrada; nenhuma muda "
                      "veredito"), "partes": saida,
            "fonte": "pré-registro, campos 20 e 23"}


def _principal_da_parte(parte, com_veredito):
    t = parte.get("teste") or {}
    iv = t.get("intervalo_do_teste") if com_veredito else t.get("intervalo_95")
    media = t.get("ganho") if t.get("ganho") is not None else t.get("ganho_medio")
    return {"ganho_medio": media,
            "intervalo": ({"nivel": iv["nivel"], "limites": list(iv["limites"])}
                          if iv else None)}

ARQUIVO_DO_IGUALADO_NA_CONFIGURACAO_PADRAO = "entre_pessoas_igualado_configuracao_padrao.csv"


def _personalizado_na_configuracao_padrao(lp, diretorio):
    """As linhas do Personalizado da 1a com o acerto da configuração padrão
    (`personalizado_configuracao_padrao.csv`), gravação a gravação. Gravação sem linha
    nesse arquivo é recusada.
    """
    brutas = _ler_csv_opcional(diretorio, ARQUIVO_DA_CONFIGURACAO_PADRAO)
    if brutas is None:
        raise ValueError("sem {}".format(ARQUIVO_DA_CONFIGURACAO_PADRAO))
    padrao = {(l["pessoa"], l["gravacao"]): (l["frase"], l["acerto"]) for l in brutas}
    saida = []
    for l in lp:
        par = padrao.get((l["pessoa"], l["gravacao"]))
        if par is None or par[0] != l["frase"]:
            raise ValueError("a gravação {} de {} não tem o Personalizado na configuração "
                             "padrao".format(l["gravacao"], l["pessoa"]))
        saida.append(dict(l, acerto=par[1]))
    return saida


def _ganhos_imputados_da_h1b(lp, lep, pessoas, sem, K):
    """(usados, ganhos) da 1b numa rodada com cada frase ausente de cada participante no menor
    ganho observado dele e o ganho como média sobre as doze frases (item 5).
    """
    ref = acerto_medio_por_gravacao(lep, "igualado", sem, K)
    reduzido = acerto_medio_por_gravacao(lep, "personalizado_reduzido", sem, K)
    rotulo = "igualado" + (" sem {}".format(sem) if sem else "")
    usados, _f, D = tabela_contra_o_entre_pessoas(lp, ref, pessoas, rotulo, reduzido)
    return usados, ganhos_da_tabela(usados, _imputada(D))


def _sensibilidade_5_da_1b(lp, lep, pessoas, K, com_veredito):
    """Campo 23, item 5, na 1b: a atribuição refeita em cada rodada (a principal e as sem k do
    jackknife), com a regra dos dois métodos.
    """
    usados, g = _ganhos_imputados_da_h1b(lp, lep, pessoas, "", K)
    medias = {}
    for k in sorted(usados):
        outros = [p for p in usados if p != k]
        u_k, g_k = _ganhos_imputados_da_h1b(lp, lep, outros, k, K)
        if sorted(u_k) != sorted(outros):
            raise ValueError("na rodada sem {}, {} ficou sem ganho".format(
                k, sorted(set(outros) - set(u_k))))
        medias[k] = float(np.mean([g_k[p] for p in outros]))
    t = teste_da_h1b_dois_metodos({p: g[p] for p in usados}, medias)
    if t.get("status") != "calculado":
        return {"executada": True, "ganho_medio": t.get("ganho_medio"), "n": len(usados),
                "intervalo": None, "motivo": t.get("motivo")}
    iv = t["intervalo_do_teste"] if com_veredito else t["intervalo_95"]
    return {"executada": True, "ganho_medio": t["ganho_medio"], "n": len(usados),
            "intervalo": {"nivel": iv["nivel"], "limites": list(iv["limites"])},
            "erro_padrao": t["erro_padrao_usado"]}


def _sensibilidade_da_1b(item, lp, diretorio, pessoas, chaves, filtros, com_veredito):
    """A linha da 1b: a regra dos dois métodos sobre as gravações que ficam.

    Item 4 (campo 23): os dois braços na configuração padrão, o Personalizado do
    `personalizado_configuracao_padrao.csv` e o igualado e o Personalizado reduzido do
    `entre_pessoas_igualado_configuracao_padrao.csv`, mesmos sorteios. Item 7: os dois braços
    refeitos sem as gravações de treino de começo antecipado
    (`personalizado_sem_comeco_antecipado.csv` e
    `entre_pessoas_igualado_sem_comeco_antecipado.csv`), sem as de teste antecipadas.
    """
    try:
        arquivo = (ARQUIVO_DO_IGUALADO_NA_CONFIGURACAO_PADRAO if item == "4"
                   else ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO if item == "7"
                   else ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO)
        brutas = _ler_csv_opcional(diretorio, arquivo)
        if brutas is None:
            raise ValueError("sem {}".format(arquivo))
        if item == "4":
            lp = _personalizado_na_configuracao_padrao(lp, diretorio)
        fora7 = set()
        if item == "7":
            lp, fora7 = _personalizado_de_arquivo(
                lp, diretorio, ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO,
                tirar_ausentes=True)
            pessoas = [p for p in pessoas if p not in fora7]
        K = int(chaves["h1b_igualado_sorteios"])
        lep = conferir_entre_pessoas_igualado(brutas, K)
        if item in ("2", "3"):
            return {"executada": False, "motivo": "o item {} refaz só a 1a".format(item)}
        if item == "5":
            return _sensibilidade_5_da_1b(lp, lep, list(pessoas), K, com_veredito)
        if item in filtros:
            lp2 = gravacoes_que_ficam(lp, filtros[item])
            de_lp = {(l["pessoa"], l["gravacao"]) for l in lp2}
            lep = [l for l in lep if (l["pessoa"], l["gravacao"]) in de_lp]
        else:
            lp2 = lp
        usados, _fr, g = _ganhos_da_h1b(lp2, lep, list(pessoas), "", K)
        medias = _medias_sem_cada_um(lp2, lep, usados, "igualado", K)
        t = teste_da_h1b_dois_metodos({p: g[p] for p in usados}, medias)
    except (ValueError, RuntimeError) as e:
        return {"executada": False, "motivo": str(e)}
    extra = _fora_do_item_7(fora7) if item == "7" else {}
    if t.get("status") != "calculado":
        return {"executada": True, "ganho_medio": t.get("ganho_medio"), "intervalo": None,
                "motivo": t.get("motivo"), **extra}
    iv = t["intervalo_do_teste"] if com_veredito else t["intervalo_95"]
    return {"executada": True, "ganho_medio": t["ganho_medio"], "n": len(usados),
            "intervalo": {"nivel": iv["nivel"], "limites": list(iv["limites"])},
            "erro_padrao": t["erro_padrao_usado"], **extra}
