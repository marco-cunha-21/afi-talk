"""Hipótese 1b: leitura do Entre-pessoas igualado, conferência dos sorteios e teste com o
maior de dois erros-padrão (campos 15, 18, 20 e 22 do pré-registro).
"""
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from .chaves import ALFA_DA_H1B, TOLERANCIA_DEGENERADO
from .leitura import (
    ARQUIVO_DA_AVALIACAO, _ler_csv_opcional, _sha256_do_arquivo, ler_acerto,
    linhas_do_personalizado_da_1a)
from .h1a import _intervalo_de_95, _intervalo_do_teste
from .sequencia_h1 import ErroForaDosMotivosRegistrados


FATOR_DA_CORRECAO_H1B = "1/N + 1/(N-1)"


def teste_nadeau_bengio_leave_one_out(ganhos, alfa=ALFA_DA_H1B):
    """Teste t corrigido para ganhos dependentes de leave-one-participant-out.

    Cada Entre-pessoas é treinado com N-1 dos mesmos participantes; portanto, os N ganhos não
    são independentes. A correção de Nadeau e Bengio infla a variância da média por ``1/N +
    n_teste/n_treino``. Aqui cada divisão deixa uma pessoa para teste: ``n_teste/n_treino =
    1/(N-1)``.
    """
    x = np.asarray(list(ganhos), dtype=float)
    x = x[np.isfinite(x)]
    n = int(x.size)
    base = {
        "metodo": "t corrigido de Nadeau-Bengio para leave-one-participant-out",
        "alfa_unilateral": float(alfa),
        "n": n,
        "gl": n - 1 if n else None,
        "fator_da_variancia": FATOR_DA_CORRECAO_H1B,
    }
    if n < 2:
        return dict(base, status="nao_calculavel", ganho_medio=(float(np.mean(x)) if n else None),
                    motivo="menos de 2 ganhos finitos")
    media = float(np.mean(x))
    desvio = float(np.std(x, ddof=1))
    fator = 1.0 / n + 1.0 / (n - 1)
    ep = float(desvio * np.sqrt(fator))
    base.update(ganho_medio=media, desvio_dos_ganhos=desvio,
                fator_numerico_da_variancia=fator, erro_padrao_corrigido=ep)
    if not np.isfinite(ep) or desvio <= TOLERANCIA_DEGENERADO:
        return dict(base, status="degenerado", p=None, t=None, intervalo_do_teste=None,
                    motivo=("os ganhos não têm dispersão; o procedimento não transforma "
                            "variância zero em evidência infinita"))
    gl = n - 1
    t = float(media / ep)
    p = float(stats.t.sf(t, gl))
    q = float(stats.t.ppf(1 - alfa, gl))
    return dict(base, status="calculado", t=t, p=p,
                intervalo_do_teste=_intervalo_do_teste(media, ep, q, alfa),
                intervalo_95=_intervalo_de_95(media, ep, gl), motivo="")

ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO = "entre_pessoas_igualado.csv"

COLUNAS_DO_ENTRE_PESSOAS_IGUALADO = ("pessoa", "versao", "sem", "sorteio", "frase",
                                     "sessao", "gravacao", "acerto")

VERSOES_DO_ENTRE_PESSOAS = ("igualado", "completo", "personalizado_reduzido")

VERSOES_COM_SORTEIOS = ("igualado", "personalizado_reduzido")

ARQUIVO_DOS_SORTEIOS_DO_IGUALADO = "entre_pessoas_igualado_sorteios.csv"

COLUNAS_DOS_SORTEIOS_DO_IGUALADO = ("pessoa", "sem", "braco", "sorteio", "doadora",
                                    "arquivo_doado", "frase_doada", "sessao_doada",
                                    "semente")

BRACOS_DOS_SORTEIOS = ("igualado", "personalizado_reduzido")

SEMENTE_DO_PERSONALIZADO_REDUZIDO = "personalizado_reduzido"

PROCEDIMENTO_DOS_DOIS_METODOS = (
    "concordância do t corrigido de Nadeau e Bengio (2003) com o jackknife por "
    "participante (o maior dos dois erros-padrão): procedimento do projeto, validado "
    "por simulação sintética; não "
    "é método estabelecido na literatura")


def conferir_entre_pessoas_igualado(linhas_ep, K):
    """As linhas do `entre_pessoas_igualado.csv`, conferidas e lidas.

    Recusa, com o motivo: arquivo vazio, coluna faltando, versão desconhecida, acerto fora de
    "0", "1" e "1/t", sorteio fora de 1..K no igualado e no Personalizado reduzido, completo
    na rodada principal (ele está no acertos.csv) ou com sorteio diferente de 0, linha
    repetida e linha marcada como não calculável: pelo campo 22 os dois lados reduzem até
    zero e nenhuma frase sai da 1b por falta de doadores. Devolve cópias com `acerto`
    (float), `sorteio` (int), `sessao` (int) e `sem` (texto, "" na rodada principal).
    """
    if not linhas_ep:
        raise ValueError("{} está vazio".format(ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO))
    faltam = [c for c in COLUNAS_DO_ENTRE_PESSOAS_IGUALADO if c not in linhas_ep[0]]
    if faltam:
        raise ValueError("{} sem as colunas {}".format(
            ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, faltam))
    vistas, saida = set(), []
    for i, l in enumerate(linhas_ep, 2):
        onde = "linha {} de {}".format(i, ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO)
        versao = str(l["versao"]).strip()
        if versao not in VERSOES_DO_ENTRE_PESSOAS:
            raise ValueError("{}: versão {!r}; vale {}".format(
                onde, l["versao"], ", ".join(VERSOES_DO_ENTRE_PESSOAS)))
        sem = str(l.get("sem") or "").strip()
        try:
            sorteio = int(str(l["sorteio"]).strip())
            sessao = int(str(l["sessao"]).strip())
        except ValueError:
            raise ValueError("{}: sorteio {!r} e sessão {!r} têm de ser inteiros".format(
                onde, l["sorteio"], l["sessao"]))
        try:
            acerto = ler_acerto(l["acerto"])
        except ValueError as e:
            raise ValueError("{}: {}".format(onde, e))
        if str(l.get("calculavel", "1")).strip() != "1":
            raise ValueError("{}: linha marcada como não calculável; pelo registro (campo "
                             "22) nenhuma frase sai da 1b por falta de doadores".format(onde))
        if versao in VERSOES_COM_SORTEIOS and not 1 <= sorteio <= K:
            raise ValueError("{}: sorteio {} do {} fora de 1 a {} (chave "
                             "h1b_igualado_sorteios)".format(onde, sorteio, versao, K))
        if versao == "completo" and (not sem or sorteio != 0):
            raise ValueError("{}: o completo só aparece nas rodadas do jackknife (sem "
                             "preenchido) e com sorteio 0; o da rodada principal é a "
                             "condição entre_pessoas do acertos.csv".format(onde))
        chave = (l["pessoa"], versao, sem, sorteio, l["gravacao"])
        if chave in vistas:
            raise ValueError("{}: gravação {} de {} repetida (versão {}, sem {!r}, "
                             "sorteio {})".format(onde, l["gravacao"], l["pessoa"],
                                                  versao, sem, sorteio))
        vistas.add(chave)
        saida.append(dict(l, versao=versao, sem=sem, sorteio=sorteio, sessao=sessao,
                          acerto=acerto))
    return saida


def acerto_medio_por_gravacao(linhas_ep, versao, sem, K):
    """{(pessoa, gravação): (frase, acerto médio)} de uma versão numa rodada.

    No completo das rodadas do jackknife há um só valor (sorteio 0). A frase tem de ser a mesma
    em todos os sorteios.
    """
    por_gravacao = defaultdict(dict)
    frase_de = {}
    for l in linhas_ep:
        if l["versao"] != versao or l["sem"] != sem:
            continue
        chave = (l["pessoa"], l["gravacao"])
        if frase_de.setdefault(chave, l["frase"]) != l["frase"]:
            raise ValueError("a gravação {} de {} aparece com as frases {!r} e {!r} no "
                             "{}".format(l["gravacao"], l["pessoa"], frase_de[chave],
                                         l["frase"], ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO))
        por_gravacao[chave][l["sorteio"]] = l["acerto"]
    esperados = set(range(1, K + 1)) if versao in VERSOES_COM_SORTEIOS else {0}
    saida = {}
    for chave, por_sorteio in por_gravacao.items():
        if set(por_sorteio) != esperados:
            raise ValueError(
                "a gravação {} de {} tem os sorteios {} no {} ({}, sem {!r}); a regra "
                "exige {}".format(chave[1], chave[0], sorted(por_sorteio),
                                  ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, versao, sem,
                                  "1 a {}".format(K) if versao in VERSOES_COM_SORTEIOS
                                  else "0"))
        saida[chave] = (frase_de[chave], float(np.mean(list(por_sorteio.values()))))
    return saida


def acerto_de_um_sorteio(linhas_ep, versao, sem, sorteio):
    """{(pessoa, gravação): (frase, acerto)} de um sorteio de uma versão numa rodada."""
    return {(l["pessoa"], l["gravacao"]): (l["frase"], l["acerto"]) for l in linhas_ep
            if l["versao"] == versao and l["sem"] == sem and l["sorteio"] == sorteio}


def tabela_contra_o_entre_pessoas(linhas_personalizado, acertos_da_referencia, pessoas,
                                  rotulo, acerto_do_personalizado=None):
    """(pessoas, frases, D): a diferença de acerto por frase, Personalizado menos a
    referência, nas mesmas gravações da 1a (pares por pessoa e gravação).

    Gravação da 1a sem par na referência é recusada (ValueError). Com
    `acerto_do_personalizado`, o acerto do Personalizado vem desse dicionário (o
    Personalizado reduzido da 1b).
    """
    pessoas = set(pessoas)
    reduzido = acerto_do_personalizado or {}
    com_reduzido = {p for (p, _g) in reduzido}
    por_frase = defaultdict(lambda: ([], []))
    faltando = []
    for l in linhas_personalizado:
        if l["pessoa"] not in pessoas:
            continue
        par = acertos_da_referencia.get((l["pessoa"], l["gravacao"]))
        if par is None:
            faltando.append((l["pessoa"], l["gravacao"]))
            continue
        if par[0] != l["frase"]:
            raise ValueError("a gravação {} de {} é {!r} no Personalizado e {!r} no {}".format(
                l["gravacao"], l["pessoa"], l["frase"], par[0], rotulo))
        acerto_p = ler_acerto(l["acerto"])
        if l["pessoa"] in com_reduzido:
            r = reduzido.get((l["pessoa"], l["gravacao"]))
            if r is None or r[0] != l["frase"]:
                raise ValueError("a gravação {} de {} não tem o Personalizado reduzido no "
                                 "{} (ou tem outra frase)".format(l["gravacao"], l["pessoa"],
                                                                 rotulo))
            acerto_p = float(r[1])
        a, b = por_frase[(l["pessoa"], l["frase"])]
        a.append(acerto_p)
        b.append(par[1])
    if faltando:
        raise ValueError("{} gravação(ões) do Personalizado da 1a sem linha no {} "
                         "(a primeira: {} {}); a hipótese 1 usa as mesmas gravações em "
                         "todos os passos".format(len(faltando), rotulo, *faltando[0]))
    com_dado = sorted(p for p in pessoas if any(k[0] == p for k in por_frase))
    frases = sorted({f for (_p, f) in por_frase})
    D = np.full((len(com_dado), len(frases)), np.nan)
    for i, p in enumerate(com_dado):
        for j, f in enumerate(frases):
            if (p, f) in por_frase:
                a, b = por_frase[(p, f)]
                D[i, j] = float(np.mean(a) - np.mean(b))
    return com_dado, frases, D


def ganhos_da_tabela(pessoas, D):
    """{pessoa: ganho}: a média das frases que cada um tem, com peso igual."""
    saida = {}
    for i, p in enumerate(pessoas):
        presente = np.isfinite(D[i])
        if presente.any():
            saida[p] = float(D[i, presente].mean())
    return saida


def erro_padrao_jackknife(medias_sem_k):
    """EP do jackknife por participante a partir de {k: ganho médio dos outros sem k}.

    EP² = (N - 1) / N · Σ_k (g_(-k) - g_(.))², com g_(.) a média dos N valores. Devolve (ep,
    detalhe). Precisa de pelo menos 2 valores.
    """
    valores = np.array([float(v) for _k, v in sorted(medias_sem_k.items())])
    n = int(valores.size)
    if n < 2 or not np.all(np.isfinite(valores)):
        raise ValueError("o jackknife precisa de pelo menos 2 rodadas com ganho finito")
    centro = float(valores.mean())
    variancia = float((n - 1) / n * np.sum((valores - centro) ** 2))
    return float(np.sqrt(variancia)), {
        "formula": "EP^2 = (N-1)/N * soma_k (g_(-k) - média dos g_(-k))^2",
        "ganho_medio_sem_cada_participante": {k: float(v) for k, v in
                                              sorted(medias_sem_k.items())},
        "media_das_rodadas": centro, "n": n}


def teste_da_h1b_dois_metodos(ganhos, medias_sem_k, alfa=ALFA_DA_H1B):
    """O teste da 1b (campos 18 e 20): t unilateral, gl N − 1, com o maior de dois
    erros-padrão, o da correção de Nadeau e Bengio e o do jackknife por participante.

    Com os mesmos graus de liberdade, usar o maior erro-padrão equivale a exigir os dois
    valores p até o nível; a função confere as duas formas e levanta RuntimeError se
    discordarem. `medias_sem_k` é {k: ganho médio dos outros com o sistema refeito sem k}.
    """
    if set(ganhos) != set(medias_sem_k):
        raise ValueError("as pessoas dos ganhos e as do jackknife diferem: {} contra "
                         "{}".format(sorted(ganhos), sorted(medias_sem_k)))
    x = np.array([ganhos[p] for p in sorted(ganhos)], dtype=float)
    n = int(x.size)
    nb = teste_nadeau_bengio_leave_one_out(x, alfa=alfa)
    base = {"regra": "nadeau_bengio_e_jackknife_por_participante",
            "descricao_da_regra": (
                "t = ganho médio / max(EP de Nadeau e Bengio, EP do jackknife por "
                "participante), gl = N - 1, unilateral; equivale a exigir que os "
                "dois métodos rejeitem"),
            "alfa_unilateral": float(alfa), "n": n, "gl": n - 1 if n else None,
            "ganho_medio": float(x.mean()) if n else None,
            "nadeau_bengio": nb}
    if n < 2:
        return dict(base, status="nao_calculavel", motivo="menos de 2 ganhos")
    if nb["status"] != "calculado":
        return dict(base, status=nb["status"], motivo=nb["motivo"], t=None, p=None,
                    intervalo_do_teste=None)
    ep_jk, detalhe = erro_padrao_jackknife(medias_sem_k)
    base["jackknife"] = dict(detalhe, erro_padrao=ep_jk)
    if not np.isfinite(ep_jk) or ep_jk <= TOLERANCIA_DEGENERADO:
        return dict(base, status="degenerado", t=None, p=None, intervalo_do_teste=None,
                    motivo=("o erro-padrão do jackknife é zero: as rodadas sem cada "
                            "participante dão o mesmo ganho médio, e o procedimento não "
                            "transforma variância zero em evidência infinita"))
    media, gl = float(x.mean()), n - 1
    ep_nb = float(nb["erro_padrao_corrigido"])
    t_jk = media / ep_jk
    p_jk = float(stats.t.sf(t_jk, gl))
    base["jackknife"].update(t=float(t_jk), p=p_jk)
    ep = max(ep_nb, ep_jk)
    t = media / ep
    p = float(stats.t.sf(t, gl))
    q = float(stats.t.ppf(1 - alfa, gl))
    rejeita_nb = bool(media > 0 and nb["p"] <= alfa)
    rejeita_jk = bool(media > 0 and p_jk <= alfa)
    passou = bool(media > 0 and p <= alfa)
    if passou != (rejeita_nb and rejeita_jk):
        raise RuntimeError("a regra do maior erro-padrão discordou de 'os dois "
                           "rejeitam' (p = {}, NB {}, jackknife {})".format(p, nb["p"], p_jk))
    return dict(base, status="calculado", erro_padrao_usado=float(ep),
                metodo_do_erro_padrao_usado=("jackknife" if ep_jk >= ep_nb
                                             else "nadeau_bengio"),
                t=float(t), p=p, intervalo_do_teste=_intervalo_do_teste(media, ep, q, alfa),
                intervalo_95=_intervalo_de_95(media, ep, gl),
                rejeita_nadeau_bengio=rejeita_nb, rejeita_jackknife=rejeita_jk,
                passou=passou, motivo="")


def _descricao_dos_ganhos(ganhos):
    """Média, mediana, menor, maior e contagem de melhoras, pioras e empates."""
    v = list(ganhos.values())
    return {"ganho_medio": float(np.mean(v)) if v else None,
            "ganho_mediano": float(np.median(v)) if v else None,
            "menor_ganho": min(v) if v else None, "maior_ganho": max(v) if v else None,
            "melhoras": sum(1 for g in v if g > 0), "pioras": sum(1 for g in v if g < 0),
            "empates": sum(1 for g in v if g == 0)}


def _ganhos_contra(linhas_p, referencia, pessoas, rotulo, acerto_do_personalizado=None):
    usados, frases, D = tabela_contra_o_entre_pessoas(
        linhas_p, referencia, pessoas, rotulo, acerto_do_personalizado)
    return usados, frases, ganhos_da_tabela(usados, D)


def _ganhos_da_h1b(linhas_p, linhas_ep, pessoas, sem, K, sorteio=None):
    """(usados, frases, ganhos) contra o igualado numa rodada: a média dos K sorteios (`sorteio`
    None) ou um sorteio só, com o Personalizado reduzido daquela rodada onde houver.
    """
    if sorteio is None:
        ref = acerto_medio_por_gravacao(linhas_ep, "igualado", sem, K)
        reduzido = acerto_medio_por_gravacao(linhas_ep, "personalizado_reduzido", sem, K)
    else:
        ref = acerto_de_um_sorteio(linhas_ep, "igualado", sem, sorteio)
        reduzido = acerto_de_um_sorteio(linhas_ep, "personalizado_reduzido", sem, sorteio)
    rotulo = "igualado" + (" sem {}".format(sem) if sem else "") + (
        " (sorteio {})".format(sorteio) if sorteio is not None else "")
    return _ganhos_contra(linhas_p, ref, pessoas, rotulo, reduzido)


def _medias_sem_cada_um(linhas_p, linhas_ep, pessoas, versao, K):
    """{k: ganho médio dos outros} com a referência da rodada sem k.

    No igualado, com o Personalizado reduzido da rodada sem k onde houver; no completo, contra
    o Personalizado do acertos.csv.
    """
    medias = {}
    for k in sorted(pessoas):
        outros = [p for p in pessoas if p != k]
        if versao == "igualado":
            usados, _f, g = _ganhos_da_h1b(linhas_p, linhas_ep, outros, k, K)
        else:
            ref = acerto_medio_por_gravacao(linhas_ep, versao, k, K)
            usados, _f, g = _ganhos_contra(linhas_p, ref, outros,
                                           "{} sem {}".format(versao, k))
        if sorted(usados) != sorted(outros):
            raise ValueError("na rodada sem {}, {} ficou sem ganho contra o {}".format(
                k, sorted(set(outros) - set(usados)), versao))
        medias[k] = float(np.mean([g[p] for p in outros]))
    return medias


def distribuicao_dos_sorteios(linhas_p, linhas_ep, pessoas, K, ganho_medio):
    """O resultado de cada um dos K sorteios da rodada principal.

    Para cada sorteio s: o ganho de cada participante contra o igualado do sorteio s (com o
    Personalizado reduzido do sorteio s onde houver) e o ganho médio do grupo. É descrição: a
    decisão usa o acerto médio dos K sorteios em cada gravação. Como todas as médias são
    lineares e com os mesmos pesos, a média dos K ganhos médios é o ganho médio relatado; o
    código confere.
    """
    por_sorteio = []
    for s in range(1, K + 1):
        usados, _f, g = _ganhos_da_h1b(linhas_p, linhas_ep, pessoas, "", K, sorteio=s)
        if sorted(usados) != sorted(pessoas):
            raise ValueError("no sorteio {}, {} ficou sem ganho".format(
                s, sorted(set(pessoas) - set(usados))))
        por_sorteio.append({"sorteio": s,
                            "ganho_medio": float(np.mean([g[p] for p in pessoas])),
                            "ganho_por_participante": {p: float(g[p]) for p in pessoas}})
    medias = np.array([x["ganho_medio"] for x in por_sorteio])
    if abs(float(medias.mean()) - float(ganho_medio)) > 1e-9:
        raise RuntimeError("a média dos ganhos dos {} sorteios ({}) difere do ganho médio "
                           "({})".format(K, medias.mean(), ganho_medio))
    return {"papel": ("descritivo: o ganho médio de cada um dos {} sorteios do igualado "
                      "(rodada principal); a decisão usa a média dos sorteios em cada "
                      "gravacao".format(K)),
            "sorteios": por_sorteio,
            "resumo": {"minimo": float(medias.min()),
                       "quartil_1": float(np.percentile(medias, 25)),
                       "mediana": float(np.median(medias)),
                       "quartil_3": float(np.percentile(medias, 75)),
                       "maximo": float(medias.max()),
                       "media_dos_sorteios": float(medias.mean())},
            "media_dos_sorteios_igual_ao_ganho_medio": True}


def semente_do_sorteio_do_igualado(semente_base, alvo, sem=""):
    """A entropia dos K sorteios de um alvo numa rodada, pela fórmula registrada.

    Cópia da fórmula de `src.entre_pessoas_igualado.semente_do_sorteio` (a análise não importa o
    motor): [semente_base, primeiros 8 bytes do sha256 do alvo, primeiros 8 bytes do sha256 de
    "sem:" + k]. `test_as_copias_das_sementes_na_analise_coincidem_com_as_do_programa`
    (tests/campo_08_aleatorizacao) confere que as duas coincidem.
    """
    def _int(texto):
        return int.from_bytes(hashlib.sha256(str(texto).encode("utf-8")).digest()[:8], "big")
    return [int(semente_base), _int(alvo), _int("sem:" + (sem or ""))]


def semente_do_personalizado_reduzido(semente_base, alvo, sem=""):
    """A entropia do Personalizado reduzido de um alvo numa rodada: a do igualado mais os primeiros
    8 bytes do sha256 de "personalizado_reduzido". Cópia de
    `src.entre_pessoas_igualado.semente_do_personalizado_reduzido`; o mesmo teste confere.
    """
    return semente_do_sorteio_do_igualado(semente_base, alvo, sem) + [int.from_bytes(
        hashlib.sha256(SEMENTE_DO_PERSONALIZADO_REDUZIDO.encode("utf-8")).digest()[:8],
        "big")]


def _ler_procedencia_do_igualado(diretorio):
    """(avaliação, metadados do igualado, linhas do registro dos sorteios), com o SHA-256 dos
    dois CSV conferido contra o declarado no `avaliacao.json`."""
    caminho_av = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    if not os.path.exists(caminho_av):
        raise FileNotFoundError("{} ausente".format(ARQUIVO_DA_AVALIACAO))
    brutas = _ler_csv_opcional(diretorio, ARQUIVO_DOS_SORTEIOS_DO_IGUALADO)
    if brutas is None:
        raise FileNotFoundError("{} ausente".format(ARQUIVO_DOS_SORTEIOS_DO_IGUALADO))
    with open(caminho_av, encoding="utf-8") as f:
        avaliacao = json.load(f)
    meta = (avaliacao.get("metadados") or {}).get("entre_pessoas_igualado") or {}
    for nome, campo in ((ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, "sha256"),
                        (ARQUIVO_DOS_SORTEIOS_DO_IGUALADO, "sha256_dos_sorteios")):
        declarado = meta.get(campo)
        if not declarado:
            raise ValueError("{} sem o sha256 de {} (metadados.entre_pessoas_igualado."
                             "{})".format(ARQUIVO_DA_AVALIACAO, nome, campo))
        lido = _sha256_do_arquivo(os.path.join(diretorio, nome))
        if lido != declarado:
            raise ValueError("o sha256 de {} ({}) difere do declarado no {} ({})".format(
                nome, lido[:12], ARQUIVO_DA_AVALIACAO, declarado[:12]))
    if brutas:
        faltam = [c for c in COLUNAS_DOS_SORTEIOS_DO_IGUALADO if c not in brutas[0]]
        if faltam:
            raise ValueError("{} sem as colunas {}".format(
                ARQUIVO_DOS_SORTEIOS_DO_IGUALADO, faltam))
    return avaliacao, meta, brutas


def _conferir_parametros_do_bloco(alvo, bloco, chaves, K, base):
    """Recusa o bloco do igualado de um participante que não usou as chaves congeladas."""
    if int(bloco["K"]) != K:
        raise ValueError("o igualado de {} usou K = {}; a chave congelada pede "
                         "{}".format(alvo, bloco["K"], K))
    if int(bloco["semente_base"]) != base:
        raise ValueError("o igualado de {} usou a semente-base {}; a chave congelada "
                         "é {}".format(alvo, bloco["semente_base"], base))
    if bloco.get("faltante") != chaves["h1b_igualado_faltante"]:
        raise ValueError("o igualado de {} usou a regra de faltante {!r}; a chave "
                         "congelada é {!r}".format(alvo, bloco.get("faltante"),
                                                   chaves["h1b_igualado_faltante"]))
    if bloco.get("minimo_por_celula") != MINIMO_POR_CELULA:
        raise ValueError("o igualado de {} usou o mínimo por célula {!r}; o registro não "
                         "tem mínimo (campo 22)".format(alvo, bloco.get("minimo_por_celula")))


def _rodada_declarada(alvo, rodada, contagem, K, base):
    """{semente, semente do reduzido, contagem usada, células reduzidas} de uma rodada do
    `avaliacao.json`, conferida contra as fórmulas registradas das sementes."""
    sem = str(rodada["sem"] or "")
    esperada = semente_do_sorteio_do_igualado(base, alvo, sem)
    if [int(v) for v in rodada["semente"]] != esperada:
        raise ValueError("a rodada sem {!r} de {} usou a entropia {}; a fórmula "
                         "registrada dá {}".format(sem, alvo, rodada["semente"], esperada))
    if int(rodada["sorteios"]) != K:
        raise ValueError("a rodada sem {!r} de {} declara {} sorteios; a chave "
                         "pede {}".format(sem, alvo, rodada["sorteios"], K))
    if rodada.get("completadas"):
        raise ValueError("a rodada sem {!r} de {} declara células completadas por "
                         "repetição; a regra só aceita gravações únicas".format(sem, alvo))
    if rodada.get("celulas_nao_calculaveis"):
        raise ValueError("a rodada sem {!r} de {} declara células não calculáveis; pelo "
                         "registro (campo 22) os dois lados reduzem até zero e nenhuma "
                         "frase sai da 1b".format(sem, alvo))
    usadas = Counter(contagem)
    reduzidas = {}
    for c in rodada.get("celulas_reduzidas") or []:
        cel = (str(c["frase"]), int(c["sessao"]))
        u = int(c["usadas"])
        if (cel not in contagem or int(c["personalizado"]) != contagem[cel]
                or not 0 <= u < contagem[cel] or int(c["disponiveis"]) != u):
            raise ValueError("a rodada sem {!r} de {} declara uma redução incoerente na "
                             "frase {!r}, sessão {}: só se reduz até as gravações "
                             "disponíveis dos outros".format(sem, alvo, cel[0], cel[1]))
        usadas[cel] = u
        reduzidas[cel] = u
    reduzido = rodada.get("personalizado_reduzido")
    if bool(reduzido) != bool(reduzidas):
        raise ValueError("a rodada sem {!r} de {} {} o Personalizado reduzido, mas "
                         "{} célula reduzida".format(
                             sem, alvo, "traz" if reduzido else "não traz",
                             "não tem" if reduzido else "tem"))
    semente_p = None
    if reduzido:
        esperada_p = semente_do_personalizado_reduzido(base, alvo, sem)
        if [int(v) for v in reduzido["semente"]] != esperada_p:
            raise ValueError("o Personalizado reduzido da rodada sem {!r} de {} "
                             "usou a entropia {}; a fórmula registrada dá "
                             "{}".format(sem, alvo, reduzido["semente"], esperada_p))
        if int(reduzido["sorteios"]) != K:
            raise ValueError("o Personalizado reduzido da rodada sem {!r} de {} "
                             "declara {} sorteios; a chave pede {}".format(
                                 sem, alvo, reduzido["sorteios"], K))
        semente_p = "-".join(str(v) for v in esperada_p)
    return sem, {"semente": "-".join(str(v) for v in esperada), "semente_do_reduzido": semente_p,
                 "contagem": +usadas, "reduzidas": reduzidas}


def _rodadas_declaradas(avaliacao, chaves, K, base):
    """{(alvo, sem): rodada conferida} de todos os participantes com o igualado disponível."""
    rodadas = {}
    for registro in avaliacao.get("registros", []):
        bloco = registro.get("entre_pessoas_igualado")
        if not isinstance(bloco, dict) or "indisponivel" in bloco:
            continue
        alvo = str(registro["participante"])
        _conferir_parametros_do_bloco(alvo, bloco, chaves, K, base)
        contagem = Counter({(str(c["frase"]), int(c["sessao"])): int(c["n"])
                            for c in bloco["contagem_do_alvo"]})
        for rodada in bloco["rodadas"]:
            sem, conferida = _rodada_declarada(alvo, rodada, contagem, K, base)
            rodadas[(alvo, sem)] = conferida
    return rodadas


def _sorteios_registrados(brutas, rodadas):
    """{(alvo, sem, braço, sorteio): [(doadora, arquivo, (frase, sessão))]} do registro dos
    sorteios, com a semente e a doadora de cada linha conferidas."""
    por_sorteio = defaultdict(list)
    for i, l in enumerate(brutas, 2):
        alvo, sem = str(l["pessoa"]), str(l.get("sem") or "").strip()
        braco = str(l.get("braco") or "").strip()
        onde = "linha {} de {}".format(i, ARQUIVO_DOS_SORTEIOS_DO_IGUALADO)
        if braco not in BRACOS_DOS_SORTEIOS:
            raise ValueError("{}: braco {!r}; vale {}".format(
                onde, l.get("braco"), ", ".join(BRACOS_DOS_SORTEIOS)))
        if (alvo, sem) not in rodadas:
            raise ValueError("{}: rodada sem {!r} de {} ausente do {}".format(
                onde, sem, alvo, ARQUIVO_DA_AVALIACAO))
        rodada = rodadas[(alvo, sem)]
        if braco == "igualado":
            if str(l["semente"]).strip() != rodada["semente"]:
                raise ValueError("{}: semente {!r} diferente da fórmula registrada".format(
                    onde, l["semente"]))
            if str(l["doadora"]) in ({alvo} | ({sem} if sem else set())):
                raise ValueError("{}: a doadora {} é o alvo ou o participante deixado "
                                 "de fora".format(onde, l["doadora"]))
        else:
            if rodada["semente_do_reduzido"] is None:
                raise ValueError("{}: Personalizado reduzido numa rodada sem célula "
                                 "reduzida".format(onde))
            if str(l["semente"]).strip() != rodada["semente_do_reduzido"]:
                raise ValueError("{}: semente {!r} do Personalizado reduzido diferente da "
                                 "fórmula registrada".format(onde, l["semente"]))
            if str(l["doadora"]) != alvo:
                raise ValueError("{}: o Personalizado reduzido de {} usa só gravações do "
                                 "próprio alvo; veio {}".format(onde, alvo, l["doadora"]))
        por_sorteio[(alvo, sem, braco, int(l["sorteio"]))].append(
            (str(l["doadora"]), str(l["arquivo_doado"]),
             (str(l["frase_doada"]), int(l["sessao_doada"]))))
    return por_sorteio


def _conferir_sorteios_contra_as_rodadas(por_sorteio, rodadas, K):
    """Cada rodada tem os K sorteios de cada braço, com a contagem registrada por frase e
    sessão e sem gravação repetida."""
    for (alvo, sem), rodada in rodadas.items():
        for braco in BRACOS_DOS_SORTEIOS:
            if braco == "personalizado_reduzido" and rodada["semente_do_reduzido"] is None:
                continue
            vistos = sorted(s for (a, k, b, s) in por_sorteio if (a, k, b) == (alvo, sem, braco))
            if vistos != list(range(1, K + 1)):
                raise ValueError("a rodada sem {!r} de {} tem os sorteios {} do {} no "
                                 "registro dos sorteios; a regra exige 1 a {}".format(
                                     sem, alvo, vistos, braco, K))
    for (alvo, sem, braco, s), doadas in por_sorteio.items():
        conta = Counter(c for _d, _a, c in doadas)
        if conta != rodadas[(alvo, sem)]["contagem"]:
            raise ValueError("o sorteio {} do {} da rodada sem {!r} de {} tem contagem por "
                             "frase e sessão diferente da registrada (a do Personalizado, "
                             "com as células reduzidas)".format(s, braco, sem, alvo))
        arquivos = [(d, a) for d, a, _c in doadas]
        if len(set(arquivos)) != len(arquivos):
            raise ValueError("o sorteio {} do {} da rodada sem {!r} de {} repete gravação; "
                             "a regra só aceita gravações únicas, sem reposição".format(
                                 s, braco, sem, alvo))


# Campo 22: sem mínimo por célula; os dois lados reduzem até zero.
MINIMO_POR_CELULA = 0


def conferir_sorteios_do_igualado(diretorio, chaves, linhas_ep):
    """Confere que a avaliação usou a semente, o K e a regra de sorteio congelados.

    Lê o `avaliacao.json` (bloco resumido do igualado de cada participante e os sha256 em
    `metadados.entre_pessoas_igualado`) e o `entre_pessoas_igualado_sorteios.csv`. Levanta
    FileNotFoundError se um dos dois falta e ValueError, com o motivo, em qualquer
    divergência. Devolve o resumo do que foi conferido.
    """
    avaliacao, meta, brutas = _ler_procedencia_do_igualado(diretorio)
    K = int(chaves["h1b_igualado_sorteios"])
    base = int(chaves["h1b_igualado_semente"])
    rodadas = _rodadas_declaradas(avaliacao, chaves, K, base)
    por_sorteio = _sorteios_registrados(brutas, rodadas)
    _conferir_sorteios_contra_as_rodadas(por_sorteio, rodadas, K)
    rodadas_no_csv = {(l["pessoa"], l["sem"]) for l in linhas_ep
                      if l["versao"] == "igualado"}
    if rodadas_no_csv != set(rodadas):
        raise ValueError("as rodadas do {} ({}) e as do registro dos sorteios ({}) "
                         "diferem".format(ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO,
                                          len(rodadas_no_csv), len(rodadas)))
    reduzidas_no_csv = {(l["pessoa"], l["sem"]) for l in linhas_ep
                        if l["versao"] == "personalizado_reduzido"}
    com_reduzido = {k for k, r in rodadas.items() if r["semente_do_reduzido"] is not None}
    if reduzidas_no_csv != com_reduzido:
        raise ValueError("as rodadas com o Personalizado reduzido no {} ({}) e as "
                         "declaradas ({}) diferem".format(
                             ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, sorted(reduzidas_no_csv),
                             sorted(com_reduzido)))
    return {"conferida": True, "K": K, "semente_base": base,
            "minimo_por_celula": MINIMO_POR_CELULA,
            "rodadas": len(rodadas),
            "sorteios": sum(1 for k in por_sorteio if k[2] == "igualado"),
            "sorteios_do_personalizado_reduzido": sum(
                1 for k in por_sorteio if k[2] == "personalizado_reduzido"),
            "celulas_reduzidas": {"{} sem {}".format(a, k): [
                {"frase": c[0], "sessao": c[1], "usadas": n}
                for c, n in sorted(r["reduzidas"].items())]
                for (a, k), r in sorted(rodadas.items()) if r["reduzidas"]},
            "versao_do_numpy_na_avaliacao": meta.get("versao_do_numpy")}


def _procedencia_dos_sorteios(diretorio, chaves, linhas_ep, modo):
    """(bloco, motivo_de_recusa). No modo pré-registrado, sem os arquivos de procedência a H1b não
    tem veredito; nos outros modos, a falta só é declarada. Com os arquivos presentes,
    divergência recusa em qualquer modo.
    """
    try:
        return conferir_sorteios_do_igualado(diretorio, chaves, linhas_ep), None
    except FileNotFoundError as erro:
        bloco = {"conferida": False, "motivo": "não conferida: {}".format(erro)}
        if modo == "pre_registrado":
            return bloco, ("procedência dos sorteios do igualado não conferida ({}); no "
                           "modo pré-registrado a H1b exige a semente e os sorteios da "
                           "avaliacao".format(erro))
        return bloco, None
    except (ValueError, KeyError, TypeError, OSError) as erro:
        motivo = "procedência dos sorteios do igualado recusada: {}".format(erro)
        return {"conferida": False, "motivo": motivo}, motivo


def doadores_nao_elegiveis(diretorio, elegiveis):
    """Campo 18: os não elegíveis doam em todas as rodadas do jackknife, e o número deles é
    relatado. A população de doadores vem do `avaliacao.json`: os avaliados do grupo com AFI e
    `doadores_fora_da_lista`; assim conta também o doador que nenhum sorteio usou. Sem essa
    chave, do registro dos sorteios do igualado (braço `igualado`)."""
    nota = ("doam em todas as rodadas do jackknife; a parte da variância que vem deles não é "
            "estimada (campo 18)")
    caminho = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    if os.path.exists(caminho):
        try:
            with open(caminho, encoding="utf-8") as f:
                documento = json.load(f)
        except (OSError, ValueError):
            documento = {}
        if isinstance(documento, dict) and isinstance(
                documento.get("doadores_fora_da_lista"), list):
            populacao = {str(r.get("participante")) for r in documento.get("registros") or []
                         if isinstance(r, dict) and r.get("grupo") == "afi"}
            populacao |= {str(p) for p in documento["doadores_fora_da_lista"]}
            fora = sorted(populacao - set(elegiveis))
            return {"n": len(fora), "participantes": fora,
                    "fonte": ("{}: avaliados do grupo com AFI e doadores fora da "
                              "lista".format(ARQUIVO_DA_AVALIACAO)),
                    "nota": nota}
    brutas = _ler_csv_opcional(diretorio, ARQUIVO_DOS_SORTEIOS_DO_IGUALADO)
    if brutas is None:
        return {"n": None, "motivo": "sem {}".format(ARQUIVO_DOS_SORTEIOS_DO_IGUALADO)}
    fora = sorted({str(l.get("doadora")) for l in brutas
                   if str(l.get("braco", "")).strip() == "igualado"
                   and l.get("doadora") and l.get("doadora") not in set(elegiveis)})
    return {"n": len(fora), "participantes": fora,
            "fonte": "{}: doadoras sorteadas".format(ARQUIVO_DOS_SORTEIOS_DO_IGUALADO),
            "nota": nota}


# O motivo que a avaliação grava quando o igualado de um participante fica indisponível por falta
# de doador numa rodada (`src/entre_pessoas_igualado.MOTIVO_REGISTRADO_SEM_DOADOR`; campos 15, 20
# e 22). A análise não importa `src/`: a cópia é conferida por teste.
MOTIVO_REGISTRADO_DO_IGUALADO = "sem_doador_na_rodada"


def sem_igualado_fora_do_motivo_registrado(diretorio, pessoas):
    """{participante: o que o `avaliacao.json` diz} dos `pessoas` sem linhas do igualado cujo
    bloco não traz `motivo_registrado` igual a `MOTIVO_REGISTRADO_DO_IGUALADO`. Vazio quando
    todos têm o motivo registrado."""
    caminho = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    try:
        with open(caminho, encoding="utf-8") as f:
            documento = json.load(f)
    except (OSError, ValueError) as erro:
        return {p: "{} ilegível: {}".format(ARQUIVO_DA_AVALIACAO, erro) for p in pessoas}
    blocos = {str(r.get("participante")): r.get("entre_pessoas_igualado")
              for r in (documento.get("registros") or [] if isinstance(documento, dict) else [])
              if isinstance(r, dict)}
    fora = {}
    for p in pessoas:
        bloco = blocos.get(str(p))
        if not isinstance(bloco, dict):
            fora[p] = "sem o bloco do igualado"
        elif bloco.get("motivo_registrado") != MOTIVO_REGISTRADO_DO_IGUALADO:
            fora[p] = str(bloco.get("indisponivel") or "bloco sem motivo registrado")[:200]
    return fora


def h1b_na_analise(pessoas, linhas, chaves, diretorio, modo=None):
    """A 1b: Personalizado contra o Entre-pessoas igualado (campos 15, 18, 20 e 22).

    Calcula os ganhos e o teste dos dois métodos sobre os elegíveis da 1a (`pessoas`).
    Em que nível o teste vale como veredito, quem decide é a regra registrada
    (`sequencia_confirmatoria_da_h1`). No modo pré-registrado, sem a conferência dos
    sorteios usados pela avaliação (`conferir_sorteios_do_igualado`) não há teste.

    Só os motivos do campo 20 deixam a 1b sem veredito: menos elegíveis que o mínimo, variância
    nula, participante sem o igualado (a avaliação não grava linhas de quem ficou sem
    classificador em algum sorteio ou rodada) e, em `h1.py`, a verificação dos dois métodos.
    Qualquer outro erro (arquivo que não passa nas conferências, procedência recusada, erro do
    programa) para a análise no modo pré-registrado (`ErroForaDosMotivosRegistrados`); nos
    outros modos sai "sem veredito" marcado `fora_dos_motivos_registrados`.
    """
    alfa = float(chaves["h1_alfa_unilateral"])
    n_minimo = int(chaves["h1_n_minimo_para_veredito"])
    K = int(chaves["h1b_igualado_sorteios"])
    base = {"hipotese": "1b (Personalizado x Entre-pessoas igualado)",
            "comparador": "entre_pessoas_igualado",
            "alfa_unilateral": alfa, "n_minimo_para_veredito": n_minimo,
            "sorteios": K, "semente": chaves["h1b_igualado_semente"],
            "contagem": chaves["h1b_igualado_contagem"],
            "faltante": chaves["h1b_igualado_faltante"],
            "configuracao_do_igualado": chaves["h1b_igualado_configuracao"],
            "metrica": ("ganho de cada participante = média, nas frases dele, com peso "
                        "igual, de (acerto do Personalizado - média dos K sorteios do "
                        "igualado), nas mesmas gravações da 1a; onde os doadores têm menos "
                        "gravações, os dois lados usam a quantidade reduzida (campo 22)"),
            "procedimento": PROCEDIMENTO_DOS_DOIS_METODOS,
            "fonte": "pré-registro, campos 03, 18, 20 e 22"}

    def _nao_calculavel(motivo, **extra):
        return dict(base, estado="nao_calculavel", motivo=motivo, **extra)

    try:
        brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO)
        if brutas is None:
            raise ValueError("sem o arquivo {}: o Entre-pessoas igualado não "
                             "rodou".format(ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO))
        linhas_ep = conferir_entre_pessoas_igualado(brutas, K)
        procedencia, recusa = _procedencia_dos_sorteios(diretorio, chaves, linhas_ep, modo)
        base["procedencia_dos_sorteios"] = procedencia
        if recusa:
            raise ValueError(recusa)
        com_igualado = {l["pessoa"] for l in linhas_ep if l["versao"] == "igualado"}
        sem_igualado = sorted(set(pessoas) - com_igualado)
        if sem_igualado:
            if modo == "pre_registrado":
                fora = sem_igualado_fora_do_motivo_registrado(diretorio, sem_igualado)
                if fora:
                    raise ValueError(
                        "sem o Entre-pessoas igualado para {}, e o {} não registra para eles "
                        "o motivo do campo 22 ({!r}): {}".format(
                            fora, ARQUIVO_DA_AVALIACAO, MOTIVO_REGISTRADO_DO_IGUALADO,
                            {p: m for p, m in fora.items()}))
            return _nao_calculavel(
                "sem veredito: sem o Entre-pessoas igualado para {}: sorteio ou rodada do "
                "jackknife sem classificador (campo 22)".format(sem_igualado),
                participantes_sem_igualado=sem_igualado)
        linhas_p = linhas_do_personalizado_da_1a(linhas, pessoas, chaves)
        usados, frases, ganhos = _ganhos_da_h1b(linhas_p, linhas_ep, pessoas, "", K)
        base.update(participantes_usados=usados, frases_no_grupo=frases,
                    ganho_por_participante=ganhos, **_descricao_dos_ganhos(ganhos))
        base["doadores_nao_elegiveis"] = doadores_nao_elegiveis(diretorio, usados)
        if usados:
            base["distribuicao_dos_sorteios"] = distribuicao_dos_sorteios(
                linhas_p, linhas_ep, usados, K, base["ganho_medio"])
        if len(usados) < n_minimo:
            return _nao_calculavel("sem veredito: {} participante(s) elegível(is), menos "
                                   "que {}; sai só a descrição".format(len(usados),
                                                                       n_minimo))
        medias = _medias_sem_cada_um(linhas_p, linhas_ep, usados, "igualado", K)
        teste = teste_da_h1b_dois_metodos(ganhos, medias, alfa=alfa)
    except (ValueError, RuntimeError) as erro:
        if modo == "pre_registrado":
            raise ErroForaDosMotivosRegistrados("1b", erro) from erro
        return _nao_calculavel(str(erro), fora_dos_motivos_registrados=True)
    if teste["status"] != "calculado":
        return _nao_calculavel("sem veredito: " + teste["motivo"], teste=teste)
    return dict(base, estado="calculada", teste=teste,
                motivo=("" if teste["passou"] else
                        "o ganho médio foi {:+.4f}; p de Nadeau e Bengio {:.4g}, p do "
                        "jackknife {:.4g}; a 1b exige ganho médio positivo e os dois "
                        "p <= {:.3g}".format(teste["ganho_medio"],
                                             teste["nadeau_bengio"]["p"],
                                             teste["jackknife"]["p"], alfa)))
