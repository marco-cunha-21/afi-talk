"""Medidas da página de coleta por participante (pré-registro, campos 11 e 16).

O campo 16 relata, por participante e ao lado do ganho, a fração das posições de treino que
foram gravadas de novo e a distribuição do intervalo entre o fim da frase-modelo e o começo
real da gravação, que a página envia; e, no contexto de cada sessão, se o adolescente recebeu
ajuda além da frase-modelo (campo 11: ajuda de conforto ou acessibilidade é permitida e
registrada). A contagem e o intervalo saem dos sidecars do banco: `condicoes.tentativas`
(quantas tomadas a posição teve até a guardada) e
`medidas_da_pagina.intervalo_modelo_gravacao_ms`. A ajuda sai do relato da sessão, que a
família responde depois da sessão (`sim` ou `nao`) e a ingestão guarda em
`relatos_da_sessao.jsonl` (`io_store.listar_relatos_da_sessao`).

Leituras declaradas, porque o registro não as fixa:
  - posição regravada: a gravação guardada com `tentativas` maior que 1; posição sem a
    contagem fica fora do numerador e do denominador e é contada à parte;
  - a distribuição do intervalo é dada por n, mínimo, quartis (interpolação linear do numpy),
    mediana e máximo, em milissegundos, sobre as gravações guardadas de todas as sessões;
  - a sessão conta como "com ajuda" com relato `sim`, "sem ajuda" com relato `nao`, e "sem
    resposta" quando tem gravação guardada e nenhum relato; vale o primeiro relato da sessão.
Nenhum texto livre da família é lido nem escrito.
"""
import json

import numpy as np

ARQUIVO = "medidas_da_pagina.csv"
COLUNAS = (
    "pessoa", "posicoes_de_treino", "posicoes_de_treino_regravadas",
    "fracao_de_posicoes_de_treino_regravadas", "posicoes_de_treino_sem_contagem",
    "intervalo_modelo_gravacao_n", "intervalo_modelo_gravacao_sem_medida",
    "intervalo_modelo_gravacao_min_ms", "intervalo_modelo_gravacao_p25_ms",
    "intervalo_modelo_gravacao_mediana_ms", "intervalo_modelo_gravacao_p75_ms",
    "intervalo_modelo_gravacao_max_ms",
    "sessoes_com_ajuda", "sessoes_sem_ajuda", "sessoes_sem_resposta_da_ajuda", "motivo")
SESSOES_DE_TREINO = (1, 2)
RESPOSTAS_DA_AJUDA = ("sim", "nao")


def _sidecar(exemplo):
    with open(exemplo["caminho"].with_suffix(".json"), encoding="utf-8") as f:
        dados = json.load(f)
    return dados if isinstance(dados, dict) else {}


def _tentativas(condicoes):
    valor = condicoes.get("tentativas")
    if isinstance(valor, bool):
        return None
    try:
        n = int(valor)
    except (TypeError, ValueError):
        return None
    return n if n >= 1 else None


def _intervalo(sidecar):
    valor = (sidecar.get("medidas_da_pagina") or {}).get("intervalo_modelo_gravacao_ms")
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    return float(valor) if np.isfinite(valor) and valor >= 0 else None


def _texto(x):
    return "{:.1f}".format(x)


def medidas_por_participante(config, pessoas):
    """Uma linha por participante, com as colunas de `COLUNAS`. Participante cujo banco não
    pôde ser lido sai numa linha só com `pessoa` e o tipo do erro em `motivo`."""
    from src import io_store

    saida = []
    for pessoa in pessoas:
        linha = dict({c: "" for c in COLUNAS}, pessoa=pessoa)
        try:
            exemplos = [(x, _sidecar(x)) for x in io_store.listar_exemplos(config, pessoa)]
        except (OSError, ValueError) as erro:
            linha["motivo"] = "banco não lido ({})".format(type(erro).__name__)
            saida.append(linha)
            continue
        treino = [(x, s) for x, s in exemplos if int(x["sessao"]) in SESSOES_DE_TREINO]
        contagens = [_tentativas(x["condicoes"] or {}) for x, _s in treino]
        com_contagem = [n for n in contagens if n is not None]
        regravadas = sum(1 for n in com_contagem if n > 1)
        linha.update(
            posicoes_de_treino=len(com_contagem),
            posicoes_de_treino_regravadas=regravadas,
            fracao_de_posicoes_de_treino_regravadas=(
                "{:.4f}".format(regravadas / len(com_contagem)) if com_contagem else ""),
            posicoes_de_treino_sem_contagem=len(contagens) - len(com_contagem))
        intervalos = [v for v in (_intervalo(s) for _x, s in exemplos) if v is not None]
        linha.update(intervalo_modelo_gravacao_n=len(intervalos),
                     intervalo_modelo_gravacao_sem_medida=len(exemplos) - len(intervalos))
        if intervalos:
            q = np.percentile(np.asarray(intervalos), [0, 25, 50, 75, 100])
            for nome, valor in zip(("min", "p25", "mediana", "p75", "max"), q):
                linha["intervalo_modelo_gravacao_{}_ms".format(nome)] = _texto(valor)
        relato = {}
        try:
            for r in io_store.listar_relatos_da_sessao(config, pessoa):
                if r.get("ajuda_alem_do_modelo") in RESPOSTAS_DA_AJUDA:
                    relato.setdefault(int(r["sessao"]), r["ajuda_alem_do_modelo"])
        except (OSError, ValueError, KeyError, TypeError) as erro:
            linha["motivo"] = "relatos da sessão não lidos ({})".format(type(erro).__name__)
            relato = None
        if relato is not None:
            sessoes = {int(x["sessao"]) for x, _s in exemplos} | set(relato)
            com = sum(1 for s in sessoes if relato.get(s) == "sim")
            sem = sum(1 for s in sessoes if relato.get(s) == "nao")
            linha.update(sessoes_com_ajuda=com, sessoes_sem_ajuda=sem,
                         sessoes_sem_resposta_da_ajuda=len(sessoes) - com - sem)
        saida.append(linha)
    return saida


def gravar_csv(linhas, diretorio):
    from src.exportar_acertos import _gravar_csv

    return _gravar_csv(linhas, COLUNAS, diretorio, ARQUIVO)
