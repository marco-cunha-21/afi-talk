"""Taxa de erro de palavras do Genérico nas gravações de treino (campo 16).

São medidas diagnósticas do Genérico e não entram no ganho. O transcritor e a normalização
de texto do Genérico são aplicados às gravações de treino das sessões 1 e 2; os erros de
cada gravação são contados contra a frase pedida com a biblioteca jiwer, e a medida do
participante é a soma dos erros sobre o total de palavras das frases pedidas, ao lado da
fração de transcrições iguais à frase pedida. Ela alimenta a correlação exploratória entre a
taxa de erro de palavras no treino e o ganho no teste (campo 23, item 13).

O módulo recusa transcrever gravação que não seja de treino das sessões 1 e 2. O texto
transcrito não sai dele: o arquivo gravado leva contagens e taxas, e o motivo de ausência é
um rótulo fixo.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

import numpy as np

CONJUNTO_DA_MEDIDA = "treino"
SESSOES_DA_MEDIDA = (1, 2)

COLUNAS = ("pessoa", "gravacoes", "gravacoes_com_taxa", "falhas_do_transcritor",
           "erros_de_palavra", "palavras", "taxa_de_erro_somada",
           "iguais_a_frase_pedida", "fracao_igual_a_frase_pedida",
           "taxa_de_erro_media", "motivo")

NOME_DO_ARQUIVO = "inteligibilidade_no_treino.csv"

MOTIVO_BANCO_ILEGIVEL = ("banco do participante não pôde ser lido ({}); "
                         "medida não calculada")
MOTIVO_SEM_GRAVACAO = ("nenhuma gravação de treino nas sessões 1 e 2; "
                       "medida não calculada")
MOTIVO_SO_FALHAS = ("o transcritor falhou em todas as gravações de treino das "
                    "sessões 1 e 2; medida não calculada")
MOTIVO_SEM_REFERENCIA = ("nenhuma gravação com frase-alvo não vazia; "
                         "medida não calculada")
MOTIVO_SEM_FRASES_ALVO = ("frases-alvo da pessoa indisponíveis ({}); "
                          "medida não calculada")


class GravacaoForaDoTreino(ValueError):
    """Uma posição fora do treino das sessões 1 e 2 chegou à medida."""


def gravacoes_da_medida(dados):
    """Posições do banco da pessoa que entram na medida: treino, sessões 1 e 2."""
    return [i for i, (conjunto, sessao) in enumerate(zip(dados["conjuntos"],
                                                         dados["sessoes"]))
            if conjunto == CONJUNTO_DA_MEDIDA and sessao in SESSOES_DA_MEDIDA]


def exigir_so_treino(dados, indices):
    """Recusa, antes de transcrever, qualquer posição fora do treino das sessões 1 e 2.

    Segunda barreira à independência entre a medida e o ganho: se o filtro acima mudar, a
    gravação de teste não chega ao transcritor.
    """
    for i in indices:
        conjunto, sessao = dados["conjuntos"][i], dados["sessoes"][i]
        if conjunto != CONJUNTO_DA_MEDIDA or sessao not in SESSOES_DA_MEDIDA:
            raise GravacaoForaDoTreino(
                "A medida de inteligibilidade só transcreve treino das sessões {}; a "
                "posição {} é do conjunto {!r}, sessão {!r}.".format(
                    SESSOES_DA_MEDIDA, i, conjunto, sessao))


def _linha(pessoa, gravacoes=0, com_taxa=0, falhas=0, media="", motivo="",
           somadas=None):
    s = somadas or {}
    return {"pessoa": pessoa, "gravacoes": gravacoes, "gravacoes_com_taxa": com_taxa,
            "falhas_do_transcritor": falhas,
            "erros_de_palavra": s.get("erros_de_palavra", ""),
            "palavras": s.get("palavras", ""),
            "taxa_de_erro_somada": s.get("wer", ""),
            "iguais_a_frase_pedida": s.get("iguais_a_frase_pedida", ""),
            "fracao_igual_a_frase_pedida": s.get("fracao_igual_a_frase_pedida", ""),
            "taxa_de_erro_media": media, "motivo": motivo}


def medida_da_pessoa(pessoa, dados, frases_alvo, transcritor, taxa):
    """Uma linha de `COLUNAS` para a pessoa, a partir do banco já carregado."""
    from src.evaluate import _transcrever_com_repeticao
    from src.transcritor import contagem_de_erros, taxa_de_erro_de_palavra, taxas_somadas

    indices = gravacoes_da_medida(dados)
    exigir_so_treino(dados, indices)
    if not indices:
        return _linha(pessoa, motivo=MOTIVO_SEM_GRAVACAO)
    taxas, contagens, falhas = [], [], 0
    for i in indices:
        transcreveu, texto, _ = _transcrever_com_repeticao(
            transcritor, dados["sinais"][i], taxa)
        if not transcreveu:
            # falha persistente não vira taxa 1,0: fica contada à parte
            falhas += 1
            continue
        if not isinstance(texto, str):
            raise ValueError(
                "O transcritor devolveu {!r}; o contrato é "
                "transcrever(sinal, taxa) -> str.".format(texto))
        valor = taxa_de_erro_de_palavra(
            frases_alvo.get(str(dados["rotulos"][i]), ""), texto)
        contagem = contagem_de_erros(frases_alvo.get(str(dados["rotulos"][i]), ""), texto)
        if valor is not None:
            taxas.append(valor)
        if contagem is not None:
            contagens.append(contagem)
    if falhas == len(indices):
        return _linha(pessoa, len(indices), 0, falhas, motivo=MOTIVO_SO_FALHAS)
    if not taxas:
        return _linha(pessoa, len(indices), 0, falhas, motivo=MOTIVO_SEM_REFERENCIA)
    return _linha(pessoa, len(indices), len(taxas), falhas,
                  media=float(np.mean(taxas)), somadas=taxas_somadas(contagens))


def inteligibilidade_no_treino(config, pessoas, transcritor):
    """Uma linha por pessoa; quem fica sem medida sai com o motivo."""
    from src import io_store
    from src.transcritor import frases_alvo_para

    taxa = config["audio"]["taxa_amostragem"]
    saida = []
    for pessoa in pessoas:
        try:
            dados = io_store.carregar_banco_de_sinais(config, [pessoa])[pessoa]
        except (ValueError, OSError) as erro:
            saida.append(_linha(pessoa, motivo=MOTIVO_BANCO_ILEGIVEL.format(
                type(erro).__name__)))
            continue
        # sem frase-alvo para a pessoa, só ela fica sem medida, com o motivo
        try:
            frases = frases_alvo_para(config, sorted(set(map(str, dados["rotulos"]))),
                                      grupo=dados.get("grupo"))
        except (KeyError, ValueError) as erro:
            saida.append(_linha(pessoa, motivo=MOTIVO_SEM_FRASES_ALVO.format(
                type(erro).__name__)))
            continue
        saida.append(medida_da_pessoa(pessoa, dados, frases, transcritor, taxa))
    return saida


def gravar_inteligibilidade_csv(linhas, diretorio):
    """Grava `diretorio/inteligibilidade_no_treino.csv` (gravação atômica)."""
    destino = Path(diretorio) / NOME_DO_ARQUIVO
    temporario = destino.with_suffix(".csv.parcial")
    with open(temporario, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS)
        escritor.writeheader()
        escritor.writerows(linhas)
    os.replace(temporario, destino)
    return destino
