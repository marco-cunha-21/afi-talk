"""Da avaliação oficial aos arquivos que o programa de análise lê.

O arquivo principal é o `acertos.csv`: uma linha por participante, gravação de teste e
condição, com as colunas

    pessoa, grupo, sessao, frase, condicao, acerto, predito, sti, gravacao, causa

- `acerto`: "1", "0" ou "1/k" (k frases empatadas na maior nota, a pedida entre elas;
  campo 20), escrito como texto exato;
- `predito`: a frase respondida; no empate, as k empatadas em ordem alfabética, separadas
  por "|"; vazio quando o sistema não respondeu;
- `sti`: o índice de variabilidade da frase (campo 17), vazio nas frases sem bloco válido;
- `gravacao`: o nome do arquivo de teste, o mesmo nas três condições;
- `causa`: `acertou`, `predicao_errada`, `empate_no_topo`, `sem_saida` (transcrição vazia
  do Genérico) ou `falha_tecnica` (falha do programa depois de uma nova tentativa; conta
  como erro, campo 22). A gravação excluída nas classes 1 e 2 não tem linha; a causa
  `gravacao_ausente`, que a análise aceita, só aparece no `acertos.csv` sintético.

Ao lado dele saem os arquivos por gravação e por célula das outras análises (Entre-pessoas
igualado e os sorteios dele, escolha forçada, large-v3, treino por sessão, datas das
sessões, marcas por gravação, inteligibilidade no treino e fidelidade da coleta). O
formato de cada um está em `docs/input_files.md`.

Nenhuma transcrição é gravada: o exportador lê rótulos, respostas, acertos e nomes de
arquivo. O exportador recusa o lote em que os sistemas não foram avaliados nas mesmas
gravações de teste.
"""
import csv
import json
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.transcritor import FALHA_DO_TRANSCRITOR, SEM_CORRESPONDENCIA

# As duas sessões de treino do protocolo (config.yaml, `sessoes`: 1 e 2, com conjunto `treino`).
# As gravações de treino válidas são contadas em cada uma delas.
SESSOES_DE_TREINO = (1, 2)


def contagem_de_treino_por_sessao(lote, pessoa, excluidas=()):
    """`Counter({(frase, sessao): n})` das gravações de treino válidas da pessoa no banco congelado
    do lote (`lote["entradas"]`). "Válida" = gravação que está no banco e não foi excluída na
    leitura: `excluidas` são os nomes de arquivo que a leitura do banco tirou na classe 1 (o
    receptor Google guarda essas gravações; pré-registro, campo 21).
    """
    entradas = (lote.get("entradas") or {}).get(pessoa)
    if entradas is None:
        raise ValueError(
            "O lote não traz as entradas (identidade das gravações) de {!r}: "
            "sem elas não se conta o treino por frase, e a regra do treino "
            "mínimo não pode ser aplicada. O acertos.csv não é "
            "gravado.".format(pessoa))
    fora = set(excluidas)
    conta = Counter()
    for e in entradas:
        if e.get("conjunto") != "treino" or e.get("arquivo") in fora:
            continue
        sessao = e.get("sessao")
        if sessao is None:
            raise ValueError(
                "A gravação de treino {!r} de {!r} não traz a sessão: o treino "
                "mínimo é contado em cada sessão de treino, e sem a sessão a "
                "regra não pode ser aplicada. O acertos.csv não é "
                "gravado.".format(e.get("arquivo"), pessoa))
        if int(sessao) not in SESSOES_DE_TREINO:
            raise ValueError(
                "A gravação de treino {!r} de {!r} está na sessão {}, fora das "
                "sessões de treino {}: o banco não segue o protocolo, e o "
                "treino mínimo por sessão não pode ser contado. O acertos.csv "
                "não é gravado.".format(e.get("arquivo"), pessoa, sessao,
                                         list(SESSOES_DE_TREINO)))
        conta[(str(e["rotulo"]), int(sessao))] += 1
    return conta


COLUNAS = ["pessoa", "grupo", "sessao", "frase", "condicao",
           "acerto", "predito", "sti", "gravacao", "causa"]


# Separador das frases empatadas na coluna `predito`. Os rótulos das frases são identificadores
# sem "|" (o config usa letras, dígitos e "_").
SEPARADOR_DO_EMPATE = "|"
# Tolerância de ponto flutuante para reconhecer 1/t num crédito em float. Créditos distintos
# possíveis (0, 1 e 1/t com t até o número de frases) diferem em pelo menos 1/(t(t+1)), muitas
# ordens acima dela.
_TOLERANCIA_DO_CREDITO = 1e-12


def texto_do_acerto(acerto, n_empatadas=0, verdadeira_no_empate=False):
    """O acerto de uma gravação como texto exato: "1", "0" ou "1/t".

    Confere a coerência com o empate antes de escrever: sem empate o acerto é 0 ou 1; com t >= 2
    empatadas na maior nota, é 1/t se a verdadeira está entre elas e 0 se não está. Qualquer
    outro valor é recusado: o crédito vem de `src/evaluate.py` e não é recalculado aqui.
    """
    valor = float(acerto)
    if n_empatadas >= 2:
        esperado = 1.0 / n_empatadas if verdadeira_no_empate else 0.0
        if abs(valor - esperado) > _TOLERANCIA_DO_CREDITO:
            raise ValueError(
                "acerto {!r} com {} frases empatadas no topo ({} a verdadeira); "
                "o esperado era {}".format(
                    acerto, n_empatadas,
                    "com" if verdadeira_no_empate else "sem",
                    "1/{}".format(n_empatadas) if verdadeira_no_empate else "0"))
        return "1/{}".format(n_empatadas) if verdadeira_no_empate else "0"
    if abs(valor - 1.0) <= _TOLERANCIA_DO_CREDITO:
        return "1"
    if abs(valor) <= _TOLERANCIA_DO_CREDITO:
        return "0"
    raise ValueError("acerto {!r} sem empate no topo: sem empate o acerto é 0 "
                     "ou 1".format(acerto))


def _linhas(lote, sti):
    condicoes = list(lote["condicoes"])
    linhas = []
    for registro in lote["registros"]:
        pessoa, grupo = registro["participante"], registro["grupo"]
        arquivos = registro["arquivos_teste"]
        # recusa o lote sem a sessão de cada gravação de treino (a mesma conta do
        # `treino_por_sessao.csv`, campo 20)
        contagem_de_treino_por_sessao(
            lote, pessoa, [e["arquivo"] for e in registro.get("gravacoes_excluidas", [])])
        for i, arquivo in enumerate(arquivos):
            if arquivo.get("sessao") is None:
                raise ValueError(
                    "A gravação de teste {!r} de {!r} não traz a sessão. A análise "
                    "pareia por (frase, sessão, gravação); sem ela o acertos.csv "
                    "não é gravado.".format(arquivo.get("arquivo"), pessoa))
        sti_pessoa = sti.get(pessoa, {})
        for condicao in condicoes:
            if condicao not in registro["resultados"]:
                # Podem faltar o Genérico de quem teve pane total do transcritor (a análise
                # deixa a pessoa fora da H1a com o motivo) e o Entre-pessoas fora do grupo com
                # AFI (campo 23, item 10). Qualquer outra ausência é lote inconsistente.
                if condicao == "generico" and registro.get("pane_do_transcritor"):
                    continue
                if condicao == "entre_pessoas" and grupo != "afi":
                    continue
                raise ValueError(
                    "O lote não traz a condição {!r} de {!r}, e ela só pode faltar "
                    "no Genérico, por pane total do transcritor, ou no Entre-pessoas, fora "
                    "do grupo com AFI.".format(condicao, pessoa))
            resultado = registro["resultados"][condicao]
            if "acertos" not in resultado or "empatadas_no_topo" not in resultado:
                raise ValueError(
                    "O resultado {!r} de {!r} não traz 'acertos' e "
                    "'empatadas_no_topo' (lote avaliado com a regra de empate "
                    "anterior?). O acerto não é recalculado por predição == "
                    "rótulo: reavalie o lote.".format(condicao, pessoa))
            acertos = resultado["acertos"]
            empatadas = resultado["empatadas_no_topo"]
            verdadeiros = resultado["verdadeiros"]
            predicoes = resultado["predicoes"]
            if not (len(acertos) == len(verdadeiros) == len(predicoes)
                    == len(empatadas) == len(arquivos)):
                raise ValueError(
                    "O resultado {!r} de {!r} tem {} acertos, {} rótulos e {} "
                    "predições para {} gravações de teste.".format(
                        condicao, pessoa, len(acertos), len(verdadeiros),
                        len(predicoes), len(arquivos)))
            vazias = sum(1 for p in predicoes if p == SEM_CORRESPONDENCIA)
            declarado = resultado.get("sem_correspondencia")
            if declarado is not None and int(declarado) != vazias:
                raise ValueError(
                    "O resultado {!r} de {!r} declara sem_correspondencia = {}, "
                    "mas {} predições são a sentinela. Lote corrompido; o "
                    "acertos.csv não é gravado.".format(
                        condicao, pessoa, declarado, vazias))
            falhas = sum(1 for p in predicoes if p == FALHA_DO_TRANSCRITOR)
            declarado_f = resultado.get("n_falhas_do_transcritor")
            if declarado_f is not None and int(declarado_f) != falhas:
                raise ValueError(
                    "O resultado {!r} de {!r} declara n_falhas_do_transcritor = "
                    "{}, mas {} predições são a sentinela de falha. Lote "
                    "corrompido; o acertos.csv não é gravado.".format(
                        condicao, pessoa, declarado_f, falhas))
            for arquivo, verdadeiro, predito, acerto, no_topo in zip(
                    arquivos, verdadeiros, predicoes, acertos, empatadas):
                if arquivo["rotulo"] != verdadeiro:
                    raise ValueError(
                        "Rótulo desalinhado em {!r} ({!r}): arquivo diz {!r}, "
                        "resultado diz {!r}.".format(
                            arquivo["arquivo"], condicao, arquivo["rotulo"],
                            verdadeiro))
                no_topo = sorted(str(g) for g in (no_topo or []))
                try:
                    acerto = texto_do_acerto(acerto, len(no_topo), verdadeiro in no_topo)
                except ValueError as erro:
                    raise ValueError("{!r} ({!r}, {!r}): {}".format(
                        arquivo["arquivo"], pessoa, condicao, erro))
                sem_saida = predito == SEM_CORRESPONDENCIA
                if (sem_saida or predito == FALHA_DO_TRANSCRITOR) and no_topo:
                    raise ValueError(
                        "{!r} ({!r}, {!r}) é sentinela e traz empate no topo: a "
                        "sentinela não é empate.".format(
                            arquivo["arquivo"], pessoa, condicao))
                if sem_saida and acerto != "0":
                    raise ValueError(
                        "{!r} ({!r}, {!r}) é sem saída (transcrição vazia) e "
                        "traz acerto = 1: a sentinela não é acerto.".format(
                            arquivo["arquivo"], pessoa, condicao))
                falha = predito == FALHA_DO_TRANSCRITOR
                if falha and acerto != "0":
                    raise ValueError(
                        "{!r} ({!r}, {!r}) é falha do transcritor e traz "
                        "acerto = 1: a sentinela não é acerto.".format(
                            arquivo["arquivo"], pessoa, condicao))
                if sem_saida:
                    causa = "sem_saida"
                elif falha:
                    # erro do Genérico nesta gravação
                    causa = "falha_tecnica"
                elif no_topo:
                    # o empate que sobra, com a verdadeira dentro ("1/t") ou fora ("0"); ver a
                    # nota do topo do módulo
                    causa = "empate_no_topo"
                elif acerto == "1":
                    causa = "acertou"
                else:
                    causa = "predicao_errada"
                valor_sti = sti_pessoa.get(verdadeiro)
                linhas.append({
                    "pessoa": pessoa,
                    "grupo": grupo,
                    "sessao": arquivo["sessao"],
                    "frase": verdadeiro,
                    "condicao": condicao,
                    "acerto": acerto,
                    "predito": ("" if (sem_saida or falha)
                                else SEPARADOR_DO_EMPATE.join(no_topo) if no_topo
                                else predito),
                    "sti": "" if valor_sti is None else valor_sti,
                    "gravacao": arquivo["arquivo"],
                    "causa": causa,
                })
    return linhas


def linhas_do_treino_por_sessao(lote):
    """Uma linha por participante, frase e sessão de treino com o número de gravações de treino
    válidas (as que a leitura do banco não excluiu). A análise lê isto para a regra da sessão de
    treino feita (campo 20: alguma frase com pelo menos duas gravações válidas na sessão).
    """
    linhas = []
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        conta = contagem_de_treino_por_sessao(
            lote, pessoa, [e["arquivo"] for e in registro.get("gravacoes_excluidas", [])])
        for (frase, sessao), n in sorted(conta.items()):
            linhas.append({"pessoa": pessoa, "frase": frase, "sessao": sessao,
                           "validas": int(n)})
    return linhas


COLUNAS_DO_TREINO_POR_SESSAO = ("pessoa", "frase", "sessao", "validas")


def gravar_acertos_csv(lote, sti, diretorio):
    """Grava `diretorio/acertos.csv` e devolve o caminho.

    Tudo é validado antes de abrir o arquivo: lote incompleto levanta `ValueError` com motivo e
    não deixa CSV parcial para trás.
    """
    linhas = _linhas(lote, sti)
    destino = Path(diretorio) / "acertos.csv"
    temporario = destino.with_suffix(".csv.parcial")
    with open(temporario, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS)
        escritor.writeheader()
        escritor.writerows(linhas)
    os.replace(temporario, destino)
    return destino


# Formato longo: uma linha por gravação de teste e por versão, com as mesmas chaves de gravação
# do acertos.csv (pessoa, frase, sessão, gravação), para a análise parear cada gravação do
# Personalizado com a mesma gravação em cada versão.
ARQUIVO_DA_ESCOLHA_FORCADA = "escolha_forcada.csv"
COLUNAS_DA_ESCOLHA_FORCADA = ("pessoa", "frase", "sessao", "gravacao", "versao",
                              "acerto", "empate", "falha", "causa")


def linhas_da_escolha_forcada(lote):
    """(linhas, indisponível): as linhas do `escolha_forcada.csv` e, por pessoa, o motivo de quem
    ficou sem o comparador.

    Lê o bloco `escolha_forcada` de cada registro do lote (posto por
    `avaliacao_estudo._escolha_forcada_no_teste`). Registro sem o bloco é recusado: com o
    comparador ligado, toda pessoa tem o bloco, com resultado ou com o motivo da ausência.
    """
    from src.escolha_forcada_calibrada import VERSOES

    linhas, indisponivel = [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        bloco = registro.get("escolha_forcada")
        if bloco is None:
            raise ValueError(
                "O registro de {!r} não traz o bloco da escolha forçada, e o "
                "comparador está ligado; o escolha_forcada.csv não é gravado.".format(
                    pessoa))
        if "indisponivel" in bloco:
            indisponivel[pessoa] = str(bloco["indisponivel"])
            continue
        arquivos = registro["arquivos_teste"]
        faltam = [v for v in VERSOES if v not in bloco.get("versoes", {})]
        if faltam:
            raise ValueError("A escolha forçada de {!r} não traz as versões {}.".format(
                pessoa, faltam))
        if list(bloco["verdadeiros"]) != [a["rotulo"] for a in arquivos]:
            raise ValueError(
                "A escolha forçada de {!r} não está nas mesmas gravações de teste, na "
                "mesma ordem, que as condições.".format(pessoa))
        for versao in VERSOES:
            dados = bloco["versoes"][versao]
            falhas = {f["indice"] for f in dados["falhas"]}
            if not (len(dados["acertos"]) == len(dados["empates"])
                    == len(dados["empatadas"]) == len(arquivos)):
                raise ValueError(
                    "A versão {!r} da escolha forçada de {!r} tem {} acertos e {} "
                    "empates para {} gravações.".format(
                        versao, pessoa, len(dados["acertos"]), len(dados["empates"]),
                        len(arquivos)))
            for i, arquivo in enumerate(arquivos):
                empate = int(dados["empates"][i])
                n_empatadas = int(dados["empatadas"][i])
                if bool(empate) != (n_empatadas >= 2):
                    raise ValueError(
                        "{!r} ({!r}, {}): empate = {} e {} frases empatadas.".format(
                            arquivo["arquivo"], pessoa, versao, empate, n_empatadas))
                bruto = float(dados["acertos"][i])
                # Com empate, a verdadeira está entre as empatadas se e só se o crédito é
                # positivo; `texto_do_acerto` confere que ele é 1/t.
                try:
                    acerto = texto_do_acerto(bruto, n_empatadas, bruto > 0)
                except ValueError as erro:
                    raise ValueError("{!r} ({!r}, {}): {}".format(
                        arquivo["arquivo"], pessoa, versao, erro))
                if i in falhas:
                    if acerto != "0" or empate:
                        raise ValueError(
                            "{!r} ({!r}, {}) falhou e traz acerto {} (empate {}): a "
                            "falha vale 0 e não é empate.".format(
                                arquivo["arquivo"], pessoa, versao, acerto, empate))
                    causa = "falha_tecnica"
                elif acerto == "1":
                    causa = "acertou"
                elif empate:
                    causa = "empate"
                else:
                    causa = "predicao_errada"
                linhas.append({"pessoa": pessoa, "frase": arquivo["rotulo"],
                               "sessao": arquivo["sessao"],
                               "gravacao": arquivo["arquivo"], "versao": versao,
                               "acerto": acerto, "empate": empate,
                               "falha": "1" if i in falhas else "0", "causa": causa})
    return linhas, indisponivel


# A configuração padrão para todos: uma linha por gravação de teste, com o acerto do
# Personalizado na primeira configuração da lista.
ARQUIVO_DA_CONFIGURACAO_PADRAO = "personalizado_configuracao_padrao.csv"
COLUNAS_DA_CONFIGURACAO_PADRAO = ("pessoa", "frase", "sessao", "gravacao", "acerto",
                                  "configuracao", "igual_a_selecionada")


def linhas_da_configuracao_padrao(lote):
    """(linhas, indisponível) do `personalizado_configuracao_padrao.csv`."""
    linhas, indisponivel = [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        bloco = registro.get("configuracao_padrao_para_todos")
        if bloco is None:
            indisponivel[pessoa] = "o registro não traz a configuração padrão"
            continue
        if "indisponivel" in bloco:
            indisponivel[pessoa] = str(bloco["indisponivel"])
            continue
        arquivos = registro["arquivos_teste"]
        if list(bloco["verdadeiros"]) != [a["rotulo"] for a in arquivos] or \
                len(bloco["acertos"]) != len(arquivos):
            raise ValueError("A configuração padrão de {!r} não está nas mesmas "
                             "gravações de teste, na mesma ordem.".format(pessoa))
        for arquivo, acerto, no_topo in zip(arquivos, bloco["acertos"],
                                            bloco["empatadas_no_topo"]):
            no_topo = sorted(str(g) for g in (no_topo or []))
            linhas.append({"pessoa": pessoa, "frase": arquivo["rotulo"],
                           "sessao": arquivo["sessao"], "gravacao": arquivo["arquivo"],
                           "acerto": texto_do_acerto(acerto, len(no_topo),
                                                     arquivo["rotulo"] in no_topo),
                           "configuracao": bloco["configuracao"],
                           "igual_a_selecionada": "1" if bloco["igual_a_selecionada"]
                           else "0"})
    return linhas, indisponivel


# A curva de treino (pré-registro, campo 23, item 11): o acerto do Personalizado treinado só com
# a sessão 1, nas mesmas gravações de teste.
ARQUIVO_DO_PERSONALIZADO_SO_SESSAO_1 = "personalizado_so_sessao_1.csv"
COLUNAS_DO_PERSONALIZADO_SO_SESSAO_1 = ("pessoa", "frase", "sessao", "gravacao",
                                        "acerto", "configuracao",
                                        "gravacoes_de_treino")


def linhas_do_personalizado_so_sessao_1(lote):
    """(linhas, indisponível) do `personalizado_so_sessao_1.csv`."""
    linhas, indisponivel = [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        bloco = registro.get("personalizado_so_sessao_1")
        if bloco is None:
            indisponivel[pessoa] = "o registro não traz o Personalizado só da sessão 1"
            continue
        if "indisponivel" in bloco:
            indisponivel[pessoa] = str(bloco["indisponivel"])
            continue
        arquivos = registro["arquivos_teste"]
        if list(bloco["verdadeiros"]) != [a["rotulo"] for a in arquivos] or \
                len(bloco["acertos"]) != len(arquivos):
            raise ValueError("O Personalizado só da sessão 1 de {!r} não está nas "
                             "mesmas gravações de teste, na mesma ordem.".format(pessoa))
        for arquivo, acerto, no_topo in zip(arquivos, bloco["acertos"],
                                            bloco["empatadas_no_topo"]):
            no_topo = sorted(str(g) for g in (no_topo or []))
            linhas.append({"pessoa": pessoa, "frase": arquivo["rotulo"],
                           "sessao": arquivo["sessao"], "gravacao": arquivo["arquivo"],
                           "acerto": texto_do_acerto(acerto, len(no_topo),
                                                     arquivo["rotulo"] in no_topo),
                           "configuracao": bloco["configuracao"],
                           "gravacoes_de_treino": bloco["gravacoes_de_treino"]})
    return linhas, indisponivel


def gravar_personalizado_so_sessao_1_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DO_PERSONALIZADO_SO_SESSAO_1, diretorio,
                       ARQUIVO_DO_PERSONALIZADO_SO_SESSAO_1)


def gravar_configuracao_padrao_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DA_CONFIGURACAO_PADRAO, diretorio,
                       ARQUIVO_DA_CONFIGURACAO_PADRAO)


# Campo 23, item 7: o começo real de cada gravação de treino e de teste do alvo em relação ao fim
# da frase-modelo, e o Personalizado retreinado sem as gravações de treino de começo antecipado
# (menos de 300 ms), nas mesmas gravações de teste.
ARQUIVO_DO_COMECO_DAS_GRAVACOES = "comeco_das_gravacoes.csv"
COLUNAS_DO_COMECO_DAS_GRAVACOES = ("pessoa", "gravacao", "conjunto", "sessao",
                                   "intervalo_ms", "antecipada")
ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO = "personalizado_sem_comeco_antecipado.csv"
COLUNAS_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO = (
    "pessoa", "frase", "sessao", "gravacao", "acerto", "configuracao",
    "gravacoes_de_treino", "gravacoes_de_treino_tiradas")
ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO = "entre_pessoas_igualado_sem_comeco_antecipado.csv"
ARQUIVO_DOS_SORTEIOS_SEM_COMECO_ANTECIPADO = (
    "entre_pessoas_igualado_sem_comeco_antecipado_sorteios.csv")


def linhas_do_comeco_das_gravacoes(lote):
    """(linhas, indisponível) do `comeco_das_gravacoes.csv` (campo 23, item 7)."""
    linhas, indisponivel = [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        bloco = registro.get("sem_comeco_antecipado")
        if bloco is None or "indisponivel" in bloco:
            indisponivel[pessoa] = str((bloco or {}).get(
                "indisponivel", "o registro não traz o começo das gravações"))
            continue
        for g in bloco["gravacoes"]:
            v = g["intervalo_ms"]
            linhas.append({"pessoa": pessoa, "gravacao": g["arquivo"],
                           "conjunto": g["conjunto"],
                           "sessao": "" if g["sessao"] is None else g["sessao"],
                           "intervalo_ms": "" if v is None else "{:.1f}".format(float(v)),
                           "antecipada": "1" if g["antecipada"] else "0"})
    return linhas, indisponivel


def linhas_do_personalizado_sem_comeco_antecipado(lote):
    """(linhas, indisponível) do `personalizado_sem_comeco_antecipado.csv` (campo 23, item 7)."""
    linhas, indisponivel = [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        bloco = (registro.get("sem_comeco_antecipado") or {}).get("personalizado")
        if bloco is None:
            indisponivel[pessoa] = str((registro.get("sem_comeco_antecipado") or {}).get(
                "indisponivel", "o registro não traz o Personalizado sem as gravações de "
                                "começo antecipado"))
            continue
        if "indisponivel" in bloco:
            indisponivel[pessoa] = str(bloco["indisponivel"])
            continue
        arquivos = registro["arquivos_teste"]
        if list(bloco["verdadeiros"]) != [a["rotulo"] for a in arquivos] or \
                len(bloco["acertos"]) != len(arquivos):
            raise ValueError("O Personalizado sem as gravações de começo antecipado de {!r} "
                             "não está nas mesmas gravações de teste, na mesma "
                             "ordem.".format(pessoa))
        for arquivo, acerto, no_topo in zip(arquivos, bloco["acertos"],
                                            bloco["empatadas_no_topo"]):
            no_topo = sorted(str(g) for g in (no_topo or []))
            linhas.append({"pessoa": pessoa, "frase": arquivo["rotulo"],
                           "sessao": arquivo["sessao"], "gravacao": arquivo["arquivo"],
                           "acerto": texto_do_acerto(acerto, len(no_topo),
                                                     arquivo["rotulo"] in no_topo),
                           "configuracao": bloco["configuracao"],
                           "gravacoes_de_treino": bloco["gravacoes_de_treino"],
                           "gravacoes_de_treino_tiradas": bloco["gravacoes_de_treino_tiradas"]})
    return linhas, indisponivel


def gravar_comeco_das_gravacoes_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DO_COMECO_DAS_GRAVACOES, diretorio,
                       ARQUIVO_DO_COMECO_DAS_GRAVACOES)


def gravar_personalizado_sem_comeco_antecipado_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO, diretorio,
                       ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO)


def gravar_escolha_forcada_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DA_ESCOLHA_FORCADA, diretorio,
                       ARQUIVO_DA_ESCOLHA_FORCADA)


# Contrato da análise (`ler_sistema_por_gravacao`): pessoa, frase, sessão, gravação e acerto
# ("0", "1" ou "1/t"), com `falha` "0"/"1" (falha do programa naquela gravação, que vale 0) e
# `empate` "0"/"1".
COLUNAS_DE_SISTEMA_POR_GRAVACAO = ("pessoa", "frase", "sessao", "gravacao", "acerto",
                                   "empate", "falha", "causa")
ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO = {
    # campo 23, item 2: o Genérico com o detector de voz padrão
    "generico_outra_versao_do_vad": "generico_outra_versao_do_vad.csv",
    # comparação secundária (campos 03, 15 e 18)
    "generico_large_v3": "generico_large_v3.csv",
    # campo 23, item 15: o Genérico com as doze frases como texto inicial do decodificador
    "generico_com_frases_como_contexto": "generico_com_frases_como_contexto.csv",
    # campo 23, itens 16, 17 e 18
    "escolha_forcada_calibrada_no_participante":
        "escolha_forcada_calibrada_no_participante.csv",
    "molde_dtw": "molde_dtw.csv",
    "transcricao_livre_no_executor_da_escolha_forcada":
        "transcricao_livre_no_executor_da_escolha_forcada.csv",
}


def linhas_de_sistema_por_gravacao(lote, bloco_do_registro):
    """(linhas, indisponível) de um dos arquivos de `ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO`.

    O bloco de cada registro traz `verdadeiros`, `acertos`, `empatadas_no_topo`, `falhas`
    (índices) e, nos sistemas com detector, `esvaziadas` (índices). Registro sem o bloco é
    recusado; bloco com `indisponivel` deixa a pessoa sem linhas, com o motivo (a análise então
    recusa a comparação inteira, e o motivo está na declaração).
    """
    linhas, indisponivel = [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        bloco = registro.get(bloco_do_registro)
        if bloco is None:
            raise ValueError("O registro de {!r} não traz o bloco {!r}; o arquivo não é "
                             "gravado.".format(pessoa, bloco_do_registro))
        if "indisponivel" in bloco:
            indisponivel[pessoa] = str(bloco["indisponivel"])
            continue
        arquivos = registro["arquivos_teste"]
        if list(bloco["verdadeiros"]) != [a["rotulo"] for a in arquivos] or not (
                len(bloco["acertos"]) == len(bloco["empatadas_no_topo"]) == len(arquivos)):
            raise ValueError("O bloco {!r} de {!r} não está nas mesmas gravações de teste, "
                             "na mesma ordem, que as condições.".format(bloco_do_registro,
                                                                        pessoa))
        falhas = {int(i) for i in bloco.get("falhas") or []}
        esvaziadas = {int(i) for i in bloco.get("esvaziadas") or []}
        predicoes = bloco.get("predicoes") or [None] * len(arquivos)
        for i, (arquivo, acerto, no_topo) in enumerate(zip(
                arquivos, bloco["acertos"], bloco["empatadas_no_topo"])):
            no_topo = sorted(str(g) for g in (no_topo or []))
            verdadeiro = arquivo["rotulo"]
            try:
                texto = texto_do_acerto(acerto, len(no_topo), verdadeiro in no_topo)
            except ValueError as erro:
                raise ValueError("{!r} ({!r}, {}): {}".format(
                    arquivo["arquivo"], pessoa, bloco_do_registro, erro))
            falha = i in falhas
            if falha and (texto != "0" or no_topo):
                raise ValueError("{!r} ({!r}, {}) falhou e traz acerto {} ou empate: a "
                                 "falha vale 0 e não é empate.".format(
                                     arquivo["arquivo"], pessoa, bloco_do_registro, texto))
            if falha:
                causa = "falha_tecnica"
            elif i in esvaziadas:
                causa = "esvaziada_pelo_detector"
            elif predicoes[i] == SEM_CORRESPONDENCIA:
                causa = "sem_saida"
            elif no_topo:
                causa = "empate_no_topo"
            elif texto == "1":
                causa = "acertou"
            else:
                causa = "predicao_errada"
            linhas.append({"pessoa": pessoa, "frase": verdadeiro,
                           "sessao": arquivo["sessao"], "gravacao": arquivo["arquivo"],
                           "acerto": texto, "empate": "1" if no_topo else "0",
                           "falha": "1" if falha else "0", "causa": causa})
    return linhas, indisponivel


def gravar_sistema_por_gravacao_csv(linhas, diretorio, bloco_do_registro):
    return _gravar_csv(linhas, COLUNAS_DE_SISTEMA_POR_GRAVACAO, diretorio,
                       ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO[bloco_do_registro])


def marcas_da_escuta(config, pessoas):
    """({pessoa: {arquivo: {"fala_cortada", "incerta"}}}, "") ou (None, motivo).

    As duas marcas vêm da ficha da escuta do pesquisador (campo 21): a resposta sobre fala
    cortada, que é só descritiva, e a marca de incerta.
    """
    from src import conferencia_humana as CH

    if not CH.escuta_exigida(config):
        return None, CH.MOTIVO_DISPENSADA
    saida = {}
    for pessoa in pessoas:
        try:
            por_arquivo = CH.decisoes_da_escuta(config, pessoa)["por_arquivo"]
        except ValueError as erro:
            return None, "escuta de {} não lida: {}".format(pessoa, erro)
        saida[pessoa] = {a: {"fala_cortada": d["fala_cortada_pela_escuta"],
                             "incerta": d["incerta"]}
                         for a, d in por_arquivo.items()}
    return saida, ""


# `marcas_por_gravacao.csv` (campo 23, item 6): uma linha por gravação de teste, com as três
# marcas "0"/"1" que a análise lê (`ler_marcas_por_gravacao`): barulho marcado pela família (a
# caixa da página; sem marca = não relatado, como no anexo, seção 7), fala cortada e incerta
# pela escuta.
ARQUIVO_DAS_MARCAS_POR_GRAVACAO = "marcas_por_gravacao.csv"
COLUNAS_DAS_MARCAS_POR_GRAVACAO = ("pessoa", "gravacao", "barulho", "fala_cortada",
                                   "incerta")


def marcas_do_banco(config, lote):
    """({pessoa: {arquivo: {barulho, fala_cortada, incerta}}}, "") das gravações de teste do lote,
    ou (None, motivo) quando alguma marca não pode ser lida.
    """
    from src import io_store

    pessoas = [r["participante"] for r in lote["registros"]]
    da_escuta, motivo = marcas_da_escuta(config, pessoas)
    if da_escuta is None:
        return None, motivo
    saida = {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        try:
            caixas = {x["caminho"].name: io_store.barulho_marcado(x)
                      for x in io_store.listar_exemplos(config, pessoa)}
        except (OSError, ValueError) as erro:
            return None, "marca de barulho de {} não lida ({})".format(
                pessoa, type(erro).__name__)
        saida[pessoa] = {}
        for arquivo in (a["arquivo"] for a in registro["arquivos_teste"]):
            if arquivo not in caixas:
                return None, "gravação de teste {} de {} sem sidecar".format(arquivo, pessoa)
            escuta = (da_escuta.get(pessoa) or {}).get(arquivo)
            if escuta is None:
                return None, "gravação de teste {} de {} sem a escuta".format(arquivo,
                                                                            pessoa)
            saida[pessoa][arquivo] = dict(escuta, barulho=caixas[arquivo])
    return saida, ""


def linhas_das_marcas_por_gravacao(lote, marcas):
    """As linhas do `marcas_por_gravacao.csv`; gravação de teste sem alguma das três marcas é
    recusada (nenhuma marca é suposta).
    """
    linhas = []
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        for arquivo in (a["arquivo"] for a in registro["arquivos_teste"]):
            m = (marcas.get(pessoa) or {}).get(arquivo)
            faltam = [c for c in ("barulho", "fala_cortada", "incerta")
                      if not isinstance((m or {}).get(c), bool)]
            if faltam:
                raise ValueError("A gravação de teste {!r} de {!r} não traz as marcas {}; "
                                 "o {} não é gravado.".format(
                                     arquivo, pessoa, faltam,
                                     ARQUIVO_DAS_MARCAS_POR_GRAVACAO))
            linhas.append({"pessoa": pessoa, "gravacao": arquivo,
                           **{c: "1" if m[c] else "0"
                              for c in ("barulho", "fala_cortada", "incerta")}})
    return linhas


def gravar_marcas_por_gravacao_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DAS_MARCAS_POR_GRAVACAO, diretorio,
                       ARQUIVO_DAS_MARCAS_POR_GRAVACAO)


# `selecao_por_participante.csv` (campo 15): a UAR da configuração escolhida para o
# Personalizado na seleção do treino, por participante, para a análise pôr ao lado da UAR do
# teste.
ARQUIVO_DA_SELECAO_POR_PARTICIPANTE = "selecao_por_participante.csv"
COLUNAS_DA_SELECAO_POR_PARTICIPANTE = ("pessoa", "configuracao", "esquema",
                                       "usa_configuracao_padrao", "uar_da_escolha")


def linhas_da_selecao_por_participante(lote):
    """(linhas, indisponível) do `selecao_por_participante.csv`."""
    linhas, indisponivel = [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        s = registro.get("selecao_da_configuracao_do_personalizado")
        if s is None:
            indisponivel[pessoa] = "o registro não traz a seleção da configuração"
            continue
        if s.get("uar_da_escolha") is None:
            indisponivel[pessoa] = str(s.get("motivo") or "sem a UAR da escolha")
            continue
        uar = float(s["uar_da_escolha"])
        if not 0.0 <= uar <= 1.0:
            raise ValueError("UAR da escolha de {!r} fora de [0, 1]: {}".format(pessoa, uar))
        padrao = s.get("usa_configuracao_padrao")
        linhas.append({"pessoa": pessoa, "configuracao": s.get("configuracao") or "",
                       "esquema": s.get("esquema") or "",
                       "usa_configuracao_padrao": "" if padrao is None else
                       ("1" if padrao else "0"),
                       "uar_da_escolha": repr(uar)})
    return linhas, indisponivel


def gravar_selecao_por_participante_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DA_SELECAO_POR_PARTICIPANTE, diretorio,
                       ARQUIVO_DA_SELECAO_POR_PARTICIPANTE)


# O Entre-pessoas igualado da H1b. Uma linha por gravação de teste, sorteio e rodada; a análise
# (`analise/analise_do_estudo.py`, `conferir_entre_pessoas_igualado`) tira a média dos K
# sorteios.
ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO = "entre_pessoas_igualado.csv"
COLUNAS_DO_ENTRE_PESSOAS_IGUALADO = ("pessoa", "versao", "sem", "sorteio", "frase",
                                     "sessao", "gravacao", "acerto")
# Auditoria dos sorteios: quais gravações de treino de quem entraram em cada sorteio, com a
# frase e a sessão de cada uma, a configuração e a semente de cada rodada (a lista de entropia,
# separada por "-").
ARQUIVO_DOS_SORTEIOS_DO_IGUALADO = "entre_pessoas_igualado_sorteios.csv"
COLUNAS_DOS_SORTEIOS_DO_IGUALADO = ("pessoa", "sem", "braco", "sorteio", "camada",
                                    "classificador", "origem_da_configuracao", "semente",
                                    "doadora", "arquivo_doado", "frase_doada",
                                    "sessao_doada")


def _linhas_de_uma_avaliacao(pessoa, arquivos, r, versao, sem, sorteio):
    if r["verdadeiros"] != [a["rotulo"] for a in arquivos]:
        raise ValueError("O igualado de {!r} (sem {!r}) não está nas mesmas gravações de "
                         "teste, na mesma ordem, que as condições.".format(pessoa, sem))
    if not (len(r["acertos"]) == len(r["empatadas_no_topo"]) == len(arquivos)):
        raise ValueError("O igualado de {!r} (sem {!r}) tem {} acertos para {} gravações."
                         .format(pessoa, sem, len(r["acertos"]), len(arquivos)))
    linhas = []
    for arquivo, verdadeiro, acerto, no_topo in zip(arquivos, r["verdadeiros"],
                                                     r["acertos"], r["empatadas_no_topo"]):
        no_topo = sorted(str(g) for g in (no_topo or []))
        try:
            texto = texto_do_acerto(acerto, len(no_topo), verdadeiro in no_topo)
        except ValueError as erro:
            raise ValueError("{!r} ({!r}, {} sem {!r}): {}".format(
                arquivo["arquivo"], pessoa, versao, sem, erro))
        linhas.append({"pessoa": pessoa, "versao": versao, "sem": sem,
                       "sorteio": sorteio, "frase": verdadeiro,
                       "sessao": arquivo["sessao"], "gravacao": arquivo["arquivo"],
                       "acerto": texto})
    return linhas


VARIANTES_DO_IGUALADO = ("configuracao_padrao", "centragem_por_falante", "sem_comeco_antecipado")


def _variante_do_igualado(configuracao_padrao, variante):
    if configuracao_padrao:
        if variante not in (None, "configuracao_padrao"):
            raise ValueError("configuracao_padrao=True com variante={!r}".format(variante))
        return "configuracao_padrao"
    if variante is not None and variante not in VARIANTES_DO_IGUALADO:
        raise ValueError("variante do igualado desconhecida: {!r}".format(variante))
    return variante


def linhas_do_entre_pessoas_igualado(lote, configuracao_padrao=False, variante=None):
    """(linhas, sorteios, indisponível) do `entre_pessoas_igualado.csv` e da auditoria.

    Lê o bloco `entre_pessoas_igualado` de cada registro (posto por
    `avaliacao_estudo._entre_pessoas_igualado_no_teste`). Registro sem o bloco é recusado; bloco
    com `indisponivel` vai para `indisponivel`, com o motivo, e a pessoa fica sem linhas (a
    análise declara a H1b sem veredito). Cada rodada tem de ter K sorteios.
    """
    variante = _variante_do_igualado(configuracao_padrao, variante)
    linhas, sorteios, indisponivel = [], [], {}
    for registro in lote["registros"]:
        pessoa = registro["participante"]
        bloco = registro.get("entre_pessoas_igualado")
        if variante and bloco is not None and "indisponivel" not in bloco:
            bloco = bloco.get(variante) or {
                "indisponivel": "o bloco do igualado não traz a variante {}".format(
                    variante)}
        if bloco is None:
            raise ValueError("O registro de {!r} não traz o bloco do Entre-pessoas "
                             "igualado; o entre_pessoas_igualado.csv não é "
                             "gravado.".format(pessoa))
        if "indisponivel" in bloco:
            indisponivel[pessoa] = str(bloco["indisponivel"])
            continue
        arquivos = registro["arquivos_teste"]
        K = int(bloco["K"])
        for rodada in bloco["rodadas"]:
            sem = str(rodada["sem"] or "")
            if len(rodada["sorteios"]) != K:
                raise ValueError("A rodada sem {!r} do igualado de {!r} tem {} sorteios; a "
                                 "chave congelada pede {}.".format(
                                     sem, pessoa, len(rodada["sorteios"]), K))
            conf = rodada["configuracao"]
            semente = "-".join(str(int(v)) for v in rodada["semente"])
            for s, r in enumerate(rodada["sorteios"], 1):
                linhas.extend(_linhas_de_uma_avaliacao(pessoa, arquivos, r, "igualado",
                                                       sem, s))
                doadoras = r.get("doadoras", [])
                celulas = r.get("doadoras_celulas")
                if celulas is None or len(celulas) != len(doadoras):
                    raise ValueError("O sorteio {} da rodada sem {!r} de {!r} não traz a "
                                     "frase e a sessão de cada gravação doada; a "
                                     "auditoria dos sorteios não é gravada.".format(
                                         s, sem, pessoa))
                for (doadora, arquivo), (frase, sessao) in zip(doadoras, celulas):
                    sorteios.append({"pessoa": pessoa, "sem": sem, "braco": "igualado",
                                     "sorteio": s,
                                     "camada": conf["camada"],
                                     "classificador": conf["classificador"],
                                     "origem_da_configuracao": rodada["origem_da_configuracao"],
                                     "semente": semente,
                                     "doadora": doadora, "arquivo_doado": arquivo,
                                     "frase_doada": frase, "sessao_doada": int(sessao)})
            reduzido = rodada.get("personalizado_reduzido")
            if bool(reduzido) != bool(rodada.get("celulas_reduzidas")):
                raise ValueError("A rodada sem {!r} de {!r} tem células reduzidas sem o "
                                 "Personalizado reduzido, ou o contrário.".format(sem, pessoa))
            if reduzido:
                if len(reduzido["sorteios"]) != K:
                    raise ValueError("O Personalizado reduzido da rodada sem {!r} de {!r} "
                                     "tem {} sorteios; a chave congelada pede {}.".format(
                                         sem, pessoa, len(reduzido["sorteios"]), K))
                semente_p = "-".join(str(int(v)) for v in reduzido["semente"])
                conf_p = bloco.get("configuracao_do_personalizado") or {}
                for s, r in enumerate(reduzido["sorteios"], 1):
                    linhas.extend(_linhas_de_uma_avaliacao(
                        pessoa, arquivos, r, "personalizado_reduzido", sem, s))
                    for arquivo, frase, sessao in r["treino_usado"]:
                        sorteios.append({"pessoa": pessoa, "sem": sem,
                                         "braco": "personalizado_reduzido", "sorteio": s,
                                         "camada": conf_p.get("camada", ""),
                                         "classificador": conf_p.get("classificador", ""),
                                         "origem_da_configuracao": "a do Personalizado",
                                         "semente": semente_p, "doadora": pessoa,
                                         "arquivo_doado": arquivo, "frase_doada": frase,
                                         "sessao_doada": int(sessao)})
            if sem and not variante:
                if not rodada.get("completo"):
                    raise ValueError("A rodada sem {!r} de {!r} não traz o completo sem "
                                     "esse participante.".format(sem, pessoa))
                linhas.extend(_linhas_de_uma_avaliacao(pessoa, arquivos, rodada["completo"],
                                                       "completo", sem, 0))
    return linhas, sorteios, indisponivel


def gravar_entre_pessoas_igualado_csv(linhas, sorteios, diretorio,
                                      configuracao_padrao=False, variante=None):
    variante = _variante_do_igualado(configuracao_padrao, variante)
    if variante == "centragem_por_falante":
        return (_gravar_csv(linhas, COLUNAS_DO_ENTRE_PESSOAS_IGUALADO, diretorio,
                            ARQUIVO_DO_IGUALADO_CENTRADO),
                _gravar_csv(sorteios, COLUNAS_DOS_SORTEIOS_DO_IGUALADO, diretorio,
                            ARQUIVO_DOS_SORTEIOS_DO_IGUALADO_CENTRADO))
    if variante == "sem_comeco_antecipado":
        return (_gravar_csv(linhas, COLUNAS_DO_ENTRE_PESSOAS_IGUALADO, diretorio,
                            ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO),
                _gravar_csv(sorteios, COLUNAS_DOS_SORTEIOS_DO_IGUALADO, diretorio,
                            ARQUIVO_DOS_SORTEIOS_SEM_COMECO_ANTECIPADO))
    if variante == "configuracao_padrao":
        return (_gravar_csv(linhas, COLUNAS_DO_ENTRE_PESSOAS_IGUALADO, diretorio,
                            ARQUIVO_DO_IGUALADO_NA_CONFIGURACAO_PADRAO),
                _gravar_csv(sorteios, COLUNAS_DOS_SORTEIOS_DO_IGUALADO, diretorio,
                            ARQUIVO_DOS_SORTEIOS_NA_CONFIGURACAO_PADRAO))
    return (_gravar_csv(linhas, COLUNAS_DO_ENTRE_PESSOAS_IGUALADO, diretorio,
                        ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO),
            _gravar_csv(sorteios, COLUNAS_DOS_SORTEIOS_DO_IGUALADO, diretorio,
                        ARQUIVO_DOS_SORTEIOS_DO_IGUALADO))


# Campo 23, item 4, na hipótese 1b: o igualado e o Personalizado reduzido na configuração
# padrão, mesmo formato do `entre_pessoas_igualado.csv`.
ARQUIVO_DO_IGUALADO_NA_CONFIGURACAO_PADRAO = "entre_pessoas_igualado_configuracao_padrao.csv"
ARQUIVO_DOS_SORTEIOS_NA_CONFIGURACAO_PADRAO = (
    "entre_pessoas_igualado_configuracao_padrao_sorteios.csv")

# Campo 23, item 9: o igualado com as representações centradas por falante, mesmo formato do
# `entre_pessoas_igualado.csv`. Exploratória: não decide.
ARQUIVO_DO_IGUALADO_CENTRADO = "entre_pessoas_igualado_centragem_por_falante.csv"
ARQUIVO_DOS_SORTEIOS_DO_IGUALADO_CENTRADO = (
    "entre_pessoas_igualado_centragem_por_falante_sorteios.csv")


ORIGEM_DO_STI = ("inconsistencia.agregar: blocos_de_consistencia_do_banco + stis_por_frase "
                 "(repetições válidas do bloco de cada frase; campos 17 e 22)")


def sti_do_banco(config, pessoas):
    """`(sti, ausente)`: o índice de cada frase com bloco válido, por pessoa.

    `sti = {pessoa: {frase: valor}}`; `ausente = {pessoa: motivo}` para quem fica sem nenhum
    índice. A frase sem bloco válido (campo 22) fica sem índice e a pessoa segue; os motivos por
    frase saem na declaração dos arquivos da hipótese 2 (`src/entradas_da_h2.py`). O motivo de
    `ausente` é um rótulo fixo; a mensagem completa fica no registro de `_registrar_ausencia`.
    Para participante, o índice só é calculado depois do sorteio de 20 % da marcação manual
    do começo (campo 08); sem ele, levanta `EscutaIncompleta`.
    """
    from inconsistencia.agregar import gravacoes_de_consistencia, stis_por_frase
    from src.conferencia_humana import exigir_sorteio_da_marcacao_do_inicio

    sti, ausente = {}, {}
    for pessoa in pessoas:
        exigir_sorteio_da_marcacao_do_inicio(config, pessoa)
        gravacoes = None
        try:
            gravacoes = gravacoes_de_consistencia(config, pessoa)
            por_frase = stis_por_frase(gravacoes, config)
        except ValueError as erro:
            ausente[pessoa] = _ausencia(config, pessoa, "sti", erro, gravacoes)
            continue
        sti[pessoa] = {frase: float(dados["sti"])
                       for frase, dados in por_frase.items()}
    return sti, ausente


# O motivo de quem ficou sem STI ou sem variação vai ao `avaliacao.json` só como rótulo fixo: a
# mensagem do soundfile traz o caminho absoluto do áudio sob AFI_DADOS. A mensagem completa fica
# no registro 0600 abaixo, sob AFI_DADOS, fora de results/.
NOME_DO_REGISTRO_DE_AUSENCIAS = "ausencias_de_medida.jsonl"
MOTIVO_SEM_CONSISTENCIA = ("{}: nenhuma gravação no conjunto 'consistencia' do "
                           "banco")
MOTIVO_SEM_GRAVACAO = "{}: nenhuma gravação no banco"
MOTIVO_SEM_BLOCO_VALIDO = "{}: nenhuma frase com bloco de consistência válido"
MOTIVO_NAO_CLASSIFICADO = ("medida não calculada (erro de validação; mensagem "
                           "completa no registro de integridade, fora de results/)")


def caminho_do_registro_de_ausencias(config):
    from src.registro_de_integridade import pasta_do_registro

    return pasta_do_registro(config) / NOME_DO_REGISTRO_DE_AUSENCIAS


def _registrar_ausencia(config, pessoa, medida, motivo, erro):
    """A mensagem completa em `store/integridade/ausencias_de_medida.jsonl` (0600, sob AFI_DADOS).
    Uma linha por (pessoa, medida, detalhe): rodar o lote de novo não repete a linha. Nomeia
    participante e pode trazer caminho e rótulo do sidecar: é dado de guarda. Imita
    `_registrar_exclusao_na_leitura` do io_store; arquivo próprio porque ali cada linha é uma
    gravação excluída (classe 1), e aqui é a medida de uma pessoa que não saiu.
    """
    caminho = caminho_do_registro_de_ausencias(config)
    detalhe = " ".join("{}: {}".format(type(erro).__name__, erro).split())
    chave = (pessoa, medida, detalhe)
    if caminho.exists():
        with open(caminho, encoding="utf-8") as f:
            for texto in f:
                try:
                    linha = json.loads(texto)
                except ValueError:
                    continue
                # linha JSON válida que não é objeto é ignorada como a ilegível, sem
                # AttributeError
                if not isinstance(linha, dict):
                    continue
                if (linha.get("pessoa"), linha.get("medida"),
                        linha.get("detalhe")) == chave:
                    return
    caminho.parent.mkdir(parents=True, exist_ok=True)
    # 0600 já na criação, sem a janela de um chmod posterior
    descritor = os.open(caminho, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(descritor, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "pessoa": pessoa, "medida": medida, "motivo": motivo,
            "detalhe": detalhe,
            "instante_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }, ensure_ascii=False) + "\n")
    os.chmod(caminho, 0o600)


def _ausencia(config, pessoa, medida, erro, gravacoes):
    """O rótulo fixo de por que `medida` não saiu para `pessoa`, e a mensagem completa no registro.
    `gravacoes` é o `{frase: [caminhos]}` do conjunto de consistência, ou None se nem ele foi
    lido.
    """
    from src import io_store
    from src.preprocess import AudioInvalido

    if isinstance(erro, AudioInvalido):
        motivo = "falha técnica: {}".format(
            getattr(erro, "tipo", None) or "[tipo não classificado]")
    elif gravacoes is None:
        # a leitura do banco não chegou ao conjunto: pessoa sem gravação, sem consistência, ou
        # outro ValueError de `listar_exemplos` (que pode trazer caminho). Cada caso conferido
        # de novo, sem ler a mensagem.
        try:
            if pessoa not in io_store.listar_participantes(config):
                motivo = MOTIVO_SEM_GRAVACAO.format(pessoa)
            elif not any(e["conjunto"] == "consistencia"
                         for e in io_store.listar_exemplos(config, pessoa)):
                motivo = MOTIVO_SEM_CONSISTENCIA.format(pessoa)
            elif MOTIVO_SEM_BLOCO_VALIDO.format(pessoa) == str(erro):
                motivo = str(erro)
            else:
                motivo = MOTIVO_NAO_CLASSIFICADO
        except (ValueError, OSError):
            # banco ilegível na reconferência (PermissionError) também vira o rótulo fixo, sem
            # derrubar a medida das outras pessoas
            motivo = MOTIVO_NAO_CLASSIFICADO
    else:
        motivo = MOTIVO_NAO_CLASSIFICADO
    _registrar_ausencia(config, pessoa, medida, motivo, erro)
    return motivo


def declaracao_do_sti(lote, sti, ausente=None):
    """O que o `avaliacao.json` declara sobre a coluna `sti` do `acertos.csv`."""
    pessoas = [r["participante"] for r in lote["registros"]]
    if sti is None:
        return {"arquivo": "acertos.csv", "origem_do_sti": None,
                "sti_ausente": {p: "STI não fornecido a gravar_avaliacao_oficial"
                                for p in pessoas}}
    ausente = dict(ausente or {})
    for pessoa in pessoas:
        if pessoa not in sti and pessoa not in ausente:
            ausente[pessoa] = "pessoa sem STI no dicionário recebido"
    return {"arquivo": "acertos.csv", "origem_do_sti": ORIGEM_DO_STI,
            "sti_ausente": ausente}


# Variação de duração e de intensidade, descritivas, publicadas ao lado do STI. Não entram no
# `acertos.csv` (que a análise pré-registrada lê e cujo formato é contrato): saem num CSV
# próprio.

ORIGEM_DA_VARIACAO = ("inconsistencia.variacao: gravacoes_de_consistencia + "
                      "variacao_por_frase (as mesmas repetições do bloco que dão o índice)")
COLUNAS_DA_VARIACAO = ["pessoa", "frase", "n_repeticoes", "sti", "cv_duracao",
                       "dp_duracao_s", "dp_intensidade_db"]


def variacao_do_banco(config, pessoas):
    """`(variação, ausente)`: `variacao = {pessoa: {"por_frase", "participante"}}` e `ausente =
    {pessoa: motivo}`. Mesma leitura e mesma regra de ausência de `sti_do_banco`: pessoa sem
    medida não some, fica em `ausente`.
    """
    from inconsistencia.agregar import gravacoes_de_consistencia
    from inconsistencia.variacao import agregar_variacao, variacao_por_frase

    variacao, ausente = {}, {}
    for pessoa in pessoas:
        gravacoes = None
        try:
            gravacoes = gravacoes_de_consistencia(config, pessoa)
            por_frase = variacao_por_frase(gravacoes, config)
        except ValueError as erro:
            # o mesmo rótulo fixo do STI (`_ausencia`)
            ausente[pessoa] = _ausencia(config, pessoa, "variacao", erro, gravacoes)
            continue
        variacao[pessoa] = {"por_frase": por_frase,
                            "participante": agregar_variacao(por_frase, config)}
    return variacao, ausente


def gravar_variacao_csv(variacao, sti, diretorio, mascarar=None):
    """Grava `diretorio/variacao_ao_lado_do_sti.csv`: uma linha por (pessoa, frase), com o STI da
    frase na mesma linha (vazio se não houver). `mascarar` recebe as linhas prontas e devolve as
    que vão ao arquivo; o STI é casado pela frase original, antes da máscara.
    """
    linhas = []
    for pessoa in sorted(variacao):
        sti_pessoa = (sti or {}).get(pessoa, {})
        for frase, v in sorted(variacao[pessoa]["por_frase"].items()):
            valor_sti = sti_pessoa.get(frase)
            linhas.append({
                "pessoa": pessoa, "frase": frase,
                "n_repeticoes": v["n_repeticoes"],
                "sti": "" if valor_sti is None else valor_sti,
                "cv_duracao": v["cv_duracao"],
                "dp_duracao_s": v["dp_duracao_s"],
                "dp_intensidade_db": v["dp_intensidade_db"],
            })
    if mascarar is not None:
        linhas = mascarar(linhas)
    destino = Path(diretorio) / "variacao_ao_lado_do_sti.csv"
    temporario = destino.with_suffix(".csv.parcial")
    with open(temporario, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS_DA_VARIACAO)
        escritor.writeheader()
        escritor.writerows(linhas)
    os.replace(temporario, destino)
    return destino


# Datas das sessões, para contar sessões abertas no mesmo dia da anterior. A recusa do mesmo dia
# é só da página; um envio direto no mesmo dia continua aceito e só fica detectável depois, pela
# data que o banco guarda.
COLUNAS_DAS_DATAS = ("pessoa", "sessao", "primeira_gravacao_em", "ultima_gravacao_em",
                     "gravacoes", "gravacoes_sem_data", "banco_ilegivel")

MOTIVO_DO_BANCO_ILEGIVEL = "banco do participante não pôde ser lido ({})"


def datas_das_sessoes(config, pessoas):
    """Uma linha por (pessoa, sessão): primeira e última gravação, pelo carimbo do banco
    (`gravado_em`; `sessao_inicio` para banco antigo). Carimbo ausente não vira data: fica
    contado em `gravacoes_sem_data`.

    Pessoa cujo banco o `io_store` recusa (arquivo órfão, sidecar ilegível) não some: sai numa
    linha sem sessão, com o motivo em `banco_ilegivel` (só o tipo do erro, sem caminho), e o
    fluxo de participantes a lista.
    """
    from datetime import datetime
    from src import io_store

    saida = []
    for pessoa in pessoas:
        try:
            exemplos = io_store.listar_exemplos(config, pessoa)
        except ValueError as erro:
            saida.append({"pessoa": pessoa, "sessao": "", "primeira_gravacao_em": "",
                          "ultima_gravacao_em": "", "gravacoes": "",
                          "gravacoes_sem_data": "",
                          "banco_ilegivel": MOTIVO_DO_BANCO_ILEGIVEL.format(
                              type(erro).__name__)})
            continue
        por = {}
        for x in exemplos:
            if x.get("sessao") is None:
                continue
            c = x.get("gravado_em") or x.get("sessao_inicio")
            por.setdefault(int(x["sessao"]), []).append(str(c) if c else None)
        for s in sorted(por):
            validos = sorted((c for c in por[s] if c), key=datetime.fromisoformat)
            saida.append({"pessoa": pessoa, "sessao": s,
                          "primeira_gravacao_em": validos[0] if validos else "",
                          "ultima_gravacao_em": validos[-1] if validos else "",
                          "gravacoes": len(por[s]),
                          "gravacoes_sem_data": len(por[s]) - len(validos),
                          "banco_ilegivel": ""})
    return saida


def gravar_datas_das_sessoes_csv(datas, diretorio):
    """Grava `diretorio/datas_das_sessoes.csv` (gravação atômica)."""
    destino = Path(diretorio) / "datas_das_sessoes.csv"
    temporario = destino.with_suffix(".csv.parcial")
    with open(temporario, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=COLUNAS_DAS_DATAS)
        escritor.writeheader()
        escritor.writerows(datas)
    os.replace(temporario, destino)
    return destino


def _gravar_csv(linhas, colunas, diretorio, nome):
    destino = Path(diretorio) / nome
    temporario = destino.with_suffix(".csv.parcial")
    with open(temporario, "w", encoding="utf-8", newline="") as f:
        escritor = csv.DictWriter(f, fieldnames=colunas)
        escritor.writeheader()
        escritor.writerows(linhas)
    os.replace(temporario, destino)
    return destino


def declaracao_da_variacao(lote, variacao, ausente=None):
    """O que o `avaliacao.json` declara sobre a variação. Nada some: sem medida, cada pessoa
    aparece em `variacao_ausente` com o motivo.
    """
    from inconsistencia.variacao import AVISO_DESCRITIVO

    pessoas = [r["participante"] for r in lote["registros"]]
    if variacao is None:
        return {"arquivo": None, "origem": None, "aviso": AVISO_DESCRITIVO,
                "variacao_ausente": {
                    p: "variação não fornecida a gravar_avaliacao_oficial"
                    for p in pessoas}}
    ausente = dict(ausente or {})
    for pessoa in pessoas:
        if pessoa not in variacao and pessoa not in ausente:
            ausente[pessoa] = "pessoa sem variação no dicionário recebido"
    return {
        "arquivo": "variacao_ao_lado_do_sti.csv",
        "origem": ORIGEM_DA_VARIACAO,
        "aviso": AVISO_DESCRITIVO,
        "por_participante": {p: variacao[p]["participante"]
                             for p in pessoas if p in variacao},
        "variacao_ausente": ausente,
    }


# Sistema do aparelho (ios, android ou indeterminado) por gravação. A fonte é a resposta da
# família à pergunta "Em que aparelho?", feita no começo de cada sessão e carimbada em cada
# gravação (`condicoes["dispositivo"]`).

COLUNAS_DO_SISTEMA = ("pessoa", "gravacao", "sessao", "sistema", "motivo",
                      "fonte", "sistema_pela_familia", "sistema_pelo_navegador",
                      "discordancia", "fabricante", "modelo", "sistema_versao",
                      "navegador", "navegador_versao")
FONTE_FAMILIA = "familia"
# A família não nomeou o sistema; a classe veio da identificação do navegador.
FONTE_NAVEGADOR = "navegador"
FONTE_NENHUMA = "nenhuma"
ARQUIVO_DO_SISTEMA = "sistema_do_aparelho_por_gravacao.csv"

MOTIVO_SEM_IDENTIFICACAO = "envio sem a identificação do navegador"
# O Safari do iPad manda, por padrão, a identificação de um computador Mac; pela identificação
# sozinha não se separa um iPad de um Mac. Não medido neste projeto: é o comportamento
# documentado do navegador, declarado como limite.
MOTIVO_MAC_OU_IPAD = ("identificação de computador Mac: pode ser um iPad, que se "
                      "apresenta como Mac por padrão, ou um computador; não classificado")
MOTIVO_NAO_RECONHECIDA = "identificação do navegador sem iPhone, iPad nem Android"
MOTIVO_BANCO_ILEGIVEL = "banco do participante não pôde ser lido ({})"


def sistema_pela_identificacao_do_navegador(texto):
    """(sistema, motivo) a partir da identificação do navegador (userAgent).

    iPhone, iPad, iPod ou a palavra iOS -> "ios"; Android -> "android"; ausente, Mac ou outra ->
    "indeterminado", com o motivo. O iOS é procurado primeiro porque o Chrome e o Firefox do
    iPhone continuam dizendo "iPhone". O motivo é vazio quando a classe é conhecida.
    """
    bruto = "" if texto is None else str(texto).strip()
    if not bruto:
        return "indeterminado", MOTIVO_SEM_IDENTIFICACAO
    minusculo = bruto.lower()
    if ("iphone" in minusculo or "ipad" in minusculo or "ipod" in minusculo
            or re.search(r"\bios\b", minusculo)):
        return "ios", ""
    if "android" in minusculo:
        return "android", ""
    if "macintosh" in minusculo or "mac os x" in minusculo:
        return "indeterminado", MOTIVO_MAC_OU_IPAD
    return "indeterminado", MOTIVO_NAO_RECONHECIDA


# Palavras da resposta livre da família que identificam o sistema. Marcas que só fabricam
# aparelhos Android entram como Android; "Apple" entra como iOS.
PALAVRAS_DO_IOS = ("iphone", "ipad", "ipod", "ios", "apple")
PALAVRAS_DO_ANDROID = ("android", "samsung", "galaxy", "motorola", "moto",
                       "xiaomi", "redmi", "poco", "lg", "asus", "zenfone",
                       "realme", "oppo", "huawei", "nokia", "infinix", "pixel",
                       "oneplus", "positivo", "multilaser")
MOTIVO_FAMILIA_SEM_RESPOSTA = "resposta da família ausente"
MOTIVO_FAMILIA_SEM_SISTEMA = ("resposta da família não nomeia o sistema nem uma "
                              "marca reconhecida")
MOTIVO_FAMILIA_COM_OS_DOIS = "resposta da família nomeia iOS e Android ao mesmo tempo"


def _palavras_sem_acento(texto):
    import unicodedata

    sem_acento = "".join(c for c in unicodedata.normalize("NFD", texto.lower())
                         if unicodedata.category(c) != "Mn")
    # "iPhone13" e "Galaxy-A54" também contam: a palavra é separada de dígitos
    return set(re.findall(r"[a-z]+", sem_acento))


def sistema_pela_resposta_da_familia(texto):
    """(sistema, motivo) a partir da resposta livre da família ("Em que aparelho?").

    iPhone, iPad, iPod, iOS ou Apple -> "ios"; Android ou marca que só fabrica Android ->
    "android"; ausente, sem palavra reconhecida ou com os dois sistemas -> "indeterminado", com
    o motivo. O motivo é vazio quando a classe é conhecida.
    """
    bruto = "" if texto is None else str(texto).strip()
    if not bruto:
        return "indeterminado", MOTIVO_FAMILIA_SEM_RESPOSTA
    palavras = _palavras_sem_acento(bruto)
    ios = bool(palavras & set(PALAVRAS_DO_IOS))
    android = bool(palavras & set(PALAVRAS_DO_ANDROID))
    if ios and android:
        return "indeterminado", MOTIVO_FAMILIA_COM_OS_DOIS
    if ios:
        return "ios", ""
    if android:
        return "android", ""
    return "indeterminado", MOTIVO_FAMILIA_SEM_SISTEMA


def sistema_da_gravacao(condicoes):
    """A classe de uma gravação, com a fonte e a conferência.

    Devolve {"sistema", "motivo", "fonte", "sistema_pela_familia", "sistema_pelo_navegador",
    "discordancia"}. A resposta da família decide quando nomeia um sistema; o navegador só
    decide quando ela não nomeia. `discordancia` é "sim" quando as duas fontes nomeiam sistemas
    diferentes, e a gravação continua com a classe da família.
    """
    condicoes = condicoes or {}
    pela_familia, motivo_familia = sistema_pela_resposta_da_familia(
        condicoes.get("dispositivo"))
    pelo_navegador, motivo_navegador = sistema_pela_identificacao_do_navegador(
        condicoes.get("navegador"))
    conhecidos = ("ios", "android")
    discorda = (pela_familia in conhecidos and pelo_navegador in conhecidos
                and pela_familia != pelo_navegador)
    if pela_familia in conhecidos:
        sistema, fonte, motivo = pela_familia, FONTE_FAMILIA, ""
    elif pelo_navegador in conhecidos:
        # a classe é conhecida, e o motivo fica vazio como nas outras; a coluna `fonte` diz que
        # ela veio do navegador
        sistema, fonte, motivo = pelo_navegador, FONTE_NAVEGADOR, ""
    else:
        sistema, fonte = "indeterminado", FONTE_NENHUMA
        motivo = "{}; {}".format(motivo_familia, motivo_navegador)
    return {"sistema": sistema, "motivo": motivo, "fonte": fonte,
            "sistema_pela_familia": pela_familia,
            "sistema_pelo_navegador": pelo_navegador,
            "discordancia": "sim" if discorda else "nao"}


# Fabricante, modelo, versão do sistema, navegador e versão. Tudo sai do que a página já grava
# em cada envio, a resposta livre da família ("Em que aparelho?") e a identificação do
# navegador, e só como classes curtas: nem a resposta nem a identificação bruta são escritas.
FABRICANTE_PELA_PALAVRA = {
    "iphone": "apple", "ipad": "apple", "ipod": "apple", "apple": "apple",
    "samsung": "samsung", "galaxy": "samsung", "motorola": "motorola",
    "moto": "motorola", "xiaomi": "xiaomi", "redmi": "xiaomi", "poco": "xiaomi",
    "lg": "lg", "asus": "asus", "zenfone": "asus", "realme": "realme",
    "oppo": "oppo", "huawei": "huawei", "nokia": "nokia", "infinix": "infinix",
    "pixel": "google", "oneplus": "oneplus", "positivo": "positivo",
    "multilaser": "multilaser"}
SUFIXOS_DE_MODELO = ("pro", "max", "plus", "ultra", "lite", "mini", "se", "fe",
                     "note", "edge", "neo")


def aparelho_pela_resposta_da_familia(texto):
    """(fabricante, modelo) a partir da resposta livre da família; "" quando não há.

    O fabricante vem da primeira palavra de marca reconhecida. O modelo é a palavra da marca
    seguida de até quatro termos imediatamente depois dela que tenham dígito (13, A54, G84),
    sejam sufixos de modelo (Pro, Max...) ou palavras de marca e linha (Galaxy, Redmi), em
    minúsculas e sem acento; para no primeiro termo que não seja assim, e só vale com algum
    número (ou iPhone, iPad e iPod sozinhos).
    """
    import unicodedata

    bruto = "" if texto is None else str(texto)
    sem_acento = "".join(c for c in unicodedata.normalize("NFD", bruto.lower())
                         if unicodedata.category(c) != "Mn")
    termos = re.findall(r"[a-z0-9]+", sem_acento)
    for i, termo in enumerate(termos):
        if termo in FABRICANTE_PELA_PALAVRA:
            modelo = []
            for seguinte in termos[i + 1:i + 5]:
                if (re.search(r"[0-9]", seguinte) or seguinte in SUFIXOS_DE_MODELO
                        or seguinte in FABRICANTE_PELA_PALAVRA):
                    modelo.append(seguinte)
                else:
                    break
            termos_do_modelo = [termo] + modelo
            # só vira modelo com algum número (13, a54) ou com a linha de produto sozinha que já
            # é um modelo reconhecível (iPhone, iPad)
            tem_numero = any(re.search(r"[0-9]", t) for t in termos_do_modelo)
            nome_do_modelo = (" ".join(termos_do_modelo)
                              if tem_numero or termos_do_modelo == [termo]
                              and termo in ("iphone", "ipad", "ipod") else "")
            return FABRICANTE_PELA_PALAVRA[termo], nome_do_modelo
    return "", ""


_NAVEGADORES = (("SamsungBrowser", "samsung_internet"), ("CriOS", "chrome"),
                ("FxiOS", "firefox"), ("EdgiOS", "edge"), ("EdgA", "edge"),
                ("Firefox", "firefox"), ("OPR", "opera"), ("Chrome", "chrome"),
                ("Version", "safari"))


def navegador_pela_identificacao(texto):
    """{sistema_versao, navegador, navegador_versao, modelo} da identificação do navegador; "" no
    que ela não informa. Só classes e números de versão.
    """
    bruto = "" if texto is None else str(texto)
    saida = {"sistema_versao": "", "navegador": "", "navegador_versao": "",
             "modelo": ""}
    m = re.search(r"(?:iPhone|CPU) OS (\d+(?:_\d+)*)", bruto)
    if m:
        saida["sistema_versao"] = "ios " + m.group(1).replace("_", ".")
    m = re.search(r"Android (\d+(?:\.\d+)*)(?:; ([^;)]+))?", bruto)
    if m:
        saida["sistema_versao"] = "android " + m.group(1)
        candidato = (m.group(2) or "").strip()
        candidato = re.sub(r"\s+Build/.*$", "", candidato)
        if candidato == "K":
            # identificação reduzida do Chrome: "Android 10; K" é fixo e não diz nem a versão
            # nem o modelo
            saida["sistema_versao"] = "android"
        if (candidato and candidato != "K"
                and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._-]{0,29}", candidato)):
            saida["modelo"] = candidato.lower()
    for marca, nome in _NAVEGADORES:
        m = re.search(r"\b{}/(\d+(?:\.\d+)?)".format(re.escape(marca)), bruto)
        if m:
            saida["navegador"], saida["navegador_versao"] = nome, m.group(1)
            break
    return saida


def aparelho_da_gravacao(condicoes):
    """As cinco colunas do aparelho de uma gravação (fabricante, modelo e sistema)."""
    condicoes = condicoes or {}
    fabricante, modelo = aparelho_pela_resposta_da_familia(condicoes.get("dispositivo"))
    nav = navegador_pela_identificacao(condicoes.get("navegador"))
    if not fabricante and nav["sistema_versao"].startswith("ios"):
        fabricante = "apple"
    return {"fabricante": fabricante, "modelo": modelo or nav["modelo"],
            "sistema_versao": nav["sistema_versao"], "navegador": nav["navegador"],
            "navegador_versao": nav["navegador_versao"]}


def sistema_do_aparelho_por_gravacao(config, pessoas):
    """Uma linha por gravação do banco: pessoa, número de ordem da gravação, sessão, sistema,
    motivo, fonte, as duas classes e a discordância (`sistema_da_gravacao`).

    Pessoa cujo banco não pôde ser lido não some nem derruba as outras: sai numa linha sem
    gravação, com o tipo do erro no motivo. Vale para a recusa do `io_store` (ValueError) e para
    falha de leitura do disco ou sidecar com forma inesperada (OSError, KeyError, TypeError,
    AttributeError); o texto do erro, que pode ter caminho do banco, não entra.
    """
    from src import io_store

    saida = []
    for pessoa in pessoas:
        try:
            exemplos = io_store.listar_exemplos(config, pessoa)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as erro:
            saida.append({"pessoa": pessoa, "gravacao": "", "sessao": "",
                          "sistema": "indeterminado",
                          "motivo": MOTIVO_BANCO_ILEGIVEL.format(type(erro).__name__)})
            continue
        # a gravação sai pelo número de ordem dentro da pessoa, não pelo nome do arquivo: nome e
        # caminho do banco não vão para `results/`
        for ordem, x in enumerate(exemplos, 1):
            linha = {"pessoa": pessoa, "gravacao": str(ordem),
                     "sessao": "" if x.get("sessao") is None else x["sessao"]}
            linha.update(sistema_da_gravacao(x.get("condicoes")))
            linha.update(aparelho_da_gravacao(x.get("condicoes")))
            saida.append(linha)
    return saida


def gravar_sistema_do_aparelho_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DO_SISTEMA, diretorio, ARQUIVO_DO_SISTEMA)


# Fidelidade da coleta: tentativas, motivos das regravações e tomadas não guardadas, por pessoa,
# sessão e frase. O pré-registro (campo 24) promete reportar por sessão quantas tentativas houve
# por frase e o motivo técnico de cada regravação, como medida de fidelidade.
ARQUIVO_DA_FIDELIDADE = "fidelidade_da_coleta.csv"
COLUNAS_DA_FIDELIDADE = (
    "pessoa", "sessao", "frase", "posicoes_gravadas", "posicoes_sem_contagem",
    "tentativas", "regravacoes",
    *("regravacoes_" + m for m in (
        "recusa_do_servidor", "falha_de_conexao", "sem_motivo_tecnico_registrado",
        "codigo_desconhecido")),
    "regravacoes_sem_motivo_no_registro", "tomadas_nao_guardadas",
    "tomadas_nao_guardadas_sem_gravacao_no_banco", "motivo")
MOTIVO_DAS_TOMADAS_ILEGIVEIS = "registro de tomadas não guardadas ilegível ({})"


def _contagem_do_sidecar(condicoes):
    """(tentativas ou None, [motivos] ou None) da gravação guardada."""
    try:
        n = int(condicoes.get("tentativas"))
    except (TypeError, ValueError):
        return None, None
    texto = condicoes.get("motivos_das_regravacoes")
    if texto is None:
        return n, None
    texto = str(texto)
    return n, ([] if texto == "nenhuma" else [m for m in texto.split(";") if m])


def _contagem_da_posicao(sidecar, registros):
    """(tentativas ou None, [motivos] ou None) de uma posição: a maior contagem entre a gravação
    guardada e os registros ligados a ela, e não a soma.
    """
    fontes = [sidecar] + [(r.get("tentativas"), r.get("motivos_das_regravacoes"))
                          for r in registros]
    conhecidas = [(t, m) for t, m in fontes if isinstance(t, int) and t >= 1]
    piso = 1 + len(registros) if registros else None
    if not conhecidas:
        return piso, None
    tentativas, motivos = max(conhecidas, key=lambda f: f[0])
    if piso is not None and piso > tentativas:
        tentativas = piso
    return tentativas, motivos


def _nome_do_arquivo(caminho):
    """Nome do arquivo sem as pastas, com `/` ou `\\` como separador; None
    quando não há caminho. A regra do nome-base é a de `io_store.nome_sem_pastas`."""
    if not caminho:
        return None
    from src import io_store
    return io_store.nome_sem_pastas(caminho)


def fidelidade_por_frase(config, pessoas):
    """Uma linha por (pessoa, sessão, frase), com as colunas de `COLUNAS_DA_FIDELIDADE`. Sem nome
    de arquivo, sem caminho, sem texto transcrito; a frase é o rótulo do banco (quem publica
    mascara o rótulo livre de participante).

    Pessoa cujo banco não pôde ser lido não some: sai numa linha sem sessão, com o tipo do erro
    em `motivo`.
    """
    from src import io_store
    from src.receptor import MOTIVO_FORA_DA_LISTA, MOTIVOS_DE_REGRAVACAO

    categorias = tuple(MOTIVOS_DE_REGRAVACAO) + (MOTIVO_FORA_DA_LISTA,)
    saida = []
    for pessoa in pessoas:
        try:
            exemplos = io_store.listar_exemplos(config, pessoa)
        except ValueError as erro:
            exemplos, motivo = [], MOTIVO_DO_BANCO_ILEGIVEL.format(type(erro).__name__)
        else:
            motivo = ""
        try:
            registros = io_store.listar_tomadas_nao_guardadas(config, pessoa)
        except ValueError as erro:
            registros = []
            motivo = "; ".join(filter(None, [motivo, MOTIVO_DAS_TOMADAS_ILEGIVEIS.format(
                type(erro).__name__)]))
        if motivo:
            saida.append(dict({c: "" for c in COLUNAS_DA_FIDELIDADE},
                              pessoa=pessoa, motivo=motivo))
            continue
        # O registro é ligado à gravação pelo nome do arquivo, que traz pessoa, sessão, frase e
        # repetição e é o mesmo em qualquer raiz; o caminho relativo muda quando o Drive é
        # baixado com outra pasta de cima, e a gravação e o registro podem ter entrado por
        # downloads diferentes.
        por_origem = {}
        for r in registros:
            por_origem.setdefault(_nome_do_arquivo(r.get("origem_drive_gravacao")),
                                  []).append(r)
        linhas = {}

        def _linha(sessao, frase):
            chave = (sessao, frase)
            if chave not in linhas:
                linhas[chave] = dict({c: 0 for c in COLUNAS_DA_FIDELIDADE},
                                     pessoa=pessoa, sessao=sessao, frase=frase,
                                     motivo="")
            return linhas[chave]

        ligadas = set()
        for x in exemplos:
            condicoes = x.get("condicoes") or {}
            origem = _nome_do_arquivo(condicoes.get("origem_drive_arquivo"))
            ligados = por_origem.get(origem, []) if origem else []
            if ligados:
                ligadas.add(origem)
            tentativas, motivos = _contagem_da_posicao(
                _contagem_do_sidecar(condicoes), ligados)
            l = _linha(x.get("sessao"), x["rotulo"])
            l["posicoes_gravadas"] += 1
            l["tomadas_nao_guardadas"] += len(ligados)
            if tentativas is None:
                l["posicoes_sem_contagem"] += 1
                continue
            l["tentativas"] += tentativas
            l["regravacoes"] += tentativas - 1
            explicadas = 0
            for m in (motivos or [])[:tentativas - 1]:
                categoria = m if m in categorias else MOTIVO_FORA_DA_LISTA
                l["regravacoes_" + categoria] += 1
                explicadas += 1
            l["regravacoes_sem_motivo_no_registro"] += tentativas - 1 - explicadas
        for origem, soltos in por_origem.items():
            if origem in ligadas:
                continue
            for r in soltos:
                _linha(r.get("sessao"), str(r.get("rotulo")))[
                    "tomadas_nao_guardadas_sem_gravacao_no_banco"] += 1
        for chave in sorted(linhas, key=lambda k: (
                not isinstance(k[0], int), k[0] if isinstance(k[0], int) else 0,
                str(k[1]))):
            saida.append(linhas[chave])
    return saida


def gravar_fidelidade_csv(linhas, diretorio):
    return _gravar_csv(linhas, COLUNAS_DA_FIDELIDADE, diretorio, ARQUIVO_DA_FIDELIDADE)
