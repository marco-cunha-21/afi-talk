"""Entre-pessoas igualado: o comparador da hipótese 1b (campos 15 e 22; Protocolo, seção 6).

Para cada participante avaliado, o classificador é treinado com gravações de treino dos
outros participantes do grupo com AFI, na mesma quantidade, por frase e por sessão de
treino, que o Personalizado dele teve. São vinte sorteios (`h1b_igualado_sorteios`), com
semente derivada da semente do estudo; o acerto em cada gravação de teste é a média dos
vinte, calculada pelo programa de análise.

  - em cada sorteio e sessão de treino sorteia-se uma ordem dos doadores, e cada frase
    recebe uma gravação de cada um dos primeiros doadores dessa ordem que a têm, até a
    quantidade igualada; faltando doadores, segundas gravações, na mesma ordem, sem
    reposição (`sortear_equilibrado`);
  - se, numa frase e sessão, os doadores têm menos gravações do que o Personalizado usou,
    os dois lados passam à quantidade dos doadores, mesmo que seja zero: o Personalizado da
    1b é treinado de novo com essa quantidade, em vinte sorteios pareados com os do igualado
    (`sortear_personalizado_reduzido`). Nenhuma frase sai da 1b por falta de doadores;
  - a configuração é escolhida só com gravações dos doadores, deixando um doador de fora de
    cada vez, na quantidade igualada (`escolher_configuracao_igualada`);
  - `rodadas_do_alvo` devolve a rodada principal e as do jackknife: em cada uma, o
    Entre-pessoas é refeito sem um participante elegível k, que não doa gravações nem entra
    na escolha da configuração (campo 18). Cada rodada traz os vinte sorteios, o
    Personalizado reduzido, quando houver, e o Entre-pessoas completo sem k.

O módulo recebe as representações já extraídas; não lê áudio.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

CHAVES_CONGELADAS = (Path(__file__).resolve().parent.parent / "analise"
                     / "chaves.json")

# Rótulo das linhas de cada rodada. A rodada principal tem `sem` vazio (todos os outros
# participantes podem doar gravações); as do jackknife têm o código do participante deixado de
# fora.
SEM_NINGUEM = ""


def parametros_congelados(caminho=CHAVES_CONGELADAS):
    """K, semente, regra de contagem, sorteio e falta de doadores do igualado, lidos das chaves
    congeladas (pré-registro, campos 15 e 22; anexo, seção 6).

    O valor vem do arquivo congelado, não de cópia: se a chave mudar, o sorteio muda junto e o
    hash das chaves acusa. Valor fora do que este módulo implementa é recusado.
    """
    with open(caminho, encoding="utf-8") as f:
        chaves = json.load(f)
    k = chaves["h1b_igualado_sorteios"]
    semente = chaves["h1b_igualado_semente"]
    regra = chaves["h1b_igualado_contagem"]
    faltante = chaves["h1b_igualado_faltante"]
    configuracao = chaves["h1b_igualado_configuracao"]
    sorteio = chaves["h1b_igualado_sorteio"]
    if chaves["h1b_igualado_minimo_por_celula"] != MINIMO_REGISTRADO:
        raise ValueError("h1b_igualado_minimo_por_celula desconhecido: {!r}".format(
            chaves["h1b_igualado_minimo_por_celula"]))
    if faltante != FALTANTE_REGISTRADO:
        raise ValueError("h1b_igualado_faltante desconhecida: {!r}".format(faltante))
    if configuracao != CONFIGURACAO_REGISTRADA:
        raise ValueError("h1b_igualado_configuracao desconhecida: {!r}".format(configuracao))
    if sorteio != SORTEIO_REGISTRADO:
        raise ValueError("h1b_igualado_sorteio desconhecido: {!r}".format(sorteio))
    if not (isinstance(k, int) and not isinstance(k, bool) and k >= 1):
        raise ValueError("h1b_igualado_sorteios tem de ser inteiro >= 1; veio {!r}".format(k))
    if not (isinstance(semente, int) and not isinstance(semente, bool)):
        raise ValueError("h1b_igualado_semente tem de ser inteiro; veio {!r}".format(semente))
    if regra != "por_frase_e_sessao_igual_ao_personalizado":
        raise ValueError("h1b_igualado_contagem desconhecida: {!r}".format(regra))
    return {"K": k, "semente": semente, "contagem": regra, "faltante": faltante,
            "minimo_por_celula": 0, "configuracao": configuracao, "sorteio": sorteio}


MINIMO_REGISTRADO = "nenhum_os_dois_lados_ate_zero"
FALTANTE_REGISTRADO = "reduz_os_dois_ate_zero_sem_reposicao_pareado_por_sorteio"
CONFIGURACAO_REGISTRADA = (
    "saida_de_um_doador_por_vez_na_quantidade_igualada_com_o_sorteio_registrado")
SORTEIO_REGISTRADO = "mesmos_doadores_por_sessao_permutacao_por_sorteio_e_sessao"


def _inteiro_do_texto(texto):
    """Os primeiros 8 bytes do sha256 do texto em UTF-8, como inteiro."""
    return int.from_bytes(hashlib.sha256(str(texto).encode("utf-8")).digest()[:8], "big")


def semente_do_sorteio(semente_base, alvo, sem=SEM_NINGUEM):
    """A semente dos K sorteios de um alvo numa rodada.

    `SeedSequence([semente_base, hash(alvo), hash("sem:" + sem)])`: determinística, independente
    da ordem dos participantes no lote e do formato do código, e diferente para cada rodada do
    jackknife. Devolve a lista de entropia, que vai para o resultado (auditoria).
    """
    return [int(semente_base), _inteiro_do_texto(alvo),
            _inteiro_do_texto("sem:" + (sem or SEM_NINGUEM))]


def contagem_do_alvo(rotulos, sessoes):
    """`Counter({(frase, sessao): n})` das gravações de treino do Personalizado do alvo.

    `rotulos` e `sessoes` são os das gravações de treino que o Personalizado usou, na mesma
    ordem. Gravação sem sessão é recusada: a contagem é por sessão.
    """
    rotulos, sessoes = list(rotulos), list(sessoes)
    if len(rotulos) != len(sessoes):
        raise ValueError("rótulos ({}) e sessões ({}) do treino do alvo têm tamanhos "
                         "diferentes".format(len(rotulos), len(sessoes)))
    if not rotulos:
        raise ValueError("o treino do alvo está vazio; não há o que igualar")
    conta = Counter()
    for r, s in zip(rotulos, sessoes):
        if s is None:
            raise ValueError("gravação de treino do alvo sem sessão: a contagem do "
                             "igualado é por frase e por sessão")
        conta[(str(r), int(s))] += 1
    return conta


def _candidatos_por_celula(pool, alvo, sem):
    """{(frase, sessão): [índices do pool]} sem o alvo e sem `sem`, ordenados por (pessoa,
    arquivo): a ordem do pool não importa.
    """
    proibidos = {str(alvo)} | ({str(sem)} if sem else set())
    candidatos = {}
    for i, g in enumerate(pool):
        if str(g["pessoa"]) in proibidos:
            continue
        chave = (str(g["frase"]), int(g["sessao"]))
        candidatos.setdefault(chave, []).append(i)
    for chave in candidatos:
        candidatos[chave].sort(key=lambda i: (str(pool[i]["pessoa"]), str(pool[i]["arquivo"])))
    return candidatos


SEMENTE_DO_PERSONALIZADO_REDUZIDO = "personalizado_reduzido"
SEMENTE_DA_CONFIGURACAO = "configuracao:"


def celulas_da_rodada(contagem, pool, alvo, sem=SEM_NINGUEM):
    """O que cada célula (frase, sessão) usa numa rodada.

    Não há mínimo por célula: na falta de doadores, os dois lados usam a quantidade dos
    doadores, mesmo que seja zero, e nenhuma frase sai da 1b (campo 22).
    """
    candidatos = _candidatos_por_celula(pool, alvo, sem)
    saida = []
    for (frase, sessao), n in sorted(contagem.items()):
        n = int(n)
        tem = len(candidatos.get((frase, sessao), []))
        usadas = min(n, tem)
        saida.append({"frase": str(frase), "sessao": int(sessao), "personalizado": n,
                      "disponiveis": int(tem), "usadas": int(usadas),
                      "reduzidas": int(n - usadas)})
    return saida


def contagem_usada(celulas):
    """`Counter({(frase, sessao): usadas})` das células com pelo menos uma gravação."""
    return Counter({(c["frase"], int(c["sessao"])): int(c["usadas"])
                    for c in celulas if int(c["usadas"]) > 0})


def _doadores_por_celula(pool, alvo, sem):
    """{(frase, sessão): {doador: [índices do pool em ordem de arquivo]}} e a lista dos doadores em
    ordem de código, sem o alvo e sem `sem`.
    """
    proibidos = {str(alvo)} | ({str(sem)} if sem else set())
    por_celula, doadores = {}, set()
    for i, g in enumerate(pool):
        p = str(g["pessoa"])
        if p in proibidos:
            continue
        doadores.add(p)
        chave = (str(g["frase"]), int(g["sessao"]))
        por_celula.setdefault(chave, {}).setdefault(p, []).append(i)
    for chave in por_celula:
        for p in por_celula[chave]:
            por_celula[chave][p].sort(key=lambda i: str(pool[i]["arquivo"]))
    return por_celula, sorted(doadores)


def um_sorteio_equilibrado(contagem, por_celula, doadores, rng):
    """Um sorteio do igualado pelo esquema registrado (anexo, seção 6)."""
    escolhidos = []
    sessoes = sorted({int(s) for (_f, s) in contagem})
    for sessao in sessoes:
        ordem = [doadores[j] for j in rng.permutation(len(doadores))]
        for frase in sorted(f for (f, s) in contagem if int(s) == sessao):
            n = int(contagem[(frase, sessao)])
            celula = por_celula.get((frase, sessao), {})
            filas = []
            for d in ordem:
                gravacoes = celula.get(d)
                if gravacoes:
                    filas.append([gravacoes[j] for j in rng.permutation(len(gravacoes))])
            tomadas, rodada = [], 0
            while len(tomadas) < n and any(len(f) > rodada for f in filas):
                for fila in filas:
                    if len(tomadas) >= n:
                        break
                    if len(fila) > rodada:
                        tomadas.append(int(fila[rodada]))
                rodada += 1
            escolhidos.extend(tomadas)
    return escolhidos


def sortear_equilibrado(contagem, pool, K, semente_base, alvo, sem=SEM_NINGUEM,
                        entropia=None):
    """Os K sorteios registrados do igualado (campo 15 e anexo, seção 6).

    Um único `default_rng` por alvo e rodada, com `SeedSequence([semente_base, h(alvo), h("sem:"
    + k)])` (ou a `entropia` dada, nas dobras da escolha da configuração), e os K sorteios saem
    em sequência dele. Em cada célula, a quantidade é a do Personalizado ou, se os doadores
    tiverem menos gravações, a deles (até zero; `celulas_da_rodada`). Devolve (sorteios,
    entropia).
    """
    if not (isinstance(K, int) and K >= 1):
        raise ValueError("K tem de ser inteiro >= 1; veio {!r}".format(K))
    por_celula, doadores = _doadores_por_celula(pool, alvo, sem)
    if entropia is None:
        entropia = semente_do_sorteio(semente_base, alvo, sem)
    rng = np.random.default_rng(np.random.SeedSequence(entropia))
    if not doadores:
        return [[] for _ in range(K)], entropia
    return ([um_sorteio_equilibrado(contagem, por_celula, doadores, rng)
             for _ in range(K)], entropia)


def semente_do_personalizado_reduzido(semente_base, alvo, sem=SEM_NINGUEM):
    """A entropia do sorteio das gravações do próprio alvo que o Personalizado reduzido usa numa
    rodada: a do igualado mais o hash de "personalizado_reduzido" (fluxo separado: o sorteio do
    igualado não muda).
    """
    return semente_do_sorteio(semente_base, alvo, sem) + [
        _inteiro_do_texto(SEMENTE_DO_PERSONALIZADO_REDUZIDO)]


def sortear_personalizado_reduzido(celulas, celulas_do_treino, K, semente_base, alvo,
                                   sem=SEM_NINGUEM):
    """K sorteios das gravações de treino do alvo para o Personalizado reduzido.

    `celulas` vem de `celulas_da_rodada`; `celulas_do_treino` é a lista [(frase, sessão)] de
    cada gravação de treino do Personalizado, na ordem das linhas da matriz de treino dele. Em
    cada célula com `reduzidas` > 0 o sorteio leva `usadas` gravações distintas do alvo naquela
    célula; nas outras células, todas. Sem célula reduzida na rodada, devolve (None, None): o
    Personalizado da comparação é o completo. Devolve (sorteios, entropia), com `sorteios` uma
    lista de K listas de posições na matriz de treino.
    """
    if not (isinstance(K, int) and K >= 1):
        raise ValueError("K tem de ser inteiro >= 1; veio {!r}".format(K))
    if not any(int(c["reduzidas"]) > 0 for c in celulas):
        return None, None
    linhas = {}
    for i, (f, s) in enumerate(celulas_do_treino):
        linhas.setdefault((str(f), int(s)), []).append(i)
    for c in celulas:
        tem = len(linhas.get((c["frase"], int(c["sessao"])), []))
        if tem != int(c["personalizado"]):
            raise ValueError(
                "o treino do Personalizado de {} tem {} gravação(ões) da frase {!r} na "
                "sessão {}, e a contagem diz {}".format(alvo, tem, c["frase"], c["sessao"],
                                                        c["personalizado"]))
    entropia = semente_do_personalizado_reduzido(semente_base, alvo, sem)
    rng = np.random.default_rng(np.random.SeedSequence(entropia))
    sorteios = []
    for _ in range(K):
        escolhidos = []
        for c in sorted(celulas, key=lambda c: (c["frase"], int(c["sessao"]))):
            disponiveis = linhas.get((c["frase"], int(c["sessao"])), [])
            if int(c["reduzidas"]) > 0:
                if int(c["usadas"]) > 0:
                    escolhidos.extend(int(disponiveis[j]) for j in rng.choice(
                        len(disponiveis), size=int(c["usadas"]), replace=False))
            else:
                escolhidos.extend(int(i) for i in disponiveis)
        sorteios.append(sorted(escolhidos))
    return sorteios, entropia


def escolher_configuracao(config_usado, X_por_camada, rotulos, pessoas, checkpoint,
                          padrao, treino_da_dobra=None):
    """A configuração do Entre-pessoas escolhida só com as pessoas dadas.

    Repete a seleção do Entre-pessoas (`pipeline.avaliar_a_grade`): para cada configuração
    (camada × classificador) da grade fixa, deixa uma pessoa de fora por vez
    (`evaluate.avaliar_entre_os_outros`) e fica com a de melhor nota pela mesma ordem de
    desempate (`selecao.chave_de_ordenacao_na_grade`). Serve ao jackknife: o participante deixado de fora não pode escolher a
    configuração.
    """
    from src import evaluate, selecao
    from src.classifier import criar_classificadores

    distintas = sorted(set(str(p) for p in pessoas))
    if len(distintas) < 2:
        return (int(padrao[0]), str(padrao[1]),
                "configuração padrão (primeiro ponto da lista): com {} pessoa(s) "
                "doadora(s) a seleção sem o alvo não roda".format(len(distintas)))
    grade = selecao.grade_do_config(config_usado)
    classificadores = criar_classificadores(config_usado)
    agregacao = ((config_usado.get("condicoes") or {})
                 .get("agregacao_da_selecao_entre_pessoas", "agrupada"))
    combinacoes = sorted(selecao.combinacoes_da_grade(grade, checkpoint))
    linhas = []
    for camada, nome in combinacoes:
        if camada not in X_por_camada or nome not in classificadores:
            continue
        base = {"condicao": "entre_pessoas", "checkpoint": checkpoint,
                "camada": camada, "classificador": nome}
        try:
            r = evaluate.avaliar_entre_os_outros(
                classificadores[nome], X_por_camada[camada], rotulos, pessoas,
                agregacao=agregacao, treino_da_dobra=treino_da_dobra)
        except ValueError as erro:
            linhas.append(dict(base, status="nao_aplicavel", motivo=str(erro)))
            continue
        linhas.append(dict(base, status="ok", uar=r["uar"], acuracia=r["acuracia"],
                           top3=r["top3"]))
    validas = [l for l in linhas if l["status"] == "ok"]
    if not validas:
        # como com um doador só (campo 15): sem nota de seleção, vale a primeira da lista
        return (int(padrao[0]), str(padrao[1]),
                "configuração padrão (primeiro ponto da lista): nenhuma configuração pôde "
                "ser avaliada deixando um doador de fora por vez com as pessoas {}".format(
                    distintas))
    melhor = sorted(validas, key=selecao.chave_de_ordenacao_na_grade(grade))[0]
    return (int(melhor["camada"]), str(melhor["classificador"]),
            "selecionada sem o alvo e sem o participante deixado de fora "
            "({} pessoas doadoras)".format(len(distintas)))


def escolher_configuracao_igualada(config_usado, X_pool_por_camada, pool, usada, alvo,
                                   sem, checkpoint, padrao, semente_base):
    """A configuração do igualado, escolhida com a quantidade de dados do Personalizado.

    Se os outros doadores da dobra têm menos gravações numa célula, a dobra usa as que existem.
    O sorteio de cada dobra tem semente própria, registrada: semente_do_sorteio(semente_base,
    alvo, sem) + [hash("configuracao:" + doador)]. O mesmo treino da dobra serve a todas as
    configurações da grade.
    """
    proibidos = {str(alvo)} | ({str(sem)} if sem else set())
    dentro = [i for i, g in enumerate(pool) if str(g["pessoa"]) not in proibidos]
    sub = [pool[i] for i in dentro]
    pessoas = [str(g["pessoa"]) for g in sub]
    rotulos = [str(g["frase"]) for g in sub]
    distintas = sorted(set(pessoas))
    if len(distintas) < 2:
        camada, nome, origem = escolher_configuracao(
            config_usado, {c: X[dentro] for c, X in X_pool_por_camada.items()},
            rotulos, pessoas, checkpoint, padrao)
        return camada, nome, origem, []
    treino_da_dobra, dobras = {}, []
    for fora in distintas:
        entropia = semente_do_sorteio(semente_base, alvo, sem) + [
            _inteiro_do_texto(SEMENTE_DA_CONFIGURACAO + fora)]
        (escolhidos,), _e = sortear_equilibrado(usada, sub, 1, semente_base, alvo, fora,
                                                entropia=entropia)
        treino_da_dobra[fora] = sorted(escolhidos)
        dobras.append({"fora": fora, "semente": entropia, "n_treino": len(escolhidos)})
    camada, nome, origem = escolher_configuracao(
        config_usado, {c: X[dentro] for c, X in X_pool_por_camada.items()},
        rotulos, pessoas, checkpoint, padrao, treino_da_dobra=treino_da_dobra)
    if origem.startswith("configuração padrão"):
        return camada, nome, origem, dobras
    return (camada, nome,
            "selecionada com a quantidade de treino do Personalizado, sem o alvo{} "
            "({} pessoas doadoras)".format(
                " e sem o participante deixado de fora" if sem else "", len(distintas)),
            dobras)


def avaliar_sorteios(classificador, X_pool, pool, sorteios, X_teste, y_teste):
    """Treina e avalia o igualado em cada sorteio; devolve a lista de K resultados.

    Cada resultado traz `acertos` (1, 0 ou 1/t por gravação de teste, pela regra de empate do
    estudo), `empatadas_no_topo`, `verdadeiros` (a frase pedida em cada tentativa), `doadoras`
    [(pessoa, arquivo)] e `doadoras_celulas` [(frase, sessão)] para auditoria.
    """
    from src import evaluate

    saida = []
    for indices in sorteios:
        r = evaluate.avaliar_treino_teste(
            classificador, X_pool[indices], [str(pool[i]["frase"]) for i in indices],
            X_teste, y_teste)
        saida.append({"acertos": [float(a) for a in r["acertos"]],
                      "empatadas_no_topo": r["empatadas_no_topo"],
                      "verdadeiros": list(r["verdadeiros"]),
                      "classes": list(r["classes"]),
                      "n": r["n"],
                      "doadoras": [[str(pool[i]["pessoa"]), str(pool[i]["arquivo"])]
                                   for i in indices],
                      # frase e sessão de cada gravação doada, na mesma ordem: a análise confere
                      # a contagem por célula
                      "doadoras_celulas": [[str(pool[i]["frase"]), int(pool[i]["sessao"])]
                                           for i in indices]})
    return saida


def avaliar_personalizado_reduzido(personalizado, sorteios, X_teste, y_teste):
    """Treina e avalia o Personalizado reduzido em cada sorteio (K resultados).

    `personalizado` = {"modelo": o classificador do Personalizado (molde: é clonado e
    retreinado), "X_treino", "y_treino", "arquivos", "celulas"} com as linhas da matriz de
    treino dele; `X_teste` é a matriz de teste na camada do Personalizado. Cada resultado traz
    `treino_usado` [[arquivo, frase, sessão]] para auditoria.
    """
    from src import evaluate

    saida = []
    X = np.asarray(personalizado["X_treino"])
    y = [str(v) for v in personalizado["y_treino"]]
    for indices in sorteios:
        r = evaluate.avaliar_treino_teste(personalizado["modelo"], X[indices],
                                          [y[i] for i in indices], X_teste, y_teste)
        saida.append({"acertos": [float(a) for a in r["acertos"]],
                      "empatadas_no_topo": r["empatadas_no_topo"],
                      "verdadeiros": list(r["verdadeiros"]),
                      "classes": list(r["classes"]), "n": r["n"],
                      "treino_usado": [[str(personalizado["arquivos"][i]),
                                        str(personalizado["celulas"][i][0]),
                                        int(personalizado["celulas"][i][1])]
                                       for i in indices]})
    return saida


# O único motivo registrado para o igualado de um participante ficar indisponível (campo 15:
# "with no donor, the Matched and the full cross-speaker systems are unavailable"; campo 20,
# "draw or jackknife round without a classifier"). A avaliação só converte esta exceção em
# "indisponível"; qualquer outro erro para a avaliação.
MOTIVO_REGISTRADO_SEM_DOADOR = "sem_doador_na_rodada"


class SemDoadorNaRodada(ValueError):
    """Rodada (principal ou do jackknife) sem nenhum doador: o motivo registrado."""


def rodadas_do_alvo(config_usado, alvo, contagem, pool, X_pool_por_camada,
                    X_teste_por_camada, y_teste, configuracao_do_completo, checkpoint,
                    padrao, K, semente_base, outros, personalizado=None,
                    com_completo=True, configuracao_fixa=None):
    """A rodada principal e as do jackknife para um alvo."""
    from src import evaluate
    from src.classifier import criar_classificadores

    classificadores = criar_classificadores(config_usado)
    rotulos_pool = np.asarray([str(g["frase"]) for g in pool], dtype=object)
    pessoas_pool = np.asarray([str(g["pessoa"]) for g in pool], dtype=object)
    rodadas = []
    for sem in [SEM_NINGUEM] + [str(k) for k in sorted(outros)]:
        doadores = {str(g["pessoa"]) for g in pool} - {str(alvo), str(sem)}
        if not doadores:
            raise SemDoadorNaRodada("sem doador na rodada {}: o Entre-pessoas fica indisponível "
                             "para {} (campo 15)".format(sem or "principal", alvo))
        celulas = celulas_da_rodada(contagem, pool, alvo, sem)
        usada = contagem_usada(celulas)
        if configuracao_fixa is not None:
            camada, nome = int(configuracao_fixa[0]), str(configuracao_fixa[1])
            origem = ("configuração padrão para todos, sem escolha (pré-registro, "
                      "campo 23, item 4)")
            dobras = None
        else:
            camada, nome, origem, dobras = escolher_configuracao_igualada(
                config_usado, X_pool_por_camada, pool, usada, alvo, sem, checkpoint,
                padrao, semente_base)
        if nome not in classificadores:
            raise ValueError("o classificador {!r} não está ativo no config da "
                             "varredura".format(nome))
        if camada not in X_pool_por_camada or camada not in X_teste_por_camada:
            raise ValueError("a camada {} não foi extraída para o igualado".format(camada))
        sorteios, entropia = sortear_equilibrado(contagem, pool, K, semente_base, alvo, sem)
        resultados = avaliar_sorteios(classificadores[nome], X_pool_por_camada[camada],
                                      pool, sorteios, X_teste_por_camada[camada], y_teste)
        reduzido = None
        indices_p, entropia_p = sortear_personalizado_reduzido(
            celulas, (personalizado or {}).get("celulas", [
                (c["frase"], c["sessao"]) for c in celulas
                for _ in range(int(c["personalizado"]))]),
            K, semente_base, alvo, sem)
        if indices_p is not None:
            if personalizado is None:
                raise ValueError(
                    "na rodada sem {!r} faltam gravações dos outros participantes, e o "
                    "Personalizado do alvo não foi passado para ser reduzido na mesma "
                    "quantidade".format(sem))
            reduzido = {"semente": entropia_p, "sorteios": avaliar_personalizado_reduzido(
                personalizado, indices_p, personalizado["X_teste"], y_teste)}
        completo = None
        if not com_completo:
            camada_c, nome_c = configuracao_do_completo
            origem_c = "não calculado (com_completo=False; verificação dos dois métodos)"
        elif sem == SEM_NINGUEM:
            camada_c, nome_c = configuracao_do_completo
            origem_c = "a do Entre-pessoas completo deste alvo (varredura sem o alvo)"
        else:
            dentro = pessoas_pool != sem
            camada_c, nome_c, origem_c = escolher_configuracao(
                config_usado,
                {c: X[dentro] for c, X in X_pool_por_camada.items()},
                list(rotulos_pool[dentro]), list(pessoas_pool[dentro]), checkpoint,
                padrao)
            if nome_c not in classificadores or camada_c not in X_pool_por_camada:
                raise ValueError("a configuração do completo sem {!r} não está "
                                 "disponível".format(sem))
            r = evaluate.avaliar_treino_teste(
                classificadores[nome_c], X_pool_por_camada[camada_c][dentro],
                list(rotulos_pool[dentro]), X_teste_por_camada[camada_c], y_teste)
            completo = {"acertos": [float(a) for a in r["acertos"]],
                        "empatadas_no_topo": r["empatadas_no_topo"],
                        "verdadeiros": list(r["verdadeiros"]),
                        "classes": list(r["classes"]), "n": r["n"]}
        rodadas.append({
            "sem": sem, "configuracao": {"camada": camada, "classificador": nome},
            "origem_da_configuracao": origem, "selecao_da_configuracao": dobras,
            "semente": entropia,
            "celulas_reduzidas": [c for c in celulas if c["reduzidas"] > 0],
            "sorteios": resultados, "personalizado_reduzido": reduzido,
            "configuracao_do_completo": {"camada": int(camada_c),
                                         "classificador": str(nome_c)},
            "origem_da_configuracao_do_completo": origem_c,
            "completo": completo})
    return rodadas
