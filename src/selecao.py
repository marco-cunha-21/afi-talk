"""Seleção de configuração entre as quatro registradas (campo 15).

Lê e valida a lista de `condicoes.grade_fixa` do config.yaml (camada 12 com um vizinho mais
próximo; camada 12 com regressão logística; camada 18 com um vizinho; camada 18 com
regressão logística), confere se cada frase tem pelo menos duas gravações válidas em cada
sessão de treino e ordena as configurações: maior UAR das previsões das duas rodadas entre
as sessões 1 e 2; no empate, acurácia, depois acerto entre as três frases de maior nota,
depois a ordem da lista (`chave_de_ordenacao_na_grade`). Sem as duas gravações por frase e
sessão, vale a primeira configuração da lista, com o motivo. Com um doador só, ou sem
configuração do Entre-pessoas que se possa avaliar, também vale a primeira da lista.

A execução da seleção (extração, rodadas e `varredura.json`) fica em `src/pipeline.py`. A nota
da seleção não é relatada como desempenho.
"""
from collections import Counter


from src.classifier import criar_classificadores

# Piso de pontos quando o config não traz `minimo_de_pontos`. A grade registrada tem quatro
# pontos (campo 15) e o config.yaml fixa o piso em 4; com mais de dez, a grade volta a ser uma
# busca ampla com outro nome.
MINIMO_DE_PONTOS = 5
MAXIMO_DE_PONTOS = 10

# O critério fica numa chave explícita para que trocá-lo não exija procurar no código. A
# seleção ordena pela UAR, com a acurácia como desempate.
CRITERIOS = ("uar",)

CAMPOS_DO_PONTO = ("nome", "camada", "classificador")


# ----------------------------------------------------------------------------
# A grade: leitura e validação
# ----------------------------------------------------------------------------
def grade_do_config(config):
    """Lê e valida a grade fixa do `config.yaml`.

    Devolve a lista de pontos validados, na ordem declarada, cada um com `posicao`, `nome`,
    `camada`, `classificador` e `checkpoint`. Levanta `ValueError` para grade desligada ou
    ausente (a configuração é sempre escolhida na lista), sem pontos, fora de 5 a 10 pontos (ou
    do piso configurado), com ponto incompleto, repetido, com classificador inativo ou com
    checkpoint desconhecido.
    """
    bloco = ((config.get("condicoes") or {}).get("grade_fixa") or {})
    if bloco.get("ativa") is not True:
        raise ValueError(
            "condicoes.grade_fixa.ativa precisa ser true: a configuração é escolhida só "
            "entre as da lista registrada (campo 15); veio {!r}.".format(bloco.get("ativa")))

    criterio = bloco.get("criterio")
    if criterio not in CRITERIOS:
        raise ValueError(
            "condicoes.grade_fixa.criterio precisa ser um de {}; veio {!r}. A "
            "nota da configuração é a UAR.".format(
                list(CRITERIOS), criterio
            )
        )

    minimo = bloco.get("minimo_por_frase_na_sessao")
    if not isinstance(minimo, int) or isinstance(minimo, bool) or minimo < 1:
        raise ValueError(
            "condicoes.grade_fixa.minimo_por_frase_na_sessao precisa ser um "
            "inteiro >= 1 (o valor proposto é 2); veio {!r}.".format(minimo)
        )

    # A grade pode vir de uma segunda lista nomeada, e o piso de pontos pode ser configurado.
    # Sem essas chaves, vale a lista `pontos` com piso de 5.
    lista = bloco.get("usar", "pontos")
    if lista not in ("pontos", "pontos_em_verificacao"):
        raise ValueError(
            "condicoes.grade_fixa.usar precisa ser \"pontos\" ou "
            "\"pontos_em_verificacao\"; veio {!r}.".format(lista))
    piso = bloco.get("minimo_de_pontos", MINIMO_DE_PONTOS)
    if not isinstance(piso, int) or isinstance(piso, bool) or not 1 <= piso <= MAXIMO_DE_PONTOS:
        raise ValueError(
            "condicoes.grade_fixa.minimo_de_pontos precisa ser inteiro de 1 a {}; "
            "veio {!r}.".format(MAXIMO_DE_PONTOS, piso))
    pontos = bloco.get(lista)
    if not isinstance(pontos, list):
        raise ValueError(
            "condicoes.grade_fixa.{} precisa ser uma lista de configurações; "
            "veio {!r}.".format(lista, type(pontos).__name__)
        )
    if not (piso <= len(pontos) <= MAXIMO_DE_PONTOS):
        raise ValueError(
            "A grade fixa precisa ter de {} a {} configurações (o piso é "
            "`minimo_de_pontos`); há {}. Grade maior volta a ser "
            "busca ampla com outro nome.".format(
                piso, MAXIMO_DE_PONTOS, len(pontos)
            )
        )

    ativos = set(criar_classificadores(config))
    vistos = set()
    validados = []
    for posicao, ponto in enumerate(pontos):
        if not isinstance(ponto, dict):
            raise ValueError(
                "O ponto {} da grade não é um mapa com {}; veio {!r}.".format(
                    posicao, list(CAMPOS_DO_PONTO), ponto
                )
            )
        faltando = [campo for campo in CAMPOS_DO_PONTO if campo not in ponto]
        if faltando:
            raise ValueError(
                "O ponto {} da grade não declara {}. Cada configuração da grade "
                "precisa de nome, camada e classificador.".format(posicao, faltando)
            )
        camada = ponto["camada"]
        if not isinstance(camada, int) or isinstance(camada, bool) or camada < 0:
            raise ValueError(
                "O ponto {!r} da grade declara camada {!r}; a camada é um índice "
                "inteiro >= 0.".format(ponto["nome"], camada)
            )
        nome_clf = ponto["classificador"]
        if nome_clf not in ativos:
            raise ValueError(
                "O ponto {!r} da grade pede o classificador {!r}, que não está "
                "ativo no config.yaml (ativos: {}). Grade que aponta para "
                "classificador desligado é seleção que não roda.".format(
                    ponto["nome"], nome_clf, sorted(ativos)
                )
            )
        checkpoint = ponto.get("checkpoint")
        chave = (checkpoint, camada, nome_clf)
        if chave in vistos:
            raise ValueError(
                "A grade repete a configuração (checkpoint={!r}, camada={}, "
                "classificador={!r}) no ponto {!r}. Ponto repetido gasta orçamento "
                "de busca sem acrescentar configuração.".format(
                    checkpoint, camada, nome_clf, ponto["nome"]
                )
            )
        vistos.add(chave)
        validados.append(
            {
                "posicao": posicao,
                "nome": str(ponto["nome"]),
                "camada": camada,
                "classificador": nome_clf,
                "checkpoint": checkpoint,
            }
        )

    nomes = Counter(p["nome"] for p in validados)
    repetidos = sorted(n for n, q in nomes.items() if q > 1)
    if repetidos:
        raise ValueError(
            "A grade usa o mesmo nome em mais de um ponto: {}. O nome é como o "
            "relatório identifica a vencedora, repetido, ele deixa de "
            "identificar.".format(repetidos)
        )

    # Com mais de um checkpoint ativo, um ponto sem checkpoint valeria para todos, e a grade
    # declarada multiplicaria de tamanho sem que ninguém o tivesse fixado.
    checkpoints = config["embeddings"]["checkpoints"]
    if len(checkpoints) > 1 and any(p["checkpoint"] is None for p in validados):
        raise ValueError(
            "Há {} checkpoints ativos e pontos da grade sem `checkpoint`. Com "
            "mais de um checkpoint, cada ponto precisa dizer a qual pertence, "
            "senão a grade de {} pontos vira uma busca de {} sem ninguém ter "
            "fixado esse tamanho.".format(
                len(checkpoints), len(validados), len(validados) * len(checkpoints)
            )
        )
    conhecidos = set(checkpoints)
    for ponto in validados:
        if ponto["checkpoint"] is not None and ponto["checkpoint"] not in conhecidos:
            raise ValueError(
                "O ponto {!r} da grade aponta para o checkpoint {!r}, que não "
                "está em embeddings.checkpoints ({}).".format(
                    ponto["nome"], ponto["checkpoint"], sorted(conhecidos)
                )
            )
    return validados


def lista_como_texto(config):
    """A grade do config no formato da chave congelada `grade_de_configuracoes`.

    Devolve "camada:classificador" de cada ponto, na ordem da grade, separados por vírgula. A
    ordem entra no texto porque é ela que desempata e que define a configuração padrão (a
    primeira).
    """
    grade = grade_do_config(config)
    return ",".join(
        "{}:{}".format(ponto["camada"], ponto["classificador"]) for ponto in grade
    )


def minimo_do_config(config):
    """Mínimo de gravações válidas por frase exigido em cada sessão de treino.

    Devolve o valor de `condicoes.grade_fixa.minimo_por_frase_na_sessao`, ou `None` se a chave
    não existir. O valor é uma convenção para decidir se há dado suficiente para selecionar; não
    garante que a seleção seja estável.
    """
    bloco = ((config.get("condicoes") or {}).get("grade_fixa") or {})
    return bloco.get("minimo_por_frase_na_sessao")


def ponto_da_grade(grade, camada, classificador, checkpoint=None):
    """O ponto da grade que corresponde a essa combinação, ou `None`."""
    for ponto in grade:
        if ponto["camada"] != camada or ponto["classificador"] != classificador:
            continue
        if ponto["checkpoint"] is not None and ponto["checkpoint"] != checkpoint:
            continue
        return ponto
    return None


def combinacoes_da_grade(grade, checkpoint):
    """Os pares (camada, classificador) que a grade autoriza neste checkpoint."""
    return {
        (ponto["camada"], ponto["classificador"])
        for ponto in grade
        if ponto["checkpoint"] is None or ponto["checkpoint"] == checkpoint
    }


def chave_de_ordenacao_na_grade(grade):
    """Chave de ordenação das linhas da seleção, melhor primeiro.

    Linha da grade antes de linha fora dela; com nota antes de sem nota; maior UAR; no empate,
    maior acurácia, depois maior top-3, depois a ordem declarada da lista. A UAR e a acurácia
    de cada linha vêm de `evaluate._resultado`, calculadas em frações exatas e arredondadas uma
    vez: a mesma UAR exata dá o mesmo número, e o empate vai para a acurácia (campo 15).
    """
    fora_da_grade = len(grade)

    def chave(linha):
        ponto = ponto_da_grade(
            grade,
            linha.get("camada"),
            linha.get("classificador"),
            linha.get("checkpoint"),
        )
        uar = linha.get("uar")
        acuracia = linha.get("acuracia")
        top3 = linha.get("top3")
        return (
            0 if ponto is not None else 1,
            0 if uar is not None else 1,
            -(uar if uar is not None else 0.0),
            -(acuracia if acuracia is not None else 0.0),
            -(top3 if top3 is not None else 0.0),
            ponto["posicao"] if ponto is not None else fora_da_grade,
            str(linha.get("checkpoint")),
            linha.get("camada") if linha.get("camada") is not None else 10**9,
            str(linha.get("classificador")),
        )

    return chave


# ----------------------------------------------------------------------------
# Cobertura mínima para selecionar
# ----------------------------------------------------------------------------
def cobertura_das_sessoes(rotulos, sessoes, minimo, frases=None):
    """Verifica se as duas sessões de treino têm gravações suficientes.

    Recebe o rótulo e a sessão de cada gravação válida de treino, na mesma ordem, e o mínimo por
    frase. O requisito é simétrico: cada frase precisa de `minimo` gravações em cada uma das
    duas sessões, porque a validação roda nos dois sentidos. Devolve um dicionário com
    `suficiente`, `motivo` (texto por extenso quando insuficiente, para registrar por que se
    usou a configuração padrão), `sessoes` e `faltantes`. Com `frases`, a frase da lista que não
    tem nenhuma gravação conta com zero (campo 21: ela continua no conjunto de respostas).
    Levanta `ValueError` se os dois vetores tiverem comprimentos diferentes.
    """
    rotulos = [str(r) for r in rotulos]
    sessoes = [str(s) for s in sessoes]
    if len(rotulos) != len(sessoes):
        raise ValueError(
            "Há {} rótulos para {} sessões, os dois vetores descrevem as mesmas "
            "gravações, na mesma ordem.".format(len(rotulos), len(sessoes))
        )
    distintas = sorted(set(sessoes))
    if len(distintas) != 2:
        return {
            "suficiente": False,
            "motivo": (
                "A seleção da grade fixa válida nos dois sentidos entre as duas "
                "sessões de treino; aqui há {} sessão(ões) ({}). Com um número "
                "diferente de 2 a regra escrita não se aplica, use a "
                "configuração padrão e registre.".format(len(distintas), distintas)
            ),
            "sessoes": distintas,
            "faltantes": [],
        }
    contagem = Counter(zip(rotulos, sessoes))
    faltantes = []
    for frase in sorted(set(rotulos) | {str(f) for f in (frases or ())}):
        for sessao in distintas:
            quantas = contagem[(frase, sessao)]
            if quantas < minimo:
                faltantes.append(
                    {"frase": frase, "sessao": sessao, "gravacoes": quantas}
                )
    if faltantes:
        resumo = ", ".join(
            "{} na sessão {} ({} gravação/ões)".format(
                f["frase"], f["sessao"], f["gravacoes"]
            )
            for f in faltantes[:5]
        )
        return {
            "suficiente": False,
            "motivo": (
                "Cobertura insuficiente para selecionar: a seleção exige {} "
                "gravações válidas de cada frase em cada sessão de treino, e {} "
                "par(es) frase×sessão ficaram abaixo ({}{}). Use a configuração "
                "padrão e registre o motivo.".format(
                    minimo,
                    len(faltantes),
                    resumo,
                    "…" if len(faltantes) > 5 else "",
                )
            ),
            "sessoes": distintas,
            "faltantes": faltantes,
        }
    return {
        "suficiente": True,
        "motivo": "",
        "sessoes": distintas,
        "faltantes": [],
    }


# ----------------------------------------------------------------------------
# Configuração padrão quando falta cobertura
# A padrão também roda para todos, como sensibilidade (`src/avaliacao_estudo.py`,
# `_personalizado_com_a_padrao`). "Válida" é a gravação que ficou no banco depois
# das exclusões das classes 1 e 2.

def conjunto_de_respostas(config, rotulos):
    """As frases entre as quais os sistemas respondem (campo 21).

    Com banco de frases registradas (`frases_alvo`), são todas elas, inclusive a frase sem
    gravação de treino válida ou sem nenhuma gravação válida; fora disso (banco de engenharia
    com rótulos sem frase no config), os rótulos do banco. Mesma condição da regra da
    configuração padrão abaixo.
    """
    registradas = {str(r) for r in (config.get("frases_alvo") or {})}
    do_banco = {str(r) for r in rotulos}
    if registradas and do_banco <= registradas:
        return sorted(registradas)
    return sorted(do_banco)


def regra_da_configuracao_padrao(config, rotulos, sessoes, indices_treino,
                                 condicoes_ativas=None):
    """Decide se o Personalizado do participante usa a configuração padrão.

    `rotulos` e `sessoes` são os vetores do banco do participante (uma posição por gravação
    válida) e `indices_treino` as posições do conjunto de treino. Devolve {aplicavel,
    usa_padrao, padrao, motivo, cobertura}: `aplicavel` é False, com o motivo, quando o
    Personalizado não está entre as condições ativas ou quando o banco não traz a sessão das
    gravações.
    """
    grade = grade_do_config(config)
    if condicoes_ativas is not None and "personalizado" not in condicoes_ativas:
        return {"aplicavel": False, "usa_padrao": False, "padrao": None,
                "motivo": "o Personalizado não está entre as condições ativas",
                "cobertura": None}
    padrao = dict(grade[0])
    if sessoes is None:
        return {"aplicavel": False, "usa_padrao": False, "padrao": padrao,
                "motivo": ("o banco não traz a sessão de cada gravação; a cobertura "
                           "por sessão de treino não pode ser conferida"),
                "cobertura": None}
    indices = [int(i) for i in indices_treino]
    # As frases registradas entram na conta quando o banco é de frases registradas: uma frase
    # sem nenhuma gravação de treino válida também tira a escolha da nota (campos 15 e 21).
    registradas = {str(r) for r in (config.get("frases_alvo") or {})}
    do_banco = {str(rotulos[i]) for i in indices}
    frases = sorted(registradas) if registradas and do_banco <= registradas else None
    cobertura = cobertura_das_sessoes([rotulos[i] for i in indices],
                                      [sessoes[i] for i in indices],
                                      minimo_do_config(config), frases=frases)
    return {"aplicavel": True, "usa_padrao": not cobertura["suficiente"],
            "padrao": padrao, "motivo": cobertura["motivo"], "cobertura": cobertura}


def linha_da_configuracao_padrao(linhas, regra, alvo, checkpoint, esquema):
    """A linha vencedora do Personalizado quando a regra manda usar a padrão.

    Usa a linha da varredura dessa configuração quando ela tem nota (status ok); sem nota (por
    exemplo, falta uma sessão de treino inteira e a validação entre sessões não roda), monta a
    linha só com a configuração e diz por quê. A nota não escolhe nada aqui: a configuração é
    a primeira da lista.
    """
    padrao = regra["padrao"]
    marca = {"selecao": "configuracao_padrao", "motivo_da_selecao": regra["motivo"],
             "faltantes_da_cobertura": (regra["cobertura"] or {}).get("faltantes", [])}
    for linha in linhas:
        if (linha.get("condicao") == "personalizado" and linha.get("status") == "ok"
                and linha.get("camada") == padrao["camada"]
                and linha.get("classificador") == padrao["classificador"]
                and (padrao["checkpoint"] is None
                     or linha.get("checkpoint") == padrao["checkpoint"])):
            return {**linha, **marca}
    return {"condicao": "personalizado", "alvo": alvo, "status": "ok",
            "checkpoint": padrao["checkpoint"] or checkpoint,
            "camada": padrao["camada"], "classificador": padrao["classificador"],
            "esquema": esquema, "uar": None, "acuracia": None, "top3": None,
            "taxa_de_empate": None, "n": 0,
            "sem_nota": ("a configuração padrão não tem nota de seleção nesta varredura "
                         "(a validação entre as sessões de treino não rodou); ela vale "
                         "pela regra, não pela nota"),
            **marca}


# ----------------------------------------------------------------------------
# A vencedora de cada condição e as configurações padrão
# ----------------------------------------------------------------------------
def escolher_melhores(linhas, grade):
    """A melhor linha de cada condição (dict condicao → linha vencedora).

    Só as linhas avaliadas (status ok) concorrem, na ordem de `chave_de_ordenacao_na_grade`:
    UAR, acurácia, top-3 e a ordem declarada da lista.
    """
    validas = [linha for linha in linhas if linha["status"] == "ok"]
    melhores = {}
    for linha in sorted(validas, key=chave_de_ordenacao_na_grade(grade)):
        melhores.setdefault(linha["condicao"], linha)
    return melhores


def aplicar_a_configuracao_padrao_do_personalizado(config, sinais_por_pessoa, divisoes, alvo,
                                                   linhas, melhores):
    """Campo 15: sem duas gravações válidas de cada frase em cada sessão de treino, o
    Personalizado usa a primeira configuração da lista. Troca a vencedora em `melhores` quando a
    regra manda e devolve o bloco que vai aos metadados (`selecao_do_personalizado`)."""
    dados_do_alvo = sinais_por_pessoa.get(alvo, {})
    regra = regra_da_configuracao_padrao(
        config, list(dados_do_alvo.get("rotulos") or []), dados_do_alvo.get("sessoes"),
        divisoes[alvo]["treino"] if alvo in divisoes else [],
        condicoes_ativas=config["condicoes"]["ativas"])
    if regra["usa_padrao"]:
        melhores["personalizado"] = linha_da_configuracao_padrao(
            linhas, regra, alvo, config["embeddings"]["checkpoints"][0],
            config["condicoes"].get("esquema_de_selecao", "loso"))
    return {
        "regra": ("mínimo de {} gravações válidas por frase em cada sessão de treino; "
                  "senão, a primeira configuração da lista (pré-registro, campo 15)"
                  .format(minimo_do_config(config))),
        "aplicavel": regra["aplicavel"],
        "usa_configuracao_padrao": regra["usa_padrao"],
        "configuracao_padrao": regra["padrao"],
        "motivo": regra["motivo"],
        "faltantes": (regra["cobertura"] or {}).get("faltantes", []),
    }


def aplicar_a_configuracao_padrao_do_entre_pessoas(config, sinais_por_pessoa, alvo, melhores):
    """Campo 15: "With a single donor, the default configuration is used". A seleção do
    Entre-pessoas deixa um doador de fora por vez e não roda com um doador só; a vencedora passa
    a ser a primeira configuração da lista, com o motivo. A mesma regra vale quando há dois ou
    mais doadores e nenhuma configuração pôde ser avaliada (leitura declarada em
    `docs/osf_map.md`). Sem doador, o Entre-pessoas fica indisponível. Devolve o bloco que vai
    aos metadados (`selecao_do_entre_pessoas`), ou None quando a regra não se aplica."""
    if "entre_pessoas" not in config["condicoes"]["ativas"] or "entre_pessoas" in melhores:
        return None
    grupo = (sinais_por_pessoa.get(alvo) or {}).get("grupo")
    if grupo in (None, "engenharia"):
        return None
    grade = grade_do_config(config)
    doadores = sorted(p for p, d in sinais_por_pessoa.items()
                      if p != alvo and d.get("grupo") == grupo)
    if not doadores:
        return None
    padrao = dict(grade[0])
    if len(doadores) == 1:
        motivo = ("um único doador ({}): a seleção deixando um doador de fora por vez não "
                  "roda; configuração padrão (pré-registro, campo 15)".format(doadores[0]))
    else:
        motivo = ("nenhuma configuração do Entre-pessoas pôde ser avaliada com os doadores "
                  "{}; configuração padrão".format(", ".join(doadores)))
    melhores["entre_pessoas"] = {
        "condicao": "entre_pessoas", "alvo": alvo, "status": "ok",
        "checkpoint": padrao["checkpoint"] or config["embeddings"]["checkpoints"][0],
        "camada": padrao["camada"], "classificador": padrao["classificador"],
        "esquema": "entre_os_outros", "uar": None, "acuracia": None, "top3": None,
        "taxa_de_empate": None, "n": 0, "selecao": "configuracao_padrao",
        "motivo_da_selecao": motivo,
        "sem_nota": "a configuração padrão vale pela regra, sem nota de seleção"}
    return {"usa_configuracao_padrao": True, "configuracao_padrao": padrao,
            "doadores": doadores, "motivo": motivo}
