"""Roteiro das sessões, ordem das frases e divisão do bloco de consistência (campos 07 e 08;
Protocolo, seções 2 e 3).

O roteiro vem de `coleta` no config.yaml: seis sessões, com o conjunto e o número de
repetições de cada uma (`posicoes_do_protocolo`). A ordem das frases de cada sessão e a
divisão das oito frases de consistência entre as sessões 3 e 4 são sorteios com semente de
texto derivada do código do participante (`random.Random(texto).shuffle` sobre os rótulos
em ordem alfabética, com as repetições de cada frase juntas).

O progresso de um participante não é guardado em arquivo próprio: é o roteiro menos o que
já está no banco (`pendentes`, `resumo`). Numa sessão interrompida, a posição conta como
feita pelo número de gravações daquela frase naquela sessão já guardadas.

O módulo não grava nada (quem grava é `io_store.salvar_exemplo`) e não avalia as
gravações.
"""
import random

from src import io_store


class ProtocoloInvalido(ValueError):
    """O `config["coleta"]` não descreve um protocolo utilizável."""


def semente_do_sorteio(config):
    """A `coleta.semente_do_sorteio` registrada (campo 08 do OSF), ou recusa.

    Sem a chave, ou com ela vazia, não há sorteio. `agenda.js` da página de coleta (repositório
    coleta-afi) recusa do mesmo modo.
    """
    valor = (config.get("coleta") or {}).get("semente_do_sorteio")
    if valor is None or str(valor).strip() == "":
        raise ProtocoloInvalido(
            "config['coleta']['semente_do_sorteio'] está vazia ou ausente: sem a "
            "semente registrada não há sorteio da ordem das frases nem da divisão "
            "dos blocos de consistência.")
    return str(valor)


def _sessoes(config):
    coleta = config.get("coleta") or {}
    sessoes = coleta.get("sessoes")
    if not sessoes:
        raise ProtocoloInvalido(
            "config['coleta']['sessoes'] está vazio ou ausente: sem protocolo não há "
            "agenda, e a agenda é o que a família recebe."
        )
    numeros = [s.get("numero") for s in sessoes]
    if numeros != list(range(1, len(numeros) + 1)):
        raise ProtocoloInvalido(
            "as sessões do protocolo têm de ser 1..N consecutivas; vieram {}. "
            "Numeração com buraco quebra a validação entre sessões (LOSO), que conta "
            "sessões, não datas.".format(numeros)
        )
    return sessoes


def frases_do_protocolo(config):
    """As frases-alvo em ordem canônica (alfabética do rótulo).

    É a ordem de descrição do protocolo (contagens, subconjunto, divisão dos blocos de
    consistência), não a ordem de gravação. A ordem de gravação de cada sessão sai de
    `ordem_das_frases_na_sessao`.
    """
    return sorted(config.get("frases_alvo") or {})


def semente_da_ordem(config, pessoa, sessao):
    """O texto que semeia o sorteio da ordem das frases numa sessão.

    Formato: "{semente_do_sorteio}|{pessoa}|sessao{N}". A semente é a mesma
    `coleta.semente_do_sorteio` já registrada para a divisão dos blocos de consistência
    ("{semente}|{pessoa}"); o sufixo da sessão separa os dois sorteios e faz cada sessão ter a
    sua ordem. `agenda.js` da página de coleta (repositório coleta-afi) monta o mesmo texto,
    caractere por caractere.
    """
    return "{}|{}|sessao{}".format(semente_do_sorteio(config), pessoa, int(sessao))


def ordem_das_frases_na_sessao(config, pessoa, sessao, frases):
    """A ordem em que as `frases` de uma sessão são gravadas.

    A ordem é sorteada por participante e por sessão, com a semente registrada:
    `random.Random(semente_da_ordem(...)).shuffle` sobre as frases em ordem canônica. Mesma
    semente, pessoa e sessão dão a mesma ordem, e a página (`rng_python.js` da página de coleta)
    reproduz o mesmo sorteio. Partir da ordem canônica faz o resultado não depender da ordem em
    que as frases foram declaradas.
    """
    ordem = sorted(frases)
    if pessoa is None:
        return ordem
    random.Random(semente_da_ordem(config, pessoa, sessao)).shuffle(ordem)
    return ordem


def subconjunto_de_consistencia(config):
    """As frases que o bloco de consistência usa, subconjunto das frases-alvo.

    O protocolo repete no bloco de consistência 8 das 12 frases, não todas, divididas em dois
    blocos de 4, um por sessão de consistência: 4 × 12 = 48 gravações por sessão, 96 nas duas.
    Com as 12 frases, seriam 144 nas duas sessões.
    """
    coleta = config.get("coleta") or {}
    declarado = coleta.get("subconjunto_consistencia")
    if not declarado:
        return None
    frases = set(frases_do_protocolo(config))
    fora = [r for r in declarado if r not in frases]
    if fora:
        raise ProtocoloInvalido(
            "coleta.subconjunto_consistencia nomeia frase que não está em "
            "frases_alvo: {}. O bloco de consistência é um subconjunto das "
            "frases-alvo, não um conjunto à parte.".format(sorted(fora))
        )
    return [r for r in frases_do_protocolo(config) if r in set(declarado)]


def blocos_de_consistencia(config, pessoa):
    """{numero_da_sessao: [frases]}: a divisão do subconjunto entre as sessões.

    O protocolo divide as 8 frases de consistência em dois blocos de 4, um por sessão. Quais 4
    vão em cada sessão é escolha clínica registrada por participante em
    `coleta.blocos_de_consistencia`. Dar as 8 em cada sessão dobraria a carga.
    """
    subconjunto = subconjunto_de_consistencia(config)
    sessoes_c = [int(s["numero"]) for s in _sessoes(config)
                 if str(s["conjunto"]) == "consistencia"]
    if subconjunto is None or not sessoes_c:
        return {}

    coleta = config.get("coleta") or {}
    if not coleta.get("dividir_consistencia", True):
        return {s: list(subconjunto) for s in sessoes_c}

    # Campo 07: quais quatro frases vão para a sessão 3 pode ser escolha clínica, registrada
    # em `coleta.blocos_de_consistencia`; sem escolha registrada, vale o sorteio (campo 08).
    # O Protocolo, seção 2, exige a escolha registrada com data antes da primeira sessão do
    # participante; a data não é conferida aqui.
    registrada = ((coleta.get("blocos_de_consistencia") or {}).get(pessoa))
    if registrada:
        divisao = {int(k): list(v) for k, v in registrada.items()}
        faltando = [s for s in sessoes_c if s not in divisao]
        if faltando:
            raise ProtocoloInvalido(
                "A escolha clínica de blocos de consistência para {!r} não cobre "
                "a(s) sessao(oes) {}. Registre todas ou nenhuma, meia escolha "
                "faria metade do protocolo sair de sorteio sem ninguém ver."
                .format(pessoa, faltando))
        declaradas = [f for bloco in divisao.values() for f in bloco]
        if sorted(declaradas) != sorted(subconjunto):
            raise ProtocoloInvalido(
                "A escolha clínica para {!r} não bate com "
                "`coleta.subconjunto_consistencia`: declaradas {}, esperadas {}."
                .format(pessoa, sorted(declaradas), sorted(subconjunto)))
        return divisao

    if len(subconjunto) % len(sessoes_c) != 0:
        raise ProtocoloInvalido(
            "O subconjunto de consistência tem {} frases e há {} sessões de "
            "consistência: a divisão não é exata. O protocolo pede blocos iguais, "
            "ajuste `coleta.subconjunto_consistencia` ou o número de "
            "sessoes.".format(len(subconjunto), len(sessoes_c)))

    semente = "{}|{}".format(semente_do_sorteio(config), pessoa)
    ordem = list(subconjunto)
    random.Random(semente).shuffle(ordem)
    por_bloco = len(ordem) // len(sessoes_c)
    return {s: ordem[i * por_bloco:(i + 1) * por_bloco]
            for i, s in enumerate(sessoes_c)}


def posicoes_do_protocolo(config, pessoa=None):
    """Toda posição esperada, na ordem em que a família vai gravar.

    Posição = (sessao, rotulo, repeticao, conjunto). A ordem é por sessão e depois por frase:
    dentro de uma sessão, as repetições de uma frase ficam juntas, o que o bloco de consistência
    exige e não atrapalha as outras sessões. Com `pessoa`, a ordem das frases em cada sessão é a
    sorteada para ela naquela sessão (`ordem_das_frases_na_sessao`) e as sessões de consistência
    usam o bloco dela; sem `pessoa`, o protocolo é descrito por inteiro, em ordem canônica.
    Levanta `ProtocoloInvalido` se não houver frases-alvo.
    """
    frases = frases_do_protocolo(config)
    if not frases:
        raise ProtocoloInvalido(
            "config['frases_alvo'] está vazio: a agenda não tem o que pedir."
        )
    subconjunto = subconjunto_de_consistencia(config)
    divisao = blocos_de_consistencia(config, pessoa) if pessoa is not None else {}
    posicoes = []
    for sessao in _sessoes(config):
        # Só as sessões de consistência usam o subconjunto; as de treino e teste usam todas as
        # frases-alvo.
        if str(sessao["conjunto"]) == "consistencia" and subconjunto is not None:
            # Com `pessoa`, o bloco desta sessão sai da divisão dela; sem `pessoa`, o protocolo
            # é descrito por inteiro, que é o que as contagens e a conferência de carga
            # precisam.
            deste_bloco = (divisao.get(int(sessao["numero"]), subconjunto)
                           if pessoa is not None else subconjunto)
        else:
            deste_bloco = frases
        deste_bloco = ordem_das_frases_na_sessao(
            config, pessoa, int(sessao["numero"]), deste_bloco)
        for rotulo in deste_bloco:
            for repeticao in range(1, int(sessao["repeticoes"]) + 1):
                posicoes.append({
                    "sessao": int(sessao["numero"]),
                    "rotulo": rotulo,
                    "repeticao": repeticao,
                    "conjunto": str(sessao["conjunto"]),
                })
    return posicoes


def roteiro_da_sessao(config, pessoa, sessao):
    """O roteiro de uma sessão: o que a pessoa grava, na ordem, e de que tipo.

    Tudo sai da configuração e do protocolo registrado; nenhuma constante de sessão, frase ou
    repetição mora neste código, e o roteiro acompanha qualquer mudança do protocolo sem edição
    de função.
    """
    descritas = {int(s["numero"]): s for s in _sessoes(config)}
    if int(sessao) not in descritas:
        raise ProtocoloInvalido(
            "A sessão {} não existe no protocolo. As registradas são {}. "
            "O número da sessão sai de `coleta.sessoes`."
            .format(sessao, sorted(descritas)))

    descricao = descritas[int(sessao)]
    conjunto = str(descricao["conjunto"])
    repeticoes = int(descricao["repeticoes"])

    if conjunto == "consistencia":
        divisao = blocos_de_consistencia(config, pessoa)
        frases = divisao.get(int(sessao))
        if frases is None:
            # Sem subconjunto, a consistência usa todas as frases, como em
            # `posicoes_do_protocolo`. Levantar erro aqui faria o roteiro ser mais estrito que a
            # agenda, e os dois descreveriam protocolos diferentes a partir do mesmo config.
            frases = frases_do_protocolo(config)
            origem = ("todas as frases, não há subconjunto declarado, "
                      "e isso dobra a carga da consistência")
        else:
            origem = ("escolha clínica registrada"
                      if ((config.get("coleta") or {}).get("blocos_de_consistencia")
                          or {}).get(pessoa)
                      else "sorteio (sem escolha clínica registrada)")
    else:
        frases = frases_do_protocolo(config)
        origem = "todas as frases-alvo do protocolo"

    frases = ordem_das_frases_na_sessao(config, pessoa, int(sessao), frases)
    posicoes = [{"sessao": int(sessao), "rotulo": rotulo, "repeticao": r,
                 "conjunto": conjunto}
                for rotulo in frases for r in range(1, repeticoes + 1)]
    return {"pessoa": pessoa, "sessao": int(sessao), "conjunto": conjunto,
            "frases": list(frases), "repeticoes": repeticoes,
            "gravacoes": len(posicoes), "origem_das_frases": origem,
            "posicoes": posicoes}


def roteiro_completo(config, pessoa):
    """Os roteiros de todas as sessões do protocolo, na ordem."""
    return [roteiro_da_sessao(config, pessoa, int(s["numero"]))
            for s in _sessoes(config)]


def _gravadas_por_bloco(config, pessoa):
    """{(sessao, rotulo): quantas já estão no banco}. Só lê."""
    try:
        exemplos = io_store.listar_exemplos(config, pessoa)
    except ValueError:
        return {}          # pessoa sem nada gravado, banco vazio não é erro aqui
    contagem = {}
    for exemplo in exemplos:
        chave = (exemplo["sessao"], exemplo["rotulo"])
        contagem[chave] = contagem.get(chave, 0) + 1
    return contagem


def pendentes(config, pessoa):
    """As posições que faltam, na ordem. Derivado do banco."""
    gravadas = dict(_gravadas_por_bloco(config, pessoa))
    faltando = []
    for posicao in posicoes_do_protocolo(config, pessoa):
        chave = (posicao["sessao"], posicao["rotulo"])
        if gravadas.get(chave, 0) > 0:
            gravadas[chave] -= 1        # esta posição já tem um arquivo
            continue
        faltando.append(posicao)
    return faltando


class FraseSemPictograma(ValueError):
    """Frase do banco sem sequência de pictogramas configurada."""


def sequencia_de_pictogramas(config, rotulo):
    """A sequência de símbolos da frase, na ordem em que ela é dita.

    Levanta `FraseSemPictograma` se a frase não tiver sequência ou se ela não for uma lista. Não
    existe valor padrão, como no `AFI_DADOS` e no `sessao_por_dia`.
    """
    mapa = config.get("pictogramas") or {}
    sequencia = mapa.get(rotulo)
    if not sequencia:
        raise FraseSemPictograma(
            "A frase {!r} não tem sequência de pictogramas em "
            "`config.yaml: pictogramas`.\n\n"
            "O que o adolescente vê é a sequência de pictogramas, não o texto, "
            "sem a sequência não há o que mostrar, e mostrar moldura genérica no "
            "lugar faria a gravação acontecer sem o apoio visual.\n"
            "A sequência não é definida pelo código.".format(rotulo)
        )
    if not isinstance(sequencia, (list, tuple)):
        raise FraseSemPictograma(
            "A sequência de {!r} não é uma lista: veio {!r}. A página desenha "
            "um símbolo por item, na ordem.".format(rotulo, sequencia)
        )
    return [str(s) for s in sequencia]


def _com_pictogramas(config, posicao):
    """Acrescenta `pictogramas` à posição; levanta se a frase não tiver sequência."""
    if posicao is None:
        return None
    enriquecida = dict(posicao)
    enriquecida["pictogramas"] = sequencia_de_pictogramas(config, posicao["rotulo"])
    # A frase vai junto, mas não para ser desenhada no palco: ela alimenta o botão "ver a
    # frase", que é da família. Ela não aparece embaixo do pictograma.
    enriquecida["frase"] = str((config.get("frases_alvo") or {}).get(
        posicao["rotulo"], ""))
    # Palavra sob o pictograma: opcional, desligada por padrão (ver config.yaml
    # `palavras_dos_pictogramas`). Ligada, a página só desenha se houver uma palavra por
    # pictograma; senão fica None e a página recusa gravar.
    ligada = bool((config.get("coleta") or {}).get("palavra_sob_pictograma"))
    enriquecida["palavra_sob_pictograma"] = ligada
    # Frase completa em cima das figuras: opcional, desligada por padrão.
    enriquecida["frase_sobre_pictogramas"] = bool(
        (config.get("coleta") or {}).get("frase_sobre_pictogramas"))
    enriquecida["palavras"] = (
        palavras_da_sequencia(config, posicao["rotulo"], enriquecida["pictogramas"])
        if ligada else None
    )
    return enriquecida


def palavras_da_sequencia(config, rotulo, pictogramas):
    """Uma palavra por pictograma, na ordem, ou None se a lista não bate."""
    palavras = (config.get("palavras_dos_pictogramas") or {}).get(rotulo)
    if not isinstance(palavras, (list, tuple)) or len(palavras) != len(pictogramas):
        return None
    limpas = [str(p).strip() for p in palavras]
    return limpas if all(limpas) else None


def blocos_de_consistencia_incompletos(config, pessoa):
    """Blocos de consistência começados e não terminados.

    Devolve [(sessao, rotulo, gravadas, esperadas)]. O bloco de consistência de uma frase é
    indivisível; esta função só detecta, não conserta.
    """
    esperadas = {}
    for posicao in posicoes_do_protocolo(config, pessoa):
        if posicao["conjunto"] != "consistencia":
            continue
        chave = (posicao["sessao"], posicao["rotulo"])
        esperadas[chave] = esperadas.get(chave, 0) + 1
    gravadas = _gravadas_por_bloco(config, pessoa)
    incompletos = []
    for chave, total in sorted(esperadas.items()):
        feitas = gravadas.get(chave, 0)
        if 0 < feitas < total:
            incompletos.append((chave[0], chave[1], feitas, total))
    return incompletos


def sessoes_com_proposito_misturado(config, pessoa):
    """Sessões que têm mais de um conjunto gravado, [(sessão, {conjunto: frase})].

    Detecção, não bloqueio. A recusa na entrada é por (frase, sessão), não por sessão: o
    protocolo exige separação para a mesma frase, e recusar por sessão tornaria a coleta
    impraticável.
    """
    try:
        exemplos = io_store.listar_exemplos(config, pessoa)
    except ValueError:
        return []
    por_sessao = {}
    for exemplo in exemplos:
        por_sessao.setdefault(exemplo["sessao"], {}).setdefault(
            exemplo["conjunto"], exemplo["rotulo"]
        )
    return [
        (sessao, conjuntos)
        for sessao, conjuntos in sorted(por_sessao.items())
        if len(conjuntos) > 1
    ]


# Sessão retomada. A página esquece as respostas da sessão quando recarrega (telefone bloqueia,
# chega mensagem, a família troca de aplicativo).
_CAMPOS_RETOMADOS = ("dispositivo", "ambiente", "posicao")


def condicoes_da_sessao_em_andamento(config, pessoa, proxima_posicao):
    """As respostas da sessão que a família está gravando, ou None.

    None quando não há próxima posição, quando a sessão ainda não tem gravação, ou quando
    nenhuma gravação dela traz o canal completo. Não devolve "algo diferente hoje": texto
    livre, pode conter saúde, e não é do canal.
    """
    if proxima_posicao is None:
        return None
    try:
        exemplos = io_store.listar_exemplos(config, pessoa)
    except ValueError:
        return None
    sessao = str(proxima_posicao.get("sessao"))
    for exemplo in exemplos:  # ordem do arquivo: a primeira da sessão define o canal
        if str(exemplo.get("sessao")) != sessao:
            continue
        condicoes = exemplo.get("condicoes") or {}
        valores = {c: str(condicoes.get(c, "") or "").strip() for c in _CAMPOS_RETOMADOS}
        if valores["dispositivo"] and valores["ambiente"]:
            return valores
    return None


def resumo(config, pessoa, hoje=None):
    """O estado da agenda que a página mostra no rodapé.

    `concluida` só é True quando não falta nada: o que falta não é apresentado como feito, e
    por isso não há campo "quase pronto".
    """
    todas = posicoes_do_protocolo(config, pessoa)
    faltando = pendentes(config, pessoa)
    proxima_posicao = faltando[0] if faltando else None
    return {
        "pessoa": pessoa,
        "total": len(todas),
        "faltam": len(faltando),
        "concluidas": len(todas) - len(faltando),
        "concluida": not faltando,
        # A posição vem com a sequência de pictogramas, que é o estímulo. Se a frase não tiver
        # sequência, isto levanta, e a página mostra que falta configuração em vez de desenhar
        # moldura vazia.
        "proxima": _com_pictogramas(config, proxima_posicao),
        "blocos_de_consistencia_incompletos": blocos_de_consistencia_incompletos(
            config, pessoa
        ),
        # só informa; ver a docstring da função
        "sessoes_com_proposito_misturado": sessoes_com_proposito_misturado(
            config, pessoa
        ),
        # Uma sessão por dia. `None` quando a política não está decidida ou quando `hoje` não
        # foi passado: a página trata `None` como "não sei", que é diferente de "pode". A regra
        # só recusa quando sabe que houve outra sessão hoje.
        "outra_sessao_hoje": _outra_sessao_hoje(
            config, pessoa, proxima_posicao, hoje
        ),
        # Sessão retomada: ver `condicoes_da_sessao_em_andamento`.
        "condicoes_da_sessao": condicoes_da_sessao_em_andamento(
            config, pessoa, proxima_posicao
        ),
    }


def _outra_sessao_hoje(config, pessoa, proxima_posicao, hoje):
    """True se a política recusa abrir hoje; None quando não se sabe.

    Envolve `pode_abrir_sessao` para que a ausência de política não derrube a página inteira: o
    resumo é o que a família vê, e um erro aqui seria uma tela em branco. A política continua
    sem valor padrão: ela para quando alguém a consulta para decidir, não quando a página só
    descreve.
    """
    if hoje is None or proxima_posicao is None:
        return None
    try:
        pode, _motivo = pode_abrir_sessao(
            config, pessoa, proxima_posicao["sessao"], hoje)
    except PoliticaDeSessaoNaoDecidida:
        return None
    return not pode


# Uma sessão por dia. A política vem de `coleta.sessao_por_dia`: "recusa" (a página recusa a
# segunda sessão do dia), "avisa" (a página não impede) ou "recusa_com_escape" (recusa, com a
# opção "preciso mesmo assim", registrada). As três dependem de saber se já houve sessão hoje.

POLITICAS_DE_SESSAO = ("recusa", "avisa", "recusa_com_escape")


class PoliticaDeSessaoNaoDecidida(ValueError):
    """A página pediu a regra de uma sessão por dia, e ela não está no config."""


def sessoes_ja_gravadas_hoje(config, pessoa, hoje):
    """Quais sessões já receberam gravação na data `hoje` (str 'AAAA-MM-DD').

    Lê o carimbo ISO do sidecar de cada exemplo: `gravado_em` (o da própria gravação) e, na
    falta dele, `sessao_inicio` (o da primeira gravação da sessão).
    """
    from src import io_store

    try:
        exemplos = io_store.listar_exemplos(config, pessoa)
    except ValueError:
        # Participante sem nenhuma gravação é estado legítimo: é a primeira sessão dele.
        # `listar_exemplos` trata isso como erro porque para os chamadores dela é; aqui não é.
        return []

    sessoes = set()
    for exemplo in exemplos:
        # `gravado_em` é o carimbo desta gravação; `sessao_inicio` é o da sessão e cobre
        # gravações que não têm `gravado_em`. A ordem importa: o mais específico primeiro.
        carimbo = str(exemplo.get("gravado_em")
                      or exemplo.get("sessao_inicio") or "")
        if carimbo.startswith(hoje) and exemplo.get("sessao") is not None:
            sessoes.add(int(exemplo["sessao"]))
    return sorted(sessoes)


def pode_abrir_sessao(config, pessoa, sessao, hoje):
    """(pode, motivo): se a sessão pode ser aberta, sob a política configurada."""
    politica = ((config.get("coleta") or {}).get("sessao_por_dia"))
    if politica not in POLITICAS_DE_SESSAO:
        raise PoliticaDeSessaoNaoDecidida(
            "A regra de uma sessão por dia não está decidida: "
            "`coleta.sessao_por_dia` precisa ser uma de {}. "
            "Não há valor padrão, para que ninguém a escolha "
            "por omissão.".format(", ".join(POLITICAS_DE_SESSAO)))

    # A suspensão não alcança participante. `ativo_para` exige as duas coisas (variável ligada e
    # `ENG###`), e `exigir_engenharia` para o sistema se a variável estiver ligada com um código de
    # participante.
    from src import ensaio

    ensaio.exigir_engenharia(pessoa)
    if ensaio.ativo_para(pessoa):
        return (True, "modo de ensaio: a regra de uma sessão por dia esta "
                      "suspensa para engenharia. Toda gravação nasce marcada como "
                      "ensaio.")

    de_hoje = sessoes_ja_gravadas_hoje(config, pessoa, hoje)
    outra = [s for s in de_hoje if s != int(sessao)]
    if not outra:
        return (True, "")

    motivo = (
        "Hoje já houve gravação da sessão {}. As sessões são em dias diferentes, "
        "para que o sistema não aprenda “a voz daquele dia”. Continue amanhã; "
        "o que já foi gravado está guardado."
    ).format(outra[0])

    if politica == "recusa":
        return (False, motivo)
    if politica == "avisa":
        return (True, motivo)
    return (False, motivo + " Se precisar mesmo assim, toque em “preciso "
                            "gravar hoje”, a gravação fica marcada.")


# Canal e bloco. Duas regras colidem: troca de canal encerra a sessão, e o bloco de 12
# repetições fica inteiro dentro de uma sessão. Se o canal muda no meio de um bloco, as duas
# não podem valer ao mesmo tempo.


