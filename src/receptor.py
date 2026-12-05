"""Receptor do programa: recebe um envio da página de coleta e o guarda no banco.

Dois caminhos chamam `receber_gravacao` (Protocolo, seção 9):

  - o envio direto da página ao servidor local, que serve as gravações de engenharia
    (`ENG###`) e recusa código de participante;
  - a ingestão do Drive (`scripts/ingerir_do_drive.py`), que traz ao banco as gravações de
    participante recebidas pelo receptor da conta do projeto e passa `origem`.

O módulo não grava por conta própria: chama `io_store.salvar_exemplo`, e valem as regras do
banco (código `P###` ou `ENG###`, condições da sessão obrigatórias, um conjunto por frase e
sessão, original imutável, sessão em ordem). O conjunto de cada envio é conferido contra o
protocolo (campo 07).
"""
import base64
import datetime as _dt
import io
import re

import numpy as np
import soundfile as sf

from src import agenda, io_store
from src.preprocess import AudioInvalido

# Teto de tamanho: o WAV não comprimido é grande, e um POST sem limite é porta aberta. 15 s a 48
# kHz float32 mono ≈ 2,8 MiB; o teto é 20 MiB.
TAMANHO_MAXIMO_BYTES = 20 * 1024 * 1024

CAMPOS_OBRIGATORIOS = ("pessoa", "rotulo", "sessao", "conjunto", "wav_base64")

# Motivo técnico de cada regravação. A instrução à família é regravar só por falha técnica, e a
# página não pergunta o motivo: registra o que ela própria viu. "sem motivo técnico registrado"
# é a regravação que a página não sabe explicar; nenhum motivo é posto no lugar.
MOTIVOS_DE_REGRAVACAO = (
    "recusa_do_servidor",               # o servidor recusou a tomada anterior
    "falha_de_conexao",                 # o envio da tomada anterior caiu
    "sem_motivo_tecnico_registrado",    # a família regravou sem falha vista pela página
)
# Marcador que o receptor da conta do projeto (repositório coleta-afi) e a leitura do registro
# de tomada não guardada põem no lugar de um código fora da lista: a regravação continua
# contada, e o texto que veio no lugar do código não é copiado.
MOTIVO_FORA_DA_LISTA = "codigo_desconhecido"


def motivos_em_lista_fechada(motivos):
    """A lista de motivos com cada código fora de `MOTIVOS_DE_REGRAVACAO` trocado por
    `MOTIVO_FORA_DA_LISTA`. Não é lista: None. É o mesmo filtro do receptor da conta do
    projeto.
    """
    if not isinstance(motivos, list):
        return None
    return [m if isinstance(m, str) and m in MOTIVOS_DE_REGRAVACAO
            else MOTIVO_FORA_DA_LISTA for m in motivos]


class EnvioRecusado(ValueError):
    """O envio não entra no banco, e a mensagem diz por quê, em PT-BR."""


def _decodificar_wav(wav_base64):
    """base64 → (sinal float mono, taxa). Erro de formato vira mensagem, não traceback."""
    try:
        bruto = base64.b64decode(wav_base64, validate=True)
    except Exception:
        raise EnvioRecusado("O áudio não chegou em base64 válido.")
    if len(bruto) > TAMANHO_MAXIMO_BYTES:
        raise EnvioRecusado(
            "O áudio tem {:.1f} MiB e o limite é {:.0f} MiB. Isso normalmente significa "
            "gravação muito longa.".format(
                len(bruto) / 1024 / 1024, TAMANHO_MAXIMO_BYTES / 1024 / 1024
            )
        )
    try:
        sinal, taxa = sf.read(io.BytesIO(bruto), dtype="float32", always_2d=False)
    except Exception:
        raise EnvioRecusado(
            "O arquivo enviado não é um WAV legível. A página escreve o WAV à mão; "
            "se isto acontecer, o defeito é na escrita, não na gravação."
        )
    return np.asarray(sinal), int(taxa)


def _motivos_das_regravacoes(envio, tentativas, aceitos=MOTIVOS_DE_REGRAVACAO):
    """Confere a lista de motivos técnicos. Nada é preenchido: ausente fica ausente.

    Um código por regravação: com `tentativas` = n, a lista tem n − 1 códigos, todos de
    `aceitos` (por padrão, `MOTIVOS_DE_REGRAVACAO`). Lista sem contagem, ou de tamanho que não
    bate, é defeito da página, e a mensagem diz isso à família.
    """
    motivos = envio.get("motivos_das_regravacoes")
    if motivos is None:
        return None
    culpa = ("A página monta esse campo sozinha, não é nada que a família "
             "tenha feito. Avise quem enviou o link.")
    if not isinstance(motivos, (list, tuple)):
        raise EnvioRecusado(
            "O campo de motivos das regravações chegou como {!r}, e devia ser "
            "uma lista. {}".format(motivos, culpa))
    desconhecidos = [m for m in motivos if m not in aceitos]
    if desconhecidos:
        raise EnvioRecusado(
            "O campo de motivos das regravações trouxe codigo(s) desconhecido(s): "
            "{}. {}".format(", ".join(repr(m) for m in desconhecidos), culpa))
    if tentativas is None:
        raise EnvioRecusado(
            "O envio trouxe motivos das regravações sem o número de tentativas. "
            + culpa)
    if len(motivos) != tentativas - 1:
        raise EnvioRecusado(
            "O envio diz {} tentativa(s) e traz {} motivo(s) de regravação; "
            "deviam ser {}. {}".format(tentativas, len(motivos), tentativas - 1,
                                       culpa))
    # O sidecar só guarda texto ou número (para continuar legível por humano): a lista vira
    # texto em ordem, separado por ";". Zero regravações vira "nenhuma", que é diferente de
    # campo ausente (página sem o campo).
    return ";".join(motivos) if motivos else "nenhuma"


# ---------------------------------------------------------------------------
# Medidas da página por tomada e ficha do ambiente da sessão.
#
# São os mesmos campos que o receptor do Apps Script põe no sidecar do Drive,
# com o mesmo filtro: só campos conhecidos, com o tipo esperado. São descrição
# da tomada, e não condição para guardar a gravação: valor com tipo errado não
# recusa o envio, vira None e o nome do campo fica em `descartados`.
MEDIDAS_NUMERICAS_DA_PAGINA = (
    "pre_rolagem_ms", "pre_rolagem_medida_ms",
    # Fluxo em dois toques: intervalo entre o fim da frase-modelo e o toque em Gravar, intervalo
    # até a gravação começar de fato (inclui a abertura do microfone) e quantas vezes o modelo
    # tocou na tomada.
    "intervalo_modelo_gravar_ms", "intervalo_modelo_gravacao_ms",
    "modelo_tocado_vezes",
    # Continuam aceitos para os sidecars das gravações de engenharia anteriores e para página
    # antiga.
    "folga_apos_modelo_ms", "folga_apos_modelo_medida_ms",
    "cauda_ms", "cauda_medida_ms",
    "saturacao_pico", "saturacao_fracao_no_teto",
)
CAMPOS_NUMERICOS_DO_AMBIENTE = ("silencio_ms", "silencio_medido_ms", "ruido_rms_dbfs",
                                "ruido_pico_dbfs", "limiar_de_ruido_dbfs",
                                "taxa_do_contexto")
CAMPOS_LOGICOS_DO_AMBIENTE = ("sinal_nulo", "ruido_acima_do_limiar")
CONFIGURACOES_BOOLEANAS_DO_MICROFONE = ("echoCancellation", "noiseSuppression",
                                        "autoGainControl")
CONFIGURACOES_NUMERICAS_DO_MICROFONE = ("sampleRate", "channelCount", "sampleSize",
                                        "latency")
CLASSES_DA_ENTRADA = ("bluetooth", "nao_bluetooth", "rotulo_indisponivel")
AVISOS_DO_AMBIENTE = ("ruido_alto", "entrada_bluetooth")

# A falha da medida do ambiente chega como texto do navegador (a mensagem do erro), que pode
# trazer rótulo de dispositivo ou caminho. Só a classe sai: nome do erro padrão da captura de
# áudio ou trecho típico da mensagem dos navegadores.
CLASSES_DA_FALHA = (
    ("permissao_negada",
     r"NotAllowedError|PermissionDenied|permission denied|permission dismissed"
     r"|not allowed|denied"),
    ("microfone_nao_encontrado",
     r"NotFoundError|DevicesNotFound|not found|can ?not be found"),
    ("microfone_ocupado_ou_ilegivel",
     r"NotReadableError|TrackStartError|could not start|in use|failed to allocate"),
    ("restricao_nao_atendida", r"OverconstrainedError|constraint"),
    ("contexto_inseguro", r"SecurityError|secure context|insecure"),
    ("interrompida", r"AbortError|aborted"),
    ("sem_suporte", r"NotSupportedError|not supported|getUserMedia|mediaDevices"),
)
FALHA_DE_OUTRA_CLASSE = "outra"


def classe_da_falha(falha):
    """Classe fechada da falha da medida do ambiente; None quando não houve falha."""
    if falha is None:
        return None
    if not isinstance(falha, str):
        return FALHA_DE_OUTRA_CLASSE
    for classe, padrao in CLASSES_DA_FALHA:
        if re.search(padrao, falha, flags=re.IGNORECASE):
            return classe
    return FALHA_DE_OUTRA_CLASSE


def _numero_ou_none(valor):
    # bool é subclasse de int em Python; no JSON da página é outro tipo
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    return valor if np.isfinite(valor) else None


def _logico_ou_none(valor):
    return valor if isinstance(valor, bool) else None


def ambiente_da_sessao(ficha):
    """A ficha do ambiente só com os campos conhecidos, com o mesmo filtro do receptor da conta
    do projeto. Ficha ausente ou que não é dicionário vira None.
    """
    if not isinstance(ficha, dict):
        return None
    saida = {c: _numero_ou_none(ficha.get(c)) for c in CAMPOS_NUMERICOS_DO_AMBIENTE}
    saida.update({c: _logico_ou_none(ficha.get(c)) for c in CAMPOS_LOGICOS_DO_AMBIENTE})
    lido = ficha.get("configuracoes_do_microfone")
    lido = lido if isinstance(lido, dict) else {}
    configuracoes = {c: _logico_ou_none(lido.get(c))
                     for c in CONFIGURACOES_BOOLEANAS_DO_MICROFONE}
    configuracoes.update({c: _numero_ou_none(lido.get(c))
                          for c in CONFIGURACOES_NUMERICAS_DO_MICROFONE})
    saida["configuracoes_do_microfone"] = configuracoes
    # classe fora da lista vira "desconhecida": texto livre não é copiado
    entrada = ficha.get("entrada_de_audio")
    saida["entrada_de_audio"] = entrada if entrada in CLASSES_DA_ENTRADA else "desconhecida"
    avisos = ficha.get("avisos")
    saida["avisos"] = ([a for a in avisos if a in AVISOS_DO_AMBIENTE]
                       if isinstance(avisos, list) else [])
    saida["falha"] = classe_da_falha(ficha.get("falha"))
    return saida


def medidas_da_pagina(envio):
    """As medidas da tomada e a ficha do ambiente, filtradas, para o sidecar.

    Campo ausente fica None (chave desligada na página ou página antiga).
    """
    saida, descartados = {}, []
    anteriores = envio.get("medidas_descartadas")
    anteriores = anteriores if isinstance(anteriores, list) else []
    for campo in MEDIDAS_NUMERICAS_DA_PAGINA:
        bruto = envio.get(campo)
        saida[campo] = _numero_ou_none(bruto)
        if saida[campo] is None and (bruto is not None or campo in anteriores):
            descartados.append(campo)
    ficha = envio.get("ambiente_da_sessao")
    saida["ambiente_da_sessao"] = ambiente_da_sessao(ficha)
    if ficha is not None and saida["ambiente_da_sessao"] is None:
        descartados.append("ambiente_da_sessao")
    saida["descartados"] = descartados
    return saida


def _conferir_conjunto_com_o_protocolo(config, envio):
    """O `conjunto` que a página manda tem de ser o que o protocolo dá à sessão.

    A separação treino/teste é a proteção contra vazamento, e não pode depender só do rótulo que
    o cliente envia: um defeito da página gravaria vazamento como rótulo definitivo (o
    `splits.py` não recalcula). A fonte é `agenda.posicoes_do_protocolo`, a mesma que monta a
    agenda; nenhuma tabela de sessões fica aqui.
    """
    try:
        posicoes = agenda.posicoes_do_protocolo(config)
    except agenda.ProtocoloInvalido as erro:
        raise EnvioRecusado(str(erro))
    try:
        sessao = int(envio["sessao"])
    except (TypeError, ValueError):
        raise EnvioRecusado(
            "O campo de sessão chegou como {!r}, que não é número. A página "
            "monta esse campo sozinha, se veio errado, é defeito dela, não da "
            "família.".format(envio["sessao"])
        )
    esperados = sorted({p["conjunto"] for p in posicoes if p["sessao"] == sessao})
    if not esperados:
        raise EnvioRecusado(
            "A gravação não foi guardada: a sessão {} não existe no protocolo. Não "
            "é nada que a família tenha feito, a página monta esse campo "
            "sozinha. Avise quem enviou o link.".format(envio["sessao"])
        )
    if str(envio["conjunto"]) not in esperados:
        raise EnvioRecusado(
            "A sessão {} é de {} pelo protocolo, mas o envio chegou marcado como "
            "{!r}. A gravação não foi salva: gravar com o conjunto errado "
            "misturaria treino e teste. Não é nada que a família tenha feito, a "
            "página monta esse campo sozinha. Avise quem enviou o link."
            .format(sessao, " / ".join(esperados), str(envio["conjunto"]))
        )


PREFIXO_DA_ORIGEM = "origem_drive_"


def receber_gravacao(config, envio, gravado_em=None, origem=None):
    """Guarda um envio no banco e devolve {"confirmado": True, "arquivo", "resumo"}, ou
    levanta EnvioRecusado com o motivo.

    Sem `origem` (envio direto ao servidor local), só código de engenharia é aceito
    (Protocolo, seção 9). `origem` são as chaves `origem_drive_*` que a ingestão do Drive
    acrescenta às condições da gravação.
    """
    faltando = [c for c in CAMPOS_OBRIGATORIOS if not envio.get(c)]
    if faltando:
        raise EnvioRecusado(
            "O envio não trouxe: {}. A página monta esses campos sozinha, se algum "
            "faltou, é defeito dela, não da família.".format(", ".join(faltando))
        )

    erro_condicoes, condicoes = io_store.validar_condicoes_da_interface(
        envio.get("condicoes") or {}
    )
    if erro_condicoes:
        raise EnvioRecusado(erro_condicoes)
    # As chaves `origem_drive_*` são da ingestão do Drive, que as põe por cima das condições.
    # Vindas nas condições, passariam por procedência do arquivo quando a ingestão não traz a
    # mesma chave; a página não as manda.
    brutas = envio.get("condicoes")
    reservadas = sorted(str(c) for c in (brutas if isinstance(brutas, dict) else condicoes)
                        if str(c).startswith(PREFIXO_DA_ORIGEM))
    if reservadas:
        raise EnvioRecusado(
            "A gravação chegou com campos que só o sistema preenche ({}). Não é "
            "nada que a família tenha feito: a página monta esses campos sozinha. "
            "Avise quem enviou o link.".format(", ".join(reservadas))
        )

    # O banco guarda as condições em categorias, sem o texto livre da família (campo 11;
    # Protocolo, seção 4), pelos dois caminhos (Drive e receptor local). O texto que a família
    # escreveu fica só no sidecar do Drive.
    condicoes = io_store.condicoes_sem_texto_livre(
        condicoes, sal=io_store.sal_das_impressoes(config))

    from src import ensaio

    if not origem and re.fullmatch(r"P\d{3}", str(envio["pessoa"])):
        raise EnvioRecusado(
            "O receptor local recebe só gravações de engenharia (código ENG###). Gravação "
            "de participante chega pelo receptor da conta do projeto e entra no banco pela "
            "ingestão do Drive.")
    # A marca do modo de ensaio vem da variável de ambiente; nenhum campo do envio a liga.
    ensaio.exigir_engenharia(str(envio["pessoa"]))
    condicoes = ensaio.marcar(condicoes, str(envio["pessoa"]))

    # Contagem de tomadas até esta; é só registro. A página tem "Gravar de novo", e o áudio
    # descartado não é salvo (fica em memória até a confirmação); sem esta contagem, as
    # tomadas descartadas não deixariam rastro.
    tentativas = envio.get("tentativas")
    if tentativas is not None:
        try:
            n = int(tentativas)
        except (TypeError, ValueError):
            raise EnvioRecusado(
                "O campo de tentativas chegou como {!r}, que não é número. "
                "A página monta esse campo sozinha, se veio errado, é "
                "defeito dela, não da família.".format(tentativas)
            )
        if n < 1:
            # A mensagem diz a quem cobrar: o campo é montado pela página, e a família não deve
            # achar que fez algo errado.
            raise EnvioRecusado(
                "O campo de tentativas chegou como {}, e a menor contagem "
                "possível é 1 (a própria gravação que está sendo enviada). "
                "Não é nada que a família tenha feito: a página monta esse "
                "campo sozinha. Avise quem enviou o link.".format(n)
            )
        condicoes = dict(condicoes, tentativas=n)
    # Ausente não vira 1: ausente quer dizer "página sem o campo, não se sabe", o que é
    # diferente de "não regravou". Preencher aqui apagaria a diferença.
    aceitos = (MOTIVOS_DE_REGRAVACAO + (MOTIVO_FORA_DA_LISTA,) if origem
               else MOTIVOS_DE_REGRAVACAO)
    motivos = _motivos_das_regravacoes(envio, condicoes.get("tentativas"), aceitos)
    if motivos is not None:
        condicoes = dict(condicoes, motivos_das_regravacoes=motivos)

    _conferir_conjunto_com_o_protocolo(config, envio)
    if origem:
        condicoes = dict(condicoes, **origem)

    sinal, taxa = _decodificar_wav(envio["wav_base64"])
    try:
        caminho = io_store.salvar_exemplo(
            config,
            str(envio["pessoa"]),
            sinal,
            taxa,
            str(envio["rotulo"]),
            str(envio["conjunto"]),
            grupo=envio.get("grupo"),
            sessao=int(envio["sessao"]),
            condicoes=condicoes,
            gravado_em=gravado_em,
            # o que a página mediu na tomada, com os nomes do sidecar do Drive; a ingestão do
            # Drive repassa os mesmos campos
            medidas_da_pagina=medidas_da_pagina(envio),
        )
    except (AudioInvalido, ValueError) as erro:
        # As travas do io_store falam PT-BR e dizem o que fazer: a mensagem sobe inteira.
        # Traduzir aqui criaria duas versões da regra.
        raise EnvioRecusado(str(erro))

    return {
        "confirmado": True,
        "arquivo": caminho.name,
        "resumo": agenda.resumo(config, str(envio["pessoa"]), hoje=hoje_local()),
    }


def hoje_local():
    """A data de hoje no relógio desta máquina, 'AAAA-MM-DD'.

    A regra de uma sessão por dia só funciona se a agenda souber que dia é hoje; sem isso,
    `agenda.resumo` devolve `outra_sessao_hoje = None` ("não sei") e a página abriria a sessão
    seguinte no mesmo dia. É a data local, a mesma em que o `io_store` carimba `gravado_em`.
    """
    return _dt.date.today().isoformat()


