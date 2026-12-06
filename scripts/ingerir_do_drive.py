#!/usr/bin/env python3
"""Ingestão do Drive: leva ao banco as gravações que o receptor da conta do projeto guardou.

    python scripts/ingerir_do_drive.py <pasta_do_drive> [--aplicar]

As gravações de participante chegam pelo receptor da conta do projeto (Protocolo, seção 9),
que confere código, segredo, campos, grupo e sessão e não abre o áudio. Aqui cada gravação
entra no banco por `receptor.receber_gravacao`, que chama o `io_store`, depois da classe 1
medida no áudio (silêncio, duração, saturação e fala cortada) e da conferência do SHA-256
(falha de integridade, classe 1): condições da sessão, conjunto da sessão, grupo, ordem das sessões, SHA-256 e
carimbos.

Sem `--aplicar` o script só relata. Com `--aplicar`:
  - a data de cada gravação é a do recebimento no Drive (`gravado_em` do sidecar);
  - a ordem é por participante, sessão e data;
  - ingerir de novo não duplica: o sidecar do banco guarda o arquivo e o SHA-256 de origem;
    mesmo nome com outro SHA-256 é recusado;
  - cada arquivo vira uma linha em `store/integridade/ingestao_do_drive.jsonl`, com o
    destino e o motivo; a reprovada na classe 1 leva a classe e o rótulo fixo (campo 21);
  - os registros de tomada não guardada (`<base>.tomada_nao_guardada_<k>.json`) entram no
    arquivo do participante no banco, só com metadados: posição, número de tentativas,
    motivos em lista fechada, SHA-256 e tamanho.

Quando chega áudio diferente para uma posição que já tem gravação, o receptor da conta do
projeto (repositório coleta-afi) guarda o primeiro, em qualquer sessão, e deixa o registro da
tomada não guardada; aqui se leem esses registros. É a regra do campo 21: de gravações
diferentes para a mesma posição, vale a primeira que chegou, em toda sessão. Se ainda assim a
pasta trouxer outra gravação com outro áudio para uma posição (pessoa, sessão, rótulo,
repetição e conjunto do sidecar) que já tem gravação no banco ou que chegou antes na pasta, na
ordem do recebimento, ela é recusada como falha de integridade (classe 1) e nada vai ao banco
(`primeira_por_posicao`). Só toma a posição a gravação que entra no banco (ou entraria, sem
`--aplicar`): a reprovada ou recusada por outra trava não barra a que vem depois.
"""
import base64
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

NOME_DO_REGISTRO = "ingestao_do_drive.jsonl"
# procedência gravada nas condições do sidecar do banco
ORIGEM_ARQUIVO = "origem_drive_arquivo"
ORIGEM_SHA256 = "origem_drive_sha256"
# O receptor refez o sidecar num reenvio do mesmo áudio, depois de uma queda entre o `.wav` e o
# sidecar: contagem e condições são as do reenvio.
ORIGEM_SIDECAR_REFEITO = "origem_drive_sidecar_refeito_no_reenvio"


def pares_do_drive(pasta):
    """[(wav, json_ou_None)]: o que o Apps Script deixou na pasta."""
    achados = []
    for raiz, subpastas, arquivos in os.walk(pasta):
        subpastas.sort()    # mesma ordem em qualquer sistema de arquivos
        for nome in sorted(arquivos):
            if not nome.lower().endswith(".wav"):
                continue
            wav = os.path.join(raiz, nome)
            meta = wav[:-4] + ".json"
            achados.append((wav, meta if os.path.exists(meta) else None))
    return achados


# O nome que o receptor da conta do projeto (repositório coleta-afi) dá ao registro:
# `<base da gravação guardada>.tomada_nao_guardada_<k>.json`, k a partir de 1.
_NOME_DO_REGISTRO_DA_TOMADA = re.compile(
    r"^(?P<base>.+)\.tomada_nao_guardada_(?P<k>[1-9]\d*)\.json\Z")
TIPO_DO_REGISTRO_DA_TOMADA = "tomada_nao_guardada"
# Os valores que `motivo_de_nao_guardar` pode ter no receptor do Drive (Apps Script); outro
# texto não é copiado.
MOTIVOS_DE_NAO_GUARDAR = ("posicao_ja_tinha_gravacao_com_audio_diferente",)
_SHA256 = re.compile(r"^[0-9a-f]{64}\Z")


def registros_de_tomada_do_drive(pasta):
    """[(registro, wav)]: os registros de tomada não guardada da pasta.

    O segundo elemento é o caminho de `<base>.wav` na mesma pasta, que existe quando o
    receptor criou o registro; ausente fica o caminho mesmo assim, e a conferência diz que
    falta.
    """
    achados = []
    for raiz, subpastas, arquivos in os.walk(pasta):
        subpastas.sort()    # mesma ordem em qualquer sistema de arquivos
        for nome in sorted(arquivos):
            casou = _NOME_DO_REGISTRO_DA_TOMADA.match(nome)
            if casou:
                achados.append((os.path.join(raiz, nome),
                                os.path.join(raiz, casou.group("base") + ".wav")))
    return achados


def _inteiro_positivo(valor):
    # bool é subclasse de int; no JSON do receptor é outro tipo
    if isinstance(valor, bool) or not isinstance(valor, int) or valor < 1:
        return None
    return valor


def filtrar_registro_da_tomada(dados, sidecar_irmao):
    """(registro para o banco, [travas]): só metadados, sem texto livre.

    A posição (pessoa, sessão, rótulo, repetição, conjunto) tem de ser a do sidecar da gravação
    irmã: assim o registro não traz nenhum texto que a gravação guardada já não trouxesse.
    Travas impedem a entrada: sem sidecar irmão, posição que não casa, sha256 fora da forma.
    """
    from src import receptor

    travas = []
    if not isinstance(dados, dict):
        return None, ["registro não é objeto JSON"]
    if not isinstance(sidecar_irmao, dict):
        return None, ["registro sem o sidecar da gravação irma"]
    posicao = {}
    for campo in ("pessoa", "sessao", "rotulo", "repeticao", "conjunto"):
        if str(dados.get(campo)) != str(sidecar_irmao.get(campo)):
            travas.append("registro com {} diferente do da gravação irma".format(campo))
        posicao[campo] = sidecar_irmao.get(campo)
    try:
        posicao["sessao"] = int(posicao["sessao"])
        posicao["repeticao"] = int(posicao["repeticao"])
    except (TypeError, ValueError):
        travas.append("posição da gravação irma sem sessão ou repetição numérica")
    sha = dados.get("sha256_audio")
    if not (isinstance(sha, str) and _SHA256.match(sha)):
        travas.append("registro sem sha256 da tomada")
    if travas:
        return None, travas

    descartados = []
    tentativas = _inteiro_positivo(dados.get("tentativas"))
    if dados.get("tentativas") is not None and tentativas is None:
        descartados.append("tentativas")
    bruto = dados.get("motivos_das_regravacoes")
    motivos = receptor.motivos_em_lista_fechada(bruto)
    if bruto is not None and motivos is None:
        descartados.append("motivos_das_regravacoes")
    motivo_de_nao_guardar = dados.get("motivo_de_nao_guardar")
    if motivo_de_nao_guardar not in MOTIVOS_DE_NAO_GUARDAR:
        if motivo_de_nao_guardar is not None:
            descartados.append("motivo_de_nao_guardar")
        motivo_de_nao_guardar = None
    tamanho = dados.get("bytes")
    if isinstance(tamanho, bool) or not isinstance(tamanho, int) or tamanho < 0:
        if tamanho is not None:
            descartados.append("bytes")
        tamanho = None
    recebido_em = dados.get("recebido_em")
    try:
        datetime.fromisoformat(str(recebido_em).replace("Z", "+00:00"))
        recebido_em = str(recebido_em)
    except ValueError:
        if recebido_em is not None:
            descartados.append("recebido_em")
        recebido_em = None
    registro = dict(
        posicao, tipo=TIPO_DO_REGISTRO_DA_TOMADA, audio_guardado=False,
        motivo_de_nao_guardar=motivo_de_nao_guardar, tentativas=tentativas,
        motivos_das_regravacoes=motivos, sha256_audio=sha, bytes=tamanho,
        recebido_em=recebido_em, campos_descartados=descartados)
    return registro, []


def _ler_json_objeto(caminho):
    """O objeto JSON do arquivo, ou None se ausente, ilegível ou não objeto."""
    try:
        with open(caminho, encoding="utf-8") as f:
            dados = json.load(f)
    except (OSError, ValueError):
        return None
    return dados if isinstance(dados, dict) else None


# O relato da sessão que o receptor da conta do projeto grava depois de cada sessão
# (pré-registro, campos 11 e 16): `<pessoa>_s<n>_relato_da_sessao.json`.
_NOME_DO_RELATO = re.compile(
    r"^(?P<pessoa>P\d{3}|ENG\d{3})_s(?P<sessao>[1-9]\d*)_relato_da_sessao\.json\Z")
TIPO_DO_RELATO = "relato_da_sessao"


def relatos_do_drive(pasta):
    """[(caminho, pessoa do nome, sessão do nome)] dos relatos da sessão da pasta."""
    achados = []
    for raiz, subpastas, arquivos in os.walk(pasta):
        subpastas.sort()    # mesma ordem em qualquer sistema de arquivos
        for nome in sorted(arquivos):
            casou = _NOME_DO_RELATO.match(nome)
            if casou:
                achados.append((os.path.join(raiz, nome), casou.group("pessoa"),
                                int(casou.group("sessao"))))
    return achados


def filtrar_relato(dados, pessoa, sessao):
    """(registro para o banco, [travas]): pessoa e sessão do nome do arquivo, a resposta
    fechada e a data; nenhum outro campo do arquivo é copiado."""
    from src import io_store

    if not isinstance(dados, dict):
        return None, ["relato não é objeto JSON"]
    travas = []
    if str(dados.get("pessoa")) != pessoa:
        travas.append("relato com pessoa diferente da do nome")
    if str(dados.get("sessao")) != str(sessao):
        travas.append("relato com sessão diferente da do nome")
    if dados.get("tipo") != TIPO_DO_RELATO:
        travas.append("relato sem o tipo")
    resposta = dados.get("ajuda_alem_do_modelo")
    if resposta not in io_store.RESPOSTAS_DO_RELATO:
        travas.append("relato sem resposta sim ou nao")
    if travas:
        return None, travas
    recebido_em = dados.get("recebido_em")
    try:
        datetime.fromisoformat(str(recebido_em).replace("Z", "+00:00"))
        recebido_em = str(recebido_em)
    except ValueError:
        recebido_em = None
    return {"pessoa": pessoa, "sessao": sessao, "tipo": TIPO_DO_RELATO,
            "ajuda_alem_do_modelo": resposta, "recebido_em": recebido_em}, []


def _ingerir_relatos(config, pasta, aplicar):
    """Uma linha por relato da sessão. destino: 'relato_aprovado' (só relato),
    'relato_ingerido', 'relato_ja_ingerido' ou 'relato_recusado' (com as travas). Vale o
    primeiro relato de cada sessão, como no receptor."""
    from src import ensaio, io_store

    saida = []
    for caminho, pessoa, sessao in relatos_do_drive(pasta):
        nome = os.path.relpath(caminho, pasta)
        registro, travas = filtrar_relato(_ler_json_objeto(caminho), pessoa, sessao)
        linha = {"arquivo": nome, "tipo": TIPO_DO_RELATO, "pessoa": pessoa, "sessao": sessao}
        if registro is not None:
            try:
                ensaio.exigir_engenharia(pessoa)
            except ensaio.EnsaioNaoSeAplicaAParticipante:
                travas = ["pessoa recusada pelo banco"]
        if travas:
            linha.update(destino="relato_recusado", travas=travas, motivo="; ".join(travas))
        elif not aplicar:
            linha["destino"] = "relato_aprovado"
        else:
            ja = [r for r in io_store.listar_relatos_da_sessao(config, pessoa)
                  if r.get("sessao") == sessao]
            if any(r.get("ajuda_alem_do_modelo") == registro["ajuda_alem_do_modelo"]
                   for r in ja):
                linha["destino"] = "relato_ja_ingerido"
            elif ja:
                linha.update(destino="relato_recusado",
                             travas=["relato divergente do que o banco já tem"],
                             motivo="o banco já tem outro relato desta sessão")
            else:
                io_store.anotar_relato_da_sessao(config, pessoa,
                                                 dict(registro, **{ORIGEM_ARQUIVO: nome}))
                linha["destino"] = "relato_ingerido"
        saida.append(linha)
    return saida


def _ingerir_registros_de_tomada(config, pasta, aplicar):
    """Uma linha por registro de tomada não guardada, como as das gravações.

    destino: 'registro_aprovado' (só relato), 'registro_ingerido', 'registro_ja_ingerido' ou
    'registro_recusado' (com as travas). Nenhum desses é 'reprovada' nem 'recusada': o registro
    não é gravação, e a lista de gravações excluídas do resultado não o conta.
    """
    from src import ensaio, io_store

    saida = []
    for caminho, wav in registros_de_tomada_do_drive(pasta):
        nome = os.path.relpath(caminho, pasta)
        dados = _ler_json_objeto(caminho)
        irmao = (_ler_json_objeto(wav[:-4] + ".json")
                 if os.path.exists(wav) else None)
        registro, travas = filtrar_registro_da_tomada(dados, irmao)
        linha = {"arquivo": nome, "tipo": TIPO_DO_REGISTRO_DA_TOMADA,
                 "pessoa": (registro or {}).get("pessoa"),
                 "sessao": (registro or {}).get("sessao"),
                 "rotulo": (registro or {}).get("rotulo"),
                 "conjunto": (registro or {}).get("conjunto"),
                 "sha256_audio": (registro or {}).get("sha256_audio")}
        motivo = "; ".join(travas)
        if registro is not None:
            try:
                pessoa = str(registro["pessoa"])
                io_store.validar_nome_de_pessoa(pessoa)
                # só pseudônimo: o nome vira pasta no banco
                if not (io_store.CODIGO_DE_PARTICIPANTE.match(pessoa)
                        or io_store.CODIGO_DE_ENGENHARIA.match(pessoa)):
                    raise ValueError("pessoa fora da forma P### ou ENG###: {!r}"
                                     .format(pessoa))
                ensaio.exigir_engenharia(pessoa)
            except (ValueError, ensaio.EnsaioNaoSeAplicaAParticipante) as erro:
                travas = ["pessoa recusada pelo banco"]
                motivo = " ".join(str(erro).split())
        if travas:
            # como nas gravações: a `results/` só vão os nomes das travas; o motivo completo
            # fica no registro da ingestão
            linha.update(destino="registro_recusado", travas=travas, motivo=motivo)
            saida.append(linha)
            continue
        if not aplicar:
            linha["destino"] = "registro_aprovado"
            saida.append(linha)
            continue
        pessoa = str(registro["pessoa"])
        # o banco guarda o caminho com o separador de quem ingeriu: comparar pelo nome-base,
        # senão um registro ingerido no Windows entraria de novo
        base = io_store.nome_sem_pastas(nome)
        ja = [r for r in io_store.listar_tomadas_nao_guardadas(config, pessoa)
              if io_store.nome_sem_pastas(r.get(ORIGEM_ARQUIVO)) == base]
        if any(r.get("sha256_audio") == registro["sha256_audio"] for r in ja):
            linha["destino"] = "registro_ja_ingerido"
        elif ja:
            linha["destino"] = "registro_recusado"
            linha["travas"] = ["sha256 divergente do registro que o banco já tem"]
            linha["motivo"] = ("o banco já tem o registro {} com outro sha256; o "
                               "registro é append-only".format(base))
        else:
            io_store.anotar_tomada_nao_guardada(config, pessoa, dict(
                registro, **{ORIGEM_ARQUIVO: nome,
                             "origem_drive_gravacao": os.path.relpath(wav, pasta)}))
            linha["destino"] = "registro_ingerido"
        saida.append(linha)
    return saida


def recusar_pasta_no_repositorio(pasta):
    """A pasta baixada do Drive não pode estar dentro do repositório.

    Mesma regra de `raiz_dos_dados`: ignorar no git não protege contra backup e sincronização, e
    os `.json` irmãos trazem código, grupo e aparelho em texto livre. Resolve o caminho (link
    simbólico e `..` incluídos). Onde baixar e quando apagar é definido pelo procedimento de
    guarda dos dados.
    """
    from pathlib import Path

    from src.config import RAIZ_PROJETO, checkout_do_projeto_acima, dentro_do_repositorio

    absoluta = Path(pasta).expanduser().resolve()
    # maiúsculas (macOS) e outro checkout do projeto não contornam a guarda
    outro = checkout_do_projeto_acima(absoluta)
    if outro is not None and not dentro_do_repositorio(absoluta):
        raise ValueError(
            "A pasta baixada do Drive ({}) esta dentro de um checkout do projeto "
            "({}). A regra de privacidade vale para toda cópia do repositório; mova a pasta para "
            "fora e de pasta sincronizada; nada foi lido nem escrito.".format(
                absoluta, outro))
    if dentro_do_repositorio(absoluta):
        raise ValueError(
            "A pasta baixada do Drive ({}) esta dentro do repositório ({}). A regra de privacidade "
            "proibe dado de participante no caminho do repositório, mesmo em pasta "
            "ignorada. Mova a pasta para fora do repositório e de pasta "
            "sincronizada; nada foi lido nem escrito.".format(absoluta, RAIZ_PROJETO))
    return absoluta


def _sha256(caminho):
    with open(caminho, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


# Travas da conferência que são classe 1 (campo 21): o áudio e a integridade (hash diferente do
# registrado). As outras (sidecar, pessoa, grupo, carimbo) são recusa do receptor.
TRAVAS_DA_CLASSE_1 = ("áudio da classe 1", "sha256")


def conferir(wav, meta, config=None):
    """[(trava, ok, detalhe)]: o que se sabe antes de escrever.

    A validação de áudio usa `preprocess.preprocessar_arquivo` com os critérios da classe 1
    (saturação e fala cortada incluídas, campos 11 e 21), a mesma da leitura do banco.
    """
    from src.config import carregar_config
    from src import receptor
    from src.preprocess import AudioInvalido, preprocessar_arquivo

    config = config if config is not None else carregar_config()
    linhas = []

    # 1 · classe 1 medida no áudio, a única conferência que lê o sinal. O arquivo com mais de
    # 20 MiB é classe 1 (campo 21) e não é aberto.
    try:
        tamanho = os.path.getsize(wav)
        if tamanho > receptor.TAMANHO_MAXIMO_BYTES:
            raise AudioInvalido("arquivo com {} bytes, acima do limite de {} bytes".format(
                tamanho, receptor.TAMANHO_MAXIMO_BYTES))
        sinal = preprocessar_arquivo(wav, config, classe_1=True)
        linhas.append(("áudio da classe 1", True, "{} amostras".format(len(sinal))))
    except (AudioInvalido, OSError, RuntimeError, ValueError) as erro:
        # O detalhe vai completo, sem corte: o pré-registro (campo 21) promete a mensagem
        # completa no registro (0600, fora de results/, onde só vai o nome da trava).
        linhas.append(("áudio da classe 1", False, " ".join(str(erro).split())))

    # 2 · sidecar legível
    dados = {}
    if meta is None:
        linhas.append(("sidecar legível", False, "ausente"))
    else:
        try:
            with open(meta, encoding="utf-8") as f:
                dados = json.load(f)
            linhas.append(("sidecar legível", True, "ok"))
        except (OSError, ValueError) as erro:
            # sem corte, como o detalhe do áudio
            linhas.append(("sidecar legível", False, " ".join(str(erro).split())))
        # JSON válido que não é objeto (`[]`, `"x"`, `null`, `3`) não conta como legível: o
        # `dados.get` abaixo derrubaria a ingestão da pasta inteira com AttributeError, sem
        # registro.
        if not isinstance(dados, dict):
            linhas[-1] = ("sidecar legível", False,
                          "não é objeto JSON ({})".format(type(dados).__name__))
            dados = {}

    # 2b · pessoa declarada; sem ela, a gravação não tem dono no banco, e a falha tem de ficar
    # ligada ao arquivo
    pessoa = dados.get("pessoa")
    linhas.append(("pessoa declarada",
                   isinstance(pessoa, str) and bool(pessoa.strip()),
                   "ok" if isinstance(pessoa, str) and pessoa.strip()
                   else "ausente, a gravação não tem dono no banco"))

    # 3 · grupo declarado
    grupo = dados.get("grupo")
    linhas.append(("grupo declarado", bool(grupo),
                   grupo or "ausente, o entre-pessoas treinaria misturando grupos"))

    # 4 · sha256 do áudio, contra o que o receptor registrou
    registrado = dados.get("sha256_audio")
    if registrado is None:
        linhas.append(("sha256", False, "não registrado, nada com que comparar depois"))
    else:
        confere = registrado == _sha256(wav)
        linhas.append(("sha256", confere, "confere" if confere else "diverge"))

    # 5 · carimbo do recebimento
    linhas.append(("carimbo de tempo", bool(dados.get("gravado_em")),
                   dados.get("gravado_em")
                   or "ausente, perde a evidência de separação no tempo"))
    return linhas, dados


def _ja_no_banco(config, pessoa):
    """{arquivo_de_origem: sha256_de_origem} do que já entrou para `pessoa`."""
    from src import io_store

    try:
        exemplos = io_store.listar_exemplos(config, pessoa)
    except ValueError:
        return {}
    return {
        (e.get("condicoes") or {}).get(ORIGEM_ARQUIVO):
            (e.get("condicoes") or {}).get(ORIGEM_SHA256)
        for e in exemplos
        if (e.get("condicoes") or {}).get(ORIGEM_ARQUIVO)
    }


def _posicoes_no_banco(config, pessoa):
    """{arquivo_de_origem: (sessao, rotulo, conjunto)} do que já entrou."""
    from src import io_store

    try:
        exemplos = io_store.listar_exemplos(config, pessoa)
    except ValueError:
        return {}
    return {
        (e.get("condicoes") or {}).get(ORIGEM_ARQUIVO):
            (str(e["sessao"]), str(e["rotulo"]), str(e["conjunto"]))
        for e in exemplos
        if (e.get("condicoes") or {}).get(ORIGEM_ARQUIVO)
    }


def _envio(dados, wav):
    from src import receptor

    with open(wav, "rb") as f:
        conteudo = base64.b64encode(f.read()).decode("ascii")
    # Os campos do envio da página que o sidecar do Drive guarda. As medidas da tomada e a ficha
    # do ambiente vão junto: o receptor as filtra e grava no banco como faz com o envio que
    # chega direto da página.
    envio = {c: dados.get(c) for c in (
        "pessoa", "rotulo", "sessao", "repeticao", "conjunto", "grupo",
        "condicoes", "tentativas", "motivos_das_regravacoes",
        *receptor.MEDIDAS_NUMERICAS_DA_PAGINA, "medidas_descartadas",
        "ambiente_da_sessao")}
    envio["wav_base64"] = conteudo
    return envio


# A repetição no nome que o receptor dá à gravação (`<pessoa>_s<sessão>_<rótulo>_rNN.wav`): o banco
# não guarda a repetição, e a posição de uma gravação já ingerida sai do nome de origem.
_REPETICAO_NO_NOME = re.compile(r"_r(\d+)\.wav\Z")
TRAVA_DA_POSICAO_TOMADA = "posição já tem gravação com outro áudio"


def posicao_da_gravacao(dados):
    """(pessoa, sessão, rótulo, repetição, conjunto) do sidecar, ou None sem pessoa, sem rótulo,
    sem conjunto ou sem sessão e repetição inteiras."""
    try:
        sessao, repeticao = int(dados.get("sessao")), int(dados.get("repeticao"))
    except (TypeError, ValueError):
        return None
    campos = [dados.get(c) for c in ("pessoa", "rotulo", "conjunto")]
    if isinstance(dados.get("sessao"), bool) or isinstance(dados.get("repeticao"), bool) or \
            not all(isinstance(c, str) and c.strip() for c in campos):
        return None
    pessoa, rotulo, conjunto = (c.strip() for c in campos)
    return (pessoa, sessao, rotulo, repeticao, conjunto)


def _posicoes_tomadas_no_banco(config, pessoa):
    """{posição: (arquivo de origem, sha256 de origem)} do que já entrou para `pessoa`, com a
    repetição lida do nome de origem; gravação cujo nome não traz a repetição fica de fora."""
    from src import io_store

    shas = _ja_no_banco(config, pessoa)
    saida = {}
    for origem, (sessao, rotulo, conjunto) in _posicoes_no_banco(config, pessoa).items():
        casou = _REPETICAO_NO_NOME.search(io_store.nome_sem_pastas(origem))
        if casou:
            posicao = posicao_da_gravacao({"pessoa": pessoa, "sessao": sessao, "rotulo": rotulo,
                                           "repeticao": casou.group(1), "conjunto": conjunto})
            if posicao is not None:
                saida.setdefault(posicao, (origem, shas.get(origem)))
    return saida


DESTINOS_QUE_TOMAM_A_POSICAO = ("aprovada", "ingerida", "ja_ingerida")


def primeira_por_posicao(ocupadas, posicao, nome, sha256):
    """Campo 21: de gravações diferentes para a mesma posição, vale a primeira que chegou, em toda
    sessão. `ocupadas` é {posição: (arquivo, sha256)} da gravação que tomou cada posição (as do
    banco e as que vieram antes na pasta, na ordem do recebimento, e entraram ou entrariam no
    banco). Devolve o arquivo dela quando esta gravação traz outro áudio para uma posição já
    tomada; senão None. Não toma a posição: quem toma é `ingerir`, quando a gravação entra (ou
    entraria, sem --aplicar). O mesmo áudio (mesmo sha256) ou o mesmo arquivo não é outra
    gravação."""
    if posicao is None or posicao not in ocupadas:
        return None
    dono, sha_do_dono = ocupadas[posicao]
    if dono == nome or (sha256 and sha256 == sha_do_dono):
        return None
    return dono


def _instante(carimbo):
    """O carimbo do recebimento como instante em UTC, para ordenar: dois carimbos do mesmo
    instante escritos com precisão ou fuso diferentes não podem trocar de ordem. Carimbo
    ilegível ou sem fuso vai para o fim, na ordem do texto; o banco não aceita gravação com ele."""
    try:
        quando = datetime.fromisoformat(str(carimbo).replace("Z", "+00:00"))
    except ValueError:
        return (1, str(carimbo or ""))
    if quando.tzinfo is None:
        return (1, str(carimbo))
    return (0, quando.astimezone(timezone.utc).isoformat(timespec="microseconds"))


def _ordem(dados, nome):
    try:
        sessao = int(dados.get("sessao") or 0)
    except (TypeError, ValueError):
        sessao = 0
    return (str(dados.get("pessoa") or ""), sessao,
            _instante(dados.get("gravado_em")), nome)


def ingerir(config, pasta, aplicar=False):
    """Uma linha por gravação: {arquivo, pessoa, sessão, destino, motivo, ...}.

    destino: 'aprovada' (só relato), 'ingerida', 'ja_ingerida', 'reprovada' (classe 1 quando a
    classe 1 recusa o áudio) ou 'recusada' (trava do receptor ou do io_store, com a mensagem
    dela). Depois das gravações vem uma linha por registro de tomada não guardada, com `tipo` e
    destino `registro_*` (`_ingerir_registros_de_tomada`).
    """
    from src import io_store, receptor

    recusar_pasta_no_repositorio(pasta)
    itens = []
    for wav, meta in pares_do_drive(pasta):
        nome = os.path.relpath(wav, pasta)
        linhas, dados = conferir(wav, meta, config)
        itens.append((wav, linhas, dados, nome))
    itens.sort(key=lambda it: _ordem(it[2], it[3]))

    saida = []
    # a primeira gravação de cada posição: as do banco (com --aplicar) e as da pasta, na ordem
    ocupadas, pessoas_do_banco = {}, set()

    def guardar(linha, posicao):
        # só a gravação que entra (ou entraria) no banco toma a posição: a reprovada ou recusada
        # por qualquer trava não barra a que vem depois
        saida.append(linha)
        if posicao is not None and linha["destino"] in DESTINOS_QUE_TOMAM_A_POSICAO:
            ocupadas.setdefault(posicao, (linha["arquivo"], linha["sha256_audio"]))

    for wav, linhas, dados, nome in itens:
        linha = {"arquivo": nome, "pessoa": dados.get("pessoa"),
                 "sessao": dados.get("sessao"), "rotulo": dados.get("rotulo"),
                 "conjunto": dados.get("conjunto"),
                 "sha256_audio": dados.get("sha256_audio")}
        posicao = posicao_da_gravacao(dados)
        if aplicar and posicao is not None and posicao[0] not in pessoas_do_banco:
            pessoas_do_banco.add(posicao[0])
            for p, dono in _posicoes_tomadas_no_banco(config, posicao[0]).items():
                ocupadas.setdefault(p, dono)
        falhas = [(t, d) for t, ok, d in linhas if not ok]
        if falhas:
            linha["destino"] = "reprovada"
            linha["classe"] = 1 if any(t in TRAVAS_DA_CLASSE_1 for t, _ in falhas) else None
            linha["motivo"] = "; ".join("{}: {}".format(t, d) for t, d in falhas)
            # só os nomes das travas (rótulos fixos) podem ir a `results/`; o motivo completo
            # (nome de arquivo, caminho, texto livre) fica no registro
            linha["travas"] = [t for t, _ in falhas]
            guardar(linha, posicao)
            continue
        primeira = primeira_por_posicao(ocupadas, posicao, nome, dados.get("sha256_audio"))
        if primeira is not None:
            linha["destino"] = "recusada"
            linha["classe"] = 1          # falha de integridade (campo 21)
            linha["travas"] = [TRAVA_DA_POSICAO_TOMADA]
            linha["motivo"] = (
                "a posição (sessão {}, rótulo {}, repetição {}, conjunto {}) já tem a gravação {}, "
                "que chegou antes com outro áudio; vale a primeira (campo 21), e nada foi posto "
                "no banco".format(posicao[1], posicao[2], posicao[3], posicao[4], primeira))
            guardar(linha, posicao)
            continue
        if not aplicar:
            linha["destino"] = "aprovada"
            guardar(linha, posicao)
            continue
        ja = _ja_no_banco(config, str(dados["pessoa"]))
        # A identidade é o sha256 na mesma pessoa, não o caminho relativo à pasta dada:
        # reingerir a mesma cópia a partir de outra raiz duplicaria a gravação e mudaria a H1 (a
        # cópia no mesmo conjunto da mesma pessoa passa pelo lote, porque recusar_audio_repetido
        # só recusa conjunto ou pessoa diferente).
        mesmo_audio = sorted(str(o) for o, h in ja.items()
                             if h and h == dados.get("sha256_audio") and o != nome)
        if nome not in ja and mesmo_audio:
            # Só é a mesma gravação se o nome-base e a posição (sessão, rótulo, conjunto) também
            # coincidem.
            posicoes = _posicoes_no_banco(config, str(dados["pessoa"]))
            aqui = (str(dados.get("sessao")), str(dados.get("rotulo")),
                    str(dados.get("conjunto")))
            base = io_store.nome_sem_pastas(nome)
            iguais = [o for o in mesmo_audio
                      if io_store.nome_sem_pastas(o) == base
                      and posicoes.get(o) == aqui]
            if iguais:
                linha["destino"] = "ja_ingerida"
                linha["motivo"] = ("o mesmo áudio (sha256) já entrou como {}"
                                   .format(iguais[0]))
            else:
                linha["destino"] = "recusada"
                linha["classe"] = 1          # falha de integridade (campo 21)
                linha["travas"] = ["mesmo áudio em outra posição"]
                linha["motivo"] = (
                    "o mesmo áudio (sha256) já entrou como {} ({}), e este chega "
                    "como sessão {}, rótulo {}, conjunto {}; nada foi posto no banco"
                    .format(mesmo_audio[0], posicoes.get(mesmo_audio[0]), *aqui))
            guardar(linha, posicao)
            continue
        if nome in ja:
            if ja[nome] == dados["sha256_audio"]:
                linha["destino"] = "ja_ingerida"
            else:
                linha["destino"] = "recusada"
                linha["classe"] = 1          # falha de integridade (campo 21)
                linha["travas"] = ["sha256 divergente do que o banco já tem"]
                linha["motivo"] = ("o banco já tem {} com outro sha256 ({}); o "
                                   "original é imutável".format(nome, ja[nome]))
            guardar(linha, posicao)
            continue
        origem = {ORIGEM_ARQUIVO: nome, ORIGEM_SHA256: dados["sha256_audio"]}
        if dados.get("sidecar_refeito_no_reenvio") is True:
            origem[ORIGEM_SIDECAR_REFEITO] = True
        try:
            r = receptor.receber_gravacao(
                config, _envio(dados, wav), gravado_em=dados["gravado_em"],
                origem=origem)
            linha["destino"] = "ingerida"
            linha["no_banco"] = r["arquivo"]
        except receptor.EnvioRecusado as erro:
            linha["destino"] = "recusada"
            linha["travas"] = ["recusada pelo receptor"]
            linha["motivo"] = " ".join(str(erro).split())
        guardar(linha, posicao)
    # depois das gravações: o registro vai para a pasta da pessoa, ao lado dela
    saida.extend(_ingerir_registros_de_tomada(config, pasta, aplicar))
    saida.extend(_ingerir_relatos(config, pasta, aplicar))
    if aplicar:
        _registrar(config, saida)
    return saida


def caminho_do_registro(config):
    from src.registro_de_integridade import pasta_do_registro

    return pasta_do_registro(config) / NOME_DO_REGISTRO


def _registrar(config, linhas):
    caminho = caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists()
    instante = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(caminho, "a", encoding="utf-8") as f:
        for linha in linhas:
            f.write(json.dumps(dict(linha, instante_utc=instante),
                               ensure_ascii=False) + "\n")
    if novo:
        os.chmod(caminho, 0o600)


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pasta", help="pasta sincronizada do Drive, fora do repositório")
    ap.add_argument("--aplicar", action="store_true",
                    help="grava no banco; sem ela, o script só relata")
    argumentos = ap.parse_args()
    pasta, aplicar = argumentos.pasta, argumentos.aplicar
    if not os.path.isdir(pasta):
        print("A pasta {!r} não existe.".format(pasta))
        return 1
    try:
        recusar_pasta_no_repositorio(pasta)
    except ValueError as erro:
        print("{}".format(erro))
        return 1
    if not pares_do_drive(pasta):
        print("Nenhum .wav em {}.".format(pasta))
        return 1

    from src.config import carregar_config

    config = carregar_config()
    linhas = ingerir(config, pasta, aplicar=aplicar)
    print("ingestão do drive, {} arquivo(s) (gravações e registros de tomada não "
          "guardada) em {}\n".format(len(linhas), pasta))
    contagem = {}
    for linha in linhas:
        contagem[linha["destino"]] = contagem.get(linha["destino"], 0) + 1
        if linha.get("motivo"):
            print("  {} ({}): {}".format(linha["arquivo"], linha["destino"],
                                           linha["motivo"]))
    print("\n" + " · ".join("{} {}".format(n, d) for d, n in sorted(contagem.items())))
    if not aplicar:
        print("\nAtenção: só relatei. Nada foi escrito no banco.")
        print("   Rode com --aplicar depois de ler este relatório.")
    else:
        print("\nRegistro: {}".format(caminho_do_registro(config)))
    # a cópia baixada continua com audio e sidecars de participante
    print("\nAtenção: a pasta {} continua sendo uma cópia do Drive com áudio e sidecars "
          "de participante. Apague-a quando o procedimento de guarda "
          "mandar.".format(pasta))
    ruins = sum(contagem.get(d, 0) for d in ("reprovada", "recusada",
                                              "registro_recusado", "relato_recusado"))
    return 1 if ruins else 0


if __name__ == "__main__":
    sys.exit(main())
