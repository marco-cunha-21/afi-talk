"""Banco de gravações, cache de representações e modelos, sob a pasta de dados (`AFI_DADOS`).

    exemplos/<código>/exemplo_NNNN.wav     o áudio como chegou, em um canal
    exemplos/<código>/exemplo_NNNN.json    sidecar: frase, conjunto, sessão, grupo,
                                           condições, SHA-256 do áudio
    store/embeddings/<checkpoint>/<pooling>/<hash>.npy
    store/modelos/<código>/modelo.joblib, modelo.json, config_usado.yaml

Regras do banco:
  - o participante é identificado por código (`P###`; `ENG###` nas gravações de
    engenharia, guardadas em raiz separada);
  - o conjunto de cada gravação (treino, consistência ou teste) vem com ela, é o da sessão
    (campo 07) e fica no sidecar; nada o recalcula depois;
  - a gravação só entra se passa pela classe 1 (campo 21), medida no áudio guardado; o
    áudio é guardado sem reamostragem, corte ou normalização, e toda leitura passa por
    `preprocessar_arquivo`;
  - o original não é sobrescrito, e as sessões entram em ordem;
  - áudio sem sidecar, ou sidecar sem áudio, interrompe a leitura com o motivo;
  - o cache de representações é endereçado pelo conteúdo do sinal padronizado, pelo
    checkpoint e pelo pooling; arquivo de cache ilegível é extraído de novo;
  - o modelo guardado leva o que é preciso para refazer a extração (checkpoint, camada,
    classificador, pooling, frases) e a cópia do config.

`joblib.load` executa código ao ler o arquivo: só os modelos gravados por este programa
devem estar em `store/modelos/`.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import warnings
from pathlib import Path

import joblib
import numpy as np
import soundfile as sf
import yaml

from src.config import (checkout_do_projeto_acima,
                        dentro_do_repositorio, raiz_dos_dados)
from src.preprocess import (
    AudioInvalido,
    para_float_mono,
    preprocessar_arquivo,
    preprocessar_sinal,
)
from src.splits import CONJUNTOS, DIVISAO_DE_ENGENHARIA, sugerir_conjunto, validar_conjunto


# ----------------------------------------------------------------------------
# caminhos e validações
# ----------------------------------------------------------------------------
def _resolver(caminho):
    """Caminho de dado de participante: absoluto passa; relativo cai em `AFI_DADOS`.

    Relativo não resolve contra `RAIZ_PROJETO`: áudio, sidecar, cache e modelos ficariam dentro
    do caminho do repositório, apenas ignorados pelo git, e dado de participante não pode estar
    no repositório nem ignorado.
    """
    caminho = Path(caminho)
    alvo = caminho if caminho.is_absolute() else raiz_dos_dados() / caminho
    # Resolve os links antes de conferir: um caminho absoluto no config.yaml ou uma subpasta de
    # AFI_DADOS que seja link para dentro do repositório também são recusados, assim como
    # qualquer outro checkout do projeto.
    real = alvo.resolve()
    outro = checkout_do_projeto_acima(real)
    if dentro_do_repositorio(real) or outro is not None:
        raise ValueError(
            "O caminho de dado de participante {} cai dentro de um checkout do "
            "projeto ({}). É proibido dado de participante no caminho do "
            "repositório, mesmo ignorado; aponte caminhos.exemplos/store para "
            "fora dele.".format(alvo, outro or "este repositório"))
    return alvo


def _sufixo_engenharia(config):
    return (config.get("engenharia") or {}).get("sufixo_da_raiz", "_engenharia")


def _e_engenharia(pessoa):
    """A separação é pelo prefixo."""
    return isinstance(pessoa, str) and pessoa.upper().startswith("ENG")


def pasta_exemplos(config, pessoa=None):
    """A raiz separada garante ainda que: · descartar o teste de fumaça é apagar uma pasta, não
    filtrar arquivos; · a política de guarda clínica não se aplica por acidente a `ENG###`; · a
    retirada de participante não alcança dado de engenharia.
    """
    base = _resolver(config["caminhos"]["exemplos"])
    if pessoa is None or not _e_engenharia(pessoa):
        return base
    validar_nome_de_pessoa(pessoa)
    sufixo = _sufixo_engenharia(config)
    separada = base.parent / (base.name + sufixo)
    antiga = base / pessoa
    if antiga.is_dir() and any(antiga.glob("exemplo_*.wav")) and not separada.exists():
        raise ValueError(
            "{!r} tem gravações em {} (raiz de participante), mas "
            "dado de engenharia mora em {}.\n"
            "Mova a pasta:  mv {} {}\n"
            "Ou, se for descarte, apague-a, é dado de engenharia, não de "
            "participante.".format(pessoa, antiga, separada, antiga, separada / pessoa)
        )
    return separada


def pasta_store(config):
    return _resolver(config["caminhos"]["store"])


# Código de participante, neutro quanto ao grupo. O código não revela o grupo. O identificador
# vira nome de pasta no disco: um prefixo por grupo diria, a quem olhasse a pasta, quem tem AFI
# e quem é controle, uma reidentificação parcial sem abrir arquivo algum.
CODIGO_DE_PARTICIPANTE = re.compile(r"^P\d{3}$")
CODIGO_DE_ENGENHARIA = re.compile(r"^ENG\d{3}$")

# Grupos cujos dados são de pessoa real e por isso exigem código.
GRUPOS_DE_PARTICIPANTE_REAL = ("afi", "tipico")


def validar_nome_de_pessoa(pessoa):
    """Nome vira pasta no disco: rejeita o que permitiria escapar da pasta de exemplos.

    Esta função protege o sistema de arquivos. Quem protege o participante é
    `validar_codigo_de_participante`, chamada quando o grupo é real; os dois problemas têm
    causas e mensagens diferentes.
    """
    if not isinstance(pessoa, str) or not pessoa.strip():
        raise ValueError("O nome do participante não pode ser vazio.")
    if pessoa != pessoa.strip():
        raise ValueError(
            "O nome do participante não pode começar nem terminar com espaço; "
            "veio {!r}.".format(pessoa)
        )
    if any(c in pessoa for c in ("/", "\\", "\0")) or pessoa.startswith("."):
        raise ValueError(
            "Nome de participante inválido: {!r}, não use barras nem comece "
            "com ponto (o nome vira uma pasta em $AFI_DADOS/exemplos/).".format(pessoa)
        )
    return pessoa


def nome_sem_pastas(caminho):
    """Nome do arquivo sem as pastas, com `/` ou `\\` como separador.

    O banco e os registros guardam o caminho com o separador do sistema que
    ingeriu; `os.path.basename` no macOS não separa `\\`. Caminho vazio ou
    ausente devolve "", para que a comparação e a checagem de forma não
    quebrem."""
    if not caminho:
        return ""
    return str(caminho).replace("\\", "/").rsplit("/", 1)[-1]


def validar_codigo_de_participante(pessoa, grupo):
    """Participante entra por código, não por nome.

    O código é neutro quanto ao grupo: ele vira nome de pasta, e um prefixo por grupo revelaria
    quem tem AFI e quem é controle a quem olhasse o disco.
    """
    if grupo is None:
        return pessoa
    if grupo == "engenharia":
        if not CODIGO_DE_ENGENHARIA.match(pessoa):
            raise ValueError(
                "Voz de engenharia é identificada por ENG + três dígitos "
                "(ENG001, ENG002, … até ENG999); veio {!r}.\n"
                "O formato separa engenharia e participante numa listagem de pastas.".format(pessoa)
            )
        return pessoa
    if grupo in GRUPOS_DE_PARTICIPANTE_REAL and not CODIGO_DE_PARTICIPANTE.match(pessoa):
        raise ValueError(
            "Participante do grupo {!r} tem de ser identificado por código, não por "
            "nome: veio {!r}.\n"
            "Use P + três dígitos, P001, P002, … até P999. "
            "O código é o mesmo para "
            "AFI e típico: o grupo vive só no sidecar, porque o identificador vira "
            "nome de pasta e um prefixo por grupo revelaria quem é quem.\n"
            "A tabela que liga o código à identidade vive só na planilha clínica, "
            "fora deste sistema.\n"
            "Para voz de engenharia, use grupo='engenharia' com ENG001, ENG002, …"
            .format(grupo, pessoa)
        )
    return pessoa


def sha256_do_arquivo(caminho):
    """sha256 do conteúdo de um arquivo, em blocos (áudio pode ser grande)."""
    h = hashlib.sha256()
    with open(caminho, "rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def _slug(texto):
    """Nome seguro de pasta para chaves como 'facebook/wav2vec2-large-xlsr-53'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(texto))


# ----------------------------------------------------------------------------
# banco de exemplos rotulados
# ----------------------------------------------------------------------------
def _proximo_numero(pasta):
    # conta .wav E .json: um rótulo órfão (áudio apagado) mantém o número reservado, reciclá-lo
    # sobrescreveria a evidência da inconsistência
    numeros = []
    for arquivo in list(pasta.glob("exemplo_*.wav")) + list(pasta.glob("exemplo_*.json")):
        try:
            numeros.append(int(arquivo.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return max(numeros, default=0) + 1


GRUPOS = ("afi", "tipico", "engenharia")

DESCRICAO_DOS_GRUPOS = {
    "afi": "adolescente com Apraxia de Fala na Infância (grupo de interesse)",
    "tipico": "adolescente com desenvolvimento típico (grupo controle)",
    "engenharia": "voz de engenharia, pesquisador, sintético, teste de sistema. "
                  "não entra na análise do estudo.",
}


def validar_grupo(grupo):
    """Valida o grupo do participante; erro nomeia os valores aceitos.

    O grupo é propriedade do participante (não da gravação), mas é gravado em cada sidecar para
    que o banco continue reconstruível a partir dos arquivos, sem depender de um índice separado
    que pode dessincronizar.
    """
    if grupo not in GRUPOS:
        raise ValueError(
            "Grupo inválido {!r}, esperado um de {}.\n{}".format(
                grupo,
                list(GRUPOS),
                "\n".join("  {}: {}".format(g, d) for g, d in DESCRICAO_DOS_GRUPOS.items()),
            )
        )
    return grupo


def grupo_do_participante(config, pessoa):
    """Grupo já registrado para a pessoa, lido dos sidecars; None se nova."""
    grupos = set()
    for sidecar in sorted((pasta_exemplos(config, pessoa) / pessoa).glob("exemplo_*.json")):
        meta = _ler_sidecar(sidecar)
        grupos.add(meta["grupo"])
    if not grupos:
        return None
    if len(grupos) > 1:
        raise ValueError(
            "Banco inconsistente: o participante {!r} tem gravações em grupos "
            "diferentes ({}). Uma pessoa pertence a um grupo, corrija os "
            "sidecars antes de treinar.".format(pessoa, sorted(grupos))
        )
    return grupos.pop()


# ----------------------------------------------------------------------------
# sessão de gravação, a unidade que o LOSO deixa de fora
# ----------------------------------------------------------------------------
# formato, justificado aqui porque a escolha tem consequência metodológica:
#
#   sessão         inteiro por participante (1, 2, 3, ...), a unidade do LOSO
#   sessao_inicio  timestamp ISO da 1ª gravação da sessão (automático), a
#                  evidência de que as sessões são "separadas no tempo" (protocolo do estudo)
#
# por que o contador é a unidade e não a data: data colapsa duas sessões no mesmo
# dia (manhã e tarde viram uma) e parte uma sessão que cruza a meia-noite, e a
# sessão é a unidade da validação cruzada. A sessão é gravada no sidecar e não é
# recalculada pela posição da gravação.
#
# por que o timestamp também: torna auditável a exigência do protocolo de etapas
# "separadas no tempo", e é a covariável (hora do dia, fadiga) que permite separar
# efeito de canal de efeito de ordem de sessão.
#
# O que o código não pode garantir: que uma "sessão nova" esteja de fato separada no tempo. O
# código registra o timestamp e avisa quando o intervalo é curto. Não bloqueia: o registro
# não fixa intervalo mínimo entre sessões.
INTERVALO_SUSPEITO_ENTRE_SESSOES_S = 600  # 10 min, só para avisar, não bloqueia
# O espelho da constante acima: o padrão "continuar a sessão atual" é certo para o caso comum,
# mas com ele uma gravação de hoje entraria na sessão de uma semana atrás sem aviso, e o sidecar
# passaria a afirmar que treino e teste vieram do mesmo momento de registro, o oposto do que o
# protocolo exige.
CONTINUACAO_SUSPEITA_DE_SESSAO_S = 6 * 3600  # 6 h


def _diferenca_em_segundos(depois, antes):
    """Segundos entre dois timestamps ISO; None se algum for ilegível.

    Um lugar só para o cálculo, usado pelos dois avisos de sessão. Subtrair timestamp com fuso
    de timestamp sem fuso levanta TypeError, não ValueError; por isso o `except` cobre os dois.
    """
    try:
        return (
            _dt.datetime.fromisoformat(depois) - _dt.datetime.fromisoformat(antes)
        ).total_seconds()
    except (ValueError, TypeError):
        return None


def sessoes_do_participante(config, pessoa):
    """{numero_da_sessao: sessao_inicio} das gravações já no banco, ordenado.

    Devolve {} para pessoa nova. Lê os sidecars direto, como grupo_do_participante, passar por
    listar_exemplos levantaria "não tem exemplos gravados" na primeira gravação.
    """
    sessoes = {}
    for sidecar in sorted((pasta_exemplos(config, pessoa) / pessoa).glob("exemplo_*.json")):
        meta = _ler_sidecar(sidecar)
        numero = meta["sessao"]
        inicio = meta["sessao_inicio"]
        anterior = sessoes.get(numero)
        if numero not in sessoes or (inicio and (anterior is None or inicio < anterior)):
            sessoes[numero] = inicio
    return dict(sorted(sessoes.items()))


def validar_sessao(sessao):
    """Valida o número da sessão: inteiro >= 1. Erro nomeia o que se espera."""
    if isinstance(sessao, bool) or not isinstance(sessao, (int, np.integer)):
        raise ValueError(
            "A sessão de gravação deve ser um número inteiro >= 1 (1 para a "
            "primeira, 2 para a segunda...); veio {!r}. A sessão é a unidade que "
            "a validação entre sessões (LOSO) deixa de fora.".format(sessao)
        )
    if int(sessao) < 1:
        raise ValueError(
            "A sessão de gravação começa em 1; veio {!r}.".format(sessao)
        )
    return int(sessao)


# ----------------------------------------------------------------------------
# condições de gravação, a infraestrutura
# O protocolo do estudo exige "tipo de dispositivo, características do ambiente,
# presença de ruídos e eventuais intercorrências técnicas" sem fixar a lista.
#
# O que esta implementação garante é a infraestrutura: o bloco viaja inteiro,
# como dicionário aberto, do sidecar até a varredura. Acrescentar um campo
# depois não exige outra passada de motor, é o ponto da passada única.
CAMPOS_DE_CONDICOES_SUGERIDOS = ("dispositivo", "ambiente", "ruidos", "intercorrencias")


# Estrutura dos metadados de condição. O sim/não fica separado da descrição porque "não houve
# intercorrência" e "ninguém preencheu" são informações diferentes, e um campo de texto em
# branco não distingue as duas.
CONDICOES_DE_TEXTO_OBRIGATORIAS = ("dispositivo", "ambiente")
# {pergunta sim/não: campo de descrição exigido quando a resposta for "sim"}
CONDICOES_SIM_NAO = {
    "houve_ruido": "ruidos",
    "houve_intercorrencia": "intercorrencias",
}
SIM, NAO = "sim", "não"
# Contrato da página de coleta: três campos de texto por sessão e uma marca opcional por
# gravação. "nao_marcado" não significa "não houve", e por isso não há valor "nao" aqui.
CONDICOES_TEXTO_DA_SESSAO = ("dispositivo", "ambiente", "posicao")
MARCA_DA_GRAVACAO = "teve_barulho"
VALORES_DA_MARCA = ("sim", "nao_marcado")


def barulho_marcado(exemplo):
    """Diz se a família marcou a caixa de barulho da gravação: só "sim" conta; ausente, vazio
    ou "nao_marcado" não (Protocolo, seção 7: sem marca é não relatado). A única leitura da
    marca, usada pelo exportador (campo 23, item 6)."""
    marca = str(((exemplo.get("condicoes") or {}).get(MARCA_DA_GRAVACAO)) or "")
    return marca.strip().lower() == "sim"


NOMES_DAS_CONDICOES = {
    "dispositivo": "Dispositivo",
    "ambiente": "Ambiente",
    "houve_ruido": "Houve ruído?",
    "houve_intercorrencia": "Houve intercorrência?",
    "ruidos": "Descrição do ruído",
    "intercorrencias": "Descrição da intercorrência",
    "posicao": "Onde o celular fica",
    "teve_barulho": "Teve barulho ou interrupção",
}


def validar_condicoes_da_interface(condicoes):
    """Devolve (mensagem_de_erro, condicoes_limpas). Mensagem None = passou."""
    limpas = {
        campo: str(valor).strip()
        for campo, valor in (condicoes or {}).items()
        if valor is not None and str(valor).strip()
    }
    # ---- dois formatos de envio aceitos ---- Formato da página de coleta (`contrato_novo`):
    # campos por sessão, entre eles `posicao`, e a marca por gravação. Formato de duas perguntas
    # sim/não obrigatórias: o que a camada de demonstração envia.
    chaves = set(condicoes or {})
    contrato_novo = bool(chaves & ({MARCA_DA_GRAVACAO} | set(CONDICOES_TEXTO_DA_SESSAO)
                                   - set(CONDICOES_DE_TEXTO_OBRIGATORIAS)))
    if contrato_novo:
        faltando_sessao = [c for c in CONDICOES_TEXTO_DA_SESSAO if not limpas.get(c)]
        if faltando_sessao:
            return (
                # Texto para a família: sem Markdown (a página mostra texto puro) e sem código
                # interno.
                "Falta preencher: {}. Precisamos saber em que aparelho, em que "
                "cômodo e onde o celular fica, porque isso não dá para descobrir "
                "depois.".format(", ".join(NOMES_DAS_CONDICOES.get(c, c)
                                           for c in faltando_sessao)),
                limpas,
            )
        # A marca é opcional: ausente, vazia ou None passa. Só valor presente e não reconhecido
        # é defeito da página.
        if MARCA_DA_GRAVACAO in limpas and limpas[MARCA_DA_GRAVACAO] not in VALORES_DA_MARCA:
            return (
                # Só dispara se a página mandar valor inválido; o texto diz à família que o
                # defeito não é dela.
                "A gravação chegou num formato que o sistema não reconhece "
                "(marca {!r}). Não é nada que você tenha feito: avise quem te "
                "enviou o link.".format(limpas.get(MARCA_DA_GRAVACAO)),
                limpas,
            )
        return None, limpas
    # ---- formato de duas perguntas sim/não obrigatórias (demonstração) ----
    faltando = [c for c in CONDICOES_DE_TEXTO_OBRIGATORIAS if not limpas.get(c)]
    for pergunta in CONDICOES_SIM_NAO:
        if limpas.get(pergunta) not in (SIM, NAO):
            faltando.append(pergunta)
    if faltando:
        return (
            "Preencha **{}** antes de salvar.\n\nEstes campos são **obrigatórios** "
            "porque o metadado de gravação é **irrecuperável**: não se descobre depois "
            "em que aparelho ou cômodo a gravação foi feita, nem se houve ruído. "
            "E *não houve* é diferente de *ninguém preencheu*, por isso as duas "
            "perguntas começam sem resposta.".format(
                " · ".join(NOMES_DAS_CONDICOES[c] for c in faltando)
            ),
            limpas,
        )
    sem_descricao = [
        descricao
        for pergunta, descricao in CONDICOES_SIM_NAO.items()
        if limpas.get(pergunta) == SIM and not limpas.get(descricao)
    ]
    if sem_descricao:
        return (
            "Você respondeu **sim** e a descrição está vazia: preencha **{}**.\n\n"
            "*Sim* sem descrição perde a informação que o *sim* prometeu, "
            "fica sabendo que houve algo, e não o quê.".format(
                " · ".join(NOMES_DAS_CONDICOES[c] for c in sem_descricao)
            ),
            limpas,
        )
    # descrição de um "não" é resíduo de digitação: não entra no sidecar.
    for pergunta, descricao in CONDICOES_SIM_NAO.items():
        if limpas.get(pergunta) == NAO:
            limpas.pop(descricao, None)
    return None, limpas


# ----------------------------------------------------------------------------
# Condições da página sem texto livre (pré-registro, campo 11: arquivos e metadados com o
# código do participante, sem nome; Protocolo detalhado, seção 4: a análise recebe o aparelho
# "with no free text from the family").
#
# O banco guarda só o que o registro pede, em categorias: o cômodo, a posição do celular, se há
# algo diferente no dia (sim ou não), a ajuda além da frase-modelo (sim ou não), a marca do
# barulho, a identificação do navegador e, da resposta "Em que aparelho?", só as palavras que
# a classificação da plataforma usa (sistema, marca, linha e número do modelo). O resto da
# resposta (por exemplo "celular da mãe") e a descrição de "algo diferente" (por exemplo
# "resfriado") não entram. O sidecar do Drive, na conta do projeto, continua com o texto que a
# família escreveu; `texto_livre_reduzido` lista os campos que foram reduzidos aqui, para a
# revisão humana saber onde olhar.
COMODOS_DA_PAGINA = ("sala", "quarto", "cozinha", "escritorio", "consultorio", "outro")
POSICOES_DA_PAGINA = ("apoiado", "na_mao", "outro")
RESPOSTAS_SIM_NAO = ("sim", "nao")
SEM_MARCA_OU_SISTEMA = "[sem marca ou sistema]"
CAMPO_DO_TEXTO_REDUZIDO = "texto_livre_reduzido"
_NEGATIVAS = ("nao", "nada", "nenhum", "nenhuma", "nao houve", "normal", "-")
# chaves que a página manda nas condições e que o banco guarda depois do filtro
_CONDICOES_DA_PAGINA = ("dispositivo", "ambiente", "posicao", "algo_diferente",
                        "ajuda_alem_do_modelo", "navegador", MARCA_DA_GRAVACAO,
                        *CONDICOES_SIM_NAO)
_PALAVRA_DO_COMODO = {"sala": "sala", "quarto": "quarto", "cozinha": "cozinha",
                      "escritorio": "escritorio", "consultorio": "consultorio"}
_PALAVRA_DA_POSICAO = {"apoiado": "apoiado", "mesa": "apoiado", "suporte": "apoiado",
                       "tripe": "apoiado", "mao": "na_mao"}
_TERMO_DE_MODELO = re.compile(r"\A(?:[a-z]{0,2}\d{1,3}[a-z]{0,2})\Z")


def _sem_acento(texto):
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFD", str(texto).lower())
                   if unicodedata.category(c) != "Mn")


def _categoria(texto, categorias, palavras):
    bruto = _sem_acento(texto).strip().replace(" ", "_")
    if bruto in categorias:
        return bruto
    for termo in re.findall(r"[a-z]+", _sem_acento(texto)):
        if termo in palavras:
            return palavras[termo]
    return "outro"


def dispositivo_sem_texto_livre(texto):
    """Só os termos da resposta "Em que aparelho?" que a classificação da plataforma usa
    (`src/exportar_acertos.py`): palavras de sistema e de marca, sufixos de modelo e um número
    curto de modelo (13, A14, G84). O número só passa logo depois de uma palavra conhecida
    ("iPhone 13", "Moto G84", "Redmi Note 12") ou colado a ela ("iphone13"), e só um por
    resposta: pedaços de documento, de telefone ou uma idade não passam. Nome de pessoa e
    parentesco não passam. Sem nenhum termo, `SEM_MARCA_OU_SISTEMA`."""
    from src import exportar_acertos as e

    conhecidas = (set(e.PALAVRAS_DO_IOS) | set(e.PALAVRAS_DO_ANDROID)
                  | set(e.FABRICANTE_PELA_PALAVRA) | set(e.SUFIXOS_DE_MODELO))
    termos, anterior, com_numero = [], None, False
    for termo in re.findall(r"[a-z0-9]+", _sem_acento(texto)):
        letras = re.match(r"[a-z]+", termo)
        if termo in conhecidas:
            termos.append(termo)
        elif (not com_numero and anterior in conhecidas
              and _TERMO_DE_MODELO.match(termo)):
            termos.append(termo)
            com_numero = True
        elif (not com_numero and letras and letras.group(0) in conhecidas
              and _TERMO_DE_MODELO.match(termo[letras.end():] or "x")):
            # "iPhone13", "galaxy-a54" já separado: a marca colada ao número
            termos.append(termo)
            com_numero = True
        anterior = termo
    return " ".join(termos) if termos else SEM_MARCA_OU_SISTEMA


CAMPO_DA_IMPRESSAO_DO_APARELHO = "dispositivo_impressao"
ARQUIVO_DO_SAL_DAS_IMPRESSOES = "sal_das_impressoes"


class SalDasImpressoesAusente(ValueError):
    """O banco já tem impressões do aparelho e o sal que as fez não está no store."""


def _ha_impressao_no_banco(config):
    base = pasta_exemplos(config)
    if not base.is_dir():
        return False
    for sidecar in base.glob("*/exemplo_*.json"):
        try:
            if '"{}"'.format(CAMPO_DA_IMPRESSAO_DO_APARELHO) in sidecar.read_text(
                    encoding="utf-8"):
                return True
        except OSError:
            continue
    return False


def sal_das_impressoes(config):
    """O sal local das impressões do aparelho, em `<store>/sal_das_impressoes` (criado na
    primeira gravação, com permissão 0600). Fica no banco, fora do repositório.

    Sem o arquivo e com o banco já guardando impressões (store movido ou restaurado sem o sal),
    um sal novo faria toda sessão seguinte sair como troca de aparelho: levanta
    `SalDasImpressoesAusente`, e a ingestão para até o sal ser restaurado."""
    caminho = pasta_store(config) / ARQUIVO_DO_SAL_DAS_IMPRESSOES
    if not caminho.exists():
        if _ha_impressao_no_banco(config):
            raise SalDasImpressoesAusente(
                "o banco já tem impressões do aparelho (campo {}) e o sal que as fez não "
                "está em {}: restaure o arquivo do sal da cópia do store. Um sal novo faria "
                "toda sessão seguinte sair como troca de aparelho".format(
                    CAMPO_DA_IMPRESSAO_DO_APARELHO, caminho))
        caminho.parent.mkdir(parents=True, exist_ok=True)
        descritor = os.open(caminho, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descritor, "w", encoding="utf-8") as f:
            f.write(os.urandom(32).hex())
    return caminho.read_text(encoding="utf-8").strip()


def _marcas_sem_peso():
    """Nomes de fabricante e as linhas que só repetem o fabricante (Galaxy, Moto): a presença
    deles na resposta não distingue um aparelho de outro."""
    from src import exportar_acertos as e

    return frozenset(e.FABRICANTE_PELA_PALAVRA.values()) | {"galaxy", "moto"}


def texto_normalizado_do_aparelho(texto):
    """A resposta "Em que aparelho?" normalizada para a impressão: sem acento, em minúsculas,
    só letras e dígitos; sem os nomes de fabricante e de linha de `_marcas_sem_peso` quando sobra
    outra palavra; tudo junto, sem espaço. Assim "iPhone 13" = "iphone13", "Galaxy A14" =
    "Samsung Galaxy A14" = "Samsung A14" e "Moto G84" = "motorola g84". Continua diferente: outra
    palavra a mais ou a menos ("celular da mãe" e "o celular da mãe"), outra ordem das palavras
    que não são marca ("13 iPhone") e erro de digitação."""
    palavras = re.findall(r"[a-z0-9]+", _sem_acento(texto or ""))
    sem_marca = [p for p in palavras if p not in _marcas_sem_peso()]
    return "".join(sem_marca or palavras)


def impressao_do_aparelho(texto, sal):
    """A impressão da resposta "Em que aparelho?": HMAC-SHA256 com o sal local do texto
    normalizado (`texto_normalizado_do_aparelho`), 16 caracteres.

    Serve só para comparar sessões (campo 11: mudança no meio do estudo). A redução a marca e
    modelo junta "celular da mãe" e "celular do pai" no mesmo valor; a impressão os separa sem
    guardar o texto. Resposta vazia não tem impressão.
    """
    import hmac

    normal = texto_normalizado_do_aparelho(texto)
    if not normal:
        return ""
    return hmac.new(str(sal).encode("utf-8"), normal.encode("utf-8"),
                    hashlib.sha256).hexdigest()[:16]


def condicoes_sem_texto_livre(condicoes, sal=None):
    """As condições da página reduzidas a categorias, para o banco. Chave fora da lista da
    página não entra; `texto_livre_reduzido` diz quais campos mudaram (vazio: nenhum). Com
    `sal`, a resposta do aparelho deixa também a impressão (`impressao_do_aparelho`)."""
    condicoes = condicoes or {}
    saida, reduzidos = {}, []
    if sal is not None and str(condicoes.get("dispositivo") or "").strip():
        saida[CAMPO_DA_IMPRESSAO_DO_APARELHO] = impressao_do_aparelho(
            condicoes["dispositivo"], sal)
    for campo, valor in condicoes.items():
        if campo not in _CONDICOES_DA_PAGINA:
            reduzidos.append(campo)
            continue
        texto = str(valor).strip()
        if campo == "dispositivo":
            novo = dispositivo_sem_texto_livre(texto)
        elif campo == "ambiente":
            novo = _categoria(texto, COMODOS_DA_PAGINA, _PALAVRA_DO_COMODO)
        elif campo == "posicao":
            novo = _categoria(texto, POSICOES_DA_PAGINA, _PALAVRA_DA_POSICAO)
        elif campo == "algo_diferente":
            sem = _sem_acento(texto).strip(" .!")
            novo = "nao" if sem in ("",) + _NEGATIVAS else "sim"
        elif campo in CONDICOES_SIM_NAO:
            # formato de duas perguntas (demonstração, só engenharia): fica o sim ou não, sem a
            # descrição
            novo = texto if texto in (SIM, NAO) else "sim"
        elif campo == "ajuda_alem_do_modelo":
            novo = _sem_acento(texto).strip()
            if novo not in RESPOSTAS_SIM_NAO:
                reduzidos.append(campo)
                continue
        elif campo == "navegador":
            # o identificador que o navegador manda (`navigator.userAgent`), nunca texto da
            # família: outra coisa nesse campo não entra
            if not re.match(r"Mozilla/\d", texto):
                reduzidos.append(campo)
                continue
            novo = texto[:120]
        else:
            novo = texto
        if novo != texto:
            reduzidos.append(campo)
        saida[campo] = novo
    saida[CAMPO_DO_TEXTO_REDUZIDO] = ",".join(sorted(set(reduzidos)))
    return saida


def validar_condicoes(condicoes):
    """Valida o bloco de condições de gravação: dicionário de texto → texto.

    O que se valida é a forma (dicionário plano, serializável), porque é o que o resto do
    sistema assume. Levanta ValueError se a forma não serve.
    """
    if condicoes is None:
        return {}
    if not isinstance(condicoes, dict):
        raise ValueError(
            "As condições de gravação devem vir num dicionário {{campo: valor}}, "
            "veio {}. Campos sugeridos: {}.".format(
                type(condicoes).__name__, list(CAMPOS_DE_CONDICOES_SUGERIDOS)
            )
        )
    limpo = {}
    for campo, valor in condicoes.items():
        if not isinstance(campo, str) or not campo.strip():
            raise ValueError(
                "Nome de campo inválido nas condições de gravação: {!r}.".format(campo)
            )
        if valor is None:
            continue
        if not isinstance(valor, (str, int, float, bool)):
            raise ValueError(
                "A condição {!r} tem valor de tipo {}, use texto ou número, "
                "para que o sidecar continue legível por humano.".format(
                    campo, type(valor).__name__
                )
            )
        limpo[campo.strip()] = valor if not isinstance(valor, str) else valor.strip()
    return limpo


def _carimbo_com_fuso(gravado_em):
    """O carimbo `gravado_em` no fuso local, em ISO 8601; recusa data ilegível ou sem fuso."""
    try:
        carimbo = _dt.datetime.fromisoformat(str(gravado_em).replace("Z", "+00:00"))
    except ValueError:
        raise ValueError("gravado_em {!r} não é uma data ISO 8601.".format(gravado_em))
    if carimbo.tzinfo is None:
        raise ValueError("gravado_em {!r} não tem fuso: sem ele não se sabe o dia da "
                         "gravação.".format(gravado_em))
    return carimbo.astimezone().isoformat(timespec="seconds")


def _grupo_da_gravacao(config, pessoa, grupo):
    """O grupo da gravação: obrigatório na primeira gravação do participante; depois vem dos
    sidecars dele e não muda."""
    grupo_atual = grupo_do_participante(config, pessoa)
    if grupo is None:
        if grupo_atual is None:
            raise ValueError(
                "O participante {!r} é novo no banco e precisa de um grupo. "
                "Informe grupo= com um de {}.\n{}".format(
                    pessoa, list(GRUPOS),
                    "\n".join("  {}: {}".format(g, d)
                              for g, d in DESCRICAO_DOS_GRUPOS.items())))
        return grupo_atual
    validar_grupo(grupo)
    if grupo_atual is not None and grupo != grupo_atual:
        raise ValueError(
            "O participante {!r} já está registrado no grupo {!r} e não pode "
            "receber gravações como {!r}, uma pessoa pertence a um grupo. "
            "Se o grupo estava errado, corrija os sidecars já gravados.".format(
                pessoa, grupo_atual, grupo))
    return grupo


def _sessao_da_gravacao(config, pessoa, sessao, agora):
    """(sessão, início da sessão) da gravação que entra.

    Sem `sessao`, a gravação continua a sessão atual. A sessão não volta atrás nem pula
    número (campo 22: a ordem do protocolo é sempre seguida). Os avisos não bloqueiam:
    gravação que entra numa sessão começada há muito tempo, e sessão nova logo depois da
    anterior ou sem como conferir o intervalo.
    """
    sessoes = sessoes_do_participante(config, pessoa)
    ultima = max(sessoes) if sessoes else 0
    if sessao is None:
        sessao = ultima if ultima >= 1 else 1
    else:
        sessao = validar_sessao(sessao)
        if sessao > ultima + 1:
            raise ValueError(
                "O participante {!r} está na sessão {} e a próxima só pode ser "
                "{}, veio {}. Numeração com buraco quebraria a validação entre "
                "sessões (LOSO), que conta sessões, não datas.".format(
                    pessoa, ultima, ultima + 1, sessao))
        if sessao < ultima:
            raise ValueError(
                "O participante {!r} já está na sessão {} e não pode receber "
                "gravação na sessão {}, sessão não volta atrás. Uma gravação de "
                "hoje dentro de uma sessão antiga afirmaria que ela veio de outro "
                "momento de registro. Para continuar a sessão atual, não passe "
                "`sessao`; para começar outra, use {}.".format(
                    pessoa, ultima, sessao, ultima + 1))
    # sessão antiga sem `sessao_inicio` (None) continua sem início; só a sessão nova recebe
    # o carimbo desta gravação
    sessao_inicio = sessoes[sessao] if sessao in sessoes else agora

    if sessao in sessoes and sessoes[sessao] is not None:
        atraso = _diferenca_em_segundos(agora, sessoes[sessao])
        if atraso is not None and atraso > CONTINUACAO_SUSPEITA_DE_SESSAO_S:
            warnings.warn(
                "Esta gravação está entrando na sessão {} de {!r}, que começou há "
                "{:.1f} h. Se é outro momento de registro, ela deveria ser uma "
                "sessão nova (sessao={}): o protocolo exige que treino e teste "
                "venham de etapas diferentes, e continuar a sessão antiga faz o "
                "sidecar afirmar que vieram da mesma. Avisa e não bloqueia, "
                "sessão longa legítima existe.".format(
                    sessao, pessoa, atraso / 3600, sessao + 1),
                UserWarning, stacklevel=3)

    if sessao == ultima + 1 and ultima >= 1:
        anterior = sessoes.get(ultima)
        if anterior is None:
            warnings.warn(
                "A sessão {} de {!r} começou, mas não foi possível verificar o "
                "intervalo desde a sessão {}: ela não tem `sessao_inicio` "
                "registrado (sidecar antigo). O protocolo exige "
                "etapas separadas no tempo, confira à mão.".format(
                    sessao, pessoa, ultima),
                UserWarning, stacklevel=3)
        else:
            delta = _diferenca_em_segundos(agora, anterior)
            if delta is not None and 0 <= delta < INTERVALO_SUSPEITO_ENTRE_SESSOES_S:
                warnings.warn(
                    "A sessão {} de {!r} começou {:.0f}s depois da sessão {}. O "
                    "protocolo exige etapas separadas no tempo, e treino e teste "
                    "vindos do mesmo momento é o vazamento que ele proíbe. "
                    "Confirme que é mesmo uma sessão nova, o intervalo mínimo não "
                    "é fixado no pré-registro, por isso isto avisa e não "
                    "bloqueia.".format(sessao, pessoa, delta, ultima),
                    UserWarning, stacklevel=3)
    return sessao, sessao_inicio


def _conjunto_da_gravacao(config, pessoa, pasta, rotulo, sessao, conjunto):
    """(conjunto, origem) da gravação. Uma frase tem um conjunto só por sessão.

    Gravação de participante sem conjunto é recusada: o conjunto é o da sessão (campo 07) e
    vem com o envio. No banco de engenharia sem sessões, vale a divisão posicional
    (`sugerir_conjunto`).
    """
    ja_nesta_sessao = _conjunto_da_frase_na_sessao(pasta, rotulo, sessao)
    if conjunto is None:
        if not _e_engenharia(pessoa):
            raise ValueError(
                "A gravação de {!r} chegou sem o conjunto. O conjunto de uma gravação de "
                "participante é o da sessão (treino nas sessões 1 e 2, consistência nas 3 "
                "e 4, teste nas 5 e 6; campo 07) e vem com o envio.".format(pessoa))
        conjunto = sugerir_conjunto(
            (config.get("splits") or DIVISAO_DE_ENGENHARIA)["fracoes"],
            _contagens_da_classe(pasta, rotulo), conjunto_da_sessao=ja_nesta_sessao)
        return conjunto, "sugerido"
    validar_conjunto(conjunto)
    if ja_nesta_sessao is not None and ja_nesta_sessao != conjunto:
        raise ValueError(
            "A frase {!r} de {!r} já está em {!r} na sessão {}, não é possível "
            "gravá-la como {!r} na mesma sessão.\n"
            "O protocolo exige que treino e teste venham de etapas diferentes, e "
            "os dois no mesmo momento de registro é o vazamento que ele proíbe. "
            "Para gravar {!r} desta frase, comece uma sessão nova.".format(
                rotulo, pessoa, ja_nesta_sessao, sessao, conjunto, conjunto))
    return conjunto, "explicito"


def _exigir_o_mesmo_canal_na_sessao(pasta, sessao, condicoes):
    """Recusa a gravação com aparelho ou cômodo declarado diferente do resto da sessão."""
    canal_agora = canal_da_gravacao(condicoes)
    canal_antes = _canal_da_sessao(pasta, sessao) if canal_agora is not None else None
    if canal_antes is None or canal_antes == canal_agora:
        return
    mudou = [
        "{}: “{}” → “{}”".format(
            {"dispositivo": "aparelho", "ambiente": "cômodo"}.get(campo, campo), antes, agora)
        for campo, antes, agora in zip(CAMPOS_DO_CANAL, canal_antes, canal_agora)
        if antes != agora]
    raise ValueError(
        "A gravação não foi guardada: o canal de gravação mudou dentro da "
        "sessão {} ({}). Cada sessão precisa ser feita toda no mesmo aparelho "
        "e no mesmo cômodo. Volte para como estava no começo da sessão e grave "
        "de novo. Se não der, pare por hoje e continue em outro dia.".format(
            sessao, "; ".join(mudou)))


def salvar_exemplo(config, pessoa, sinal, taxa_origem, rotulo, conjunto=None, grupo=None,
                   sessao=None, condicoes=None, gravado_em=None, medidas_da_pagina=None):
    """Confere e guarda uma gravação com o sidecar dela; devolve o caminho do .wav.

    Valem as regras do banco (cabeçalho do módulo): código do participante, grupo, sessão em
    ordem, um conjunto por frase e sessão, mesmo aparelho e cômodo na sessão, áudio aceito
    pela padronização e original não sobrescrito. O áudio é guardado em um canal, na taxa
    original, sem corte nem normalização.
    """
    validar_nome_de_pessoa(pessoa)
    if medidas_da_pagina is not None and not isinstance(medidas_da_pagina, dict):
        raise ValueError(
            "As medidas da página devem vir num dicionário; veio {}."
            .format(type(medidas_da_pagina).__name__))
    if gravado_em is not None:
        gravado_em = _carimbo_com_fuso(gravado_em)
    if not isinstance(rotulo, str) or not rotulo.strip():
        raise ValueError("O rótulo da frase não pode ser vazio.")
    rotulo = rotulo.strip()
    grupo = _grupo_da_gravacao(config, pessoa, grupo)
    # o formato do código depende do grupo, já resolvido
    validar_codigo_de_participante(pessoa, grupo)
    if not (isinstance(taxa_origem, (int, np.integer)) and taxa_origem > 0):
        raise ValueError(
            "taxa_origem deve ser um inteiro positivo (Hz); veio {!r}.".format(taxa_origem)
        )
    agora = gravado_em or _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    sessao, sessao_inicio = _sessao_da_gravacao(config, pessoa, sessao, agora)
    condicoes = validar_condicoes(condicoes)
    pasta = pasta_exemplos(config, pessoa) / pessoa
    conjunto, origem_do_conjunto = _conjunto_da_gravacao(
        config, pessoa, pasta, rotulo, sessao, conjunto)
    _exigir_o_mesmo_canal_na_sessao(pasta, sessao, condicoes)

    # a gravação só entra se a padronização a aceita
    preprocessar_sinal(sinal, taxa_origem, config)
    mono = para_float_mono(sinal, mono=True)

    pasta.mkdir(parents=True, exist_ok=True)
    base = pasta / "exemplo_{:04d}".format(_proximo_numero(pasta))
    caminho_wav = base.with_suffix(".wav")
    if caminho_wav.exists() or base.with_suffix(".json").exists():
        raise ValueError(
            "Já existe {} no banco de {!r}, o original não é "
            "sobrescrito.\n"
            "Isto não deveria acontecer no fluxo normal: significa que o contador "
            "de gravações e o disco divergiram. Confira a pasta antes de gravar de "
            "novo.".format(caminho_wav.name, pessoa)
        )
    sf.write(caminho_wav, mono, int(taxa_origem), subtype="FLOAT")
    sidecar_conteudo = {
        "rotulo": rotulo,
        "conjunto": conjunto,
        "grupo": grupo,
        "sessao": int(sessao),
        "sessao_inicio": sessao_inicio,
        # carimbo desta gravação; `agenda.py` o lê para a regra de uma sessão por dia
        "gravado_em": agora,
        "condicoes": condicoes,
        "conjunto_origem": origem_do_conjunto,
        "sha256_audio": sha256_do_arquivo(caminho_wav),
        "taxa_origem": int(taxa_origem),
        **medidas_do_sinal(
            mono, taxa_origem, config["audio"]["cortar_silencio"]["top_db"]
        ),
    }
    if medidas_da_pagina is not None:
        sidecar_conteudo["medidas_da_pagina"] = medidas_da_pagina
    with open(base.with_suffix(".json"), "w", encoding="utf-8") as arquivo:
        json.dump(sidecar_conteudo, arquivo, ensure_ascii=False, indent=2)
    # o hash do sidecar vai para o registro fora da pasta do participante
    from src import registro_de_integridade

    registro_de_integridade.anotar(config, pessoa, base.with_suffix(".json").name,
                                   sidecar_conteudo)
    return caminho_wav


def _ler_sidecar(sidecar):
    """Lê e valida um sidecar de exemplo; qualquer defeito nomeia o arquivo."""
    try:
        with open(sidecar, encoding="utf-8") as arquivo:
            meta = json.load(arquivo)
    except (json.JSONDecodeError, UnicodeDecodeError) as erro:
        raise ValueError(
            "Banco inconsistente: o arquivo de rótulo {} está ilegível "
            "({}). Restaure ou apague esse exemplo.".format(sidecar, erro)
        ) from erro
    # `sessao`, `sessao_inicio` e `condicoes` são opcionais no arquivo de rótulo, ao contrário
    # do `grupo`.
    meta.setdefault("sessao", 1)
    meta.setdefault("sessao_inicio", None)
    meta.setdefault("condicoes", {})

    faltando = [chave for chave in ("rotulo", "conjunto", "grupo") if chave not in meta]
    if faltando:
        raise ValueError(
            "Banco inconsistente: {} está sem as chaves {}. Adicione as "
            "chaves ao arquivo ou regrave o exemplo. O campo 'grupo' é obrigatório "
            "(um de {}): sem ele, o entre-pessoas não sabe em quem pode "
            "treinar.".format(sidecar, faltando, list(GRUPOS))
        )
    if meta["conjunto"] not in CONJUNTOS:
        raise ValueError(
            "Banco inconsistente: {} tem conjunto inválido {!r}, esperado um "
            "de {}.".format(sidecar, meta["conjunto"], list(CONJUNTOS))
        )
    if meta["grupo"] not in GRUPOS:
        raise ValueError(
            "Banco inconsistente: {} tem grupo inválido {!r}, esperado um de "
            "{}.".format(sidecar, meta["grupo"], list(GRUPOS))
        )
    try:
        meta["sessao"] = validar_sessao(meta["sessao"])
    except ValueError as erro:
        raise ValueError(
            "Banco inconsistente: {} tem sessão inválida, {}".format(sidecar, erro)
        ) from erro
    # `sessao_inicio` é validado aqui: um timestamp sem fuso (por exemplo, num sidecar editado à
    # mão) faria o cálculo do intervalo estourar em TypeError cru, em inglês, bloqueando
    # qualquer gravação nova da pessoa.
    if meta["sessao_inicio"] is not None:
        if not isinstance(meta["sessao_inicio"], str):
            raise ValueError(
                "Banco inconsistente: {} tem 'sessao_inicio' que não é texto ({}). "
                "Esperado timestamp ISO com fuso, como "
                "'AAAA-MM-DDThh:mm:ss-03:00', ou ausente.".format(
                    sidecar, type(meta["sessao_inicio"]).__name__
                )
            )
        try:
            momento = _dt.datetime.fromisoformat(meta["sessao_inicio"])
        except ValueError as erro:
            raise ValueError(
                "Banco inconsistente: {} tem 'sessao_inicio' ilegível ({!r}), "
                "esperado timestamp ISO.".format(sidecar, meta["sessao_inicio"])
            ) from erro
        if momento.tzinfo is None:
            raise ValueError(
                "Banco inconsistente: {} tem 'sessao_inicio' sem fuso horário "
                "({!r}). Sem fuso não se compara com os outros e o cálculo do "
                "intervalo entre sessões falha, acrescente o fuso.".format(
                    sidecar, meta["sessao_inicio"]
                )
            )
    if not isinstance(meta["condicoes"], dict):
        raise ValueError(
            "Banco inconsistente: {} tem 'condicoes' que não é um dicionário "
            "({}). O bloco de condições de gravação é {{campo: valor}}.".format(
                sidecar, type(meta["condicoes"]).__name__)
        )
    return meta


def _conjunto_da_frase_na_sessao(pasta, rotulo, sessao):
    """O conjunto que esta frase já ocupa nesta sessão, ou None.

    Só lê sidecars; não escreve nada. O primeiro encontrado basta: a própria regra garante que
    não há dois conjuntos diferentes para (frase, sessão).
    """
    for sidecar in sorted(pasta.glob("exemplo_*.json")) if pasta.is_dir() else []:
        meta = _ler_sidecar(sidecar)
        if meta["rotulo"] == rotulo and meta["sessao"] == sessao:
            return meta["conjunto"]
    return None


# O canal delimita a sessão. Os campos que, juntos, identificam a cadeia de gravação. Trocar
# qualquer um deles encerra a sessão: o que separa uma sessão da seguinte é o canal, não o
# relógio.
CAMPOS_DO_CANAL = ("dispositivo", "ambiente")


def medidas_do_sinal(sinal, taxa, top_db):
    """Duração e fração de silêncio da gravação, os dois confundidores medidos."""
    import numpy as np

    from src.preprocess import cortar_silencio, para_float_mono

    # A conversão pode levantar antes da guarda `if total == 0`: áudio vazio faz
    # `para_float_mono` recusar.
    try:
        mono = np.asarray(para_float_mono(sinal, mono=True), dtype=float)
    except Exception:                                      # noqa: BLE001
        return {"duracao_s": 0.0, "fracao_de_silencio": None}
    total = len(mono)
    if total == 0 or taxa <= 0:
        return {"duracao_s": 0.0, "fracao_de_silencio": None}
    try:
        aparado = cortar_silencio(mono, top_db=top_db)
    except Exception:                                      # noqa: BLE001
        # a medida é auxiliar: se o corte falhar, o campo sai None em vez de derrubar a
        # gravação. Perder o metadado é ruim; perder o áudio é pior.
        return {"duracao_s": round(total / float(taxa), 4), "fracao_de_silencio": None}
    return {
        "duracao_s": round(total / float(taxa), 4),
        "fracao_de_silencio": round(1.0 - (len(aparado) / total), 4),
    }


def canal_da_gravacao(condicoes):
    """A impressão do canal, ou None quando não há o que comparar.

    Na coleta real os dois campos são obrigatórios, então o canal existe sempre.
    """
    valores = [str((condicoes or {}).get(c, "")).strip() for c in CAMPOS_DO_CANAL]
    if not all(valores):
        return None
    return tuple(valores)


def _canal_da_sessao(pasta, sessao):
    """O canal que esta sessão já usa, ou None. Só lê sidecars."""
    for sidecar in sorted(pasta.glob("exemplo_*.json")) if pasta.is_dir() else []:
        meta = _ler_sidecar(sidecar)
        if meta["sessao"] != sessao:
            continue
        canal = canal_da_gravacao(meta.get("condicoes"))
        if canal is not None:
            return canal
    return None


def _contagens_da_classe(pasta, rotulo):
    """{conjunto: n} dos exemplos já gravados desta classe (só lê sidecars)."""
    contagens = {}
    for sidecar in sorted(pasta.glob("exemplo_*.json")) if pasta.is_dir() else []:
        meta = _ler_sidecar(sidecar)
        if meta["rotulo"] == rotulo:
            contagens[meta["conjunto"]] = contagens.get(meta["conjunto"], 0) + 1
    return contagens


def listar_exemplos(config, pessoa):
    """Lista os exemplos de uma pessoa: [{numero, caminho, rótulo, conjunto, taxa_origem}], em
    ordem de número.

    Banco inconsistente é erro barulhento: .wav sem .json (áudio sem rótulo), .json sem .wav
    (rótulo sem áudio), sidecar ilegível ou sem as chaves, cada erro diz qual
    arquivo.
    """
    validar_nome_de_pessoa(pessoa)
    pasta = pasta_exemplos(config, pessoa) / pessoa

    exemplos = []
    for caminho_wav in sorted(pasta.glob("exemplo_*.wav")) if pasta.is_dir() else []:
        sidecar = caminho_wav.with_suffix(".json")
        if not sidecar.exists():
            raise ValueError(
                "Banco inconsistente: o áudio {} não tem o arquivo de rótulo "
                "({}). Apague o .wav órfão ou restaure o .json.".format(
                    caminho_wav.name, sidecar.name
                )
            )
        meta = _ler_sidecar(sidecar)
        exemplos.append(
            {
                "numero": int(caminho_wav.stem.split("_")[1]),
                "caminho": caminho_wav,
                "rotulo": str(meta["rotulo"]),
                "conjunto": meta["conjunto"],
                "grupo": meta["grupo"],
                # sessão: unidade do LOSO · condições: bloco aberto de gravação
                "sessao": meta["sessao"],
                "sessao_inicio": meta["sessao_inicio"],
                # carimbo desta gravação; o dia de cada gravação não é o dia do início da sessão
                # quando a sessão atravessa a meia-noite ou continua noutro dia. None em sidecar
                # antigo, sem o campo.
                "gravado_em": meta.get("gravado_em"),
                "condicoes": meta["condicoes"],
                "taxa_origem": meta.get("taxa_origem"),
            }
        )

    if pasta.is_dir():
        for sidecar in sorted(pasta.glob("exemplo_*.json")):
            if not sidecar.with_suffix(".wav").exists():
                raise ValueError(
                    "Banco inconsistente: o rótulo {} não tem o áudio "
                    "correspondente ({}).".format(sidecar.name, sidecar.with_suffix(".wav").name)
                )

    if not exemplos:
        raise ValueError(
            "Participante {!r} não tem exemplos gravados, grave ou importe "
            "exemplos antes.".format(pessoa)
        )
    return exemplos


def listar_participantes(config):
    """Pessoas com ao menos um exemplo no banco (ordem alfabética)."""
    sufixo = _sufixo_engenharia(config)
    principal = _resolver(config["caminhos"]["exemplos"])
    raizes = [principal, principal.parent / (principal.name + sufixo)]
    pessoas = set()
    for base in raizes:
        if not base.is_dir():
            continue
        for pasta in base.iterdir():
            if pasta.is_dir() and _tem_exemplo(pasta):
                pessoas.add(pasta.name)
    return sorted(pessoas)


def doadores_do_grupo_com_afi(config):
    """Todo `P###` do grupo com AFI com ao menos uma gravação de treino válida no banco.

    Campos 15 e 18 e Protocolo, seção 2: os doadores do Entre-pessoas são todos os outros
    participantes com AFI com gravações de treino válidas, elegíveis ou não, inclusive quem
    parou antes do teste. Válida é a
    gravação que fica depois das classes 1 e 2 (`carregar_banco_de_sinais`).
    """
    doadores = []
    for pessoa in listar_participantes(config):
        if not CODIGO_DE_PARTICIPANTE.match(pessoa):
            continue
        if {e["grupo"] for e in listar_exemplos(config, pessoa)} != {"afi"}:
            continue
        try:
            dados = carregar_banco_de_sinais(config, [pessoa])[pessoa]
        except AudioInvalido:
            continue  # nenhuma gravação válida: não doa
        if "treino" in dados["conjuntos"]:
            doadores.append(pessoa)
    return doadores


def populacao_da_varredura(config, participantes, doadores=None):
    """Os participantes avaliados e os doadores com AFI, em ordem: a população da seleção do
    Entre-pessoas e do igualado (campos 15 e 18)."""
    if doadores is None:
        doadores = doadores_do_grupo_com_afi(config)
    return sorted(set(str(p) for p in participantes) | set(doadores))


def _tem_exemplo(pasta):
    """Diz se a pasta tem `exemplo_*.wav` ou `exemplo_*.json`.

    Usa `os.scandir` em vez de `Path.glob`, que engole o `PermissionError`: uma subpasta
    ilegível sumiria da população sem aviso. O erro sai com motivo em PT-BR.
    """
    try:
        with os.scandir(pasta) as entradas:
            return any(e.name.startswith("exemplo_") and e.name.endswith((".wav", ".json"))
                       for e in entradas)
    except PermissionError as erro:
        raise PermissionError(
            "Pasta do banco ilegível ({}): quem está nela não pode ser listado, e "
            "sairia da população sem aviso. Corrija a permissão e execute de novo."
            .format(pasta)
        ) from erro


# ----------------------------------------------------------------------------
# Tomadas que chegaram ao receptor e não foram guardadas
#
# Quando chega áudio diferente para uma posição que já tem gravação, o receptor
# do Drive não guarda o áudio novo, mas deixa um registro com a contagem de
# tentativas e os motivos das regravações daquela tomada. A ingestão do Drive
# traz esses registros para cá, já filtrados (só metadados, sem áudio e sem
# texto livre), um por linha, na pasta da pessoa. O nome não começa com
# `exemplo_`, então nenhuma leitura de gravação o confunde com gravação; a
# retirada, que apaga a pasta da pessoa, o apaga junto.
# ----------------------------------------------------------------------------
NOME_DAS_TOMADAS_NAO_GUARDADAS = "tomadas_nao_guardadas.jsonl"


def caminho_das_tomadas_nao_guardadas(config, pessoa):
    validar_nome_de_pessoa(pessoa)
    return pasta_exemplos(config, pessoa) / pessoa / NOME_DAS_TOMADAS_NAO_GUARDADAS


NOME_DOS_RELATOS_DA_SESSAO = "relatos_da_sessao.jsonl"
RESPOSTAS_DO_RELATO = ("sim", "nao")


def caminho_dos_relatos_da_sessao(config, pessoa):
    validar_nome_de_pessoa(pessoa)
    return pasta_exemplos(config, pessoa) / pessoa / NOME_DOS_RELATOS_DA_SESSAO


def anotar_relato_da_sessao(config, pessoa, registro):
    """Acrescenta o relato da sessão (pré-registro, campo 16: a ajuda além da frase-modelo,
    respondida pela família depois da sessão), já filtrado pela ingestão: só pessoa, sessão,
    resposta (`sim` ou `nao`) e datas, sem texto livre. Append-only e 0600."""
    if not isinstance(registro, dict):
        raise ValueError("relato da sessão tem de ser dicionário")
    validar_nome_de_pessoa(pessoa)
    if not (CODIGO_DE_PARTICIPANTE.match(pessoa) or CODIGO_DE_ENGENHARIA.match(pessoa)):
        raise ValueError("Relato da sessão recusado: a pessoa tem de ser um código P### ou "
                         "ENG###. Nomes não vão para o banco.")
    if registro.get("ajuda_alem_do_modelo") not in RESPOSTAS_DO_RELATO:
        raise ValueError("Relato da sessão recusado: a resposta tem de ser sim ou nao.")
    caminho = caminho_dos_relatos_da_sessao(config, pessoa)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists()
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False, sort_keys=True) + "\n")
    if novo:
        os.chmod(caminho, 0o600)
    return caminho


def listar_relatos_da_sessao(config, pessoa):
    """Os relatos da sessão de `pessoa`, na ordem em que entraram; sem arquivo, lista vazia.
    Linha ilegível é erro, com o número da linha."""
    caminho = caminho_dos_relatos_da_sessao(config, pessoa)
    if not caminho.exists():
        return []
    saida = []
    with open(caminho, encoding="utf-8") as f:
        for numero, texto in enumerate(f, 1):
            if not texto.strip():
                continue
            try:
                linha = json.loads(texto)
            except ValueError:
                linha = None
            if not isinstance(linha, dict):
                raise ValueError("Banco inconsistente: a linha {} de {} de {!r} está "
                                 "ilegível.".format(numero, NOME_DOS_RELATOS_DA_SESSAO, pessoa))
            saida.append(linha)
    return saida


def listar_tomadas_nao_guardadas(config, pessoa):
    """Os registros de tomada não guardada de `pessoa`, na ordem em que entraram.

    Sem arquivo: lista vazia. Linha ilegível ou que não é objeto é erro barulhento com o número
    da linha: um registro que some da contagem mudaria a medida de fidelidade sem aviso.
    """
    caminho = caminho_das_tomadas_nao_guardadas(config, pessoa)
    if not caminho.exists():
        return []
    saida = []
    with open(caminho, encoding="utf-8") as f:
        for numero, texto in enumerate(f, 1):
            if not texto.strip():
                continue
            try:
                linha = json.loads(texto)
            except ValueError:
                linha = None
            if not isinstance(linha, dict):
                raise ValueError(
                    "Banco inconsistente: a linha {} de {} de {!r} está ilegível; a "
                    "contagem de tomadas não guardadas não pode ser feita."
                    .format(numero, NOME_DAS_TOMADAS_NAO_GUARDADAS, pessoa))
            saida.append(linha)
    return saida


def anotar_tomada_nao_guardada(config, pessoa, registro):
    """Acrescenta um registro (dicionário já filtrado pela ingestão) ao arquivo da pessoa. Append-
    only e 0600: nada é reescrito nem apagado aqui.

    Só aceita código `P###` ou `ENG###`: esta função cria a pasta da pessoa, e um nome livre
    viraria pasta no banco. O registro não traz grupo, por isso a trava é a da forma do código,
    e não `validar_codigo_de_participante`.
    """
    if not isinstance(registro, dict):
        raise ValueError("registro de tomada não guardada tem de ser dicionário")
    validar_nome_de_pessoa(pessoa)
    if not (CODIGO_DE_PARTICIPANTE.match(pessoa) or CODIGO_DE_ENGENHARIA.match(pessoa)):
        raise ValueError(
            "Registro de tomada não guardada recusado: a pessoa tem de ser um código "
            "P### ou ENG###, e veio outro nome. Nomes não vão para o banco.")
    caminho = caminho_das_tomadas_nao_guardadas(config, pessoa)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists()
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False, sort_keys=True) + "\n")
    if novo:
        os.chmod(caminho, 0o600)
    return caminho


NOME_DO_REGISTRO_DE_EXCLUSOES = "exclusoes_na_leitura.jsonl"


def caminho_do_registro_de_exclusoes(config):
    from src.registro_de_integridade import pasta_do_registro

    return pasta_do_registro(config) / NOME_DO_REGISTRO_DE_EXCLUSOES


def _registrar_exclusao_na_leitura(config, pessoa, arquivo, tipo, erro):
    """Grava a mensagem completa da exclusão feita na leitura.

    Vai para `store/integridade/exclusoes_na_leitura.jsonl` (0600, sob AFI_DADOS, fora de
    results/). Uma linha por (pessoa, arquivo, detalhe): reler o banco não repete a linha.
    Nomeia participante e arquivo, portanto é dado de guarda.
    """
    caminho = caminho_do_registro_de_exclusoes(config)
    detalhe = " ".join(str(erro).split())
    chave = (pessoa, arquivo, detalhe)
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
                if (linha.get("pessoa"), linha.get("arquivo"),
                        linha.get("detalhe")) == chave:
                    return
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists()
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "pessoa": pessoa, "arquivo": arquivo, "classe": 1, "tipo": tipo,
            "detalhe": detalhe,
            "instante_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        }, ensure_ascii=False) + "\n")
    if novo:
        os.chmod(caminho, 0o600)


def carregar_banco_de_sinais(config, pessoas=None):
    """Carrega o banco no formato que a varredura consome.

    Devolve {pessoa: {"sinais": [np.ndarray 16 kHz, ...], "rotulos": [...], "conjuntos":
    [...]}}, os conjuntos são os rótulos explícitos dos sidecars (fonte de verdade da divisão
    anti-circularidade). Cada áudio passa por preprocessar_arquivo, o mesmo caminho de
    padronização de áudio usado em toda entrada do sistema.
    """
    if pessoas is None:
        pessoas = listar_participantes(config)
    pessoas = list(pessoas)
    if not pessoas:
        raise ValueError(
            "Não há participantes com exemplos gravados, grave exemplos antes "
            "de montar o banco."
        )

    # Classe 1: saturação, fala cortada e duração máxima entram na leitura quando têm valor; sem
    # valor, a declaração diz que não foram aplicados, e o lote oficial recusa rodar.
    from src.preprocess import declaracao_dos_criterios_da_classe_1
    declaracao_da_classe_1 = declaracao_dos_criterios_da_classe_1(config)

    banco = {}
    for pessoa in pessoas:
        exemplos = listar_exemplos(config, pessoa)
        sinais = []
        validos = []
        excluidas = []
        com_duracao_acima_do_limite = []
        for exemplo in exemplos:
            try:
                medidas = {}
                sinais.append(preprocessar_arquivo(exemplo["caminho"], config,
                                                   classe_1=True,
                                                   medidas_da_classe_1=medidas))
                validos.append(exemplo)
                if medidas.get("duracao_acima_do_limite"):
                    com_duracao_acima_do_limite.append({
                        "arquivo": exemplo["caminho"].name,
                        "rotulo": exemplo["rotulo"],
                        "conjunto": exemplo["conjunto"],
                        "sessao": exemplo["sessao"],
                        "duracao_apos_corte_s": round(medidas["duracao_apos_corte_s"], 3),
                        "sinal": "duracao_acima_do_limite",
                        "efeito": "não exclui (campo 21); o número é relatado",
                    })
            except AudioInvalido as erro:
                # Pré-registro, campo 21: a gravação inválida sai do banco com classe e motivo,
                # e com isso sai das três condições, que leem todas este mesmo banco.
                tipo = getattr(erro, "tipo", None) or "[tipo não classificado]"
                excluidas.append({
                    "arquivo": exemplo["caminho"].name,
                    "rotulo": exemplo["rotulo"],
                    "conjunto": exemplo["conjunto"],
                    "sessao": exemplo["sessao"],
                    "classe": 1,
                    "motivo": "falha técnica: {}".format(tipo),
                })
                _registrar_exclusao_na_leitura(
                    config, pessoa, exemplo["caminho"].name, tipo, erro)
        # Classe 2, pela escuta (campo 21).
        from src.conferencia_humana import exclusoes_da_escuta
        grupos_da_pessoa = {e["grupo"] for e in exemplos}
        escuta = exclusoes_da_escuta(
            config, pessoa, [e["caminho"].name for e in validos],
            grupo=next(iter(grupos_da_pessoa)) if len(grupos_da_pessoa) == 1 else None)
        if escuta["excluidas"]:
            ficam_sinais, ficam = [], []
            for sinal, exemplo in zip(sinais, validos):
                saida = escuta["excluidas"].get(exemplo["caminho"].name)
                if saida is None:
                    ficam_sinais.append(sinal)
                    ficam.append(exemplo)
                    continue
                excluidas.append({
                    "arquivo": exemplo["caminho"].name,
                    "rotulo": exemplo["rotulo"],
                    "conjunto": exemplo["conjunto"],
                    "sessao": exemplo["sessao"],
                    "classe": saida["classe"],
                    "motivo": saida["motivo"],
                })
            sinais, validos = ficam_sinais, ficam
        if not validos:
            raise AudioInvalido(
                "Todas as {} gravações de {!r} foram rejeitadas pela política "
                "atual de áudio do config (classe 1, falha técnica) ou pela "
                "escuta (classe 2); não há o que avaliar. Primeira: {}, "
                "{}".format(
                    len(exemplos), pessoa, excluidas[0]["arquivo"],
                    excluidas[0]["motivo"],
                )
            )
        grupos = {e["grupo"] for e in exemplos}
        if len(grupos) > 1:
            raise ValueError(
                "Banco inconsistente: o participante {!r} tem gravações em "
                "grupos diferentes ({}). Uma pessoa pertence a um grupo.".format(
                    pessoa, sorted(grupos)
                )
            )
        exemplos = validos
        banco[pessoa] = {
            "sinais": sinais,
            "rotulos": [e["rotulo"] for e in exemplos],
            "conjuntos": [e["conjunto"] for e in exemplos],
            # nome do arquivo por posição: as posições do banco pulam as excluídas, e deixam de
            # coincidir com as de listar_exemplos
            "arquivos": [e["caminho"].name for e in exemplos],
            # o registro da exclusão, com classe e motivo (pré-registro, campo 21)
            "gravacoes_excluidas": excluidas,
            # as gravações válidas com duração acima do limite, contadas no relato
            "gravacoes_com_duracao_acima_do_limite": com_duracao_acima_do_limite,
            # o grupo viaja com o participante até conditions.py, que decide quem pode treinar
            # em quem
            "grupo": grupos.pop() if grupos else None,
            # sessões por gravação, na mesma ordem de sinais/rotulos/conjuntos, é o vetor de
            # grupos que um LeaveOneGroupOut consumiria. O LOSO em si está em src/conditions.py;
            # aqui só existe o dado que o viabiliza.
            "sessoes": [e["sessao"] for e in exemplos],
            # condições de gravação por gravação: bloco aberto, para servir de covariável na
            # análise do confundidor de canal
            "condicoes": [e["condicoes"] for e in exemplos],
            # o que a leitura aplicou da classe 1 e o que ficou sem valor
            "criterios_da_classe_1": declaracao_da_classe_1,
            # a escuta: aplicada ou não, incertas, marcas de fala cortada e o relato da segunda
            # escuta
            "escuta": escuta,
        }
    return banco


# ----------------------------------------------------------------------------
# cache de embeddings (descartável, endereçado por conteúdo)
# ----------------------------------------------------------------------------
def chave_de_embedding(sinal_padronizado):
    """Chave de cache = hash do conteúdo do sinal padronizado (src/preprocess.py)."""
    s = np.ascontiguousarray(np.asarray(sinal_padronizado, dtype=np.float32))
    return hashlib.sha256(s.tobytes()).hexdigest()[:32]


def _caminho_cache(config, checkpoint, nome_pooling, chave):
    # o nome do arquivo re-hasheia chave+checkpoint+pooling com os nomes crus: dois checkpoints
    # que colidem no _slug de pasta (ex.: 'org/x' e 'org_x') não compartilham entrada de
    # cache; as pastas são só navegação
    distintivo = hashlib.sha256(
        "{}|{}|{}".format(chave, checkpoint, nome_pooling).encode("utf-8")
    ).hexdigest()[:32]
    return pasta_store(config) / "embeddings" / _slug(checkpoint) / _slug(nome_pooling) / (
        distintivo + ".npy"
    )


def carregar_embedding_do_cache(config, checkpoint, nome_pooling, chave):
    """Estados (L, H) do cache, ou None se ausente ou ilegível.

    Cache é descartável: arquivo corrompido/truncado é tratado como ausência, quem chamou re-
    extrai e regrava por cima (auto-reparo, sem erro).
    """
    caminho = _caminho_cache(config, checkpoint, nome_pooling, chave)
    if not caminho.exists():
        return None
    try:
        estados = np.load(caminho)
    except Exception:
        return None
    if estados.ndim != 2:
        return None
    return estados.astype(np.float32)


def gravar_embedding_no_cache(config, checkpoint, nome_pooling, chave, estados):
    """Grava os estados (L, H) no cache e devolve o caminho."""
    estados = np.asarray(estados, dtype=np.float32)
    if estados.ndim != 2:
        raise ValueError(
            "O cache guarda estados (n_camadas, H) de uma gravação; veio forma {}.".format(
                estados.shape
            )
        )
    caminho = _caminho_cache(config, checkpoint, nome_pooling, chave)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    np.save(caminho, estados)
    return caminho


# ----------------------------------------------------------------------------
# classificador treinado (um modelo ativo por pessoa)
# ----------------------------------------------------------------------------
METADADOS_OBRIGATORIOS = ("checkpoint", "camada", "classificador", "pooling", "classes", "audio")


def _pasta_modelo(config, pessoa):
    return pasta_store(config) / "modelos" / pessoa


def salvar_classificador(config, pessoa, modelo, metadados):
    """Persiste o classificador treinado + metadados + cópia exata do config.

    Sobrescreve o modelo anterior da pessoa (há um modelo ativo por pessoa; o histórico
    auditável vive nas pastas de results/, não aqui). Os metadados precisam trazer tudo que o
    Reconhecedor usa para reproduzir a extração, faltar chave é erro na hora de salvar, não na
    hora de reconhecer.
    """
    validar_nome_de_pessoa(pessoa)
    # Esta função cria store/modelos/<pessoa>/ e é pública: um nome real chegaria ao disco por
    # aqui sem passar pelo banco.
    grupo_da_pessoa = grupo_do_participante(config, pessoa)
    if grupo_da_pessoa is None:
        raise ValueError(
            "Não há gravações de {!r} no banco, um classificador só é persistido para "
            "quem já tem exemplos.\n"
            "Se a intenção era salvar um modelo de engenharia, grave ao menos um exemplo "
            "com grupo='engenharia' antes.".format(pessoa)
        )
    # Fica porque cobriria um sidecar editado à mão; a checagem que de fato fecha a porta é a
    # recusa acima, essa sim exercida por teste.
    validar_codigo_de_participante(pessoa, grupo_da_pessoa)
    faltando = [chave for chave in METADADOS_OBRIGATORIOS if chave not in metadados]
    if faltando:
        raise ValueError(
            "Metadados do modelo sem as chaves obrigatórias {}, sem elas o "
            "Reconhecedor não reproduz a extração do treino.".format(faltando)
        )
    # Participante real cujo teste já foi olhado não troca de modelo; a recusa fica na trilha.
    # Aqui, e não no pipeline, porque esta é a porta pela qual todo modelo chega ao disco.
    from src import avaliacoes_do_teste

    avaliacoes_do_teste.recusar_retreino_se_ja_olhado(config, pessoa)

    pasta = _pasta_modelo(config, pessoa)
    pasta.mkdir(parents=True, exist_ok=True)

    temporario = pasta / "modelo.joblib.tmp"
    joblib.dump(modelo, temporario)
    resumo = hashlib.sha256(temporario.read_bytes()).hexdigest()
    os.replace(temporario, pasta / "modelo.joblib")

    temporario = pasta / "modelo.json.tmp"
    with open(temporario, "w", encoding="utf-8") as arquivo:
        json.dump(
            {"pessoa": pessoa, **metadados, "joblib_sha256": resumo},
            arquivo,
            ensure_ascii=False,
            indent=2,
        )
    os.replace(temporario, pasta / "modelo.json")

    temporario = pasta / "config_usado.yaml.tmp"
    with open(temporario, "w", encoding="utf-8") as arquivo:
        yaml.safe_dump(config, arquivo, allow_unicode=True, sort_keys=False)
    os.replace(temporario, pasta / "config_usado.yaml")
    return pasta


def carregar_classificador(config, pessoa):
    """Devolve (modelo, metadados) do disco; sem modelo → erro que orienta.

    Cada caso tem a sua mensagem: sem treino, store pela metade, e par joblib e json que
    não correspondem (gravação interrompida).
    """
    validar_nome_de_pessoa(pessoa)
    pasta = _pasta_modelo(config, pessoa)
    caminho_modelo = pasta / "modelo.joblib"
    caminho_meta = pasta / "modelo.json"

    if not caminho_modelo.exists() and not caminho_meta.exists():
        raise FileNotFoundError(
            "Não há classificador treinado para {!r}, treine primeiro "
            "(pipeline.treinar_para_pessoa).".format(pessoa)
        )
    if caminho_modelo.exists() != caminho_meta.exists():
        presente, ausente = (
            ("modelo.joblib", "modelo.json")
            if caminho_modelo.exists()
            else ("modelo.json", "modelo.joblib")
        )
        raise ValueError(
            "Store inconsistente para {!r}: existe {} mas falta {}, houve "
            "perda ou corrupção em $AFI_DADOS/store. Re-treine "
            "(pipeline.treinar_para_pessoa).".format(pessoa, presente, ausente)
        )

    with open(caminho_meta, encoding="utf-8") as arquivo:
        metadados = json.load(arquivo)
    faltando = [chave for chave in METADADOS_OBRIGATORIOS if chave not in metadados]
    if faltando:
        raise ValueError(
            "O modelo.json de {!r} está sem as chaves {}, re-treine o modelo "
            "(pipeline.treinar_para_pessoa).".format(pessoa, faltando)
        )
    resumo = hashlib.sha256(caminho_modelo.read_bytes()).hexdigest()
    if metadados.get("joblib_sha256") != resumo:
        raise ValueError(
            "O modelo e os metadados de {!r} não correspondem (gravação "
            "interrompida no meio de um re-treino?), re-treine "
            "(pipeline.treinar_para_pessoa).".format(pessoa)
        )
    return joblib.load(caminho_modelo), metadados
