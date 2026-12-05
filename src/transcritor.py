"""Transcrição livre e casamento com as doze frases: o caminho do Genérico (campo 15).

    sinal padronizado → transcritor.transcrever(sinal, taxa) → texto
                      → casar_com_frase_alvo(texto, frases) → (frase, similaridade)

Casamento: a transcrição e as frases são normalizadas (minúsculas; acentos retirados por
decomposição NFKD; todo caractere fora de a-z e 0-9, pontuação e símbolos, trocado por um
espaço; espaços repetidos reduzidos a um), e a transcrição é casada com a frase de maior similaridade pela razão do
`difflib.SequenceMatcher`, com a transcrição como primeiro argumento e sem limiar mínimo.
Empate na maior similaridade vale 1/k (campo 20). Transcrição vazia depois da normalização
conta como erro e não é empate.

Transcritor do estudo: Whisper medium pelo WhisperX 3.8.6 (`TranscritorWhisperX`), num
ambiente virtual próprio (`.venv-whisperx/`), porque as versões que o WhisperX pede não são
as do resto do programa. O processo filho (`src/ponte_whisperx.py`) carrega o modelo uma
vez e responde por linhas JSON. Qualquer objeto com `transcrever(sinal, taxa) -> str` serve
de transcritor; os testes usam transcritores falsos.
"""
from __future__ import annotations

import atexit
import base64
import difflib
import json
import os
import queue
import re
import subprocess
import tempfile
import threading
import unicodedata
from pathlib import Path

import numpy as np

from src.config import RAIZ_PROJETO

# Sentinela de fim de fluxo na fila do leitor (ver _bombear_saida). Um objeto próprio, não None
# nem "", para não colidir com nenhuma linha real do filho.
_FIM_DO_FLUXO = object()


def caminho_do_python(venv):
    """Caminho do interpretador dentro de um venv, portável entre sistemas.

    POSIX (macOS/Linux): <venv>/bin/python
    Windows:             <venv>\\Scripts\\python.exe

    Um caminho fixo em "bin/python" tornaria a ponte inalcançável no Windows
    mesmo com o venv instalado.
    """
    venv = Path(venv)
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def instrucao_de_instalacao(venv, modelo):
    """Instruções de instalação do venv da ponte, no dialeto do sistema atual.

    Erro que orienta: mostrar comandos posix a quem está no Windows não ajuda.
    """
    if os.name == "nt":
        return (
            "    py -3.12 -m venv {venv}\n"
            "    {venv}\\Scripts\\pip install whisperx==3.8.6\n"
            "    {venv}\\Scripts\\python src\\ponte_whisperx.py --modelo {modelo} "
            "--aquecer".format(venv=venv, modelo=modelo)
        )
    return (
        "    python3.12 -m venv {venv}\n"
        "    {venv}/bin/pip install -r requirements-whisperx.lock.txt\n"
        "    {venv}/bin/python src/ponte_whisperx.py --modelo {modelo} "
        "--aquecer".format(venv=venv, modelo=modelo)
    )


def _bombear_saida(fluxo, fila):
    """Lê o stdout do filho linha a linha e empilha na fila, até o eof.

    Roda numa thread daemon, no lugar de `select.select()`: select só aceita descritores de
    socket no Windows, e a ponte ficaria inalcançável lá (WinError 10038). Uma thread bloqueando
    em readline() e uma fila com timeout dão o mesmo comportamento em todos os sistemas.
    """
    try:
        for linha in iter(fluxo.readline, ""):
            fila.put(linha)
    except (ValueError, OSError):
        # fluxo fechado embaixo da thread durante o encerramento; o eof abaixo é a informação
        # que interessa a quem espera
        pass
    finally:
        fila.put(_FIM_DO_FLUXO)


AVISO_FALA_TIPICA = (
    "Validação com fala típica/sintética confere o encanamento do caminho de "
    "transcrição, não o desempenho em fala atípica (AFI), que é o cenário "
    "real do estudo."
)


def normalizar_texto(texto):
    """Normaliza texto para o casamento: minúsculas, sem acentos, e todo caractere fora de a-z e
    0-9 trocado por um espaço (Protocolo, seção 6).

    "Não quero!!" e "nao quero" viram a mesma string: a comparação mede a fala, não a
    ortografia da transcrição.
    """
    texto = unicodedata.normalize("NFKD", str(texto))
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = texto.lower()
    texto = re.sub(r"[^a-z0-9]+", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


SEM_CORRESPONDENCIA = "__sem_correspondencia__"

# Falha do transcritor numa gravação (a ponte caiu, não respondeu, rejeitou o áudio), depois de
# repetir, é erro do Genérico naquela gravação; o participante continua.
FALHA_DO_TRANSCRITOR = "__falha_do_transcritor__"


# ----------------------------------------------------------------------------
# A WER, medida diagnóstica do Genérico
# ----------------------------------------------------------------------------
def taxa_de_erro_de_palavra(referencia, hipotese):
    """WER clássica: (substituições + inserções + remoções) / palavras da referência.

    A WER é medida diagnóstica do Genérico e não entra no ganho (campo 16).
    """
    ref = normalizar_texto(referencia).split()
    hip = normalizar_texto(hipotese).split()
    if not ref:
        return None
    # Levenshtein em palavras, iterativo (a recursão estoura em frase longa).
    anterior = list(range(len(hip) + 1))
    for i, palavra_ref in enumerate(ref, start=1):
        atual = [i]
        for j, palavra_hip in enumerate(hip, start=1):
            custo = 0 if palavra_ref == palavra_hip else 1
            atual.append(min(anterior[j] + 1, atual[j - 1] + 1, anterior[j - 1] + custo))
        anterior = atual
    return float(anterior[-1]) / len(ref)


def contagem_de_erros(referencia, hipotese):
    """Erros e tamanho da referência, em palavras (jiwer).

    Devolve `{"palavras": (erros, n), "igual": bool}` depois de `normalizar_texto` nas duas
    strings, ou `None` quando a referência fica vazia (sem palavras a taxa não está definida).
    Hipótese vazia conta todas as palavras da referência como remoções. Erros = substituições +
    remoções + inserções, como no jiwer. `igual` diz se a transcrição normalizada é a frase
    pedida normalizada (campo 16).
    """
    import jiwer

    ref = normalizar_texto(referencia)
    hip = normalizar_texto(hipotese)
    if not ref:
        return None
    if not hip:
        return {"palavras": (len(ref.split()), len(ref.split())), "igual": False}
    pw = jiwer.process_words(ref, hip)
    return {"palavras": (pw.substitutions + pw.deletions + pw.insertions,
                         pw.hits + pw.substitutions + pw.deletions),
            "igual": hip == ref}


def taxas_somadas(contagens):
    """`{"wer", "fracao_igual_a_frase_pedida", "palavras", "gravacoes"}`: erros somados sobre o
    total de palavras da referência e a fração de transcrições iguais à frase pedida (campo 16).
    Contagens `None` (referência vazia) ficam fora e são contadas em `sem_referencia`.
    """
    validas = [c for c in contagens if c is not None]
    if not validas:
        return {"wer": None, "fracao_igual_a_frase_pedida": None, "erros_de_palavra": 0,
                "palavras": 0, "iguais_a_frase_pedida": 0, "gravacoes": 0,
                "sem_referencia": len(contagens)}
    ep = sum(c["palavras"][0] for c in validas)
    npal = sum(c["palavras"][1] for c in validas)
    iguais = sum(1 for c in validas if c["igual"])
    return {"wer": float(ep) / npal,
            "fracao_igual_a_frase_pedida": iguais / len(validas),
            "erros_de_palavra": ep, "palavras": npal, "iguais_a_frase_pedida": iguais,
            "gravacoes": len(validas),
            "sem_referencia": len(contagens) - len(validas)}


def _similaridade(transcrito, frase):
    """A razão do `difflib.SequenceMatcher` entre os textos normalizados, com a transcrição
    como primeiro argumento (campo 15)."""
    return difflib.SequenceMatcher(None, transcrito, frase).ratio()


def casar_com_frase_alvo(texto, frases_alvo):
    """Casa um texto transcrito com a frase-alvo mais próxima do conjunto fechado.

    `frases_alvo` = {rotulo: frase falada}. A similaridade é a razão do
    `difflib.SequenceMatcher` com a transcrição como primeiro argumento, sem limiar mínimo.
    """
    if not frases_alvo:
        raise ValueError(
            "O conjunto de frases-alvo está vazio, defina a seção frases_alvo "
            "no config.yaml (rótulo → frase falada)."
        )
    normalizadas = {}
    for rotulo, frase in frases_alvo.items():
        frase_normalizada = normalizar_texto(frase)
        if not frase_normalizada:
            # frase sem letras/dígitos casaria com transcrição vazia com 1.0
            # (SequenceMatcher('','')=1.0), o oposto de um piso sem palpite
            raise ValueError(
                "A frase-alvo de {!r} ({!r}) normaliza para vazio, use uma "
                "frase com letras/dígitos no config.yaml.".format(rotulo, frase)
            )
        normalizadas[str(rotulo)] = frase_normalizada

    transcrito = normalizar_texto(texto)
    if not transcrito:
        # sem texto não há o que casar: o ranking sai com a sentinela na frente, para que top-k
        # e probabilidades funcionem sem caso especial adiante.
        ranking_vazio = [(SEM_CORRESPONDENCIA, 1.0)] + [
            (rotulo, 0.0) for rotulo in sorted(normalizadas)
        ]
        return SEM_CORRESPONDENCIA, 0.0, ranking_vazio
    ranking = sorted(
        (
            (rotulo, float(_similaridade(transcrito, frase)))
            for rotulo, frase in normalizadas.items()
        ),
        key=lambda par: (-par[1], par[0]),
    )
    rotulo, similaridade = ranking[0]
    return rotulo, similaridade, ranking


def frases_alvo_para(config, rotulos, grupo=None):
    """Monta {rotulo: frase} para os rótulos dados + todo o conjunto do config.

    Prioridade: a seção frases_alvo do config.yaml. Rótulo sem frase definida usa o fallback de
    engenharia (o próprio rótulo com '_' vira espaço, "me_ajuda" → "me ajuda"), que serve
    para validação, e não para o estudo. O casamento considera o conjunto fechado inteiro
    (todas as frases do config), e não só as presentes na avaliação: o sistema não sabe qual frase virá.
    """
    definidas = config.get("frases_alvo") or {}
    frases = {}
    for rotulo, frase in definidas.items():
        if not isinstance(rotulo, str):
            raise ValueError(
                "frases_alvo tem rótulo não-textual {!r}, no YAML, escreva o "
                "rótulo entre aspas.".format(rotulo)
            )
        if not isinstance(frase, str) or not frase.strip():
            raise ValueError(
                "frases_alvo.{} está vazia no config.yaml ({!r}), preencha a "
                "frase falada ou remova a chave.".format(rotulo, frase)
            )
        frases[rotulo] = frase
    sem_frase = sorted({str(r) for r in rotulos} - set(frases))
    if sem_frase and grupo is not None and str(grupo) != "engenharia":
        raise ValueError(
            "Rótulo(s) sem frase em frases_alvo do config.yaml: {}. O participante "
            "é do grupo {!r}, e fora do grupo 'engenharia' o rótulo não vira "
            "frase por conta própria: o Genérico seria pontuado contra texto "
            "errado. Escreva a frase falada de cada rótulo em frases_alvo."
            .format(", ".join(sem_frase), str(grupo))
        )
    for rotulo in sem_frase:
        frases[rotulo] = rotulo.replace("_", " ")
    return frases


class TranscritorWhisperX:
    """O lado pai da ponte: fala com src/ponte_whisperx.py por linhas JSON.

    O processo filho (no .venv-whisperx) carrega o modelo uma vez e serve transcrições em série;
    a partida é preguiçosa (nada sobe até a primeira transcrição) e o processo é reutilizado
    entre chamadas.
    """

    def __init__(self, modelo="medium", idioma="pt", caminho_python=None,
                 caminho_ponte=None, tempo_maximo_carga=3600, tempo_maximo_resposta=600,
                 revisao=None, identidade_esperada=None):
        self.modelo = str(modelo)
        # commit do Hub repassado à ponte como --revisao; None = versão corrente, e a ponte
        # declara isso na saudação
        self.revisao = None if revisao is None else str(revisao)
        # {revisao, sha256_dos_arquivos[, sha256_do_vad]} registrados no config
        # (`src/identidade_dos_pesos.py`); conferidos contra a saudação da ponte
        self.identidade_esperada = dict(identidade_esperada or {})
        self.idioma = str(idioma)
        self.nome = "whisperx_{}".format(self.modelo)
        self.caminho_python = Path(caminho_python) if caminho_python is not None else (
            caminho_do_python(RAIZ_PROJETO / ".venv-whisperx")
        )
        self.caminho_ponte = Path(caminho_ponte) if caminho_ponte is not None else (
            Path(__file__).with_name("ponte_whisperx.py")
        )
        # a primeira carga pode incluir o download do modelo: tempo generoso
        self.tempo_maximo_carga = tempo_maximo_carga
        self.tempo_maximo_resposta = tempo_maximo_resposta
        self._processo = None
        self._log = None
        self._contador = 0
        self._fila = None
        self._leitor = None
        # procedência lida da saudação da ponte; só existe depois que o processo sobe, e antes
        # disso diz por quê, não fica vazia
        self.procedencia = {
            "modelo": self.modelo,
            "idioma": self.idioma,
            "revisao_pedida": self.revisao,
            "estado": "NAO_LIDA: a ponte ainda não foi iniciada (partida preguiçosa)",
        }

    # -- ciclo de vida do processo ----------------------------------------
    def _cauda_do_log(self):
        if self._log is None:
            return ""
        try:
            self._log.flush()
            self._log.seek(max(0, self._log.tell() - 2000))
            return self._log.read().strip()
        except Exception:
            return ""

    def _ler_linha(self, tempo_maximo, contexto):
        """Espera uma linha do filho, com timeout, portável entre sistemas.

        A espera é na fila alimentada pela thread leitora, não em select(): select() só aceita
        sockets no Windows.
        """
        try:
            linha = self._fila.get(timeout=tempo_maximo)
        except queue.Empty:
            cauda = self._cauda_do_log()
            self.fechar()
            raise RuntimeError(
                "A ponte do WhisperX não respondeu em {}s ({}). Log: {}".format(
                    tempo_maximo, contexto, cauda or "(vazio)"
                )
            )
        if linha is _FIM_DO_FLUXO:
            cauda = self._cauda_do_log()
            self.fechar()
            raise RuntimeError(
                "A ponte do WhisperX encerrou inesperadamente ({}). Log: {}".format(
                    contexto, cauda or "(vazio)"
                )
            )
        return linha

    def _argumentos_da_ponte(self):
        """Argumentos de linha de comando do processo filho."""
        argumentos = ["--modelo", self.modelo, "--idioma", self.idioma]
        if self.revisao is not None:
            argumentos += ["--revisao", self.revisao]
        return argumentos

    def _garantir_processo(self):
        if self._processo is not None and self._processo.poll() is None:
            return
        if not self.caminho_python.exists():
            raise RuntimeError(
                "O venv dedicado do WhisperX não existe ({}). Instale com:\n"
                "{}\n(ver docs/reproduce.md).".format(
                    self.caminho_python,
                    instrucao_de_instalacao(".venv-whisperx", self.modelo),
                )
            )
        self._log = tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace")
        comando = ([str(self.caminho_python), str(self.caminho_ponte)]
                   + self._argumentos_da_ponte())
        self._processo = subprocess.Popen(
            comando,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1,
        )
        self._fila = queue.Queue()
        self._leitor = threading.Thread(
            target=_bombear_saida, args=(self._processo.stdout, self._fila), daemon=True
        )
        self._leitor.start()
        atexit.register(self.fechar)

        linha = self._ler_linha(self.tempo_maximo_carga, "carregando o modelo")
        try:
            saudacao = json.loads(linha)
        except json.JSONDecodeError:
            saudacao = {}
        if not saudacao.get("pronto"):
            cauda = self._cauda_do_log()
            self.fechar()
            raise RuntimeError(
                "A ponte do WhisperX não confirmou a carga do modelo "
                "(resposta: {!r}). Log: {}".format(linha.strip(), cauda or "(vazio)")
            )
        self.procedencia = self._procedencia_da_saudacao(saudacao)
        from src.identidade_dos_pesos import IdentidadeDivergente, conferir_pesos_do_whisper
        try:
            self.procedencia["identidade_conferida"] = conferir_pesos_do_whisper(
                saudacao.get("pesos"), self.identidade_esperada)
        except IdentidadeDivergente:
            self.fechar()
            raise

    def _procedencia_da_saudacao(self, saudacao):
        """Versões e parâmetros de decodificação que a ponte declarou ao subir.

        Ponte antiga (sem esses campos) não derruba a transcrição, mas a lacuna fica escrita na
        procedência.
        """
        procedencia = {"modelo": self.modelo, "idioma": self.idioma,
                       "revisao_pedida": self.revisao}
        # "pesos": commit e sha256 dos arquivos que a ponte carregou
        for campo in ("versoes", "pesos", "decodificacao"):
            if campo in saudacao:
                procedencia[campo] = saudacao[campo]
            else:
                procedencia[campo] = (
                    "NAO_INFORMADO: a ponte não declarou '{}' na saudação".format(campo)
                )
        procedencia["estado"] = "lida da saudação da ponte"
        return procedencia

    def fechar(self):
        """Encerra o processo da ponte (idempotente); a próxima transcrição sobe um processo novo."""
        processo, self._processo = self._processo, None
        if processo is not None and processo.poll() is None:
            processo.terminate()
            try:
                processo.wait(timeout=5)
            except subprocess.TimeoutExpired:
                processo.kill()
        # a thread leitora termina sozinha no eof do stdout do filho (daemon, não segura a
        # saída do processo); soltamos as referências para que a próxima transcrição suba fila e
        # thread novas
        self._leitor = None
        self._fila = None
        log, self._log = self._log, None
        if log is not None:
            log.close()

    # -- o contrato --------------------------------------------------------
    def transcrever(self, sinal, taxa):
        """Texto da transcrição livre sem o detector de voz, a versão da comparação principal
        (campo 15)."""
        return self.transcrever_detalhado(sinal, taxa, sem_detector=True)["texto"]

    def transcrever_detalhado(self, sinal, taxa, sem_detector=False, initial_prompt=None):
        """{"texto", "trechos", "sem_detector"} de uma gravação (campo 15).

        `trechos` = 0 com o detector é a gravação esvaziada pelo detector; trechos com texto
        vazio são transcrição vazia. `sem_detector` = a versão sem o detector (a gravação
        inteira, ou trechos de até 30 s); `initial_prompt` serve só ao item 15 do campo 23.
        """
        self._garantir_processo()
        s = np.ascontiguousarray(np.asarray(sinal, dtype=np.float32))
        self._contador += 1
        pedido = {
            "id": self._contador,
            "taxa": int(taxa),
            "sinal_b64": base64.b64encode(s.tobytes()).decode("ascii"),
            "sem_detector": bool(sem_detector),
        }
        if initial_prompt is not None:
            pedido["initial_prompt"] = str(initial_prompt)
        self._processo.stdin.write(json.dumps(pedido) + "\n")
        self._processo.stdin.flush()

        linha = self._ler_linha(self.tempo_maximo_resposta, "transcrevendo")
        try:
            resposta = json.loads(linha)
        except json.JSONDecodeError:
            self.fechar()
            raise RuntimeError(
                "A ponte do WhisperX respondeu fora do protocolo: {!r}".format(linha.strip())
            )
        if resposta.get("id") != pedido["id"]:
            self.fechar()
            raise RuntimeError(
                "A ponte do WhisperX respondeu fora de ordem (pedido {}, "
                "resposta {}).".format(pedido["id"], resposta.get("id"))
            )
        if "erro" in resposta:
            raise ValueError(
                "O transcritor rejeitou o áudio: {}".format(resposta["erro"])
            )
        texto = resposta.get("texto")
        if not isinstance(texto, str):
            self.fechar()
            raise RuntimeError(
                "A ponte do WhisperX devolveu resposta sem texto: {!r}".format(resposta)
            )
        trechos = resposta.get("trechos")
        if trechos is not None and not (isinstance(trechos, int) and trechos >= 0):
            self.fechar()
            raise RuntimeError("A ponte devolveu `trechos` inválido: {!r}".format(trechos))
        return {"texto": texto, "trechos": trechos, "sem_detector": bool(sem_detector)}


def opcoes_do_large_v3(config):
    """As opções do Whisper large-v3 (comparação secundária; campo 15, anexo 6).

    As do Genérico (idioma, venv, detector) com o modelo, a revisão e o SHA-256 dos
    arquivos do large-v3 de `condicoes.generico_large_v3`; o SHA-256 do detector é o mesmo do
    modelo médio (mesmo executor). Sem o bloco, recusa.
    """
    cond = config.get("condicoes") or {}
    base = dict(cond.get("generico") or {})
    proprio = cond.get("generico_large_v3")
    if not proprio:
        raise RuntimeError("config.yaml sem condicoes.generico_large_v3: a comparação "
                           "secundária com o large-v3 não roda")
    for chave in ("modelo", "revisao", "sha256_dos_arquivos"):
        if not proprio.get(chave):
            raise RuntimeError("condicoes.generico_large_v3.{} ausente".format(chave))
        base[chave] = proprio[chave]
    return base


def criar_transcritor(config, opcoes=None):
    """Fábrica de produção: WhisperX (padrão medium) via ponte por subprocesso.

    Lê condicoes.generico.{modelo, idioma, venv} do config.yaml. A checagem do venv dedicado é
    feita aqui (erro cedo, orientando a instalação); o processo e o modelo só sobem na primeira
    transcrição (preguiçoso).
    """
    if opcoes is None:
        opcoes = (config.get("condicoes") or {}).get("generico") or {}
    modelo = str(opcoes.get("modelo", "medium"))
    idioma = str(opcoes.get("idioma", "pt"))
    venv = Path(opcoes.get("venv", ".venv-whisperx"))
    if not venv.is_absolute():
        venv = RAIZ_PROJETO / venv
    caminho_python = caminho_do_python(venv)
    if not caminho_python.exists():
        raise RuntimeError(
            "O venv dedicado do WhisperX não existe ({}). Instale com:\n"
            "{}\n(ver docs/reproduce.md). Para "
            "engenharia/testes, injete um mock com transcrever(sinal, taxa) "
            "-> str.".format(
                caminho_python,
                instrucao_de_instalacao(opcoes.get("venv", ".venv-whisperx"), modelo),
            )
        )
    # `condicoes.generico.revisao` = commit do Hub; ausente = NAO_FIXADA; marcada a preencher =
    # recusa (src/identidade_dos_pesos.py), depois da conferência do venv
    from src.identidade_dos_pesos import identidade_do_whisper
    esperada = identidade_do_whisper(opcoes, com_vad=True)
    return TranscritorWhisperX(modelo=modelo, idioma=idioma, caminho_python=caminho_python,
                               revisao=esperada["revisao"], identidade_esperada=esperada)
