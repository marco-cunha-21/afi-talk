"""Escolha forçada entre as doze frases, o comparador da hipótese 1c (campo 15).

O Whisper de tamanho médio, no checkpoint original, rodado em PyTorch com ponto flutuante de
32 bits, dá uma nota a cada frase escrita e a resposta é a frase de maior nota. O áudio é o
mesmo das outras condições (16 kHz, um canal, pontas cortadas, pico normalizado), sem o
detector de voz, completado com zeros até 30 s.

    sinal → ponte (`src/ponte_escolha_forcada_pytorch.py`): soma dos logaritmos das
            probabilidades dos tokens de cada texto, fim de texto incluído
          → nota de cada frase → maior nota

Cada frase é pontuada nas grafias de `condicoes.whisper_forcado.grafias` e fica com a maior
nota entre elas. As notas `soma` e `media_por_token` (a soma dividida pelo número de tokens)
saem daqui; a calibrada com silêncio é calculada em `src/escolha_forcada_calibrada.py`. A
média por token decide a 1c; as outras duas são sensibilidades.

Empate na maior nota vale 1/k (campo 20). O vetor gravado como probabilidades é o softmax das
notas: preserva a ordem e os empates e serve só ao crédito do acerto.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from src.config import RAIZ_PROJETO
from src.transcritor import (
    TranscritorWhisperX, caminho_do_python,
)

NORMALIZACOES = ("soma", "media_por_token")
GRAFIAS = {
    "como_escrita": lambda frase: frase,
    "maiuscula_e_ponto": lambda frase: frase[:1].upper() + frase[1:] + ".",
    "maiuscula": lambda frase: frase[:1].upper() + frase[1:],
    "com_ponto": lambda frase: frase + ".",
}


class FalhaDaEscolhaForcada(RuntimeError):
    """Nenhuma gravação pôde ser pontuada: o comparador fica indisponível."""


def conferir_opcoes(normalizacao, grafias):
    """Recusa normalização ou grafia desconhecida, e lista de grafias vazia."""
    if normalizacao not in NORMALIZACOES:
        raise ValueError(
            "normalização da escolha forçada precisa ser uma de {}; veio {!r}".format(
                NORMALIZACOES, normalizacao))
    grafias = list(grafias or [])
    if not grafias:
        raise ValueError("a escolha forçada precisa de pelo menos uma grafia")
    desconhecidas = [g for g in grafias if g not in GRAFIAS]
    if desconhecidas:
        raise ValueError("grafia desconhecida {}; disponíveis: {}".format(
            desconhecidas, sorted(GRAFIAS)))
    if len(set(grafias)) != len(grafias):
        raise ValueError("grafia repetida em {}".format(grafias))
    return normalizacao, grafias


def textos_a_pontuar(frases_alvo, grafias):
    """Lista (rótulo, grafia, texto) na ordem dos rótulos e das grafias.

    Recusa duas frases que, na mesma grafia, virem o mesmo texto: a escolha entre elas seria
    decidida pela ordem, não pelo áudio.
    """
    rotulos = sorted(str(r) for r in frases_alvo)
    if len(rotulos) < 2:
        raise ValueError("a escolha forçada precisa de pelo menos duas frases-alvo")
    itens = []
    for grafia in grafias:
        vistos = {}
        for rotulo in rotulos:
            frase = str(frases_alvo[rotulo]).strip()
            if not frase:
                raise ValueError("a frase-alvo de {!r} está vazia".format(rotulo))
            texto = GRAFIAS[grafia](frase)
            if texto in vistos:
                raise ValueError("{!r} e {!r} viram o mesmo texto {!r}".format(
                    vistos[texto], rotulo, texto))
            vistos[texto] = rotulo
            itens.append((rotulo, grafia, texto))
    return itens


def texto_das_sequencias(frases_alvo, grafias):
    """O texto canônico das sequências literais que a escolha forçada pontua.

    Uma linha por sequência, `rótulo<TAB>grafia<TAB>texto`, na ordem de `textos_a_pontuar`
    (grafias na ordem dada; dentro de cada grafia, rótulos em ordem alfabética), com quebra de
    linha LF também no fim. O texto é o que vai ao Whisper, já com a transformação da grafia.
    Com as doze frases e as duas grafias congeladas, são 24 linhas.
    """
    _normalizacao, grafias = conferir_opcoes("soma", grafias)
    itens = textos_a_pontuar(frases_alvo, grafias)
    return "".join("{}\t{}\t{}\n".format(r, g, t) for r, g, t in itens), len(itens)


def sha256_das_sequencias(frases_alvo, grafias):
    """(sha256 em hexadecimal, número de sequências) do texto canônico.

    O sha256 é o dos bytes UTF-8 de `texto_das_sequencias`, sem normalização Unicode adicional.
    É o valor congelado em `h1c_sha256_das_sequencias` (analise/chaves.json): qualquer mudança
    de pontuação, acento, maiúscula ou grafia muda o hash.
    """
    texto, n = texto_das_sequencias(frases_alvo, grafias)
    return hashlib.sha256(texto.encode("utf-8")).hexdigest(), n


def notas_por_frase(itens, pontuacoes):
    """Notas de cada rótulo nas duas normalizações.

    `itens` vem de `textos_a_pontuar`; `pontuacoes` é a resposta da ponte, na mesma ordem. Em
    cada normalização, a frase fica com a maior nota entre as suas grafias; a grafia que deu
    essa nota sai junto.
    """
    if len(itens) != len(pontuacoes):
        raise RuntimeError("a ponte devolveu {} pontuações para {} textos".format(
            len(pontuacoes), len(itens)))
    notas = {n: {} for n in NORMALIZACOES}
    grafia_vencedora = {n: {} for n in NORMALIZACOES}
    for (rotulo, grafia, _), p in zip(itens, pontuacoes):
        soma = float(p["log_verossimilhanca"])
        tokens = int(p["tokens_pontuados"])
        if not math.isfinite(soma) or tokens < 2:
            raise RuntimeError("pontuação inválida para {!r}: {!r}".format(rotulo, p))
        for normalizacao, valor in (("soma", soma), ("media_por_token", soma / tokens)):
            if rotulo not in notas[normalizacao] or valor > notas[normalizacao][rotulo]:
                notas[normalizacao][rotulo] = valor
                grafia_vencedora[normalizacao][rotulo] = grafia
    return notas, grafia_vencedora


def escolher(notas):
    """Rótulo de maior nota e a lista das empatadas na maior nota.

    No empate, o rótulo devolvido é o primeiro na ordem, só para ter uma predição; o acerto e a
    matriz não o usam: a gravação empatada vale 1/t (`src/evaluate.py`, `_resultado`).
    """
    rotulos = sorted(notas)
    maior = max(notas[r] for r in rotulos)
    empatados = [r for r in rotulos if notas[r] == maior]
    return empatados[0], empatados


def softmax_alinhado(classes, notas):
    """Softmax das notas na ordem de `classes`; classe sem nota recebe 0."""
    presentes = [c for c in classes if c in notas]
    valores = np.array([notas[c] for c in presentes], dtype=float)
    pesos = np.exp(valores - valores.max())
    pesos = pesos / pesos.sum()
    alinhado = np.zeros(len(classes), dtype=float)
    posicao = {c: i for i, c in enumerate(classes)}
    for c, p in zip(presentes, pesos):
        alinhado[posicao[c]] = float(p)
    return alinhado


def avaliar_escolha_forcada(sinais, rotulos, frases_alvo, pontuador, taxa,
                            normalizacao="soma", grafias=("como_escrita",)):
    """Avalia a escolha forçada nas gravações dadas, com a régua das três condições.

    Devolve o resultado da normalização principal (mesmas métricas de `evaluate._resultado`, com
    UAR e acerto com crédito 1/t no empate) e, em `sensibilidade_da_normalizacao`, o mesmo
    resultado com a outra normalização. Por gravação ficam as notas de cada frase, a grafia
    vencedora e o tempo de pontuação. Falha de uma gravação conta erro e fica registrada; falha
    em todas torna o comparador indisponível.
    """
    from src.evaluate import _resultado

    normalizacao, grafias = conferir_opcoes(normalizacao, grafias)
    rotulos = [str(r) for r in rotulos]
    if len(sinais) != len(rotulos):
        raise ValueError("Quantidade de sinais ({}) difere da de rótulos ({}).".format(
            len(sinais), len(rotulos)))
    if len(set(rotulos)) < 2:
        raise ValueError("A avaliação precisa de pelo menos 2 frases diferentes.")
    frases_alvo = {str(r): f for r, f in frases_alvo.items()}
    faltando = sorted(set(rotulos) - set(frases_alvo))
    if faltando:
        raise ValueError("Rótulos sem frase-alvo: {}".format(faltando))
    itens = textos_a_pontuar(frases_alvo, grafias)
    classes = sorted(set(rotulos) | set(frases_alvo))
    outra = [n for n in NORMALIZACOES if n != normalizacao][0]

    por_normalizacao = {n: {"predicoes": [], "probabilidades": []} for n in NORMALIZACOES}
    por_gravacao, falhas = [], []
    for indice, sinal in enumerate(sinais):
        inicio = time.perf_counter()
        try:
            pontuacoes = pontuador.pontuar(sinal, taxa, [t for _, _, t in itens])
            notas, grafia = notas_por_frase(itens, pontuacoes)
        except ValueError as erro:
            falhas.append({"indice": indice, "motivo": str(erro)})
            for n in NORMALIZACOES:
                por_normalizacao[n]["predicoes"].append("FALHA_DA_ESCOLHA_FORCADA")
                por_normalizacao[n]["probabilidades"].append(np.zeros(len(classes)))
            por_gravacao.append({"indice": indice, "falhou": True})
            continue
        registro = {"indice": indice, "segundos": time.perf_counter() - inicio}
        for n in NORMALIZACOES:
            predicao, empatados = escolher(notas[n])
            por_normalizacao[n]["predicoes"].append(predicao)
            por_normalizacao[n]["probabilidades"].append(softmax_alinhado(classes, notas[n]))
            registro[n] = {"notas": notas[n], "grafia_vencedora": grafia[n],
                           "predicao": predicao, "empatados": empatados}
        por_gravacao.append(registro)

    if falhas and len(falhas) == len(rotulos):
        raise FalhaDaEscolhaForcada(
            "A escolha forçada falhou em todas as {} gravações; o comparador fica "
            "indisponível para esta pessoa. Primeiro motivo: {}".format(
                len(rotulos), falhas[0]["motivo"]))

    def _empacotar(n):
        return _resultado("escolha_forcada", rotulos, por_normalizacao[n]["predicoes"],
                          por_normalizacao[n]["probabilidades"], classes)

    resultado = _empacotar(normalizacao)
    resultado["normalizacao"] = normalizacao
    resultado["grafias"] = list(grafias)
    resultado["sensibilidade_da_normalizacao"] = dict(_empacotar(outra), normalizacao=outra)
    resultado["por_gravacao"] = por_gravacao
    resultado["falhas"] = falhas
    tempos = [r["segundos"] for r in por_gravacao if "segundos" in r]
    resultado["segundos_por_gravacao"] = {
        "n": len(tempos),
        "mediana": float(np.median(tempos)) if tempos else None,
        "maximo": float(max(tempos)) if tempos else None,
        "textos_por_gravacao": len(itens),
    }
    return resultado


def opcoes_da_escolha_forcada(config):
    """As opções de `condicoes.whisper_forcado`, conferidas."""
    opcoes = (config.get("condicoes") or {}).get("whisper_forcado") or {}
    normalizacao, grafias = conferir_opcoes(opcoes.get("normalizacao"), opcoes.get("grafias"))
    return {"ligado": bool(opcoes.get("ligado", False)),
            "normalizacao": normalizacao, "grafias": grafias}


class PontuadorWhisperPyTorch(TranscritorWhisperX):
    """Lado pai da ponte da escolha forçada (`src/ponte_escolha_forcada_pytorch.py`).

    Usa o ciclo de vida do processo da ponte de transcrição (partida na primeira chamada,
    espera com prazo, procedência lida da saudação). O filho recebe o checkpoint e o SHA-256
    registrado e recusa subir com outro arquivo. A gravação com mais de 30 s é pontuada nos
    primeiros 30 s (Protocolo, seção 6); a marca `cortado_em_30s` de cada resposta fica em
    `ultima_resposta` e é gravada por `src/saidas_do_whisper.py`.
    """

    def __init__(self, checkpoint, sha256_do_checkpoint, **kwargs):
        super().__init__(caminho_ponte=Path(__file__).with_name(
            "ponte_escolha_forcada_pytorch.py"), **kwargs)
        self.checkpoint = str(checkpoint)
        self.sha256_do_checkpoint = str(sha256_do_checkpoint)
        self.identidade_esperada = {"sha256_do_checkpoint": self.sha256_do_checkpoint}
        self.revisao = None
        self.nome = "whisper_forcado_pytorch_{}".format(self.modelo)

    def _argumentos_da_ponte(self):
        return ["--checkpoint", self.checkpoint,
                "--sha256_do_checkpoint", self.sha256_do_checkpoint, "--idioma", self.idioma]

    def transcrever(self, sinal, taxa):
        raise NotImplementedError("a escolha forçada não transcreve; use pontuar()")

    def _pedir(self, pedido, fazendo):
        """Envia um pedido à ponte e devolve a resposta. Recusa do áudio chega como
        ValueError; resposta fora do protocolo ou fora de ordem, como RuntimeError."""
        self._garantir_processo()
        self._contador += 1
        pedido = dict(pedido, id=self._contador)
        self._processo.stdin.write(json.dumps(pedido, ensure_ascii=False) + "\n")
        self._processo.stdin.flush()
        linha = self._ler_linha(self.tempo_maximo_resposta, fazendo)
        try:
            resposta = json.loads(linha)
        except json.JSONDecodeError:
            self.fechar()
            raise RuntimeError("A ponte da escolha forçada respondeu fora do protocolo: "
                               "{!r}".format(linha.strip()))
        if resposta.get("id") != pedido["id"]:
            self.fechar()
            raise RuntimeError("A ponte da escolha forçada respondeu fora de ordem.")
        return resposta

    @staticmethod
    def _sinal_em_base64(sinal):
        s = np.ascontiguousarray(np.asarray(sinal, dtype=np.float32))
        return base64.b64encode(s.tobytes()).decode("ascii")

    def pontuar(self, sinal, taxa, textos):
        """A nota de cada texto para o áudio, na ordem de `textos`."""
        resposta = self._pedir({"taxa": int(taxa), "textos": list(textos),
                                "sinal_b64": self._sinal_em_base64(sinal)},
                               "pontuando as frases")
        if "erro" in resposta:
            raise ValueError("A ponte da escolha forçada recusou o áudio: {}".format(
                resposta["erro"]))
        self.ultima_resposta = resposta
        pontuacoes = resposta.get("pontuacoes")
        if not isinstance(pontuacoes, list) or len(pontuacoes) != len(textos):
            self.fechar()
            raise RuntimeError("A ponte da escolha forçada devolveu {!r} pontuações para "
                               "{} textos.".format(pontuacoes, len(textos)))
        return pontuacoes

    def transcrever_livre(self, sinal, taxa):
        """Item 18 do campo 23: transcrição livre no mesmo executor, precisão e áudio da escolha
        forçada, sem detector de voz. Devolve {"texto", "cortado_em_30s"}.
        """
        resposta = self._pedir({"taxa": int(taxa), "modo": "livre",
                                "sinal_b64": self._sinal_em_base64(sinal)},
                               "transcrevendo no modo livre")
        if "erro" in resposta:
            raise ValueError("A ponte da escolha forçada recusou o áudio no modo livre: "
                             "{}".format(resposta["erro"]))
        if not isinstance(resposta.get("texto"), str):
            self.fechar()
            raise RuntimeError("A ponte da escolha forçada devolveu o modo livre sem "
                               "texto.")
        return {"texto": resposta["texto"],
                "cortado_em_30s": bool(resposta.get("cortado_em_30s"))}


def criar_pontuador_pytorch(config):
    """Fábrica do executor registrado da escolha forçada.

    Lê `condicoes.whisper_forcado.{checkpoint, sha256_do_checkpoint}`; com a marca "A PREENCHER"
    ou sem o venv, recusa com o motivo.
    """
    generico = (config.get("condicoes") or {}).get("generico") or {}
    forcado = (config.get("condicoes") or {}).get("whisper_forcado") or {}
    if forcado.get("executor") != "pytorch":
        raise RuntimeError("condicoes.whisper_forcado.executor = {!r}; o pré-registro "
                           "pede 'pytorch'".format(forcado.get("executor")))
    for chave in ("checkpoint", "sha256_do_checkpoint"):
        valor = str(forcado.get(chave) or "")
        if not valor or valor == "A PREENCHER":
            raise RuntimeError("condicoes.whisper_forcado.{} está a preencher: a escolha "
                               "forçada em PyTorch não roda sem o checkpoint registrado "
                               "(arquivo do ambiente congelado)".format(chave))
    venv = Path(generico.get("venv", ".venv-whisperx"))
    if not venv.is_absolute():
        venv = RAIZ_PROJETO / venv
    caminho_python = caminho_do_python(venv)
    if not caminho_python.exists():
        raise RuntimeError("O venv dedicado não existe ({}).".format(caminho_python))
    return PontuadorWhisperPyTorch(
        forcado["checkpoint"], forcado["sha256_do_checkpoint"],
        modelo=str(generico.get("modelo", "medium")),
        idioma=str(generico.get("idioma", "pt")), caminho_python=caminho_python)


