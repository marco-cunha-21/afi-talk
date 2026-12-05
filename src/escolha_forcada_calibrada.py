"""As três versões da nota da escolha forçada (campo 15; Protocolo, seção 6).

  soma                 soma dos logaritmos das probabilidades dos tokens da frase, fim de
                       texto incluído, dado o áudio;
  media_por_token      a soma dividida pelo número de tokens;
  calibrada_silencio   para cada grafia, a soma dado o áudio menos a soma da mesma grafia
                       dados 30 s de silêncio digital.

A média por token decide a hipótese 1c; a soma e a calibrada com silêncio são
sensibilidades, sem veredito. A calibração é uma adaptação da calibração por entrada nula
de Ma et al. (2024); a escolha do silêncio na forma de onda como entrada nula é deste
estudo.

O áudio de cada gravação é pontuado uma vez e serve às três versões
(`PontuadorComMemoria`); o silêncio é pontuado uma vez por sequência
(`PontuadorCalibradoPorSilencio`). Empate na maior nota vale 1/k nas três versões (campo
20).
"""
from __future__ import annotations

import hashlib

import numpy as np

from src.escolha_forcada import FalhaDaEscolhaForcada, avaliar_escolha_forcada

# A mesma lista está congelada nas chaves da análise pré-registrada (`h1c_versoes_da_nota`); um
# teste confere.
VERSOES = ("soma", "media_por_token", "calibrada_silencio")
# Pré-registro (campo 15; anexo, seção 6): a referência é a mesma grafia diante de 30 s de
# silêncio digital na forma de onda, calculada uma vez por sequência.
REFERENCIA_DE_SILENCIO = "silencio_digital_30s_uma_vez_por_sequencia"
SEGUNDOS_DO_SILENCIO = 30
DESCRICAO_DA_CALIBRACAO = (
    "nota da frase com o áudio menos a nota da mesma grafia diante de 30 s de "
    "silêncio digital, calculada uma vez por sequência; mesma normalização (soma, "
    "fim de texto incluído) e mesmas grafias")


def silencio_de_30_s(taxa):
    """30 s de zeros digitais na taxa dada."""
    return np.zeros(int(SEGUNDOS_DO_SILENCIO * int(taxa)), dtype=np.float32)


def silencio_da_mesma_duracao(sinal):
    """Silêncio digital (zeros) com o mesmo número de amostras de `sinal`."""
    return np.zeros(np.asarray(sinal).shape[0], dtype=np.float32)


class PontuadorComMemoria:
    """Guarda a resposta da ponte para cada (sinal, taxa, textos).

    As versões pontuam o mesmo áudio com os mesmos textos; a memória evita pedir duas vezes.
    Pedido recusado não é guardado: a recusa se repete na outra série e a gravação conta como
    falha nas duas.
    """

    def __init__(self, pontuador):
        self.pontuador = pontuador
        self._memoria = {}
        self.pedidos_ao_modelo = 0

    @staticmethod
    def _chave(sinal, taxa, textos):
        bruto = np.ascontiguousarray(np.asarray(sinal, dtype=np.float32))
        return (hashlib.sha256(bruto.tobytes()).hexdigest(), bruto.shape[0], int(taxa),
                tuple(textos))

    def pontuar(self, sinal, taxa, textos):
        chave = self._chave(sinal, taxa, textos)
        if chave not in self._memoria:
            self.pedidos_ao_modelo += 1
            self._memoria[chave] = [dict(p) for p in
                                    self.pontuador.pontuar(sinal, taxa, list(textos))]
        return [dict(p) for p in self._memoria[chave]]


class PontuadorCalibradoPorSilencio:
    """Pontuador que devolve a nota com o áudio menos a nota com silêncio.

    O silêncio de cada duração é pontuado uma vez e guardado em `notas_do_silencio`, para
    auditoria.
    """

    def __init__(self, pontuador):
        self.pontuador = pontuador
        self.notas_do_silencio = {}

    def _pontuar_silencio(self, sinal, taxa, textos):
        """Nota de cada sequência diante de 30 s de silêncio, uma vez por sequência (texto): uma
        sequência já pontuada não é pontuada de novo.
        """
        silencio = silencio_de_30_s(taxa)
        faltam = [t for t in textos if (int(taxa), t) not in self.notas_do_silencio]
        if faltam:
            try:
                resposta = self.pontuador.pontuar(silencio, taxa, list(faltam))
            except ValueError as erro:
                raise ValueError(
                    "a ponte recusou o silêncio de 30 s usado na calibração: "
                    "{}".format(erro)) from erro
            for t, r in zip(faltam, resposta):
                self.notas_do_silencio[(int(taxa), t)] = dict(r)
        return [self.notas_do_silencio[(int(taxa), t)] for t in textos]

    def pontuar(self, sinal, taxa, textos):
        textos = list(textos)
        com_audio = self.pontuador.pontuar(sinal, taxa, textos)
        com_silencio = self._pontuar_silencio(sinal, taxa, textos)
        if len(com_audio) != len(textos) or len(com_silencio) != len(textos):
            raise RuntimeError(
                "a calibração recebeu {} pontuações com áudio e {} com silêncio para {} "
                "textos".format(len(com_audio), len(com_silencio), len(textos)))
        calibradas = []
        for texto, a, s in zip(textos, com_audio, com_silencio):
            # O mesmo texto vira os mesmos tokens nos dois pedidos. Se não virar, a diferença
            # das somas não compara a mesma sequência, e o defeito é do instrumento: recusa-se a
            # pessoa inteira, sem contar erro.
            if int(a["tokens_pontuados"]) != int(s["tokens_pontuados"]):
                raise RuntimeError(
                    "o texto {!r} teve {} tokens pontuados com o áudio e {} com o "
                    "silêncio; a nota calibrada não é calculada".format(
                        texto, a["tokens_pontuados"], s["tokens_pontuados"]))
            calibradas.append({
                "log_verossimilhanca": float(a["log_verossimilhanca"])
                - float(s["log_verossimilhanca"]),
                "tokens_pontuados": int(a["tokens_pontuados"]),
                "log_verossimilhanca_com_audio": float(a["log_verossimilhanca"]),
                "log_verossimilhanca_com_silencio": float(s["log_verossimilhanca"]),
            })
        return calibradas


def _n_empatadas(registro, normalizacao):
    """Quantas frases empataram na maior nota nesta normalização (0 sem empate).

    O exportador confere com este número que o acerto fracionário é 1/t.
    """
    if registro.get("falhou"):
        return 0
    n = len(registro[normalizacao]["empatados"])
    return n if n > 1 else 0


def _por_versao(resultado, normalizacao, rotulos):
    """Acerto, empate e falha por gravação de um resultado de `avaliar_escolha_forcada`."""
    bloco = (resultado if resultado["normalizacao"] == normalizacao
             else resultado["sensibilidade_da_normalizacao"])
    if bloco["normalizacao"] != normalizacao or list(bloco["verdadeiros"]) != rotulos:
        raise RuntimeError("o resultado da escolha forçada não traz a normalização "
                           "{!r} nas gravações pedidas".format(normalizacao))
    falhas = {f["indice"]: f["motivo"] for f in resultado["falhas"]}
    return {
        "uar": float(bloco["uar"]),
        "acuracia": float(bloco["acuracia"]),
        # crédito por gravação: 1, 0 ou 1/t (t = empatadas na maior nota)
        "acertos": [float(a) for a in bloco["acertos"]],
        "empates": [int(_n_empatadas(r, normalizacao) > 0)
                    for r in resultado["por_gravacao"]],
        "empatadas": [_n_empatadas(r, normalizacao) for r in resultado["por_gravacao"]],
        "falhas": [{"indice": i, "motivo": m} for i, m in sorted(falhas.items())],
        "predicoes": list(bloco["predicoes"]),
    }


PREDICAO_DA_FALHA = "FALHA_DA_ESCOLHA_FORCADA"


def versao_toda_em_falha(rotulos, motivo):
    """O bloco de uma versão em que a nota falhou em todas as gravações.

    Pré-registro (campo 22): falha conta como erro, gravação por gravação, e o indicador de
    falha é gravado; quem falhou em todas sai da comparação que usa aquela nota, e só dela. Por
    isso a falha total vira um bloco com todas as gravações marcadas, e não a ausência das
    linhas: sem as linhas, a análise recusaria a comparação inteira, de todos os participantes.
    """
    n = len(rotulos)
    return {"uar": None, "acuracia": None, "acertos": [0.0] * n, "empates": [0] * n,
            "empatadas": [0] * n,
            "falhas": [{"indice": i, "motivo": str(motivo)} for i in range(n)],
            "predicoes": [PREDICAO_DA_FALHA] * n, "falha_em_todas": str(motivo)}


def avaliar_tres_versoes(sinais, rotulos, frases_alvo, pontuador, taxa, grafias):
    """As três versões da escolha forçada nas mesmas gravações."""
    rotulos = [str(r) for r in rotulos]
    memoria = PontuadorComMemoria(pontuador)
    sem_calibracao = avaliar_escolha_forcada(
        sinais, rotulos, frases_alvo, memoria, taxa, normalizacao="soma", grafias=grafias)
    calibrador = PontuadorCalibradoPorSilencio(memoria)
    try:
        calibrada = avaliar_escolha_forcada(
            sinais, rotulos, frases_alvo, calibrador, taxa, normalizacao="soma",
            grafias=grafias)
    except FalhaDaEscolhaForcada as erro:
        bloco_calibrada = versao_toda_em_falha(rotulos, erro)
    else:
        bloco_calibrada = _por_versao(calibrada, "soma", rotulos)
    versoes = {
        "soma": _por_versao(sem_calibracao, "soma", rotulos),
        "media_por_token": _por_versao(sem_calibracao, "media_por_token", rotulos),
        "calibrada_silencio": bloco_calibrada,
    }
    silencio = [
        {"segundos": SEGUNDOS_DO_SILENCIO, "taxa": taxa_s, "texto": texto,
         "log_verossimilhanca": p["log_verossimilhanca"]}
        for (taxa_s, texto), p in sorted(calibrador.notas_do_silencio.items())
    ]
    return {
        "versoes": versoes,
        "ordem_das_versoes": list(VERSOES),
        "verdadeiros": rotulos,
        "grafias": list(grafias),
        "calibracao": DESCRICAO_DA_CALIBRACAO,
        "referencia_de_silencio": REFERENCIA_DE_SILENCIO,
        "notas_do_silencio": silencio,
        # o silêncio passa pela mesma memória; o total inclui os dois tipos
        "pedidos_ao_modelo": {"total": memoria.pedidos_ao_modelo,
                              "com_silencio": len(calibrador.notas_do_silencio)},
        "empate": ("crédito 1/t: com t frases empatadas na maior nota, vale 1/t "
                   "se a verdadeira está entre elas e 0 se não está, como nas "
                   "três condições"),
    }


__all__ = [
    "VERSOES", "REFERENCIA_DE_SILENCIO", "FalhaDaEscolhaForcada",
    "PontuadorCalibradoPorSilencio", "PontuadorComMemoria", "avaliar_tres_versoes",
    "silencio_da_mesma_duracao", "silencio_de_30_s", "versao_toda_em_falha",
]
