"""Índice de variabilidade de um bloco de repetições da mesma frase (campo 17).

Os sete passos registrados: (1) em cada repetição, o silêncio antes e depois da fala é
cortado; (2) a envoltória de amplitude é extraída; (3) cada envoltória é padronizada para
média zero e desvio-padrão um; (4) cada envoltória é reamostrada para 1.000 pontos; (5) em
cada ponto, calcula-se o desvio-padrão amostral entre as repetições; (6) os 1.000 pontos
são agrupados em 50 intervalos de 2% da duração, cada um com a média dos desvios do
trecho; (7) o índice da frase é a soma dos 50 valores.

Valores do programa (campo 17), lidos do `config.yaml`: áudio de um canal a 16 kHz; corte
do passo 1 no trecho mais de 30 dB abaixo do pico (`audio.cortar_silencio.top_db`);
envoltória de `inconsistencia/envoltoria.py`; reamostragem por spline cúbico; desvio-padrão
com divisor igual ao número de repetições menos um. A soma sobre 50 intervalos, em vez de
50 pontos no tempo, é um afastamento deliberado do método original (Smith et al., 1995;
Benham et al., 2023).

O índice depende do número de repetições; por isso esse número sai ao lado do índice.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from inconsistencia.envoltoria import (
    extrair_envoltoria,
    normalizar_amplitude,
    normalizar_tempo,
)


def _carregar_repeticao(item, config):
    """Uma repetição: sinal (já na taxa do índice) ou caminho de arquivo.

    O caminho passa por `src.preprocess` (um canal, taxa alvo, silêncio das pontas
    cortado). O import é local para o pacote carregar sem o resto do sistema.
    """
    if isinstance(item, (str, Path)):
        taxa_da_padronizacao = int(config["audio"]["taxa_amostragem"])
        taxa_alvo = int(config["inconsistencia"]["taxa_amostragem"])
        if taxa_da_padronizacao != taxa_alvo:
            raise ValueError(
                "Config incoerente: audio.taxa_amostragem={} difere de "
                "inconsistencia.taxa_amostragem={}, iguale as duas.".format(
                    taxa_da_padronizacao, taxa_alvo
                )
            )
        from src.preprocess import preprocessar_arquivo

        return preprocessar_arquivo(item, config)

    sinal = np.asarray(item, dtype=np.float64)
    if not np.isfinite(sinal).all():
        raise ValueError(
            "Uma repetição contém valores inválidos (NaN/infinito), corrija a "
            "gravação antes de calcular o STI."
        )
    return sinal


def calcular_sti(lista_de_audios, config):
    """O índice de um bloco: as repetições da mesma frase de uma pessoa, um número.

    `lista_de_audios`: caminhos de arquivo ou sinais 1-D já na taxa
    `inconsistencia.taxa_amostragem`. Índice maior, repetições mais diferentes entre si.
    """
    opcoes = config["inconsistencia"]
    n_repeticoes = len(lista_de_audios)
    if n_repeticoes < 2:
        raise ValueError(
            "O STI compara repetições: são necessárias 2+ gravações da mesma "
            "frase; veio {}.".format(n_repeticoes)
        )

    taxa = int(opcoes["taxa_amostragem"])
    pontos_no_tempo = int(opcoes["pontos_no_tempo"])
    pontos_do_desvio = int(opcoes["pontos_do_desvio"])
    ddof = int(opcoes["ddof"])
    if not 2 <= pontos_do_desvio <= pontos_no_tempo:
        raise ValueError(
            "inconsistencia.pontos_do_desvio deve estar entre 2 e "
            "pontos_no_tempo ({}); veio {}.".format(pontos_no_tempo, pontos_do_desvio)
        )
    if ddof >= n_repeticoes:
        raise ValueError(
            "inconsistencia.ddof={} exige mais repetições do que as {} "
            "recebidas (o desvio-padrão ficaria indefinido).".format(ddof, n_repeticoes)
        )

    # passos 1 a 4
    envoltorias = []
    for item in lista_de_audios:
        sinal = _carregar_repeticao(item, config)
        envoltoria = extrair_envoltoria(sinal, taxa, opcoes["suavizacao"])
        envoltoria = normalizar_amplitude(envoltoria)
        envoltorias.append(normalizar_tempo(envoltoria, pontos_no_tempo))
    matriz = np.vstack(envoltorias)

    # passos 5 a 7
    desvio_ponto_a_ponto = matriz.std(axis=0, ddof=ddof)
    intervalos = np.array_split(desvio_ponto_a_ponto, pontos_do_desvio)
    return float(np.array([intervalo.mean() for intervalo in intervalos]).sum())
