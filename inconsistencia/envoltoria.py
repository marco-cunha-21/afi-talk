"""Envoltória de amplitude de uma repetição e as duas normalizações (campo 17).

A envoltória é a retificação de meia onda seguida de um passa-baixa Butterworth aplicado
nos dois sentidos (ordem 4 e corte de 15 Hz no `config.yaml`). A meia onda e os 15 Hz seguem
a versão acústica do método (Benham et al., 2023); a ordem 4 foi fixada pelo pesquisador.

O pacote `inconsistencia` não importa torch, transformers nem sklearn: o índice é medido
fora da representação que classifica. Há teste que confere os imports.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

METODO_REGISTRADO = "meia_onda"
# Coeficiente de variação abaixo do qual a envoltória é tratada como constante.
TOLERANCIA_DE_ENVOLTORIA_CONSTANTE = 1e-9


def extrair_envoltoria(sinal, taxa, opcoes):
    """A envoltória de amplitude de uma repetição.

    `sinal` é mono, 1-D, na taxa `taxa` (Hz); `opcoes` é `inconsistencia.suavizacao` do
    config (`metodo`, `frequencia_de_corte_hz`, `ordem_do_filtro`).
    """
    sinal = np.asarray(sinal, dtype=np.float64)
    if sinal.ndim != 1:
        raise ValueError(
            "A envoltória espera sinal mono 1-D; veio forma {}.".format(sinal.shape))
    if sinal.size < 8:
        raise ValueError(
            "Sinal curto demais para extrair a envoltória ({} amostras).".format(sinal.size))
    if opcoes["metodo"] != METODO_REGISTRADO:
        raise ValueError(
            "inconsistencia.suavizacao.metodo deve ser {!r} (campo 17); veio {!r}.".format(
                METODO_REGISTRADO, opcoes["metodo"]))
    corte = float(opcoes["frequencia_de_corte_hz"])
    if not 0.0 < corte < taxa / 2.0:
        raise ValueError(
            "inconsistencia.suavizacao.frequencia_de_corte_hz deve estar entre 0 e a "
            "metade da taxa ({} Hz); veio {}.".format(taxa / 2.0, corte))
    ordem = int(opcoes["ordem_do_filtro"])
    sos = butter(ordem, corte, btype="low", fs=taxa, output="sos")
    # o filtro nos dois sentidos exige mais amostras que o seu preenchimento de borda
    padlen = 3 * (2 * len(sos) + 1)
    if sinal.size <= padlen:
        raise ValueError(
            "Sinal curto demais ({} amostras) para o filtro de ordem {} (precisa de mais "
            "de {} amostras).".format(sinal.size, ordem, padlen))
    return sosfiltfilt(sos, np.maximum(sinal, 0.0))


def normalizar_amplitude(envoltoria):
    """Padroniza a envoltória para média zero e desvio-padrão um.

    Envoltória constante (silêncio, tom sustentado) não tem padronização: devolve zeros e
    avisa. A comparação é pelo coeficiente de variação, porque uma envoltória constante
    sai do filtro com desvio da ordem de 1e-14, não zero exato.
    """
    envoltoria = np.asarray(envoltoria, dtype=np.float64)
    desvio = float(envoltoria.std())
    escala = abs(float(envoltoria.mean()))
    variacao_relativa = desvio / escala if escala > 0.0 else desvio
    if variacao_relativa <= TOLERANCIA_DE_ENVOLTORIA_CONSTANTE:
        warnings.warn(
            "Envoltória constante (variação relativa {:.1e}, abaixo de {:.0e}, "
            "áudio silencioso, tom sustentado ou ruído estacionário?): z-score "
            "indefinido; usando envoltória de zeros no lugar.".format(
                variacao_relativa, TOLERANCIA_DE_ENVOLTORIA_CONSTANTE
            ),
            stacklevel=2,
        )
        return np.zeros_like(envoltoria)
    return (envoltoria - envoltoria.mean()) / desvio


def normalizar_tempo(envoltoria, pontos):
    """Reamostra a envoltória para `pontos` amostras por spline cúbico."""
    envoltoria = np.asarray(envoltoria, dtype=np.float64)
    if envoltoria.size < 4:
        raise ValueError(
            "Envoltória curta demais para o spline cúbico ({} pontos; "
            "mínimo 4).".format(envoltoria.size)
        )
    tempo_original = np.linspace(0.0, 1.0, envoltoria.size)
    tempo_normalizado = np.linspace(0.0, 1.0, int(pontos))
    return CubicSpline(tempo_original, envoltoria)(tempo_normalizado)
