"""Variação de duração e de intensidade entre as repetições de um bloco (campo 17).

O índice de variabilidade remove o volume e a duração total das repetições; essa variação
é relatada à parte, só como descrição, nas mesmas repetições do bloco.

- duração de uma repetição: amostras do trecho depois do corte das pontas silenciosas,
  dividido pela taxa; entre repetições, o coeficiente de variação e o desvio em segundos;
- intensidade: nível RMS do trecho em dBFS (não dB SPL), antes da normalização de volume;
  entre repetições, o desvio-padrão em dB.

O divisor do desvio é o do índice (`inconsistencia.ddof`).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# evita log de zero
RMS_MINIMO = 1e-12

AVISO_DESCRITIVO = (
    "descritivo: relatado ao lado do índice, sem teste. Intensidade em dBFS (não dB SPL), "
    "antes da normalização de volume.")


def _carregar_sem_normalizar(item, config):
    """Uma repetição sem a normalização de volume (caminho de arquivo ou sinal)."""
    if isinstance(item, (str, Path)):
        from src.preprocess import preprocessar_arquivo

        return np.asarray(preprocessar_arquivo(item, config, normalizar=False),
                          dtype=np.float64)
    sinal = np.asarray(item, dtype=np.float64)
    if sinal.ndim != 1 or sinal.size == 0 or not np.isfinite(sinal).all():
        raise ValueError(
            "Uma repetição não é sinal mono 1-D finito e não vazio, corrija a "
            "gravação antes de medir duração e intensidade."
        )
    return sinal


def medidas_da_repeticao(item, config):
    """`{"duracao_s", "intensidade_dbfs"}` de uma repetição."""
    taxa = int(config["inconsistencia"]["taxa_amostragem"])
    sinal = _carregar_sem_normalizar(item, config)
    rms = float(np.sqrt(np.mean(sinal ** 2)))
    return {
        "duracao_s": float(sinal.size / taxa),
        "intensidade_dbfs": float(20.0 * np.log10(max(rms, RMS_MINIMO))),
    }


def variacao_da_frase(lista_de_audios, config):
    """Variação de duração e de intensidade entre as N repetições de uma frase.

    Recusa menos de duas repetições ou N não maior que `inconsistencia.ddof`.
    """
    n = len(lista_de_audios)
    ddof = int(config["inconsistencia"]["ddof"])
    if n < 2 or ddof >= n:
        raise ValueError(
            "A variação entre repetições exige 2+ gravações da mesma frase (e "
            "mais do que inconsistencia.ddof={}); veio {}.".format(ddof, n)
        )
    medidas = [medidas_da_repeticao(item, config) for item in lista_de_audios]
    duracoes = np.array([m["duracao_s"] for m in medidas])
    niveis = np.array([m["intensidade_dbfs"] for m in medidas])
    dp_duracao = float(duracoes.std(ddof=ddof))
    return {
        "n_repeticoes": n,
        "duracoes_s": duracoes.tolist(),
        "intensidades_dbfs": niveis.tolist(),
        "dp_duracao_s": dp_duracao,
        "cv_duracao": float(dp_duracao / duracoes.mean()),
        "dp_intensidade_db": float(niveis.std(ddof=ddof)),
    }


def variacao_por_frase(gravacoes_por_frase, config):
    """`{frase: variacao_da_frase(...)}`, mesma entrada de `stis_por_frase`."""
    if not gravacoes_por_frase:
        raise ValueError("Não há frases para medir a variação (dict vazio).")
    return {frase: variacao_da_frase(gravacoes_por_frase[frase], config)
            for frase in sorted(gravacoes_por_frase)}


def agregar_variacao(por_frase, config):
    """A variação do participante: `inconsistencia.agregacao` (mediana) das frases."""
    if not por_frase:
        raise ValueError("Não há frases para agregar a variação (dict vazio).")
    metodo = config["inconsistencia"]["agregacao"]
    funcoes = {"media": np.mean, "mediana": np.median}
    if metodo not in funcoes:
        raise ValueError(
            "Método de agregação desconhecido: {!r}, use 'media' ou 'mediana' "
            "(inconsistencia.agregacao).".format(metodo))
    f = funcoes[metodo]
    return {
        "agregacao": metodo,
        "cv_duracao": float(f([v["cv_duracao"] for v in por_frase.values()])),
        "dp_intensidade_db": float(
            f([v["dp_intensidade_db"] for v in por_frase.values()])),
        "n_frases": len(por_frase),
        "aviso": AVISO_DESCRITIVO,
    }
