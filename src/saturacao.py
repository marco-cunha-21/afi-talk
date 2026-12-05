"""Saturação de uma gravação: pico e fração das amostras no teto.

A mesma medida da página de coleta (`captura.js` da página de coleta (repositório coleta-afi),
`medirSaturacao`), aplicada ao arquivo WAV de 16 bits que chegou. Uma amostra
com módulo no teto do formato foi ceifada ou está no limite, e a forma de onda
perde o pico.

A página mede antes de escrever o WAV (ponto flutuante) e esta medida depois
(16 bits); as duas podem diferir em amostras a menos de um passo de
quantização do teto.
"""
from __future__ import annotations

import numpy as np

# 32767 é o maior inteiro positivo de 16 bits; -32768 também conta como teto.
TETO_INT16 = 32767


def medir_saturacao_int16(amostras):
    """(pico em escala 0 a 1, fração das amostras no teto) de amostras int16."""
    a = np.asarray(amostras)
    if a.ndim > 1:
        a = a.reshape(-1)
    if a.size == 0:
        return {"pico": 0.0, "fracao_no_teto": 0.0, "amostras": 0}
    modulo = np.abs(a.astype(np.int32))
    return {"pico": float(min(modulo.max() / 32768.0, 1.0)),
            "fracao_no_teto": float(np.count_nonzero(modulo >= TETO_INT16) / a.size),
            "amostras": int(a.size)}


def medir_saturacao_de_arquivo(caminho):
    """Lê o arquivo sem converter para ponto flutuante e mede a saturação."""
    import soundfile as sf

    amostras, _ = sf.read(str(caminho), dtype="int16", always_2d=False)
    return medir_saturacao_int16(amostras)


