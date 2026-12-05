"""Item 17 do campo 23 (pré-registro): molde por alinhamento temporal dinâmico sobre
MFCC. Exploratório.

Cada gravação de teste recebe a frase da gravação de treino do próprio
participante mais próxima por DTW.

  - áudio já pré-processado (16 kHz, mono, pontas cortadas, pico normalizado);
  - 13 coeficientes MFCC (librosa), janela de 400 amostras (25 ms), passo de 160
    (10 ms), 40 bandas Mel; deltas de primeira ordem (largura 9, librosa);
  - normalização de média e variância por gravação, coeficiente a coeficiente;
  - DTW com distância euclidiana entre quadros (librosa.sequence.dtw, passos
    padrão); custo = custo acumulado ÷ comprimento do caminho;
  - nota de cada frase = menos o menor custo às gravações de treino dela; o acerto
    segue a regra comum (1/k no empate; frase sem treino não é prevista).
"""
from __future__ import annotations

import numpy as np

TAXA = 16000
N_MFCC = 13
N_FFT = 400
PASSO = 160
N_MELS = 40
LARGURA_DO_DELTA = 9


def caracteristicas(sinal, taxa=TAXA):
    """Matriz (quadros, 26): 13 MFCC + 13 deltas, normalizada por gravação."""
    import librosa

    if int(taxa) != TAXA:
        raise ValueError("o molde espera 16 kHz")
    s = np.asarray(sinal, dtype=np.float32)
    m = librosa.feature.mfcc(y=s, sr=TAXA, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=PASSO,
                             n_mels=N_MELS)
    largura = min(LARGURA_DO_DELTA, m.shape[1] - (1 - m.shape[1] % 2))
    if largura < 3:
        raise ValueError("gravação curta demais para os deltas ({} quadros)".format(
            m.shape[1]))
    d = librosa.feature.delta(m, width=largura)
    f = np.vstack([m, d]).T
    dp = f.std(axis=0)
    dp[dp == 0] = 1.0
    return (f - f.mean(axis=0)) / dp


def custo_dtw(a, b):
    """Custo acumulado do melhor caminho ÷ comprimento do caminho."""
    import librosa

    D, caminho = librosa.sequence.dtw(X=a.T, Y=b.T, metric="euclidean")
    return float(D[-1, -1]) / len(caminho)


def classificar(caracteristicas_treino, y_treino, caracteristicas_teste, classes):
    """Notas por frase (menos o menor custo) de cada gravação de teste."""
    notas = []
    for c_te in caracteristicas_teste:
        linha = np.full(len(classes), -np.inf)
        for c_tr, y in zip(caracteristicas_treino, y_treino):
            j = classes.index(str(y))
            linha[j] = max(linha[j], -custo_dtw(c_te, c_tr))
        notas.append(linha)
    return notas


def acertos(notas, y_teste, classes):
    """Acerto por gravação pela regra comum: 1 se a frase certa é a única de maior nota, 1/k se
    empata com k − 1, 0 se não está no topo.
    """
    saida = []
    for linha, y in zip(notas, y_teste):
        topo = np.flatnonzero(linha == linha.max())
        j = classes.index(str(y))
        saida.append(1.0 / len(topo) if j in topo else 0.0)
    return saida
