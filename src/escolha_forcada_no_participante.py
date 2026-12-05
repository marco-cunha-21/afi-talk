"""Item 16 do campo 23 (pré-registro): escolha forçada calibrada no participante.
Exploratório.

As doze notas de média por token de cada gravação (uma por frase, na ordem das
frases) formam um vetor; uma regressão logística com os parâmetros do
Personalizado (scikit-learn, lbfgs, L2, C = 1,0, 2.000 iterações, semente 42, com
o mesmo padronizador do pipeline) é treinada nas gravações de treino do próprio
participante e classifica as de teste. É uma personalização do Whisper sem ajuste
do modelo. O acerto segue a regra comum (1/k no empate).
"""
from __future__ import annotations

import numpy as np


def vetor_de_notas(notas_por_frase, frases):
    """O vetor das notas de média por token na ordem de `frases`; frase sem nota é recusada, para
    que o vetor mantenha a dimensão.
    """
    faltam = [f for f in frases if f not in notas_por_frase]
    if faltam:
        raise ValueError("gravação sem a nota de média por token de {}".format(faltam))
    return np.array([float(notas_por_frase[f]) for f in frases])


def avaliar_no_participante(config, notas_treino, y_treino, notas_teste, y_teste, frases):
    """Treina a RL do Personalizado nas notas do treino e avalia no teste.

    `notas_*` = listas de {frase: nota de média por token}, uma por gravação. Devolve o
    resultado de `evaluate.avaliar_treino_teste` (acertos 1/k).
    """
    from src import evaluate
    from src.classifier import criar_regressao_logistica

    rl = config["classificadores"]["regressao_logistica"]
    modelo = criar_regressao_logistica(C=rl["C"], max_iter=rl["max_iter"],
                                       seed=config["reprodutibilidade"]["seed"])
    X_tr = np.vstack([vetor_de_notas(n, frases) for n in notas_treino])
    X_te = np.vstack([vetor_de_notas(n, frases) for n in notas_teste])
    return evaluate.avaliar_treino_teste(modelo, X_tr, y_treino, X_te, y_teste)
