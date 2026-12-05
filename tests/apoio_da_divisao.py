"""Divisão aleatória de gravações em treino, teste e consistência, só para os testes.

O estudo divide as gravações por sessão (`src/splits.py:montar_divisao`); os testes que
precisam de uma divisão qualquer para montar um banco sintético usam esta.
"""
import math

import numpy as np

from src.splits import CONJUNTOS, DIVISAO_DE_ENGENHARIA, _validar_fracoes, sugerir_conjunto  # noqa: F401


def sugerir_conjuntos(fracoes, rotulos):
    """Sugestão em lote (engenharia/testes): como se cada gravação entrasse no
    banco uma a uma, na ordem dada, cada classe com a própria contagem.

    O resultado vira rótulo explícito por gravação; não é uma regra
    recalculada depois.
    """
    contagens = {}
    conjuntos = []
    for rotulo in rotulos:
        # o rótulo cru é a chave: 1 (int) e "1" (str) são classes distintas,
        # como em dividir_tres_vias, nada é fundido por conversão
        da_classe = contagens.setdefault(rotulo, {c: 0 for c in CONJUNTOS})
        conjunto = sugerir_conjunto(fracoes, da_classe)
        da_classe[conjunto] += 1
        conjuntos.append(conjunto)
    return conjuntos


def _repartir(n, fracoes):
    """Decide quantos itens vão para cada conjunto, somando n.

    Método do maior resto: arredondar para baixo e distribuir a sobra a quem
    tem a maior parte fracionária (empates resolvidos pela ordem fixa de
    conjuntos, determinístico). Garantia extra: havendo ao menos 1 item,
    o treino recebe ao menos 1 (não existe classificador sem exemplo).
    """
    alvos = {c: float(fracoes[c]) * n for c in CONJUNTOS}
    contagens = {c: int(math.floor(alvos[c])) for c in CONJUNTOS}
    sobra = n - sum(contagens.values())

    por_maior_resto = sorted(
        CONJUNTOS, key=lambda c: (-(alvos[c] - contagens[c]), CONJUNTOS.index(c))
    )
    for conjunto in por_maior_resto[:sobra]:
        contagens[conjunto] += 1

    if n >= 1 and contagens["treino"] == 0:
        doador = max(
            (c for c in CONJUNTOS if c != "treino"), key=lambda c: contagens[c]
        )
        contagens[doador] -= 1
        contagens["treino"] += 1

    return contagens


def dividir_tres_vias(rotulos, fracoes, seed, estratificado_por_classe=True):
    """Divide os índices [0..n-1] das gravações de uma pessoa em 3 conjuntos.

    fora do fio de produção: a divisão posicional muda quando o banco cresce,
    então a fonte de verdade do sistema é o conjunto explícito por gravação
    (montar_divisao + sidecars do io_store).

    Parâmetros
    ----------
    rotulos : sequência
        O rótulo de frase de cada gravação (a posição é o índice da gravação).
    frações : dict
        {"treino": .., "teste": .., "consistencia": ..} somando 1.0 (do config).
    seed : int
        semente do embaralhamento (reprodutibilidade.seed do config).
    estratificado_por_classe : bool
        true (padrão do config): divide cada classe separadamente, preservando
        as proporções das frases em cada conjunto.

    Retorna
    -------
    dict
        {"treino": [índices], "teste": [...], "consistencia": [...]}, partição exata de range(len(rotulos)), com índices ordenados.
    """
    rotulos = list(rotulos)
    if not rotulos:
        raise ValueError("Não há gravações para dividir (lista de rótulos vazia).")
    _validar_fracoes(fracoes)

    rng = np.random.default_rng(seed)
    divisao = {conjunto: [] for conjunto in CONJUNTOS}

    if estratificado_por_classe:
        grupos = [
            [i for i, r in enumerate(rotulos) if r == classe]
            for classe in sorted(set(rotulos), key=str)
        ]
    else:
        grupos = [list(range(len(rotulos)))]

    for indices in grupos:
        embaralhados = rng.permutation(np.asarray(indices, dtype=int))
        contagens = _repartir(len(embaralhados), fracoes)
        cursor = 0
        for conjunto in CONJUNTOS:
            fatia = embaralhados[cursor : cursor + contagens[conjunto]]
            divisao[conjunto].extend(int(i) for i in fatia)
            cursor += contagens[conjunto]

    for conjunto in CONJUNTOS:
        divisao[conjunto].sort()
    return divisao


def criar_divisao(config, rotulos):
    """Divisão posicional para bancos sintéticos de engenharia (ver `DIVISAO_DE_ENGENHARIA`)."""
    cfg = config.get("splits") or DIVISAO_DE_ENGENHARIA
    if cfg["esquema"] != "tres_vias":
        raise ValueError(
            "Requisito metodológico fixo: splits.esquema deve ser 'tres_vias'; "
            "veio {!r}.".format(cfg["esquema"])
        )
    return dividir_tres_vias(
        rotulos,
        fracoes=cfg["fracoes"],
        seed=config["reprodutibilidade"]["seed"],
        estratificado_por_classe=cfg["estratificado_por_classe"],
    )
