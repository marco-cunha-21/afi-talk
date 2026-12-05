"""Índice de variabilidade da hipótese 2 (campo 17) e a regra do bloco de repetições.

O pacote importa só numpy e scipy; o áudio de arquivo é lido por `src.preprocess`. Nenhum
módulo daqui importa torch, transformers ou sklearn (há teste que confere).
"""
from inconsistencia.agregar import (
    blocos_de_consistencia_do_banco,
    gravacoes_de_consistencia,
    stis_por_frase,
)
from inconsistencia.blocos import bloco_da_frase
from inconsistencia.envoltoria import (
    extrair_envoltoria,
    normalizar_amplitude,
    normalizar_tempo,
)
from inconsistencia.sti import calcular_sti
from inconsistencia.variacao import (
    agregar_variacao,
    medidas_da_repeticao,
    variacao_da_frase,
    variacao_por_frase,
)

__all__ = [
    "agregar_variacao",
    "bloco_da_frase",
    "blocos_de_consistencia_do_banco",
    "calcular_sti",
    "extrair_envoltoria",
    "gravacoes_de_consistencia",
    "medidas_da_repeticao",
    "normalizar_amplitude",
    "normalizar_tempo",
    "stis_por_frase",
    "variacao_da_frase",
    "variacao_por_frase",
]
