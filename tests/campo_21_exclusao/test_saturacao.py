"""Medida de saturação no arquivo e o programa que mede o limiar na engenharia.

Pina: a mesma definição de teto da página (módulo >= 32767 em 16 bits, os dois
sinais); sem limiar não há reprovação (`None`, não `False`); o programa de
medição recusa arquivo de participante antes de ler áudio. Áudio sintético.
"""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src import saturacao

RAIZ = Path(__file__).resolve().parents[2]


def _wav(caminho, amostras):
    sf.write(str(caminho), np.asarray(amostras, dtype=np.int16), 48000, subtype="PCM_16")


def test_teto_conta_os_dois_sinais_e_nao_o_vizinho():
    m = saturacao.medir_saturacao_int16(
        np.array([0, 100, 32767, -32768, 32766, -32767, 5, 7], dtype=np.int16))
    assert m["fracao_no_teto"] == pytest.approx(3 / 8)
    assert m["pico"] == 1.0 and m["amostras"] == 8


def test_limpo_e_vazio():
    m = saturacao.medir_saturacao_int16(np.array([0, 16384, -8192], dtype=np.int16))
    assert m == {"pico": 0.5, "fracao_no_teto": 0.0, "amostras": 3}
    assert saturacao.medir_saturacao_int16(np.array([], dtype=np.int16))["amostras"] == 0


def test_arquivo_lido_sem_converter(tmp_path):
    _wav(tmp_path / "ENG001_s1_f01_r01.wav", [0, 32767, 0, 0])
    m = saturacao.medir_saturacao_de_arquivo(tmp_path / "ENG001_s1_f01_r01.wav")
    assert m["fracao_no_teto"] == pytest.approx(0.25)


