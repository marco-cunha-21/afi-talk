"""Campo 22: falha do programa numa gravação é exceção ou mais de 600 s sem resposta, depois de
uma nova tentativa. O prazo vale para a ponte do Genérico e para a da escolha forçada."""
import queue
import sys

import pytest

from src.escolha_forcada import PontuadorWhisperPyTorch
from src.transcritor import TranscritorWhisperX


def test_o_prazo_padrao_das_duas_pontes_e_600_s():
    assert TranscritorWhisperX(caminho_python=sys.executable).tempo_maximo_resposta == 600
    p = PontuadorWhisperPyTorch("ckpt", "0" * 64, caminho_python=sys.executable)
    assert p.tempo_maximo_resposta == 600


def test_sem_resposta_no_prazo_e_falha(monkeypatch):
    t = TranscritorWhisperX(caminho_python=sys.executable)
    t._fila = queue.Queue()
    monkeypatch.setattr(t, "_cauda_do_log", lambda: "")
    monkeypatch.setattr(t, "fechar", lambda: None)
    with pytest.raises(RuntimeError, match="não respondeu em 0.01s"):
        t._ler_linha(0.01, "transcrevendo")
