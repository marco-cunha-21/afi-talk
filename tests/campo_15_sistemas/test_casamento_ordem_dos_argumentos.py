"""Campo 15: o casamento usa `SequenceMatcher(None, transcrição, frase).ratio()`, com a
transcrição como primeiro argumento. A razão não é simétrica."""
import difflib

import pytest
import yaml

from src.transcritor import casar_com_frase_alvo
from apoio_do_programa import RAIZ

FRASES = yaml.safe_load(open(RAIZ / "config.yaml", encoding="utf-8"))["frases_alvo"]


def test_a_nota_e_a_da_transcricao_como_primeiro_argumento():
    transcrito = "mdajzudma"
    _rotulo, _nota, ranking = casar_com_frase_alvo(transcrito, FRASES)
    nota = dict(ranking)["me_ajuda"]
    esperado = difflib.SequenceMatcher(None, transcrito, "me ajuda").ratio()
    invertido = difflib.SequenceMatcher(None, "me ajuda", transcrito).ratio()
    assert esperado != pytest.approx(invertido)          # 0,353 contra 0,706
    assert nota == pytest.approx(esperado)
