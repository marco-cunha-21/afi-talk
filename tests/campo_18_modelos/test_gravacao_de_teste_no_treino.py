"""Campo 18: a análise para se acha uma gravação de teste nos dados de treino. Na avaliação
oficial, o modelo cuja divisão põe a mesma gravação em treino e teste é recusado antes de
olhar o teste."""
import pytest

from src.avaliacao_estudo import _conferir_modelo_para_o_teste


def test_gravacao_em_treino_e_teste_e_recusada():
    meta = {"divisao": {"treino": [0, 1, 2], "teste": [2, 3]}}
    with pytest.raises(ValueError, match="Vazamento na divisão"):
        _conferir_modelo_para_o_teste({}, "P001", meta)
