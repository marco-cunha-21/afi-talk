"""Frase sem nenhuma gravação válida do participante, em treino, consistência e teste (campos 17
e 21).

Registro, campo 21: "A phrase with no valid training recording stays in the response set: the
classifier is trained on the phrases that have examples and never predicts that phrase";
campo 17: a frase que não é avaliável sai das três condições na análise. O universo de
respostas é o das frases registradas, o mesmo nos três sistemas, mesmo quando a frase some do
banco do participante.

Todas as gravações de "aguda" de P001 ficam mudas (classe 1 na leitura). Os testes que tiram
só o treino ou só o teste deixam a frase no banco por outro caminho; aqui ela não está em
lugar nenhum do banco de P001.
"""
import pytest

from apoio_dos_dados_faltantes import lote, montar

from src import io_store

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

FRASES = ["aguda", "grave", "media"]


def _aguda_de_p001(pessoa, exemplo):
    return pessoa == "P001" and exemplo["rotulo"] == "aguda"


def test_frase_sem_gravacao_valida_fica_no_universo_das_tres_condicoes(tmp_path):
    config = montar(tmp_path, mudas=_aguda_de_p001)
    _, meta = io_store.carregar_classificador(config, "P001")
    assert meta["classes"] == FRASES
    assert meta["frases_sem_treino_valido"] == ["aguda"]

    resultado = lote(config)
    registro = {r["participante"]: r for r in resultado["registros"]}["P001"]
    assert registro["classes"] == FRASES
    for condicao in ("personalizado", "entre_pessoas", "generico"):
        r = registro["resultados"][condicao]
        assert r["classes"] == FRASES, condicao
        assert r["n"] == 8 and "aguda" not in r["verdadeiros"]
        # o Personalizado não prediz a frase sem treino (campo 21)
        if condicao == "personalizado":
            assert "aguda" not in r["predicoes"]
