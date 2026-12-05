"""Frase sem gravação de treino válida, do treino à análise (campo 21).

Registro, campo 21: "A phrase with no valid training recording stays in the response set: the
classifier is trained on the phrases that have examples and never predicts that phrase, and
its test recordings count as errors of the Personalized and the cross-speaker systems."

As quatro gravações de treino de "aguda" de P001 ficam mudas (classe 1 na leitura). O treino
do Personalizado segue com "grave" e "media", o modelo guarda as três frases como universo de
respostas, o lote avalia, "aguda" conta como erro do Personalizado e do igualado (a quantidade
igualada da frase é zero) e a análise a mantém avaliável (quatro gravações de teste válidas).
"""
import csv

import pytest

from apoio_dos_dados_faltantes import PESSOAS, linhas_da_analise, lote, montar

from analise.estudo.chaves import chaves_congeladas
from analise.estudo.leitura import frases_avaliaveis
from src import io_store

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _sem_treino_de_aguda(pessoa, exemplo):
    return (pessoa == "P001" and exemplo["conjunto"] == "treino"
            and exemplo["rotulo"] == "aguda")


def test_frase_sem_treino_valido_fica_no_universo_e_conta_como_erro(tmp_path):
    config = montar(tmp_path, mudas=_sem_treino_de_aguda)

    _, meta = io_store.carregar_classificador(config, "P001")
    assert meta["classes"] == ["aguda", "grave", "media"]
    assert meta["frases_sem_treino_valido"] == ["aguda"]

    resultado = lote(config)
    registro = {r["participante"]: r for r in resultado["registros"]}["P001"]
    for condicao in ("personalizado", "entre_pessoas", "generico"):
        assert registro["resultados"][condicao]["classes"] == ["aguda", "grave", "media"]

    linhas, pasta = linhas_da_analise(config, resultado)
    aguda_p = [l for l in linhas if l["pessoa"] == "P001" and l["frase"] == "aguda"
               and l["condicao"] == "personalizado"]
    assert len(aguda_p) == 4
    assert all(l["acerto"] == 0 for l in aguda_p)
    assert all("aguda" not in l["predito"].split("|") for l in aguda_p)
    # as outras frases do Personalizado de P001 seguem reconhecidas
    outras = [l for l in linhas if l["pessoa"] == "P001" and l["frase"] != "aguda"
              and l["condicao"] == "personalizado"]
    assert outras and all(l["acerto"] == 1 for l in outras)

    # igualado: a quantidade de "aguda" é a do Personalizado (zero), e o teste dela é erro
    with open(pasta / "entre_pessoas_igualado.csv", encoding="utf-8") as f:
        igualado = [l for l in csv.DictReader(f)
                    if l["pessoa"] == "P001" and l["frase"] == "aguda"
                    and l["versao"] == "igualado" and l["sem"] == ""]
    assert igualado and all(float(l["acerto"]) == 0.0 for l in igualado)

    # a análise mantém a frase: avaliável é ter três gravações de teste válidas
    assert "aguda" in frases_avaliaveis(linhas, chaves_congeladas()[0])["P001"]
    assert sorted({l["pessoa"] for l in linhas}) == PESSOAS
