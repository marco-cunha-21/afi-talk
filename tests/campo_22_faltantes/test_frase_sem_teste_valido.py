"""Frase sem gravação de teste válida, do lote à análise (campos 17, 20 e 22).

Registro, campo 17: "Phrases not evaluable for the participant are dropped from all three
conditions"; campo 20: a frase é avaliável com "at least three valid test recordings"; campo
22: o ganho é a média das frases avaliáveis que o participante tem.

O lote avalia e exporta as gravações de teste que existem; quem decide o que é avaliável é a
análise. Dois casos em P001: as quatro gravações de teste de "aguda" mudas (nenhuma no teste)
e só duas delas mudas (duas no teste, abaixo de três).
"""
import pytest

from apoio_dos_dados_faltantes import PESSOAS, linhas_da_analise, lote, montar

from analise.estudo.chaves import chaves_congeladas
from analise.estudo.leitura import frases_avaliaveis

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


@pytest.mark.parametrize("mudas_de_aguda", [4, 2])
def test_frase_sem_teste_suficiente_sai_das_tres_condicoes_so_na_analise(tmp_path,
                                                                        mudas_de_aguda):
    contador = {"n": 0}

    def _mudas(pessoa, exemplo):
        if (pessoa == "P001" and exemplo["conjunto"] == "teste"
                and exemplo["rotulo"] == "aguda" and contador["n"] < mudas_de_aguda):
            contador["n"] += 1
            return True
        return False

    config = montar(tmp_path, mudas=_mudas)
    resultado = lote(config)
    registro = {r["participante"]: r for r in resultado["registros"]}["P001"]
    restantes = 4 - mudas_de_aguda
    assert sorted(registro["resultados"]) == ["entre_pessoas", "generico", "personalizado"]
    for condicao in ("personalizado", "entre_pessoas", "generico"):
        r = registro["resultados"][condicao]
        assert r["verdadeiros"].count("aguda") == restantes
        assert r["n"] == 8 + restantes
        assert r["classes"] == ["aguda", "grave", "media"]

    linhas, _ = linhas_da_analise(config, resultado)
    por_condicao = {c: [l for l in linhas if l["pessoa"] == "P001" and l["condicao"] == c
                        and l["frase"] == "aguda"]
                    for c in ("personalizado", "entre_pessoas", "generico")}
    assert all(len(v) == restantes for v in por_condicao.values())
    avaliaveis = frases_avaliaveis(linhas, chaves_congeladas()[0])
    assert avaliaveis["P001"] == {"grave", "media"}
    assert all(avaliaveis[p] == {"aguda", "grave", "media"} for p in PESSOAS[1:])
