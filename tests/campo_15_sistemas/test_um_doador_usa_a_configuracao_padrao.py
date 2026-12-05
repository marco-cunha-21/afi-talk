"""Configuração padrão do Entre-pessoas quando a seleção sem o alvo não roda (campo 15).

Registro, campo 15: "With a single donor, the default configuration is used; with no donor,
the Matched and the full cross-speaker systems are unavailable for the participant";
Protocolo, seção 6: "When only one donor remains, the default configuration applies, with the
reason recorded".

Caso 1: grupo com AFI com dois participantes, varredura real com uma lista de quatro
configurações nas camadas do extrator minúsculo. Cada um tem um doador só: a vencedora do
Entre-pessoas é a primeira da lista, com o motivo, e o lote roda.
Caso 2: dois doadores na rodada do jackknife (P003 só com a sessão 1, P004 só com duas
gravações de uma frase), e nenhuma configuração pode ser avaliada deixando um de fora: a
rodada usa a configuração padrão, com o motivo, em vez de deixar o igualado indisponível
(leitura declarada em `docs/osf_map.md`).
"""
import json
from pathlib import Path

import pytest

from apoio_dos_dados_faltantes import (PLANO, TranscritorPelaFrequencia, lote, montar)
from apoio_do_banco import fabrica_extrator_minusculo

from src.pipeline import treinar_para_pessoa

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

LISTA_PEQUENA = [
    {"nome": "knn1_c2", "camada": 2, "classificador": "knn_k1"},
    {"nome": "log_c2", "camada": 2, "classificador": "regressao_logistica"},
    {"nome": "knn1_c3", "camada": 3, "classificador": "knn_k1"},
    {"nome": "log_c3", "camada": 3, "classificador": "regressao_logistica"},
]


def test_um_doador_so_leva_a_configuracao_padrao_e_o_lote_roda(tmp_path):
    pessoas = ["P001", "P002"]
    config = montar(tmp_path, pessoas=pessoas)
    grade = config["condicoes"]["grade_fixa"]
    grade.update(ativa=True, pontos=LISTA_PEQUENA, minimo_de_pontos=4)
    for p in pessoas:
        saida = treinar_para_pessoa(config, p, fabrica_extrator=fabrica_extrator_minusculo,
                                    participantes=pessoas,
                                    transcritor=TranscritorPelaFrequencia(), usar_cache=False)
        varredura = json.loads((Path(saida["varredura"]) / "varredura.json").read_text())
        escolha = varredura["melhores"]["entre_pessoas"]
        assert (escolha["camada"], escolha["classificador"]) == (2, "knn_k1")
        assert escolha["selecao"] == "configuracao_padrao"
        assert "um único doador" in escolha["motivo_da_selecao"]
        assert varredura["metadados"]["selecao_do_entre_pessoas"]["doadores"] == [
            q for q in pessoas if q != p]

    resultado = lote(config, pessoas)
    for registro in resultado["registros"]:
        assert sorted(registro["resultados"]) == ["entre_pessoas", "generico",
                                                  "personalizado"]
        assert registro["classificador_por_condicao"]["entre_pessoas"] == "knn_k1"


def test_rodada_sem_configuracao_avaliavel_usa_a_padrao(tmp_path):
    pessoas = ["P001", "P002", "P003", "P004"]
    planos = {"P003": PLANO[:1], "P004": [(1, "treino", {"grave": 2})]}
    config = montar(tmp_path, planos=planos, pessoas=pessoas, avaliados=["P001", "P002"],
                    populacao=pessoas)
    resultado = lote(config, ["P001", "P002"])
    for registro in resultado["registros"]:
        igualado = registro["entre_pessoas_igualado"]
        assert "indisponivel" not in igualado
        outro = [p for p in ("P001", "P002") if p != registro["participante"]][0]
        rodada = {r["sem"]: r for r in igualado["rodadas"]}[outro]
        assert "configuração padrão" in rodada["origem_da_configuracao"]
        assert "nenhuma configuração pôde ser avaliada" in rodada["origem_da_configuracao"]
