"""Quem está no banco e não é avaliado no teste aparece no relato, com grupo e motivo.

Registro, campo 20: entra no teste do grupo quem tem "at least one valid test recording in each
of sessions 5 and 6"; campo 21: "The flow of recordings (received, excluded by class, and
analyzed) is reported by participant, session and phrase"; campo 22: "Participants who leave
the main analysis or one of the hypotheses are described alongside those who remain, with the
reason". Campo 23, item 10: no grupo típico, só o Personalizado e o Genérico.

Casos: P003 parou antes do teste e doa (duas gravações de treino mudas); P003 está na lista e
todas as gravações de teste dele são mudas; um participante do grupo típico fora da lista não
doa ao grupo com AFI; um participante do grupo típico sozinho na lista.
"""
import json

import pytest

from apoio_dos_dados_faltantes import SO_TREINO, PLANO, linhas_da_analise, lote, montar

from analise.estudo.leitura import fluxo_de_participantes
from src import avaliacao_estudo as A
from src import exportar_acertos as E

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _treino_mudo_de_p003(pessoa, exemplo):
    return pessoa == "P003" and exemplo["rotulo"] == "aguda" and exemplo["sessao"] == 1


def test_doador_fora_da_lista_sai_no_relato_com_exclusoes_fluxo_e_grupo(tmp_path):
    config = montar(tmp_path, mudas=_treino_mudo_de_p003, planos={"P003": SO_TREINO},
                    avaliados=["P001", "P002"])
    resultado = lote(config, ["P001", "P002"])
    relato = resultado["nao_avaliados"]
    assert sorted(relato) == ["P003"]
    p003 = relato["P003"]
    assert p003["grupo"] == "afi" and p003["doou_ao_entre_pessoas"] is True
    assert p003["motivo"].startswith("parou antes das sessões de teste")
    assert "doou ao Entre-pessoas" in p003["motivo"]
    assert [(e["classe"], e["rotulo"], e["sessao"]) for e in p003["gravacoes_excluidas"]] == [
        (1, "aguda", 1), (1, "aguda", 1)]
    total = {k: sum(c[k] for c in p003["fluxo_de_gravacoes"])
             for k in ("recebidas", "excluidas_na_leitura", "analisadas", "fora_da_divisao")}
    # 12 gravações de treino: 2 mudas (classe 1) e 10 que doaram
    assert total == {"recebidas": 12, "excluidas_na_leitura": 2, "analisadas": 10,
                     "fora_da_divisao": 0}

    datas = E.datas_das_sessoes(config, A.populacao_com_quem_parou(config, ["P001", "P002"]))
    saidas = A.gravar_avaliacao_oficial(config, resultado, datas_das_sessoes=datas)
    publico = json.loads((saidas["resultados"] / "avaliacao.json").read_text())
    assert len(publico["nao_avaliados"]["P003"]["gravacoes_excluidas"]) == 2

    fluxo = fluxo_de_participantes(str(saidas["resultados"]), [], {}, {}, {})
    entrada = fluxo["participantes"]["P003"]
    assert entrada["grupo"] == "afi"
    assert entrada["sessoes_feitas"] == [1, 2]
    assert "todas" not in entrada["saiu_de"]
    assert entrada["saiu_de"]["avaliacao_no_teste"] == p003["motivo"]


def _teste_mudo_de_p003(pessoa, exemplo):
    return pessoa == "P003" and exemplo["conjunto"] == "teste"


def test_participante_da_lista_sem_teste_valido_sai_com_motivo_e_o_lote_segue(tmp_path):
    config = montar(tmp_path, mudas=_teste_mudo_de_p003)
    resultado = lote(config, ["P001", "P002", "P003"])
    assert [r["participante"] for r in resultado["registros"]] == ["P001", "P002"]
    assert resultado["participantes"] == ["P001", "P002"]
    # P003 não foi avaliado: a trilha não marca o teste dele como olhado
    assert sorted(resultado["trilha_do_teste"]["vez_por_participante"]) == ["P001", "P002"]
    motivo = resultado["populacao_do_banco"]["fora_do_lote"]["P003"]
    assert motivo.startswith("estava na lista e saiu da avaliação no teste")
    assert "classes 1 e 2" in motivo and "doou ao Entre-pessoas" in motivo
    assert resultado["nao_avaliados"]["P003"]["motivo"] == motivo
    assert resultado["doadores_fora_da_lista"] == ["P003"]
    # P003 doa e não tem rodada própria do jackknife
    for alvo, outro in (("P001", "P002"), ("P002", "P001")):
        igualado = {r["participante"]: r for r in resultado["registros"]}[alvo][
            "entre_pessoas_igualado"]
        assert [r["sem"] for r in igualado["rodadas"]] == ["", outro]
        assert "P003" in igualado["doadores_possiveis"]


def test_fora_da_lista_sem_teste_valido_leva_o_motivo_calculado(tmp_path):
    config = montar(tmp_path, mudas=_teste_mudo_de_p003)
    resultado = lote(config, ["P001", "P002"])
    motivo = resultado["populacao_do_banco"]["fora_do_lote"]["P003"]
    assert motivo.startswith("nenhuma gravação de teste válida")
    assert "precisa de motivo declarado" not in motivo


def test_mensagem_do_modelo_sem_teste_aponta_a_exclusao():
    meta = {"divisao": {"treino": [0, 1], "teste": []}}
    with pytest.raises(ValueError, match="classes 1 e 2"):
        A._conferir_modelo_para_o_teste({}, "P009", meta)


def test_tipico_fora_da_lista_nao_doa_ao_grupo_com_afi(tmp_path):
    """Campo 15: doam os participantes do grupo com AFI. Um típico fora da lista, com treino
    válido, não é doador nem recebe a marca de doador."""
    pessoas = ["P001", "P002", "P003", "P004"]
    config = montar(tmp_path, pessoas=pessoas, avaliados=["P001", "P002", "P003"],
                    populacao=["P001", "P002", "P003"], grupos={"P004": "tipico"})
    resultado = lote(config, ["P001", "P002", "P003"])
    assert resultado["doadores_fora_da_lista"] == []
    assert "doou" not in resultado["populacao_do_banco"]["fora_do_lote"]["P004"]


def test_tipico_sozinho_na_lista_sai_sem_entre_pessoas(tmp_path):
    """Campo 23, item 10: no grupo típico, o Personalizado e o Genérico; sem colega do mesmo
    grupo, o Entre-pessoas fica indisponível com o motivo e o lote segue."""
    pessoas = ["P001", "P002", "P004"]
    config = montar(tmp_path, pessoas=pessoas, planos={"P004": PLANO},
                    grupos={"P004": "tipico"})
    resultado = lote(config, pessoas)
    registro = {r["participante"]: r for r in resultado["registros"]}["P004"]
    assert sorted(registro["resultados"]) == ["generico", "personalizado"]
    assert "entre_pessoas" in registro["indisponiveis"]
    for afi in ("P001", "P002"):
        assert sorted({r["participante"]: r for r in resultado["registros"]}[afi][
            "resultados"]) == ["entre_pessoas", "generico", "personalizado"]
    # o exportador e a análise leem o típico sem as linhas do Entre-pessoas
    linhas, _ = linhas_da_analise(config, resultado)
    assert {l["condicao"] for l in linhas if l["pessoa"] == "P004"} == {"generico",
                                                                       "personalizado"}
    assert "entre_pessoas" in {l["condicao"] for l in linhas if l["pessoa"] == "P001"}
