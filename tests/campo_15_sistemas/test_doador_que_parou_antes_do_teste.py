"""Doadores do Entre-pessoas (campos 15, 18 e 22).

Registro, campo 15: "Donors are all the other participants in the CAS group who have valid
training recordings, eligible or not"; campo 18: "Non-eligible participants donate recordings
to all cross-speaker systems and are not left out in the jackknife"; Protocolo, seção 2:
"Ineligible participants remain donors in all rounds".

P003 fez só as sessões 1 e 2 (parou antes das de consistência e de teste). O lote avalia P001
e P002; P003 doa ao Entre-pessoas e ao igualado de ambos e não tem rodada própria do jackknife.
"""
import csv

import pytest

from apoio_dos_dados_faltantes import SO_TREINO, linhas_da_analise, lote, montar

from analise.estudo.h1b import doadores_nao_elegiveis
from src import avaliacoes_do_teste as T
from src import io_store


pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

AVALIADOS = ["P001", "P002"]


def _montar(tmp_path):
    return montar(tmp_path, planos={"P003": SO_TREINO}, avaliados=AVALIADOS)


def test_quem_parou_antes_do_teste_doa_ao_entre_pessoas(tmp_path):
    config = _montar(tmp_path)
    resultado = lote(config, AVALIADOS)
    registros = {r["participante"]: r for r in resultado["registros"]}
    assert sorted(registros) == AVALIADOS
    assert resultado["doadores_fora_da_lista"] == ["P003"]
    assert "doou ao Entre-pessoas" in resultado["populacao_do_banco"]["fora_do_lote"]["P003"]
    for alvo in AVALIADOS:
        igualado = registros[alvo]["entre_pessoas_igualado"]
        outro = [p for p in AVALIADOS if p != alvo]
        assert igualado["doadores_possiveis"] == sorted(outro + ["P003"])
        # rodada principal e a rodada sem o outro avaliado; P003 não sai em rodada nenhuma
        assert [r["sem"] for r in igualado["rodadas"]] == [""] + outro

    _, pasta = linhas_da_analise(config, resultado)
    with open(pasta / "entre_pessoas_igualado_sorteios.csv", encoding="utf-8") as f:
        sorteios = list(csv.DictReader(f))
    for alvo in AVALIADOS:
        doadoras = {l["doadora"] for l in sorteios
                    if l["pessoa"] == alvo and l["braco"] == "igualado"}
        assert "P003" in doadoras
        doadoras_sem_o_outro = {l["doadora"] for l in sorteios
                                if l["pessoa"] == alvo and l["braco"] == "igualado"
                                and l["sem"] not in ("", alvo)}
        assert doadoras_sem_o_outro == {"P003"}
    # a análise conta P003 entre os doadores não elegíveis (campo 18)
    assert doadores_nao_elegiveis(str(pasta), AVALIADOS)["participantes"] == ["P003"]


def test_populacao_dos_doadores_e_todo_o_grupo_com_afi_com_treino(tmp_path):
    config = _montar(tmp_path)
    assert io_store.doadores_do_grupo_com_afi(config) == ["P001", "P002", "P003"]
    assert io_store.populacao_da_varredura(config, AVALIADOS) == ["P001", "P002", "P003"]


def test_varredura_sem_o_doador_e_recusada_antes_de_anotar(tmp_path):
    """Seleção e modelos feitos só com a lista avaliada deixam P003 de fora: o lote recusa
    antes de anotar a trilha do teste."""
    config = montar(tmp_path, planos={"P003": SO_TREINO}, avaliados=AVALIADOS,
                    populacao=AVALIADOS)
    with pytest.raises(ValueError, match="P003"):
        lote(config, AVALIADOS)
    assert not [l for l in T.ler(config) if l.get("evento") == "avaliacao"]


def test_divisao_do_doador_fora_da_lista_passa_pela_trava_do_protocolo(tmp_path):
    """A linha de comando confere o conjunto de cada sessão também nos sidecars do doador
    que não está na lista (campo 07): o treino dele entra no Entre-pessoas."""
    import copy

    from apoio_do_banco import seno
    from apoio_do_programa import carregar
    from src.config import carregar_config

    config = copy.deepcopy(carregar_config())
    for chave in ("exemplos", "store", "resultados"):
        config["caminhos"][chave] = str(tmp_path / chave)
    io_store.salvar_exemplo(config, "P001", seno(220.0), 16000, "grave", "treino",
                            grupo="afi", sessao=1)
    io_store.salvar_exemplo(config, "P003", seno(330.0), 16000, "grave", "treino",
                            grupo="afi", sessao=1)
    # sessão 2 é de treino no protocolo; o sidecar diz teste
    io_store.salvar_exemplo(config, "P003", seno(440.0), 16000, "grave", "teste",
                            grupo="afi", sessao=2)
    cli = carregar("avaliar_estudo")
    with pytest.raises(ValueError, match="conjunto fora do protocolo"):
        cli._conferir_divisao_registrada(config, ["P001"])
