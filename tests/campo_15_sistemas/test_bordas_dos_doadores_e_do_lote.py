"""Casos de borda dos doadores e do lote oficial.

Campo 15: "With a single donor, the default configuration is used; with no donor, the Matched
and the full cross-speaker systems are unavailable for the participant"; doam os outros
participantes do mesmo grupo. Campo 21: os critérios da classe 1 têm valor antes de qualquer
exclusão. Campo 22: a voz de engenharia não é participante e não entra na população do banco.
"""
import pytest

import apoio_dos_dados_faltantes as apoio
from apoio_do_banco import seno

from src import avaliacao_estudo as A
from src import avaliacoes_do_teste, io_store
from src.config import carregar_config
from src.selecao import aplicar_a_configuracao_padrao_do_entre_pessoas
from src.preprocess import CriteriosDaClasse1SemValor

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_sem_doador_o_entre_pessoas_fica_indisponivel():
    config = carregar_config()
    melhores = {}
    bloco = aplicar_a_configuracao_padrao_do_entre_pessoas(
        config, {"P001": {"grupo": "afi"}, "P101": {"grupo": "tipico"}}, "P001", melhores)
    assert bloco is None and "entre_pessoas" not in melhores


def test_doador_unico_conta_so_o_mesmo_grupo():
    config = carregar_config()
    melhores = {}
    bloco = aplicar_a_configuracao_padrao_do_entre_pessoas(
        config, {"P001": {"grupo": "afi"}, "P002": {"grupo": "afi"},
                 "P101": {"grupo": "tipico"}}, "P001", melhores)
    assert bloco["doadores"] == ["P002"]
    assert melhores["entre_pessoas"]["motivo_da_selecao"].startswith("um único doador (P002)")


def test_voz_de_engenharia_fica_fora_da_populacao_do_banco(tmp_path):
    config = apoio.montar(tmp_path)
    io_store.salvar_exemplo(config, "ENG001", seno(300.0, amplitude=0.2), 16000, "grave",
                            "treino", grupo="engenharia", sessao=1)
    assert "ENG001" in io_store.listar_participantes(config)
    populacao = A._populacao_do_banco(config, ["P001", "P002", "P003"])
    assert "ENG001" not in populacao["no_banco"]
    assert "ENG001" not in populacao["fora_do_lote"]


def test_lote_sem_valor_nos_criterios_da_classe_1_recusa_antes_de_anotar(tmp_path,
                                                                        monkeypatch):
    original = apoio.criterios_da_classe_1_que_nao_reprovam

    def sem_valor(cfg):
        original(cfg)
        cfg["audio"]["criterios_da_classe_1"]["saturacao"] = None
        return cfg

    monkeypatch.setattr(apoio, "criterios_da_classe_1_que_nao_reprovam", sem_valor)
    config = apoio.montar(tmp_path)
    with pytest.raises(CriteriosDaClasse1SemValor, match="saturacao"):
        apoio.lote(config, apoio.PESSOAS)
    trilha = avaliacoes_do_teste.caminho_da_trilha(config)
    assert not trilha.exists() or not trilha.read_text(encoding="utf-8").strip()
