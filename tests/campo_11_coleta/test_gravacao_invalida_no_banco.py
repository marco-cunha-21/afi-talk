"""Gravação inválida no banco sai das três condições com classe e motivo, sem
abortar a leitura (pré-registro, campo 21).

O receptor que guarda as gravações na conta Google confere só o tamanho do
arquivo: a gravação silenciosa chega ao banco. Uma só dessas não pode abortar a
leitura inteira. Áudio sintético, caminhos temporários.
"""
import copy

import numpy as np
import pytest
import soundfile as sf

from src import avaliacao_estudo, exportar_acertos
from src.config import carregar_config
from src.io_store import carregar_banco_de_sinais, listar_exemplos, salvar_exemplo
from src.preprocess import AudioInvalido
from conftest import criterios_da_classe_1_que_nao_reprovam

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    # Esta fixture exercita o encanamento, não os critérios (que têm testes próprios):
    # valores que não reprovam, como no conftest.
    criterios_da_classe_1_que_nao_reprovam(cfg)
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def seno(freq, duracao_s=0.5, taxa=16000):
    t = np.linspace(0.0, duracao_s, int(taxa * duracao_s), endpoint=False)
    return (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _estragar_em_silencio(config, pessoa, numero):
    """Troca o áudio de uma gravação guardada por silêncio digital puro, o que
    o receptor Google guarda sem abrir o áudio."""
    exemplo = [e for e in listar_exemplos(config, pessoa)
               if e["caminho"].name == "exemplo_{:04d}.wav".format(numero)][0]
    sf.write(exemplo["caminho"], np.zeros(8000, dtype=np.float32), 16000)
    return exemplo["caminho"].name


def test_gravacao_invalida_sai_com_classe_e_motivo_sem_abortar(config):
    for i, (rotulo, conjunto) in enumerate(
            [("a", "treino"), ("b", "treino"), ("a", "teste"), ("b", "teste")]):
        salvar_exemplo(config, "ENG001", seno(220 + 50 * i), 16000, rotulo,
                       conjunto=conjunto, grupo="engenharia",
                       sessao=1 if conjunto == "treino" else 2)
    ruim = _estragar_em_silencio(config, "ENG001", 3)

    dados = carregar_banco_de_sinais(config, ["ENG001"])["ENG001"]

    assert dados["arquivos"] == ["exemplo_0001.wav", "exemplo_0002.wav",
                                 "exemplo_0004.wav"]
    assert dados["rotulos"] == ["a", "b", "b"]
    assert dados["conjuntos"] == ["treino", "treino", "teste"]
    assert len(dados["sinais"]) == 3
    [excluida] = dados["gravacoes_excluidas"]
    assert excluida["arquivo"] == ruim
    assert excluida["classe"] == 1
    assert excluida["rotulo"] == "a" and excluida["conjunto"] == "teste"
    assert excluida["motivo"].startswith("falha técnica")


def test_sem_nenhuma_gravacao_valida_erra_alto(config):
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", grupo="engenharia")
    _estragar_em_silencio(config, "ENG001", 1)
    with pytest.raises(AudioInvalido, match="Todas as 1 gravações"):
        carregar_banco_de_sinais(config, ["ENG001"])


def test_exclusao_mudou_desde_o_treino_e_recusada():
    """As posições da divisão pulam as excluídas: se a lista mudou, deslizam."""
    dados = {"gravacoes_excluidas": [{"arquivo": "exemplo_0003.wav"}]}
    avaliacao_estudo._conferir_exclusoes_do_treino(
        {"gravacoes_excluidas": ["exemplo_0003.wav"]}, dados, "ENG001")
    with pytest.raises(ValueError, match="mudaram desde o treino"):
        avaliacao_estudo._conferir_exclusoes_do_treino({}, dados, "ENG001")


def test_identidade_do_teste_segue_as_posicoes_do_banco(config):
    for i, rotulo in enumerate(["a", "b", "a"]):
        salvar_exemplo(config, "ENG001", seno(300 + 40 * i), 16000, rotulo,
                       conjunto="teste", grupo="engenharia")
    _estragar_em_silencio(config, "ENG001", 1)
    dados = carregar_banco_de_sinais(config, ["ENG001"])["ENG001"]
    ids = avaliacao_estudo._identidades_do_teste(
        config, "ENG001", [0, 1], dados["arquivos"])
    assert [x["arquivo"] for x in ids] == ["exemplo_0002.wav", "exemplo_0003.wav"]
    assert [x["rotulo"] for x in ids] == ["b", "a"]


def test_treino_excluido_nao_conta_no_treino_minimo():
    lote = {"entradas": {"P001": [
        {"arquivo": "exemplo_0001.wav", "rotulo": "a", "conjunto": "treino",
         "sessao": 1},
        {"arquivo": "exemplo_0002.wav", "rotulo": "a", "conjunto": "treino",
         "sessao": 1},
        {"arquivo": "exemplo_0003.wav", "rotulo": "a", "conjunto": "teste",
         "sessao": 5},
    ]}}
    conta = exportar_acertos.contagem_de_treino_por_sessao
    assert conta(lote, "P001")[("a", 1)] == 2
    assert conta(lote, "P001", ["exemplo_0002.wav"])[("a", 1)] == 1
    # o treino_por_sessao.csv, que decide a sessão de treino feita (campo 20), também não a
    # conta: com ela excluída, a sessão 1 tem uma gravação válida e não está feita
    lote["registros"] = [{"participante": "P001", "gravacoes_excluidas": [
        {"arquivo": "exemplo_0002.wav", "classe": 1}]}]
    assert exportar_acertos.linhas_do_treino_por_sessao(lote) == [
        {"pessoa": "P001", "frase": "a", "sessao": 1, "validas": 1}]
    lote["registros"][0]["gravacoes_excluidas"] = []
    assert exportar_acertos.linhas_do_treino_por_sessao(lote)[0]["validas"] == 2
