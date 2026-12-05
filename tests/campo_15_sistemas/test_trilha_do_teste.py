"""Trilha do teste nas três portas, com o hash do modelo; retreino de participante
real depois de olhar o teste é recusado e registrado. Pré-registro, campo 24 ("uma
única vez") e campo 5 ("verificável por terceiros").

Áudio sintético, store temporário; a leitura do teste é substituída por um
dublê que, no instante da leitura, confere que a linha já existe.
"""
import copy

import numpy as np
import pytest

from src import avaliacao_estudo, avaliacoes_do_teste as T, io_store
from src.classifier import criar_knn
from src.config import carregar_config
from src.io_store import salvar_classificador, salvar_exemplo

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def _seno(freq=300):
    t = np.linspace(0.0, 0.5, 8000, endpoint=False)
    return (0.5 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _modelo(seed=0):
    rng = np.random.default_rng(seed)
    m = criar_knn(1)
    m.fit(rng.normal(size=(4, 3)), np.asarray(["a", "a", "b", "b"], dtype=object))
    return m


def _meta(config):
    return {"checkpoint": "ckpt", "camada": 0, "classificador": "knn_k1",
            "pooling": config["embeddings"]["pooling"], "classes": ["a", "b"],
            "audio": copy.deepcopy(config["audio"]),
            "divisao": {"treino": [0], "teste": [1, 2], "consistencia": []}}


class _Extrator:
    n_estados = 2


def _fabrica(_config, _checkpoint):
    return _Extrator(), None


def _com_modelo(config, pessoa="P001", grupo="afi"):
    salvar_exemplo(config, pessoa, _seno(), 16000, "a", "treino", grupo=grupo, sessao=1)
    # o banco tem de casar com a divisão do _meta (teste na posição 1, com as duas
    # frases); banco incoerente é recusado antes de anotar, e estes testes medem
    # a anotação
    salvar_exemplo(config, pessoa, _seno(350), 16000, "a", "teste", grupo=grupo, sessao=2)
    salvar_exemplo(config, pessoa, _seno(400), 16000, "b", "teste", grupo=grupo, sessao=2)
    salvar_classificador(config, pessoa, _modelo(), _meta(config))
    return pessoa


class _Lido(Exception):
    pass


def _dublê_que_le(config, monkeypatch, alvo, nome):
    vistas = []

    def _ler(*_a, **_k):
        vistas.append(len(T.ler(config)))
        raise _Lido()

    monkeypatch.setattr(alvo, nome, _ler)
    return vistas


def test_porta_motor_anota_antes_de_ler_com_hash_do_modelo(config, monkeypatch):
    pessoa = _com_modelo(config)
    vistas = _dublê_que_le(config, monkeypatch, io_store, "carregar_banco_de_sinais")
    with pytest.raises(_Lido):
        avaliacao_estudo.avaliar_modelo_no_teste(config, pessoa, fabrica_extrator=_fabrica)
    assert vistas == [1], "a linha tem de existir antes de o teste ser lido"
    [linha] = T.ler(config)
    assert linha["porta"] == "motor" and linha["evento"] == "avaliacao"
    pasta = io_store._pasta_modelo(config, pessoa)
    assert linha["sha256_do_modelo"][pessoa] == {
        "modelo.joblib": io_store.sha256_do_arquivo(pasta / "modelo.joblib"),
        "modelo.json": io_store.sha256_do_arquivo(pasta / "modelo.json"),
    }


def test_porta_regua_comum_anota_uma_vez(config, monkeypatch):
    pessoa = _com_modelo(config)
    # o modelo do dublê não referencia varredura, e a régua comum recusa isso antes
    # de anotar; aqui só interessa que a porta anote uma vez antes de ler
    monkeypatch.setattr(avaliacao_estudo, "_conferir_varredura", lambda *_a, **_k: None)
    vistas = _dublê_que_le(config, monkeypatch, io_store, "carregar_banco_de_sinais")
    with pytest.raises(_Lido):
        avaliacao_estudo.avaliar_condicoes_no_teste(config, pessoa, fabrica_extrator=_fabrica)
    assert vistas == [1]
    assert [l["porta"] for l in T.ler(config)] == ["regua_comum"]


def test_sem_modelo_nada_e_lido_e_nada_e_anotado(config):
    salvar_exemplo(config, "P001", _seno(), 16000, "a", "treino", grupo="afi", sessao=1)
    with pytest.raises(FileNotFoundError):
        avaliacao_estudo.avaliar_condicoes_no_teste(config, "P001")
    assert T.ler(config) == []


def test_retreino_depois_de_olhar_e_recusado_e_registrado(config, monkeypatch):
    pessoa = _com_modelo(config)
    _dublê_que_le(config, monkeypatch, io_store, "carregar_banco_de_sinais")
    with pytest.raises(_Lido):
        avaliacao_estudo.avaliar_modelo_no_teste(config, pessoa, fabrica_extrator=_fabrica)
    antes = io_store.sha256_do_arquivo(
        io_store._pasta_modelo(config, pessoa) / "modelo.joblib")

    with pytest.raises(ValueError, match="Retreinar depois de olhar o teste é recusado"):
        salvar_classificador(config, pessoa, _modelo(seed=1), _meta(config))

    assert io_store.sha256_do_arquivo(
        io_store._pasta_modelo(config, pessoa) / "modelo.joblib") == antes
    linhas = T.ler(config)
    assert [l["evento"] for l in linhas] == ["avaliacao", "retreino_recusado"]
    assert linhas[1]["participante"] == pessoa
    assert T.vezes_avaliado(config, pessoa) == 1, "a recusa não conta como avaliação"
    assert T.verificar(config) == []


def test_engenharia_continua_retreinando(config, monkeypatch):
    pessoa = _com_modelo(config, "ENG001", "engenharia")
    _dublê_que_le(config, monkeypatch, io_store, "carregar_banco_de_sinais")
    with pytest.raises(_Lido):
        avaliacao_estudo.avaliar_modelo_no_teste(config, pessoa, fabrica_extrator=_fabrica)
    salvar_classificador(config, pessoa, _modelo(seed=1), _meta(config))
    assert [l["evento"] for l in T.ler(config)] == ["avaliacao"]


def test_porta_desconhecida_e_recusada(config):
    with pytest.raises(ValueError, match="Porta de avaliação desconhecida"):
        T.anotar(config, ["P001"], {}, porta="atalho")
