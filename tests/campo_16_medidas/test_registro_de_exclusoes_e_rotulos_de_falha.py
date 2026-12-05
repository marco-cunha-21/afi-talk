"""Registro de exclusões na leitura, rótulos de falha e mensagens da ingestão.

- registro 0600 da leitura: chave (pessoa, arquivo, detalhe); o mesmo nome de
  arquivo em duas pessoas dá duas linhas; linha ilegível no registro não derruba
  a leitura do banco.
- cada ponto de falha de `para_float_mono` sai com o seu rótulo.
- `AudioInvalido` sem tipo (ponto futuro) sai "falha técnica: [tipo não
  classificado]", sem a mensagem, que pode trazer caminho absoluto.
- pessoa que não é texto (`"   "`, `1`, `True`) reprova no relato da ingestão
  (sem --aplicar o receptor não roda: a trava tem de pegar sozinha).
- o pré-registro (campo 21) promete a mensagem completa no registro da entrada
  no banco, sem corte de caracteres. O que vai ao resultado continua sendo só o
  nome da trava.

Áudio sintético, caminhos temporários, códigos ENG###.
"""
import copy
import json

import numpy as np
import pytest
import soundfile as sf

import scripts.ingerir_do_drive as ingestao
from src import io_store
from src.config import carregar_config
from src.preprocess import AudioInvalido, para_float_mono, preprocessar_arquivo

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive
from tests.campo_11_coleta.test_ingestao_do_drive import config as config_da_ingestao  # noqa: F401
from tests.campo_15_sistemas.test_trilha_do_teste import _seno
from conftest import criterios_da_classe_1_que_nao_reprovam


# ------------------------------------------------ registro 0600 da leitura
@pytest.fixture()
def cfg_leitura(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    # Esta fixture exercita o encanamento, não os critérios (que têm testes próprios):
    # valores que não reprovam, como no conftest.
    criterios_da_classe_1_que_nao_reprovam(cfg)
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def _silenciosa_e_boa(cfg, pessoa):
    """Duas gravações; a primeira vira silêncio (a mensagem não traz caminho)."""
    io_store.salvar_exemplo(cfg, pessoa, _seno(220), 16000, "a", conjunto="treino",
                            grupo="engenharia", sessao=1)
    io_store.salvar_exemplo(cfg, pessoa, _seno(280), 16000, "a", conjunto="treino",
                            grupo="engenharia", sessao=1)
    primeira = io_store.listar_exemplos(cfg, pessoa)[0]["caminho"]
    sf.write(primeira, np.zeros(8000, dtype=np.float32), 16000)
    return primeira


def _linhas(cfg):
    caminho = io_store.caminho_do_registro_de_exclusoes(cfg)
    return [json.loads(t) for t in caminho.read_text(encoding="utf-8").splitlines()
            if t.strip()]


def test_registro_mesmo_arquivo_em_duas_pessoas_da_duas_linhas(cfg_leitura):
    """exemplo_0001.wav existe em toda pessoa; a mensagem do silêncio não tem caminho."""
    a = _silenciosa_e_boa(cfg_leitura, "ENG001")
    b = _silenciosa_e_boa(cfg_leitura, "ENG002")
    assert a.name == b.name
    io_store.carregar_banco_de_sinais(cfg_leitura, ["ENG001", "ENG002"])
    assert sorted(l["pessoa"] for l in _linhas(cfg_leitura)) == ["ENG001", "ENG002"]


def test_registro_reler_nao_repete_e_detalhe_novo_ganha_linha(cfg_leitura):
    """A chave declarada é (pessoa, arquivo, detalhe)."""
    primeira = _silenciosa_e_boa(cfg_leitura, "ENG001")
    io_store.carregar_banco_de_sinais(cfg_leitura, ["ENG001"])
    io_store.carregar_banco_de_sinais(cfg_leitura, ["ENG001"])
    assert [l["tipo"] for l in _linhas(cfg_leitura)] == ["silencio"]
    primeira.write_bytes(b"RIFF isto nao e' um wav")
    io_store.carregar_banco_de_sinais(cfg_leitura, ["ENG001"])
    assert [l["tipo"] for l in _linhas(cfg_leitura)] == ["silencio", "não abre"]


def test_registro_com_linha_ilegivel_nao_derruba_a_leitura(cfg_leitura):
    """Linha truncada no registro (queda no meio da escrita) não trava o banco."""
    _silenciosa_e_boa(cfg_leitura, "ENG001")
    caminho = io_store.caminho_do_registro_de_exclusoes(cfg_leitura)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text('{"pessoa": "ENG0\n', encoding="utf-8")
    io_store.carregar_banco_de_sinais(cfg_leitura, ["ENG001"])
    legiveis = []
    for texto in caminho.read_text(encoding="utf-8").splitlines():
        try:
            legiveis.append(json.loads(texto))
        except ValueError:
            pass
    assert [l["tipo"] for l in legiveis] == ["silencio"]


# ------------------------------------------------ rótulo de cada falha
@pytest.mark.parametrize("sinal,tipo", [
    (np.array([], dtype=np.float32), "vazio"),
    (np.array([0.1, np.nan], dtype=np.float32), "valores inválidos"),
    (np.zeros((2, 2, 2), dtype=np.float32), "formato não suportado"),
])
def test_tipo_de_cada_falha_de_para_float_mono(sinal, tipo):
    """Cada ponto de falha sai com o seu rótulo fixo."""
    with pytest.raises(AudioInvalido) as erro:
        para_float_mono(sinal)
    assert erro.value.tipo == tipo


def test_tipo_nao_classificado_nao_leva_a_mensagem(cfg_leitura, monkeypatch):
    """AudioInvalido sem tipo (ponto futuro) não pode levar a mensagem ao resultado."""
    io_store.salvar_exemplo(cfg_leitura, "ENG001", _seno(220), 16000, "a",
                            conjunto="treino", grupo="engenharia", sessao=1)
    io_store.salvar_exemplo(cfg_leitura, "ENG001", _seno(280), 16000, "a",
                            conjunto="treino", grupo="engenharia", sessao=1)
    original = io_store.preprocessar_arquivo

    # **opções: a leitura do banco passa `classe_1=True` (regra 3)
    def _falha_na_primeira(caminho, config, **opcoes):
        if caminho.name.endswith("0001.wav"):
            raise AudioInvalido("/home/fulana/pasta_de_dados/P001/exemplo_0001.wav quebrou")
        return original(caminho, config, **opcoes)

    monkeypatch.setattr(io_store, "preprocessar_arquivo", _falha_na_primeira)
    dados = io_store.carregar_banco_de_sinais(cfg_leitura, ["ENG001"])["ENG001"]
    [excluida] = dados["gravacoes_excluidas"]
    assert excluida["motivo"] == "falha técnica: [tipo não classificado]"
    # a mensagem completa fica só no registro 0600
    [linha] = _linhas(cfg_leitura)
    assert "fulana" in linha["detalhe"]


# ------------------------------------------------ pessoa que não é texto
@pytest.mark.parametrize("pessoa", ["   ", 1, True])
def test_pessoa_que_nao_e_texto_reprova_no_relato(config_da_ingestao, tmp_path, pessoa):
    """No relato (sem --aplicar) o receptor não roda: a trava tem de pegar sozinha."""
    pasta = tmp_path / "drive"
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z", freq=350)
    sidecar = pasta / "ENG001" / "sessao_1" / "ENG001_s1_b_r01.json"
    dados = json.loads(sidecar.read_text(encoding="utf-8"))
    dados["pessoa"] = pessoa
    sidecar.write_text(json.dumps(dados), encoding="utf-8")
    [linha] = ingestao.ingerir(config_da_ingestao, str(pasta), aplicar=False)
    assert linha["destino"] == "reprovada" and linha["travas"] == ["pessoa declarada"]


# ------------------------------------------------ mensagem completa no registro
def _registro(cfg):
    return [json.loads(t) for t in ingestao.caminho_do_registro(cfg)
            .read_text(encoding="utf-8").splitlines() if t.strip()]


def test_registro_da_ingestao_guarda_a_mensagem_de_audio_inteira(config_da_ingestao,
                                                                 tmp_path):
    """Com corte em 200 caracteres, o caminho longo os consumiria e o detalhe técnico se perderia."""
    pasta = tmp_path / ("drive_" + "x" * 150)
    nome = _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z")
    wav = pasta / nome
    wav.write_bytes(b"RIFF isto nao e' um wav")
    # o sha256 do sidecar deixa de conferir; a trava do áudio é a que interessa aqui
    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(wav, config_da_ingestao)
    esperado = " ".join(str(erro.value).split())
    assert len(esperado) > 200

    [linha] = ingestao.ingerir(config_da_ingestao, str(pasta), aplicar=True)

    [registrada] = _registro(config_da_ingestao)
    assert "áudio da classe 1: {}".format(esperado) in registrada["motivo"]
    # no que pode ir a results/ continua só o nome fixo da trava
    assert "áudio da classe 1" in linha["travas"]
    assert all(str(pasta) not in t for t in linha["travas"])


def test_registro_da_ingestao_guarda_a_mensagem_do_sidecar_inteira(config_da_ingestao,
                                                                   tmp_path, monkeypatch):
    pasta = tmp_path / "drive"
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z")
    longa = "sidecar truncado " + "y" * 200 + " FIM"

    def _falha(_arquivo):
        raise ValueError(longa)

    monkeypatch.setattr(ingestao.json, "load", _falha)
    ingestao.ingerir(config_da_ingestao, str(pasta), aplicar=True)
    [registrada] = _registro(config_da_ingestao)
    assert "sidecar legível: {}".format(longa) in registrada["motivo"]
