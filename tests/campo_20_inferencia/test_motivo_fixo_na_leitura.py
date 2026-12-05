"""A exclusão feita na leitura leva ao resultado só um rótulo fixo do tipo de
falha (pré-registro, campo 21).

O erro do soundfile traz o caminho absoluto do áudio sob AFI_DADOS; se entrasse no
`motivo`, iria para results/. A mensagem completa fica num registro 0600 sob o store.
Áudio sintético, caminhos temporários.
"""
import copy
import json
import stat

import numpy as np
import pytest
import soundfile as sf

from src import io_store
from src.config import carregar_config
from src.io_store import carregar_banco_de_sinais, listar_exemplos, salvar_exemplo
from src.preprocess import TIPOS_DE_FALHA
from conftest import criterios_da_classe_1_que_nao_reprovam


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


def _seno(freq):
    t = np.arange(8000, dtype=np.float32) / 16000
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _tres_gravacoes(config):
    for i in range(3):
        salvar_exemplo(config, "ENG001", _seno(220 + 60 * i), 16000, "a",
                       conjunto="treino", grupo="engenharia", sessao=1)
    return [e["caminho"] for e in listar_exemplos(config, "ENG001")]


def test_arquivo_que_nao_abre_sai_sem_caminho_e_com_rotulo_fixo(config):
    caminhos = _tres_gravacoes(config)
    caminhos[1].write_bytes(b"RIFF isto nao e' um wav")

    dados = carregar_banco_de_sinais(config, ["ENG001"])["ENG001"]

    [excluida] = dados["gravacoes_excluidas"]
    assert excluida["motivo"] == "falha técnica: não abre"
    texto = json.dumps(dados["gravacoes_excluidas"], ensure_ascii=False)
    assert str(caminhos[1].parent) not in texto
    assert "/" not in texto and "\\" not in texto


def test_silencio_e_curta_tem_rotulos_proprios(config):
    caminhos = _tres_gravacoes(config)
    sf.write(caminhos[0], np.zeros(8000, dtype=np.float32), 16000)
    curta = np.zeros(8000, dtype=np.float32)
    curta[:160] = _seno(300)[:160]
    sf.write(caminhos[2], curta, 16000)

    dados = carregar_banco_de_sinais(config, ["ENG001"])["ENG001"]

    motivos = {e["arquivo"]: e["motivo"] for e in dados["gravacoes_excluidas"]}
    assert motivos == {caminhos[0].name: "falha técnica: silencio",
                       caminhos[2].name: "falha técnica: curta demais"}


def test_mensagem_completa_vai_ao_registro_0600_sem_repetir(config):
    caminhos = _tres_gravacoes(config)
    caminhos[1].write_bytes(b"RIFF isto nao e' um wav")

    carregar_banco_de_sinais(config, ["ENG001"])
    carregar_banco_de_sinais(config, ["ENG001"])

    registro = io_store.caminho_do_registro_de_exclusoes(config)
    assert stat.S_IMODE(registro.stat().st_mode) == 0o600
    linhas = [json.loads(t) for t in registro.read_text(encoding="utf-8").splitlines()]
    assert len(linhas) == 1, "reler o banco não repete a linha"
    [linha] = linhas
    assert (linha["pessoa"], linha["arquivo"], linha["tipo"]) == (
        "ENG001", caminhos[1].name, "não abre")
    assert caminhos[1].name in linha["detalhe"]
    assert str(config["caminhos"]["resultados"]) not in str(registro)


def test_tipo_desconhecido_nao_vira_texto_livre():
    from src.preprocess import AudioInvalido

    assert AudioInvalido("x", tipo="/Users/fulana/a.wav").tipo is None
    assert AudioInvalido("x", tipo="silencio").tipo == "silencio"
    assert all("/" not in t for t in TIPOS_DE_FALHA)
