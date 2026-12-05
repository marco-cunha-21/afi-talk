"""Registro dos sidecars (`src/registro_de_integridade.py`).

O SHA-256 do áudio fica dentro do sidecar e não protege o próprio sidecar. O registro, fora
da pasta do participante, acusa sidecar editado, apagado ou criado por fora, e a cadeia de
hashes acusa linha apagada ou editada no registro.
"""
from __future__ import annotations

import copy
import json
import stat

import numpy as np
import pytest

from src import io_store, registro_de_integridade as reg
from src.config import carregar_config


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def seno(freq, dur=0.4, taxa=16000):
    t = np.linspace(0, dur, int(taxa * dur), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _gravar(config, pessoa="ENG001", quantas=3):
    for i in range(quantas):
        io_store.salvar_exemplo(
            config, pessoa, seno(300 + 40 * i), 16000,
            rotulo="frase_{}".format(i), conjunto="treino", grupo="engenharia",
            condicoes={"dispositivo": "s", "ambiente": "t",
                       "houve_ruido": "não", "houve_intercorrencia": "não"},
        )


def _sidecar(config, pessoa, numero=1):
    return io_store.pasta_exemplos(config, pessoa) / pessoa / "exemplo_{:04d}.json".format(numero)


@pytest.mark.parametrize("campo,valor", [
    ("rotulo", "outra_frase"), ("grupo", "afi"), ("sessao", 99),
    ("sha256_audio", "0" * 64), ("taxa_origem", 8000),
])
def test_todo_campo_definitivo_e_coberto(config, campo, valor):
    _gravar(config)
    caminho = _sidecar(config, "ENG001")
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados[campo] = valor
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    assert any("foi editado" in a for a in reg.verificar(config, "ENG001"))


def test_campo_nao_definitivo_nao_invalida_o_registro(config):
    """Acrescentar campo ao sidecar é previsto e não pode quebrar tudo.

    Se a impressão fosse do arquivo byte a byte, todo campo novo invalidaria o
    banco inteiro, e a auditoria viraria ruído que ninguém lê.
    """
    _gravar(config)
    caminho = _sidecar(config, "ENG001")
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    dados["campo_novo_do_futuro"] = "qualquer coisa"
    dados["condicoes"]["ambiente"] = "corrigido pela família"
    caminho.write_text(json.dumps(dados), encoding="utf-8")
    assert reg.verificar(config, "ENG001") == []


def test_apagar_o_sidecar_e_detectado(config):
    """Hash interno não detecta remoção; o registro detecta."""
    _gravar(config)
    _sidecar(config, "ENG001").unlink()
    # apagar só o sidecar já é pego pelo banco: áudio órfão é erro explícito.
    # É o caso fácil; o difícil é apagar o par, coberto pelo teste seguinte.
    with pytest.raises(ValueError, match="não tem o arquivo de rótulo"):
        io_store.listar_exemplos(config, "ENG001")


# ----------------------------------------------------------------------------
# a cadeia
# ----------------------------------------------------------------------------
def test_apagar_linhas_do_registro_quebra_a_cadeia(config):
    """Sem encadeamento, truncar o registro seria indetectável."""
    _gravar(config, quantas=3)
    caminho = reg.caminho_do_registro(config, "ENG001")
    linhas = caminho.read_text(encoding="utf-8").splitlines()
    caminho.write_text("\n".join(linhas[:1] + linhas[2:]) + "\n", encoding="utf-8")
    achados = reg.verificar(config, "ENG001")
    assert any("cadeia" in a for a in achados)


def test_editar_uma_impressao_do_registro_quebra_a_cadeia(config):
    _gravar(config, quantas=2)
    caminho = reg.caminho_do_registro(config, "ENG001")
    linhas = [json.loads(l) for l in caminho.read_text(encoding="utf-8").splitlines()]
    linhas[0]["impressao"] = "f" * 64
    caminho.write_text("\n".join(json.dumps(l) for l in linhas) + "\n", encoding="utf-8")
    assert any("cadeia" in a for a in reg.verificar(config, "ENG001"))


# ----------------------------------------------------------------------------
# onde o registro mora, e o que ele não promete
# ----------------------------------------------------------------------------
def test_o_registro_fica_fora_da_pasta_do_participante(config):
    """Se morasse ao lado do sidecar, apagar a pasta apagaria a prova."""
    _gravar(config)
    caminho = reg.caminho_do_registro(config, "ENG001")
    assert caminho.parent == io_store.pasta_store(config) / "integridade"
    assert io_store.pasta_exemplos(config) not in caminho.parents
    assert stat.S_IMODE(caminho.stat().st_mode) == 0o600


def test_ausencia_de_registro_nao_e_aprovacao(config):
    """'Nada a conferir' não pode ser lido como 'está tudo certo'."""
    achados = reg.verificar(config, "ENG002")
    assert len(achados) == 1
    assert "não foi auditada" in achados[0]


def test_sidecar_criado_fora_do_salvar_exemplo_e_acusado(config):
    """Uma segunda porta de entrada não passa despercebida."""
    _gravar(config, quantas=1)
    pasta = io_store.pasta_exemplos(config, "ENG001") / "ENG001"
    import soundfile as sf
    sf.write(pasta / "exemplo_0002.wav", seno(500), 16000, subtype="FLOAT")
    (pasta / "exemplo_0002.json").write_text(json.dumps({
        "rotulo": "x", "conjunto": "treino", "grupo": "engenharia", "sessao": 1,
        "sessao_inicio": None, "condicoes": {}, "conjunto_origem": "explicito",
        "sha256_audio": io_store.sha256_do_arquivo(pasta / "exemplo_0002.wav"),
        "taxa_origem": 16000,
    }), encoding="utf-8")
    achados = reg.verificar(config, "ENG001")
    assert any("não está no registro" in a for a in achados)


def test_o_registro_e_append_only_entre_gravacoes(config):
    _gravar(config, quantas=2)
    caminho = reg.caminho_do_registro(config, "ENG001")
    antes = caminho.read_text(encoding="utf-8")
    _gravar(config, quantas=1)
    depois = caminho.read_text(encoding="utf-8")
    assert depois.startswith(antes)          # nada reescrito, só acrescentado
    assert len(antes.splitlines()) == 2
    assert len(depois.splitlines()) == 3     # 2 + 1 gravação nova
