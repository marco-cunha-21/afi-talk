"""Frases por grupo, conjunto conferido contra o protocolo e procedência dos modelos.

Tudo aqui é sintético: frases inventadas, seno no lugar de voz, wav2vec
minúsculo de pesos aleatórios e uma ponte falsa. Nenhum teste baixa modelo.

  · rótulo sem frase fora do grupo `engenharia` é erro, não fallback;
  · o receptor recusa `conjunto` que contradiz o protocolo da sessão;
  · revisão repassada aos dois modelos e identidade dos pesos na procedência
    (commit + sha256 medidos, não inventados).
"""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch

from src import embeddings, io_store, receptor
from src.config import carregar_config
from src.transcritor import TranscritorWhisperX, frases_alvo_para

RAIZ = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------
# Fallback de frases_alvo só no grupo engenharia
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("grupo", ["afi", "tipico"])
def test_rotulo_sem_frase_fora_da_engenharia_e_erro(grupo):
    config = {"frases_alvo": {"vamos_conversar": "vamos conversar"}}
    with pytest.raises(ValueError) as erro:
        frases_alvo_para(config, ["vamos_conversar", "frase_de_fora"], grupo=grupo)
    mensagem = str(erro.value)
    assert "config.yaml: frase_de_fora. " in mensagem, (
        "a mensagem lista só o rótulo que de fato ficou sem frase"
    )
    assert repr(grupo) in mensagem


def test_engenharia_continua_com_o_fallback():
    frases = frases_alvo_para({}, ["quero_pausa"], grupo="engenharia")
    assert frases == {"quero_pausa": "quero pausa"}


def test_grupo_do_estudo_com_todas_as_frases_nao_e_erro():
    config = {"frases_alvo": {"vamos_conversar": "vamos conversar", "extra": "frase extra"}}
    frases = frases_alvo_para(config, ["vamos_conversar"], grupo="afi")
    assert frases == {"vamos_conversar": "vamos conversar", "extra": "frase extra"}


# ----------------------------------------------------------------------------
# Conjunto conferido contra agenda.posicoes_do_protocolo
# ----------------------------------------------------------------------------
COND_OK = {"dispositivo": "iPhone 13", "ambiente": "quarto",
           "houve_ruido": "não", "houve_intercorrencia": "não"}


@pytest.fixture
def config_receptor(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"] = {
        "dados": str(tmp_path), "exemplos": str(tmp_path / "exemplos"),
        "store": str(tmp_path / "store"), "resultados": str(tmp_path / "results"),
    }
    cfg["frases_alvo"] = {"a": "frase a", "b": "frase b"}
    cfg["pictogramas"] = {"a": ["A1"], "b": ["B1"]}
    cfg["coleta"] = {# sorteio exige semente registrada; "afi" era o padrão antigo
                    "semente_do_sorteio": "afi", "sessoes": [
        {"numero": 1, "conjunto": "treino", "repeticoes": 1},
        {"numero": 2, "conjunto": "teste", "repeticoes": 1},
    ]}
    return cfg


def _wav_base64(taxa=16000):
    t = np.arange(int(taxa * 0.5), dtype=np.float32) / taxa
    sinal = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, sinal, taxa, format="WAV", subtype="FLOAT")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _envio(**extra):
    base = {"pessoa": "ENG001", "rotulo": "a", "sessao": 1, "conjunto": "treino",
            "grupo": "engenharia", "condicoes": dict(COND_OK), "wav_base64": _wav_base64()}
    base.update(extra)
    return base


def test_primeiro_envio_com_conjunto_errado_e_recusado_e_nada_e_salvo(config_receptor):
    """A trava do io_store só pega o segundo conjunto da mesma sessão; sem a
    conferência no receptor, a primeira gravação com o rótulo errado entraria
    como definitiva."""
    with pytest.raises(receptor.EnvioRecusado) as erro:
        receptor.receber_gravacao(config_receptor, _envio(conjunto="teste"))
    mensagem = str(erro.value)
    assert "sessão 1" in mensagem and "treino" in mensagem and "'teste'" in mensagem
    with pytest.raises(ValueError, match="não tem exemplos gravados"):
        io_store.listar_exemplos(config_receptor, "ENG001")


def test_conjunto_que_bate_com_o_protocolo_passa(config_receptor):
    resposta = receptor.receber_gravacao(config_receptor, _envio())
    assert resposta["confirmado"] is True
    gravados = io_store.listar_exemplos(config_receptor, "ENG001")
    assert [g["conjunto"] for g in gravados] == ["treino"]


def test_sessao_de_teste_recusa_treino(config_receptor):
    receptor.receber_gravacao(config_receptor, _envio())
    receptor.receber_gravacao(config_receptor, _envio(rotulo="b"))
    with pytest.raises(receptor.EnvioRecusado, match="sessão 2 é de teste"):
        receptor.receber_gravacao(config_receptor, _envio(sessao=2, conjunto="treino"))


# ----------------------------------------------------------------------------
# wav2vec: revision= repassada e hash dos tensores na procedência
# ----------------------------------------------------------------------------
def _modelo_minusculo(semente):
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    torch.manual_seed(semente)
    cfg = Wav2Vec2Config(hidden_size=32, num_hidden_layers=2,
                         num_attention_heads=2, intermediate_size=64)
    return Wav2Vec2Model(cfg), Wav2Vec2FeatureExtractor()


def test_revisao_do_config_chega_ao_from_pretrained(monkeypatch):
    chamadas = []
    modelo, extrator = _modelo_minusculo(1)

    class ModeloFalso:
        @staticmethod
        def from_pretrained(checkpoint, **kwargs):
            chamadas.append(("modelo", checkpoint, kwargs.get("revision")))
            return modelo

    class ExtratorFalso:
        @staticmethod
        def from_pretrained(checkpoint, **kwargs):
            chamadas.append(("extrator", checkpoint, kwargs.get("revision")))
            return extrator

    monkeypatch.setattr(embeddings, "Wav2Vec2Model", ModeloFalso)
    monkeypatch.setattr(embeddings, "Wav2Vec2FeatureExtractor", ExtratorFalso)
    config = {"embeddings": {"checkpoints": ["org/ckpt"], "dispositivo": "cpu",
                             "congelado": True, "pooling": "media",
                             "revisoes": {"org/ckpt": "0123456789abcdef0123456789abcdef01234567"}}}
    extrator_pronto, _ = embeddings.criar_extrator(config)
    assert chamadas == [("modelo", "org/ckpt", "0123456789abcdef0123456789abcdef01234567"),
                        ("extrator", "org/ckpt", "0123456789abcdef0123456789abcdef01234567")]
    assert extrator_pronto.procedencia["revisao_pedida"] == "0123456789abcdef0123456789abcdef01234567"


def test_sem_revisao_a_procedencia_diz_que_nao_foi_fixada():
    modelo, extrator = _modelo_minusculo(2)
    ext = embeddings.ExtratorEmbeddings("(local)", dispositivo="cpu",
                                        modelo=modelo, extrator_features=extrator)
    proc = ext.procedencia
    assert proc["revisao_pedida"].startswith("NAO_FIXADA")
    assert proc["checkpoint"] == "(local)"
    assert len(proc["sha256_dos_tensores"]) == 64
    assert json.loads(json.dumps(proc)) == proc, "a procedência vai para JSON"


def test_hash_dos_tensores_muda_quando_um_peso_muda():
    modelo_a, extrator = _modelo_minusculo(3)
    modelo_b = copy.deepcopy(modelo_a)
    with torch.no_grad():
        next(modelo_b.parameters()).view(-1)[0] += 1.0
    a = embeddings.ExtratorEmbeddings("x", dispositivo="cpu", modelo=modelo_a,
                                      extrator_features=extrator)
    b = embeddings.ExtratorEmbeddings("x", dispositivo="cpu", modelo=modelo_b,
                                      extrator_features=extrator)
    c = embeddings.ExtratorEmbeddings("x", dispositivo="cpu",
                                      modelo=copy.deepcopy(modelo_a),
                                      extrator_features=extrator)
    assert a.hash_dos_pesos() != b.hash_dos_pesos()
    assert a.hash_dos_pesos() == c.hash_dos_pesos(), "mesmos pesos, mesmo hash"


# ----------------------------------------------------------------------------
# Ponte do WhisperX: revisão, commit carregado e sha256 medido
# ----------------------------------------------------------------------------
def _ponte():
    especificacao = importlib.util.spec_from_file_location(
        "ponte_whisperx_isolada_r2", RAIZ / "src" / "ponte_whisperx.py")
    modulo = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(modulo)
    return modulo


def test_identidade_dos_pesos_le_o_commit_do_snapshot_e_mede_o_sha256(tmp_path):
    ponte = _ponte()
    pasta = tmp_path / "models--x" / "snapshots" / "deadbeef01"
    pasta.mkdir(parents=True)
    (pasta / "model.bin").write_bytes(b"pesos sinteticos")
    identidade = ponte.identidade_dos_pesos(pasta, "deadbeef01")
    assert identidade["commit_carregado"] == "deadbeef01"
    assert identidade["revisao_pedida"] == "deadbeef01"
    assert identidade["sha256_dos_arquivos"] == {
        "model.bin": hashlib.sha256(b"pesos sinteticos").hexdigest()}
    assert str(tmp_path) not in json.dumps(identidade), "caminho completo não sai"


def test_identidade_fora_do_cache_deixa_a_lacuna_escrita(tmp_path):
    ponte = _ponte()
    (tmp_path / "model.bin").write_bytes(b"x")
    identidade = ponte.identidade_dos_pesos(tmp_path)
    assert identidade["commit_carregado"].startswith("NAO_LIDO")
    assert identidade["revisao_pedida"].startswith("NAO_FIXADA")


def test_resolver_modelo_repassa_a_revisao(tmp_path):
    ponte = _ponte()
    recebidos = []

    def baixar(nome, revision=None):
        recebidos.append((nome, revision))
        return str(tmp_path)

    assert ponte.resolver_modelo("medium", "abc123", baixar=baixar) == str(tmp_path)
    assert recebidos == [("medium", "abc123")]


def test_a_ponte_carrega_a_pasta_que_ela_declara():
    """Lido por AST (o whisperx não existe neste venv): o load_model recebe a
    pasta resolvida, e a saudação declara os pesos dessa pasta."""
    import ast

    fonte = (RAIZ / "src" / "ponte_whisperx.py").read_text(encoding="utf-8")
    carga = next(no for no in ast.walk(ast.parse(fonte))
                 if isinstance(no, ast.Call) and isinstance(no.func, ast.Attribute)
                 and no.func.attr == "load_model")
    assert ast.unparse(carga.args[0]) == "pasta_do_modelo"
    assert "identidade_dos_pesos(pasta_do_modelo, argumentos.revisao)" in fonte


PONTE_QUE_ECOA_A_REVISAO = '''\
import json, os, sys
protocolo = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
argv = sys.argv[1:]
revisao = argv[argv.index("--revisao") + 1] if "--revisao" in argv else None
protocolo.write(json.dumps({"pronto": True, "modelo": "falso",
    "pesos": {"revisao_pedida": revisao, "commit_carregado": "c0ffee"}}) + "\\n")
for linha in sys.stdin:
    pedido = json.loads(linha)
    protocolo.write(json.dumps({"id": pedido["id"], "texto": "ok"}) + "\\n")
'''


def test_transcritor_repassa_a_revisao_e_guarda_os_pesos(tmp_path):
    caminho = tmp_path / "ponte.py"
    caminho.write_text(PONTE_QUE_ECOA_A_REVISAO, encoding="utf-8")
    transcritor = TranscritorWhisperX(
        modelo="falso", caminho_python=sys.executable, caminho_ponte=caminho,
        tempo_maximo_carga=30, tempo_maximo_resposta=30, revisao="abc123")
    try:
        transcritor.transcrever(np.ones(10, dtype=np.float32), 16000)
        assert transcritor.procedencia["pesos"] == {
            "revisao_pedida": "abc123", "commit_carregado": "c0ffee"}
        assert transcritor.procedencia["revisao_pedida"] == "abc123"
    finally:
        transcritor.fechar()


def test_criar_transcritor_le_a_revisao_do_config(tmp_path):
    from src.transcritor import caminho_do_python, criar_transcritor

    venv = tmp_path / "venv"
    interpretador = caminho_do_python(venv)
    interpretador.parent.mkdir(parents=True)
    interpretador.write_text("")
    # A revisão é um commit inteiro do Hub (40 hexadecimais): identificador
    # imutável, conferido por src/identidade_dos_pesos.py
    config = {"condicoes": {"generico": {"venv": str(venv), "revisao": "0123456789abcdef0123456789abcdef01234567"}}}
    assert criar_transcritor(config).revisao == "0123456789abcdef0123456789abcdef01234567"


# ----------------------------------------------------------------------------
# Fiação: os dois chamadores passam o grupo do alvo.
# Sem isso a trava de `frases_alvo_para` não dispara no estudo real.
# ----------------------------------------------------------------------------
def test_condicao_generico_passa_o_grupo_e_a_trava_dispara():
    """sintético: alvo do grupo 'afi' com rótulo sem frase definida → erro."""
    from src.conditions import CondicaoGenerico

    banco = {"P001": {"grupo": "afi", "sinais": [np.zeros(1600)] * 2,
                      "rotulos": ["frase_sem_texto", "frase_sem_texto"],
                      "divisao": {"treino": [0, 1], "teste": [], "consistencia": []}}}
    condicao = CondicaoGenerico(transcritor=object(), taxa=16000)
    with pytest.raises(ValueError, match="frase_sem_texto"):
        condicao.montar(banco, "P001")


def test_avaliacao_do_estudo_passa_o_grupo_do_alvo():
    """O chamador do teste reservado (`src/avaliacao_estudo.py`) entrega o grupo."""
    fonte = (Path(__file__).resolve().parents[2] / "src" / "avaliacao_estudo.py").read_text(
        encoding="utf-8")
    chamadas = [l for l in fonte.split("frases_alvo_para(")[1:]]
    assert chamadas, "avaliacao_estudo.py deixou de chamar frases_alvo_para"
    for trecho in chamadas:
        argumentos = trecho.split(")\n", 1)[0]
        # a conferência do lote antes de anotar lê o grupo do alvo dos sidecars
        # (`entradas`), não do banco carregado
        assert ("grupo=dados_alvo.get(\"grupo\")" in argumentos
                or "grupo=grupo_do_alvo" in argumentos), argumentos


def test_o_trecho_impresso_para_o_config_tem_as_chaves_do_config():
    """`scripts/identidade_dos_pesos.py` imprime um trecho para substituir valores do
    config.yaml; cada chave do trecho existe no config.yaml, no mesmo lugar."""
    import yaml

    from apoio_do_programa import carregar
    script = carregar("identidade_dos_pesos")
    xlsr = {"revisao": "r1", "sha256_dos_tensores": "h1"}
    whisper = {"revisao": "r2", "sha256_dos_arquivos": "h2", "sha256_do_vad": "h3"}
    trecho, chaves = script.trechos(xlsr, whisper)
    config = yaml.safe_load(open(RAIZ / "config.yaml", encoding="utf-8"))

    def mesmas_chaves(parte, todo, onde=""):
        for k, v in parte.items():
            assert k in todo, "{}{} não existe no config.yaml".format(onde, k)
            if isinstance(v, dict):
                mesmas_chaves(v, todo[k], onde + k + ".")

    mesmas_chaves(yaml.safe_load(trecho), config)
    assert set(json.loads(chaves)) <= set(carregar("analise_do_estudo").CHAVES)
