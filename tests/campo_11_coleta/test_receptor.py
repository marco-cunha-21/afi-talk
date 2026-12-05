"""O receptor do programa (Protocolo, seção 9).

O receptor guarda pelo `io_store.salvar_exemplo`, e as regras do banco valem através dele:
código no formato registrado, condições da sessão, um conjunto por frase e sessão, sessão em
ordem. O envio direto serve as gravações de engenharia e recusa código de participante.
"""
from __future__ import annotations

import base64
import copy
import io

import numpy as np
import pytest
import soundfile as sf

from src import io_store, receptor
from src.config import carregar_config

TAXA = 16000
COND_OK = {"dispositivo": "iPhone 13", "ambiente": "quarto",
           "houve_ruido": "não", "houve_intercorrencia": "não"}


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"] = {
        "dados": str(tmp_path), "exemplos": str(tmp_path / "exemplos"),
        "store": str(tmp_path / "store"), "resultados": str(tmp_path / "results"),
    }
    cfg["frases_alvo"] = {"a": "frase a", "b": "frase b"}
    # O banco de frases de teste precisa das sequências de pictogramas: a
    # agenda recusa frase sem sequência, para que a família não veja moldura
    # vazia. Fixture sem isto reproduz o estado que a trava proíbe.
    cfg["pictogramas"] = {"a": ["A1", "A2"], "b": ["B1"]}
    cfg["coleta"] = {# sorteio exige semente registrada; "afi" era o padrão antigo
                    "semente_do_sorteio": "afi", "sessoes": [
        {"numero": 1, "conjunto": "treino", "repeticoes": 2},
    ]}
    return cfg


def wav_base64(freq=220, duracao_s=0.5, taxa=TAXA):
    t = np.arange(int(taxa * duracao_s), dtype=np.float32) / taxa
    sinal = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buffer = io.BytesIO()
    sf.write(buffer, sinal, taxa, format="WAV", subtype="FLOAT")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def envio(**extra):
    base = {"pessoa": "ENG001", "rotulo": "a", "sessao": 1, "conjunto": "treino",
            "grupo": "engenharia", "condicoes": dict(COND_OK), "wav_base64": wav_base64()}
    base.update(extra)
    return base


def test_envio_valido_confirma_e_o_arquivo_existe(config):
    """`confirmado` quer dizer que o arquivo está no disco."""
    resposta = receptor.receber_gravacao(config, envio())
    assert resposta["confirmado"] is True
    gravados = io_store.listar_exemplos(config, "ENG001")
    assert len(gravados) == 1 and gravados[0]["caminho"].exists()
    assert resposta["resumo"]["faltam"] == 3, "2 frases × 2 repetições, menos esta"


# ----------------------------------------------------------------------------
# As travas do io_store continuam valendo através do receptor
# ----------------------------------------------------------------------------
def test_identificador_por_nome_e_recusado_pelo_receptor(config):
    with pytest.raises(receptor.EnvioRecusado, match="código, não por nome"):
        receptor.receber_gravacao(config, envio(pessoa="fulana", grupo="afi"))
    with pytest.raises(receptor.EnvioRecusado, match="ENG \\+ três dígitos"):
        receptor.receber_gravacao(config, envio(pessoa="fulana"))


# ----------------------------------------------------------------------------
# Protocolo, seção 9: o receptor do programa serve as gravações de engenharia e
# recusa código de participante; a gravação de participante entra pela ingestão
# do Drive, que passa a procedência do arquivo.
# ----------------------------------------------------------------------------
ORIGEM = {"origem_drive_arquivo": "P001_s1_a_r1.wav", "origem_drive_sha256": "0" * 64}


def test_envio_direto_com_codigo_de_participante_e_recusado_e_nada_e_salvo(config):
    with pytest.raises(receptor.EnvioRecusado, match="só gravações de engenharia"):
        receptor.receber_gravacao(config, envio(pessoa="P001", grupo="afi"))
    with pytest.raises(ValueError, match="não tem exemplos gravados"):
        io_store.listar_exemplos(config, "P001")


def test_gravacao_de_participante_vinda_da_ingestao_do_drive_e_guardada(config):
    resposta = receptor.receber_gravacao(config, envio(pessoa="P001", grupo="afi"),
                                         origem=dict(ORIGEM))
    assert resposta["confirmado"] is True
    gravados = io_store.listar_exemplos(config, "P001")
    assert len(gravados) == 1 and gravados[0]["caminho"].exists()


def test_gravacao_de_engenharia_e_aceita_pelos_dois_caminhos(config):
    assert receptor.receber_gravacao(config, envio())["confirmado"] is True
    assert receptor.receber_gravacao(config, envio(rotulo="b"),
                                     origem=dict(ORIGEM))["confirmado"] is True


def test_metadados_de_condicao_obrigatorios_valem_aqui(config):
    """Sem eles, o metadado é irrecuperável."""
    with pytest.raises(receptor.EnvioRecusado):
        receptor.receber_gravacao(config, envio(condicoes={"dispositivo": "x"}))
    with pytest.raises(ValueError, match="não tem exemplos gravados"):
        io_store.listar_exemplos(config, "ENG001")


def test_um_conjunto_por_frase_e_sessao_vale_aqui(config):
    """O vazamento entre etapas não entra pela porta nova.

    O receptor recusa antes da trava do io_store: a sessão 1 é de treino pelo
    protocolo, então "teste" nela já é recusado pela conferência com
    `agenda.posicoes_do_protocolo`. A trava "na mesma sessão" do io_store segue
    coberta nos testes do io_store."""
    receptor.receber_gravacao(config, envio())
    with pytest.raises(receptor.EnvioRecusado, match="pelo protocolo"):
        receptor.receber_gravacao(config, envio(conjunto="teste"))


def test_a_mensagem_da_trava_sobe_inteira_sem_traducao(config):
    """Traduzir aqui criaria duas versões da mesma regra.

    A família lê a mensagem do io_store, que já é PT-BR e já diz o que fazer.
    Sessão fora do protocolo é recusada antes, pelo receptor; para chegar à
    trava de buraco do io_store, a sessão 3 tem de existir no protocolo."""
    config["coleta"]["sessoes"] = [
        {"numero": n, "conjunto": "treino", "repeticoes": 2} for n in (1, 2, 3)]
    with pytest.raises(receptor.EnvioRecusado) as erro:
        receptor.receber_gravacao(config, envio(conjunto="treino",
                                                sessao=3))
    assert "sessão" in str(erro.value) and "buraco" in str(erro.value).lower()


# ----------------------------------------------------------------------------
# O que é responsabilidade do receptor, e o lado oposto de cada uma
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("faltando", ["pessoa", "rotulo", "sessao", "conjunto",
                                      "wav_base64"])
def test_campo_ausente_e_recusado_e_a_culpa_e_nomeada(config, faltando):
    dados = envio()
    dados.pop(faltando)
    with pytest.raises(receptor.EnvioRecusado) as erro:
        receptor.receber_gravacao(config, dados)
    assert faltando in str(erro.value)
    assert "defeito dela" in str(erro.value), (
        "a mensagem tem de dizer que a culpa é da página, não da família"
    )


def test_base64_invalido_vira_mensagem_e_nao_traceback(config):
    with pytest.raises(receptor.EnvioRecusado, match="base64 válido"):
        receptor.receber_gravacao(config, envio(wav_base64="isto não é base64!!"))


def test_bytes_que_nao_sao_wav_viram_mensagem_que_aponta_a_escrita(config):
    """A página escreve o WAV à mão; se chegar ilegível, o defeito é lá."""
    lixo = base64.b64encode(b"nao sou um wav").decode("ascii")
    with pytest.raises(receptor.EnvioRecusado, match="escrita, não na gravação"):
        receptor.receber_gravacao(config, envio(wav_base64=lixo))


def test_o_teto_e_20_mib():
    assert receptor.TAMANHO_MAXIMO_BYTES == 20 * 1024 * 1024


def test_audio_acima_do_teto_e_recusado_com_o_tamanho_dito(config, monkeypatch):
    monkeypatch.setattr(receptor, "TAMANHO_MAXIMO_BYTES", 1024)
    with pytest.raises(receptor.EnvioRecusado, match="o limite é"):
        receptor.receber_gravacao(config, envio())


def test_audio_abaixo_do_teto_passa(config):
    """O lado oposto: um teto que recusasse tudo seria indistinguível de correto
    enquanto ninguém gravasse."""
    assert receptor.receber_gravacao(config, envio())["confirmado"] is True


def test_sessao_fora_do_protocolo_e_recusada_pelo_receptor(config):
    """A sessão 2, fora deste protocolo de uma sessão, é recusada pelo receptor
    em vez de seguir para o io_store e ser aceita como sessão nova."""
    receptor.receber_gravacao(config, envio())
    with pytest.raises(receptor.EnvioRecusado, match="não existe no protocolo"):
        receptor.receber_gravacao(config, envio(sessao=2))
