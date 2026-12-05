"""Formatos que o celular do participante produz.

A coleta é 100% remota, no aparelho da própria família. O que chega não é `.wav`:
é `.opus` (Android) ou `.m4a`/AAC (app Gravador do
iPhone). O leitor precisa abrir esses formatos sem pedir à família que instale
`ffmpeg`, um pedido impossível para quem grava de casa.

**Os arquivos daqui são gerados em tempo de execução, não versionados.** A
regra é absoluta: **zero arquivo de áudio rastreado no repositório, em pasta
nenhuma, inclusive `tests/`**. Por isso a validação com gravação real de celular
é opt-in e aponta para fora do repositório, ver
`test_gravacao_real_de_celular` no fim.

**O que estes testes não provam.** Um `.m4a` gerado aqui tem o mesmo codec e o
mesmo contêiner de um do iPhone, mas não os metadados que o aparelho escreve.
Isto é validação de engenharia (o encanamento lê o formato), não prova de que o
arquivo do aparelho da família abre; para isso existe o teste opt-in.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.config import carregar_config
from src.preprocess import AudioInvalido, preprocessar_arquivo

TAXA = 16000


@pytest.fixture
def config():
    return carregar_config()


def _seno(duracao_s=1.0, taxa=TAXA, freq=220.0):
    t = np.arange(int(taxa * duracao_s), dtype=np.float32) / taxa
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def opus(tmp_path):
    """`.opus`, o formato do Android.

    Escrito pelo próprio soundfile: libsndfile 1.2.2 traz OPUS como subtipo do
    contêiner ogg. Nada instalado no sistema.
    """
    caminho = tmp_path / "nota_de_voz.opus"
    sf.write(caminho, _seno(), TAXA, format="OGG", subtype="OPUS")
    return caminho


@pytest.fixture
def m4a(tmp_path):
    """`.m4a`/AAC, o formato do app Gravador do iPhone.

    Gerado com o `av` (mesmo pacote que o código usa para ler), para não exigir
    o binário ffmpeg na máquina que roda a suíte.
    """
    av = pytest.importorskip("av", reason="o pacote `av` é a rota de leitura do .m4a")
    caminho = tmp_path / "gravacao_iphone.m4a"
    sinal = _seno(duracao_s=1.0, taxa=44100)
    with av.open(str(caminho), mode="w") as recipiente:
        fluxo = recipiente.add_stream("aac", rate=44100)
        fluxo.layout = "mono"
        quadro = av.AudioFrame.from_ndarray(
            sinal.reshape(1, -1), format="fltp", layout="mono"
        )
        quadro.rate = 44100
        for pacote in fluxo.encode(quadro):
            recipiente.mux(pacote)
        for pacote in fluxo.encode(None):
            recipiente.mux(pacote)
    return caminho


# --------------------------------------------------------------------------
# O caminho feliz, os dois formatos que vão chegar
# --------------------------------------------------------------------------

def test_opus_do_android_e_lido(opus, config):
    """`.opus` passa pelo leitor nativo, sem `av`, sem ffmpeg."""
    sinal = preprocessar_arquivo(opus, config)
    assert sinal.ndim == 1 and sinal.dtype == np.float32
    assert len(sinal) > TAXA * 0.5, "veio áudio, não um resto"


def test_m4a_do_iphone_e_lido(m4a, config):
    """`.m4a`/AAC passa pelo `av`, sem binário de sistema."""
    sinal = preprocessar_arquivo(m4a, config)
    assert sinal.ndim == 1 and sinal.dtype == np.float32
    assert len(sinal) > TAXA * 0.5


def test_m4a_e_opus_chegam_ao_mesmo_lugar(m4a, opus, config):
    """Os dois caminhos de leitura desembocam no mesmo pré-processamento.

    Mesmo tom, mesma duração, contêineres e codecs diferentes: o que sai tem de
    ser equivalente. Sem isto, iPhone e Android produziriam sinais com
    propriedades distintas e a condição do participante ficaria confundida com o
    aparelho dele.
    """
    a = preprocessar_arquivo(m4a, config)
    b = preprocessar_arquivo(opus, config)
    assert abs(len(a) - len(b)) < TAXA * 0.15, "durações muito diferentes: {} x {}".format(len(a), len(b))
    assert abs(float(np.abs(a).max()) - float(np.abs(b).max())) < 0.2


# --------------------------------------------------------------------------
# O caminho infeliz, gravação de celular chega incompleta com frequência
# --------------------------------------------------------------------------

def test_m4a_truncado_nomeia_o_arquivo(m4a, config):
    """Envio interrompido no meio: metade dos bytes. O erro nomeia o arquivo e diz a causa."""
    bytes_originais = m4a.read_bytes()
    m4a.write_bytes(bytes_originais[: len(bytes_originais) // 2])

    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(m4a, config)
    mensagem = str(erro.value)
    assert "gravacao_iphone.m4a" in mensagem, "o erro precisa dizer qual arquivo"
    assert "corrompido ou incompleto" in mensagem, mensagem


def test_m4a_corrompido_nomeia_o_arquivo(tmp_path, config):
    """Bytes embaralhados com extensão de áudio: erro nomeando o arquivo."""
    caminho = tmp_path / "corrompido_da_familia.m4a"
    caminho.write_bytes(b"isto nao e audio nenhum" * 200)

    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(caminho, config)
    assert "corrompido_da_familia.m4a" in str(erro.value)


def test_opus_truncado_nomeia_o_arquivo(opus, config):
    """O mesmo pelo leitor nativo, as duas rotas têm de orientar igual."""
    bytes_originais = opus.read_bytes()
    opus.write_bytes(bytes_originais[: len(bytes_originais) // 3])

    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(opus, config)
    assert "nota_de_voz.opus" in str(erro.value)


def test_arquivo_vazio_nomeia_o_arquivo(tmp_path, config):
    """Zero byte, o caso do envio que não chegou a começar."""
    caminho = tmp_path / "vazio.m4a"
    caminho.write_bytes(b"")
    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(caminho, config)
    assert "vazio.m4a" in str(erro.value)


def test_formato_desconhecido_orienta_o_reenvio(tmp_path, config):
    """Formato fora das duas listas: a mensagem diz a saída mais simples."""
    caminho = tmp_path / "coisa.xyz"
    caminho.write_bytes(b"conteudo qualquer" * 100)
    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(caminho, config)
    mensagem = str(erro.value)
    assert "coisa.xyz" in mensagem
    assert ".wav" in mensagem.lower(), "a mensagem diz que formato entra: {}".format(mensagem)


def test_mensagem_nao_manda_mais_instalar_ffmpeg(tmp_path, config):
    """A mensagem não manda a família instalar o ffmpeg.

    Com o `av`, `.m4a` é lido sem binário de sistema, e pedir isso a quem está
    gravando de casa não é praticável.
    """
    caminho = tmp_path / "coisa.xyz"
    caminho.write_bytes(b"conteudo qualquer" * 100)
    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(caminho, config)
    assert "ffmpeg" not in str(erro.value).lower()


# --------------------------------------------------------------------------
# Validação com gravação real, opt-in, e fora do repositório
# --------------------------------------------------------------------------

@pytest.mark.skipif(
    not os.environ.get("AFI_AUDIO_REAL"),
    reason="aponte AFI_AUDIO_REAL para uma pasta com gravações reais de celular "
           "(fora do repositório, áudio rastreado é proibido)",
)
def test_gravacao_real_de_celular(config):
    """Lê toda gravação real na pasta apontada por AFI_AUDIO_REAL.

    Este é o único teste que prova o que interessa: que o arquivo saído de um
    aparelho real abre. Os demais usam áudio gerado, que tem o mesmo codec
    e contêiner mas não os metadados que cada fabricante escreve.

    A pasta não pode estar dentro do repositório, e o conteúdo dela não é versionado.
    """
    pasta = Path(os.environ["AFI_AUDIO_REAL"]).expanduser()
    assert pasta.is_dir(), "AFI_AUDIO_REAL não aponta para uma pasta: {}".format(pasta)

    arquivos = sorted(
        p for p in pasta.iterdir()
        if p.suffix.lower() in (".m4a", ".opus", ".wav", ".aac", ".caf", ".mp3", ".3gp", ".amr")
    )
    assert arquivos, "nenhuma gravação reconhecível em {}".format(pasta)

    falhas = []
    for arquivo in arquivos:
        try:
            sinal = preprocessar_arquivo(arquivo, config)
            assert sinal.ndim == 1 and len(sinal) > 0
        except Exception as erro:  # noqa: BLE001 (queremos o relatório completo)
            falhas.append("{}: {}".format(arquivo.name, erro))
    assert not falhas, "gravações reais que não abriram:\n  " + "\n  ".join(falhas)
