"""Testes unitários do pré-processamento (src/preprocess.py), só com áudio sintético.

Cada teste declara no nome o comportamento que verifica. Os sinais são gerados
com numpy (senoides + silêncio); nenhum dado real é usado aqui.
"""
import copy

import numpy as np
import pytest
import soundfile as sf

from src.config import carregar_config
from src.preprocess import (
    AudioInvalido,
    normalizar_volume,
    para_float_mono,
    preprocessar_arquivo,
    preprocessar_sinal,
)


# ----------------------------------------------------------------------------
# Utilitários dos testes
# ----------------------------------------------------------------------------
@pytest.fixture()
def config():
    """O config.yaml real do projeto: assim os testes validam o config do repositório.

    Cada teste recebe uma cópia própria, para poder alterar chaves sem afetar
    os demais.
    """
    return copy.deepcopy(carregar_config())


def seno(freq=440.0, duracao_s=1.0, taxa=16000, amplitude=0.5):
    """Senoide sintética: o 'áudio de mentira' padrão destes testes."""
    t = np.linspace(0.0, duracao_s, int(taxa * duracao_s), endpoint=False)
    return (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def com_silencio_nas_pontas(sinal, taxa, silencio_s=0.5):
    """Cola `silencio_s` segundos de silêncio antes e depois do sinal."""
    zeros = np.zeros(int(taxa * silencio_s), dtype=np.float32)
    return np.concatenate([zeros, sinal, zeros])


# ----------------------------------------------------------------------------
# O contrato principal: arquivo em qualquer formato → 16 kHz mono float32
# ----------------------------------------------------------------------------
def test_arquivo_estereo_44k_vira_16k_mono(tmp_path, config):
    taxa_original = 44100
    duracao_s = 1.0
    mono = seno(duracao_s=duracao_s, taxa=taxa_original)
    estereo = np.stack([mono, mono], axis=1)  # (n, 2), como soundfile grava

    caminho = tmp_path / "estereo_44k.wav"
    sf.write(caminho, estereo, taxa_original)

    saida = preprocessar_arquivo(caminho, config)

    assert saida.ndim == 1, "a saída deve ser mono (1-D)"
    assert saida.dtype == np.float32
    taxa_alvo = config["audio"]["taxa_amostragem"]
    # senoide sem silêncio: o corte não deve comer mais que ~0.1 s das pontas
    assert abs(len(saida) / taxa_alvo - duracao_s) < 0.1


def test_saida_e_deterministica(tmp_path, config):
    caminho = tmp_path / "a.wav"
    sf.write(caminho, seno(), 16000)

    primeira = preprocessar_arquivo(caminho, config)
    segunda = preprocessar_arquivo(caminho, config)

    assert np.array_equal(primeira, segunda), "mesma entrada deve dar saída idêntica bit a bit"


# ----------------------------------------------------------------------------
# Normalização de volume
# ----------------------------------------------------------------------------
def test_normalizacao_pico_leva_o_pico_a_1():
    saida = normalizar_volume(seno(amplitude=0.2), metodo="pico")
    assert np.isclose(np.abs(saida).max(), 1.0, atol=1e-6)


def test_normalizacao_rms_atinge_o_alvo(config):
    alvo = config["audio"]["rms_alvo"]
    saida = normalizar_volume(seno(amplitude=0.5), metodo="rms", rms_alvo=alvo)
    rms = float(np.sqrt(np.mean(saida.astype(np.float64) ** 2)))
    assert np.isclose(rms, alvo, atol=1e-3)


def test_normalizacao_rms_fim_a_fim_pelo_config(config):
    """A cadeia completa lê audio.rms_alvo do config: testa a integração,
    não só a função isolada (um erro de digitação na chave deve falhar aqui)."""
    config["audio"]["normalizacao"] = "rms"
    taxa = config["audio"]["taxa_amostragem"]

    saida = preprocessar_sinal(seno(taxa=taxa), taxa, config)

    rms = float(np.sqrt(np.mean(saida.astype(np.float64) ** 2)))
    assert np.isclose(rms, config["audio"]["rms_alvo"], atol=1e-3)


def test_normalizacao_rms_com_clip_fica_dentro_do_formato(config):
    """Com alvo alto os picos estourariam [-1, 1]; o clip garante o teto físico."""
    config["audio"]["normalizacao"] = "rms"
    config["audio"]["rms_alvo"] = 0.9  # senoide: RMS = pico/raiz(2) → pico iria a ~1.27
    taxa = config["audio"]["taxa_amostragem"]

    saida = preprocessar_sinal(seno(taxa=taxa), taxa, config)

    assert np.isfinite(saida).all()
    assert np.abs(saida).max() <= 1.0 + 1e-6


def test_normalizacao_rms_sem_alvo_e_erro():
    with pytest.raises(ValueError, match="rms_alvo") as excecao:
        normalizar_volume(seno(), metodo="rms", rms_alvo=None)
    assert excecao.type is ValueError


def test_normalizacao_desconhecida_e_erro():
    with pytest.raises(ValueError, match="desconhecida") as excecao:
        normalizar_volume(seno(), metodo="volumao")
    assert excecao.type is ValueError


# ----------------------------------------------------------------------------
# Corte de silêncio
# ----------------------------------------------------------------------------
def test_corte_remove_silencio_das_pontas(config):
    # fixa a escolha de que este teste depende, para não quebrar se o
    # config.yaml real mudar (o fixture é uma cópia, alterar aqui é seguro)
    config["audio"]["cortar_silencio"]["ativo"] = True
    taxa = config["audio"]["taxa_amostragem"]
    voz = seno(duracao_s=1.0, taxa=taxa)
    gravacao = com_silencio_nas_pontas(voz, taxa, silencio_s=0.5)  # 2.0 s no total

    saida = preprocessar_sinal(gravacao, taxa, config)

    # O trim do librosa decide em janelas de 2048 amostras (~0,128 s a 16 kHz),
    # então pode sobrar até ~1 janela de borda em cada ponta. O que o teste
    # garante: (a) a voz não é comida; (b) o grosso do silêncio (1 s) sai.
    duracao = len(saida) / taxa
    assert duracao >= 1.0 - 0.05, "o corte não pode comer a voz"
    assert duracao <= 1.0 + 0.30, "o corte deveria remover quase todo o silêncio"


def test_corte_desligado_preserva_o_comprimento(config):
    config["audio"]["cortar_silencio"]["ativo"] = False
    taxa = config["audio"]["taxa_amostragem"]
    gravacao = com_silencio_nas_pontas(seno(taxa=taxa), taxa, silencio_s=0.5)

    saida = preprocessar_sinal(gravacao, taxa, config)

    assert len(saida) == len(gravacao), "sem corte (e sem reamostragem), nada muda de tamanho"


# ----------------------------------------------------------------------------
# Entradas problemáticas → AudioInvalido com mensagem clara
# ----------------------------------------------------------------------------
def test_silencio_puro_e_rejeitado(config):
    taxa = config["audio"]["taxa_amostragem"]
    with pytest.raises(AudioInvalido, match="silêncio digital"):
        preprocessar_sinal(np.zeros(taxa, dtype=np.float32), taxa, config)


def test_gravacao_curta_demais_e_rejeitada(config):
    taxa = config["audio"]["taxa_amostragem"]
    curta = seno(duracao_s=config["audio"]["duracao_minima_s"] / 2.0, taxa=taxa)
    with pytest.raises(AudioInvalido, match="mínimo"):
        preprocessar_sinal(curta, taxa, config)


def test_audio_vazio_e_rejeitado(config):
    with pytest.raises(AudioInvalido, match="vazio"):
        preprocessar_sinal(np.array([], dtype=np.float32), 16000, config)


def test_audio_com_nan_e_rejeitado(config):
    taxa = config["audio"]["taxa_amostragem"]
    sujo = seno(taxa=taxa)
    sujo[100] = np.nan
    with pytest.raises(AudioInvalido, match="inválidos"):
        preprocessar_sinal(sujo, taxa, config)


def test_arquivo_inexistente_e_erro_claro(config):
    with pytest.raises(FileNotFoundError, match="não encontrado"):
        preprocessar_arquivo("nao_existe_mesmo.wav", config)


def test_arquivo_corrompido_e_rejeitado_com_mensagem_clara(tmp_path, config):
    caminho = tmp_path / "corrompido.wav"
    caminho.write_bytes(b"isto nao e um arquivo de audio de verdade")

    # O librosa tenta um leitor reserva (audioread, deprecado) antes de desistir;
    # silenciamos os avisos desse caminho porque o que testamos aqui é o erro final.
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(AudioInvalido, match="não pôde ser lido"):
            preprocessar_arquivo(caminho, config)


def test_config_mono_false_e_rejeitado_como_erro_de_configuracao(config):
    config["audio"]["mono"] = False
    taxa = config["audio"]["taxa_amostragem"]
    with pytest.raises(ValueError, match="mono") as excecao:
        preprocessar_sinal(seno(taxa=taxa), taxa, config)
    assert excecao.type is ValueError, "erro de config é do desenvolvedor, não AudioInvalido"


# ----------------------------------------------------------------------------
def test_entrada_int16_do_microfone_vira_float(config):
    taxa = config["audio"]["taxa_amostragem"]
    original = seno(taxa=taxa)
    int16 = (original * 32767).astype(np.int16)

    # A conversão em si preserva forma e escala (a normalização de pico do fim
    # da cadeia apagaria a escala, então testamos a função de conversão direto;
    # tolerância = erro de quantização de 16 bits, ~3e-5)
    convertido = para_float_mono(int16)
    assert convertido.dtype == np.float32
    assert np.allclose(convertido, original, atol=1e-4)

    # e a cadeia completa também aceita essa entrada
    saida = preprocessar_sinal(int16, taxa, config)
    assert saida.dtype == np.float32
    assert np.abs(saida).max() <= 1.0 + 1e-6


def test_entrada_estereo_n_por_2_vira_mono(config):
    taxa = config["audio"]["taxa_amostragem"]
    mono = seno(taxa=taxa)
    estereo_n2 = np.stack([mono, mono], axis=1)  # (n, 2)

    saida = preprocessar_sinal(estereo_n2, taxa, config)

    assert saida.ndim == 1


def test_estereo_2_por_n_do_librosa_vira_mono():
    mono = seno()
    estereo_2n = np.stack([mono, mono], axis=0)  # (2, n), como o librosa entrega
    saida = para_float_mono(estereo_2n)
    assert saida.ndim == 1
    assert len(saida) == len(mono)


# ----------------------------------------------------------------------------
# Mensagem de leitura que orienta (formato não suportado / ffmpeg ausente)
# ----------------------------------------------------------------------------
def test_formato_nao_suportado_diz_o_que_fazer(tmp_path, config):
    """Formato realmente fora das duas listas: a mensagem dá saída praticável.

    `.m4a`/AAC é lido pelo pacote `av` (FFmpeg embutido na wheel, sem binário
    de sistema), e mandar a família instalar ffmpeg não é praticável; por isso
    o exemplo aqui é um formato de fato desconhecido.
    """
    from src.preprocess import AudioInvalido, preprocessar_arquivo

    formato_estranho = tmp_path / "gravacao.xyz"
    formato_estranho.write_bytes(b"isto nao e um arquivo de audio valido")

    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(formato_estranho, config)

    mensagem = str(erro.value)
    assert "gravacao.xyz" in mensagem, "a mensagem nomeia o arquivo"
    assert ".xyz" in mensagem, "precisa dizer qual formato não entra"
    assert ".wav" in mensagem, "precisa dizer que formato entra"
    assert "ffmpeg" not in mensagem.lower(), "a mensagem não pede instalação de ffmpeg"


def test_arquivo_corrompido_de_formato_suportado_tem_outra_orientacao(tmp_path, config):
    """Um .wav ilegível é dito corrompido ou incompleto; a mensagem não lista formatos."""
    from src.preprocess import AudioInvalido, preprocessar_arquivo

    wav_corrompido = tmp_path / "quebrado.wav"
    wav_corrompido.write_bytes(b"RIFF____nao e wav de verdade")

    with pytest.raises(AudioInvalido) as erro:
        preprocessar_arquivo(wav_corrompido, config)

    mensagem = str(erro.value)
    assert "corrompido ou incompleto" in mensagem
    assert "não está entre os que o programa lê" not in mensagem
