"""Fala cortada com um começo fraco na medida das bordas contra o piso de ruído (pré-registro,
campo 21; Protocolo detalhado, seção 9: "recordings with truncated speech must fail").

Quando a fala começa no primeiro quadro com um trecho fraco (0,1 a 0,3 s, 10 a 20 dB abaixo do
pico) e o silêncio real fica só no fim, os quadros mais fracos da gravação caem dentro da fala,
o piso sobe e o trecho fraco contava como silêncio, com folga acima de 0,1 s. As duas pontas
passam a ser comparadas: a ponta cujo silêncio está mais de 10 dB acima do da outra é medida de
novo contra o silêncio da outra. Sinais sintéticos (harmônicos com modulação, ruído branco),
não é fala.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

from src import preprocess   # noqa: E402
from src.config import carregar_config   # noqa: E402
import validacao_das_bordas as v   # noqa: E402

T = 16000


@pytest.fixture(scope="module")
def config():
    return carregar_config()


def _passa(r, config):
    m = preprocess.medir_criterios_da_classe_1(r, T, config)
    return not preprocess.reprovacoes_da_classe_1(m, preprocess.criterios_da_classe_1(config))


def _voz(seg, prof=0.6):
    t = np.arange(int(T * seg)) / T
    s = sum(a * np.sin(2 * np.pi * k * 180 * t) for k, a in ((1, 1), (2, .5), (3, .25)))
    env = (1 - prof) + prof * np.abs(np.sin(2 * np.pi * 2 * t))
    return s * env / np.max(np.abs(s * env)) * 0.3


def _g(db):
    return 10 ** (db / 20)


def _cortada(dur, fim_s, fraco_s, fraco_db, ruido_db=-60, semente=7):
    """Fala que começa no primeiro quadro, com `fraco_s` segundos a `fraco_db` dB, e silêncio só
    no fim."""
    rng = np.random.default_rng(semente)
    x = np.concatenate([_voz(fraco_s) * _g(fraco_db), _voz(dur), np.zeros(int(T * fim_s))])
    return (x + rng.normal(0, _g(ruido_db), x.size)).astype(np.float32)


def _inteira(dur, fraco_s, fraco_db, ruido_db=-60, antes=0.3, depois=0.5, semente=11):
    """A mesma fala com começo fraco, com silêncio real antes e depois."""
    rng = np.random.default_rng(semente)
    x = np.concatenate([np.zeros(int(T * antes)), _voz(fraco_s) * _g(fraco_db), _voz(dur),
                        np.zeros(int(T * depois))])
    return (x + rng.normal(0, _g(ruido_db), x.size)).astype(np.float32)


@pytest.mark.parametrize("dur", [2.0, 4.0, 6.0, 8.0, 10.0, 12.0])
@pytest.mark.parametrize("fim_s", [0.5, 1.0])
@pytest.mark.parametrize("fraco_s", [0.1, 0.15, 0.3])
@pytest.mark.parametrize("fraco_db", [-10, -16])
def test_fala_cortada_com_comeco_fraco_reprova(config, dur, fim_s, fraco_s, fraco_db):
    assert not _passa(_cortada(dur, fim_s, fraco_s, fraco_db), config)


def test_comeco_fraco_a_20_db_do_pico_nao_e_medido_de_novo(config):
    # Limite declarado: um trecho 20 dB abaixo do pico tem o nível de ruído de sala a 20 dB do
    # pico, e a regra das pontas só age a menos de 18 dB do pico (para não reprovar fala inteira
    # com ruído que muda entre as pontas). Esta tomada cortada passa.
    r = _cortada(4.0, 0.5, 0.3, -20)
    d = preprocess.folgas_contra_o_piso(r, T, 30, config["audio"]["bordas"])
    assert d["borda_medida_de_novo"] is None
    assert _passa(r, config)


def test_a_ponta_do_comeco_e_medida_de_novo(config):
    # 4 s, 0,5 s de silêncio no fim, 0,15 s a -12 dB: a medida só pelo piso dava 0,16 s de folga
    b = config["audio"]["bordas"]
    r = _cortada(4.0, 0.5, 0.15, -12)
    so_o_piso = {k: x for k, x in b.items() if k != "desnivel_maximo_entre_as_bordas_db"}
    antes = preprocess.folgas_contra_o_piso(r, T, 30, so_o_piso)
    depois = preprocess.folgas_contra_o_piso(r, T, 30, b)
    assert antes["folga_inicio_s"] >= 0.1 and antes["borda_medida_de_novo"] is None
    assert depois["folga_inicio_s"] < 0.1 and depois["borda_medida_de_novo"] == "inicio"


def test_fala_cortada_no_fim_com_final_fraco_reprova(config):
    rng = np.random.default_rng(3)
    x = np.concatenate([np.zeros(int(T * 0.5)), _voz(4.0), _voz(0.2) * _g(-14)])
    r = (x + rng.normal(0, _g(-60), x.size)).astype(np.float32)
    d = preprocess.folgas_contra_o_piso(r, T, 30, config["audio"]["bordas"])
    assert d["borda_medida_de_novo"] == "fim"
    assert not _passa(r, config)


@pytest.mark.parametrize("dur", [2.0, 6.0, 12.0])
@pytest.mark.parametrize("fraco_s", [0.1, 0.3])
@pytest.mark.parametrize("fraco_db", [-10, -20])
@pytest.mark.parametrize("ruido_db", [-60, -45, -38])
def test_fala_inteira_com_comeco_fraco_passa(config, dur, fraco_s, fraco_db, ruido_db):
    assert _passa(_inteira(dur, fraco_s, fraco_db, ruido_db), config)


@pytest.mark.parametrize("snr", [28, 30, 32, 34])
@pytest.mark.parametrize("caso", ["inteira_0.30", "inteira_0.20", "inteira_inicio_fraco"])
def test_fala_inteira_com_ruido_a_cerca_de_30_db_passa(config, snr, caso):
    antes, depois, ci, cf, fraco, esperado = v.CASOS[caso]
    rng = np.random.default_rng(v.SEMENTE + snr)
    for _ in range(5):
        assert _passa(v.montar(rng, antes, depois, snr, ci, cf, fraco), config)


@pytest.mark.parametrize("seg", [10, 12, 15])
@pytest.mark.parametrize("ruido_db", [-65, -40])
def test_som_longo_inteiro_continua_passando(config, seg, ruido_db):
    rng = np.random.default_rng(2)
    t = np.arange(int(seg * T)) / T
    env = 0.4 + 0.6 * np.abs(np.sin(2 * np.pi * 2 * t))
    som = 0.3 * env * (np.sin(2 * np.pi * 150 * t) + 0.5 * np.sin(2 * np.pi * 300 * t)) / 1.5
    x = np.concatenate([np.zeros(int(0.35 * T)), som, np.zeros(int(0.55 * T))])
    assert _passa((x + rng.normal(0, _g(ruido_db), x.size)).astype(np.float32), config)


@pytest.mark.parametrize("dif", [-8, -4, 4, 8])
def test_ruido_diferente_nas_duas_pontas_ate_8_db_passa(config, dif):
    rng = np.random.default_rng(13)
    x = np.concatenate([np.zeros(int(0.3 * T)), _voz(1.5), np.zeros(int(0.4 * T))])
    ganho = np.full(x.size, _g(-40))
    ganho[int(1.8 * T):] *= _g(dif)
    assert _passa((x + rng.normal(0, 1, x.size) * ganho).astype(np.float32), config)


@pytest.mark.parametrize("rampa", [0.1, 0.2])
def test_rampa_de_abertura_do_microfone_passa(config, rampa):
    # amostras quase nulas no começo do silêncio, como na abertura do microfone
    rng = np.random.default_rng(17)
    x = np.concatenate([np.zeros(int(0.3 * T)), _voz(1.5), np.zeros(int(0.4 * T))])
    ruido = rng.normal(0, _g(-40), x.size)
    ruido[:int(rampa * T)] *= 1e-3
    assert _passa((x + ruido).astype(np.float32), config)


def test_sem_a_chave_a_medida_e_a_do_piso(config):
    b = {k: x for k, x in config["audio"]["bordas"].items()
         if k not in ("desnivel_maximo_entre_as_bordas_db", "quantil_do_silencio_da_borda")}
    d = preprocess.folgas_contra_o_piso(_cortada(4.0, 0.5, 0.15, -12), T, 30, b)
    assert d["borda_medida_de_novo"] is None


def test_os_parametros_estao_no_config(config):
    b = config["audio"]["bordas"]
    assert b["quantil_do_silencio_da_borda"] == 75
    assert b["desnivel_maximo_entre_as_bordas_db"] == 10


def test_desnivel_dentro_do_limite_deixa_a_borda_como_estava(config):
    # níveis por quadro (dB): silêncio do começo 6 dB acima do do fim, com um quadro 12 dB
    # acima; fala de -10 dB. Dentro dos 10 dB, a borda é a do piso.
    b = {k: x for k, x in config["audio"]["bordas"].items()
         if k != "distancia_maxima_do_pico_para_medir_de_novo_db"}
    db = np.array([-54.0] * 7 + [-48.0] + [-10.0] * 20 + [-60.0] * 8)
    assert preprocess._conferir_as_duas_bordas(db, 8, 27, 10.0, -80.0, b) == (8, 27, None)
    # 12 dB acima: a ponta é medida de novo contra o silêncio do fim mais a margem (-50 dB)
    db[:7] = -48.0
    assert preprocess._conferir_as_duas_bordas(db, 8, 27, 10.0, -80.0, b) == (0, 27, "inicio")
