"""Som longo e contínuo na medida das bordas contra o piso de ruído (pré-registro, campo 21:
acima de 10 s de som a gravação fica, classe 3; Protocolo detalhado, seção 9).

Com o piso no percentil 10, um som que ocupa mais de 90 % dos quadros fazia o piso subir ao nível
do próprio som, nenhum quadro passava do limiar, e a folga saía 0 nas duas pontas: "fala
cortada". O piso passa a ser procurado nos quadros mais fracos quando o percentil 10 não separa
o som. Sinais sintéticos (harmônicos com modulação, ruído branco), não é fala.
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


def _passa(r, config):
    m = preprocess.medir_criterios_da_classe_1(r, T, config)
    return not preprocess.reprovacoes_da_classe_1(m, preprocess.criterios_da_classe_1(config))


def _som(seg, antes=0.35, depois=0.55, prof=0.6, ruido_db=-65, semente=2):
    """Harmônicos de 150 e 300 Hz com modulação de amplitude, entre silêncios com ruído fraco."""
    rng = np.random.default_rng(semente)
    t = np.arange(int(seg * T)) / T
    env = (1 - prof) + prof * np.abs(np.sin(2 * np.pi * 2 * t))
    som = 0.3 * env * (np.sin(2 * np.pi * 150 * t) + 0.5 * np.sin(2 * np.pi * 300 * t)) / 1.5
    x = np.concatenate([np.zeros(int(antes * T)), som, np.zeros(int(depois * T))])
    return (x + rng.normal(0, 10 ** (ruido_db / 20), len(x))).astype(np.float32)


def _rajadas(n, seg, pausa, antes=0.35, depois=0.55, semente=5):
    """`n` rajadas de `seg` segundos separadas por `pausa` segundos de silêncio."""
    rng = np.random.default_rng(semente)
    t = np.arange(int(seg * T)) / T
    env = 0.4 + 0.6 * np.abs(np.sin(2 * np.pi * 2 * t))
    rajada = 0.3 * env * (np.sin(2 * np.pi * 150 * t) + 0.5 * np.sin(2 * np.pi * 300 * t)) / 1.5
    partes = [np.zeros(int(antes * T))]
    for i in range(n):
        partes.append(rajada)
        if i < n - 1:
            partes.append(np.zeros(int(pausa * T)))
    partes.append(np.zeros(int(depois * T)))
    x = np.concatenate(partes)
    return (x + rng.normal(0, 10 ** (-65 / 20), len(x))).astype(np.float32)


@pytest.fixture(scope="module")
def config():
    return carregar_config()


@pytest.mark.parametrize("seg", [8, 12, 15])
@pytest.mark.parametrize("prof", [0.6, 0.95, 1.0])
def test_som_continuo_longo_com_silencio_nas_bordas_passa(config, seg, prof):
    r = _som(seg, prof=prof)
    assert _passa(r, config)
    m = preprocess.medir_criterios_da_classe_1(r, T, config)
    # a folga medida é a do silêncio posto antes e depois, com a resolução dos quadros
    assert m["folga_inicio_s"] == pytest.approx(0.35, abs=0.13)
    assert m["folga_fim_s"] == pytest.approx(0.55, abs=0.13)


@pytest.mark.parametrize("caso", [(1, 10, 0), (4, 2.5, 0.3), (4, 2.5, 0.6), (5, 2.0, 0.5),
                                  (3, 3.5, 1.0), (6, 1.8, 0.4)])
def test_som_longo_com_pausas_passa(config, caso):
    assert _passa(_rajadas(*caso), config)


@pytest.mark.parametrize("snr", [20, 26, 30, 40])
def test_som_longo_com_ruido_perto_passa(config, snr):
    rng = np.random.default_rng(7)
    r = v.montar(rng, 0.3, 0.3, snr, duracao_s=12.0)
    assert _passa(r, config)


@pytest.mark.parametrize("snr", [20, 30, 50])
@pytest.mark.parametrize("caso", [(0.0, 0.30, 0.15, 0.0), (0.30, 0.0, 0.0, 0.15),
                                  (0.03, 0.30, 0.0, 0.0), (0.0, 0.0, 0.10, 0.10)])
def test_som_longo_cortado_continua_reprovado(config, snr, caso):
    rng = np.random.default_rng(8)
    antes, depois, corte_inicio, corte_fim = caso
    r = v.montar(rng, antes, depois, snr, corte_inicio, corte_fim, duracao_s=12.0)
    assert not _passa(r, config)


@pytest.mark.parametrize("snr", [20, 30, 50])
@pytest.mark.parametrize("caso", [(0.0, 0.30, 0.15, 0.0), (0.30, 0.0, 0.0, 0.15),
                                  (0.03, 0.30, 0.0, 0.0), (0.30, 0.03, 0.0, 0.0)])
def test_fala_curta_cortada_continua_reprovada(config, snr, caso):
    rng = np.random.default_rng(9)
    antes, depois, corte_inicio, corte_fim = caso
    assert not _passa(v.montar(rng, antes, depois, snr, corte_inicio, corte_fim), config)


def test_gravacao_comum_nao_muda(config):
    """Quando o percentil 10 já separa o som, nada muda: o percentil usado é o 10."""
    rng = np.random.default_rng(10)
    r = v.montar(rng, 0.3, 0.3, 26)
    n = preprocess.folgas_contra_o_piso(r, T, 30, config["audio"]["bordas"])
    assert n["percentil_do_piso_usado"] == 10 and n["piso_separa_o_som"] is True


def test_validacao_do_paragrafo_9_tem_os_sons_longos():
    assert {"longa_12s_inteira_0.30", "longa_12s_truncada_inicio",
            "longa_12s_sem_silencio"} <= set(v.CASOS_LONGOS)
