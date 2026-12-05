"""Folga das bordas contra o piso de ruído (anexo do pré-registro, "Bordas").
Sinais sintéticos (harmônicos + ruído branco), não é fala."""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "scripts"))

import librosa   # noqa: E402
from src import preprocess   # noqa: E402
from src.config import carregar_config   # noqa: E402
import validacao_das_bordas as v   # noqa: E402

BORDAS = {"metodo": "piso_de_ruido", "percentil_do_piso": 10, "margem_db": 10,
          "percentis_quando_o_piso_nao_separa": [5, 2, 1, 0],
          "quantil_do_silencio_da_borda": 75, "desnivel_maximo_entre_as_bordas_db": 10,
          "distancia_maxima_do_pico_para_medir_de_novo_db": 18,
          "minimo_de_quadros_consecutivos_na_separacao": 8}
CORTE = {"inicio_s": 0.1, "fim_s": 0.1}


def _passa(r, metodo):
    if metodo == "referencia":
        _, (i, f) = librosa.effects.trim(r, top_db=30)
        return i / v.TAXA >= 0.1 and (len(r) - f) / v.TAXA >= 0.1
    n = preprocess.folgas_contra_o_piso(r, v.TAXA, 30, BORDAS)
    return v._passa(n["folga_inicio_s"], n["folga_fim_s"], CORTE)


@pytest.mark.parametrize("snr", [20, 26, 30])
def test_fala_inteira_com_ruido_perto_da_fala_passa_so_na_medida_nova(snr):
    rng = np.random.default_rng(1)
    r = v.montar(rng, 0.3, 0.3, snr)
    assert _passa(r, "nova")
    assert not _passa(r, "referencia")   # o defeito que a medida nova corrige


@pytest.mark.parametrize("snr", [20, 30, 50])
@pytest.mark.parametrize("caso", [(0.0, 0.3, 0.15, 0.0), (0.3, 0.0, 0.0, 0.15),
                                  (0.03, 0.3, 0.0, 0.0), (0.3, 0.03, 0.0, 0.0)])
def test_fala_truncada_ou_sem_folga_reprova(snr, caso):
    rng = np.random.default_rng(2)
    assert not _passa(v.montar(rng, *caso, snr), "nova")


def test_sem_ruido_a_medida_nova_e_a_de_referencia():
    """Com ruído muito abaixo da fala, o limiar é `pico - top_db`, o da referência."""
    rng = np.random.default_rng(3)
    r = v.montar(rng, 0.25, 0.18, 60)
    _, (i, f) = librosa.effects.trim(r, top_db=30)
    n = preprocess.folgas_contra_o_piso(r, v.TAXA, 30, BORDAS)
    assert n["folga_inicio_s"] == pytest.approx(i / v.TAXA)
    assert n["folga_fim_s"] == pytest.approx((len(r) - f) / v.TAXA)


def test_a_classe_1_usa_a_medida_do_config():
    config = carregar_config()
    assert config["audio"]["bordas"] == BORDAS
    rng = np.random.default_rng(4)
    r = v.montar(rng, 0.3, 0.3, 26)
    m = preprocess.medir_criterios_da_classe_1((r * 32767).astype(np.int16), v.TAXA, config)
    assert m["folga_inicio_s"] >= 0.1 and m["folga_fim_s"] >= 0.1
    # e o corte que mede os 0,25 s de som continua com top_db: com ruído a 26 dB,
    # ele mantém a gravação inteira
    assert m["duracao_apos_corte_s"] == pytest.approx(len(r) / v.TAXA, abs=0.04)
