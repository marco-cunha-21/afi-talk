"""Bordas da fala cortada (pré-registro, campo 21; Protocolo detalhado, seção 9): as classes de
caso da grade das bordas que a regra das duas pontas e o recuo do piso erravam.

- Fala inteira com ruído que muda 12 a 20 dB entre as pontas, com o ruído mais alto a 20 a 28 dB
  do pico (ventilador ou televisão que liga ou desliga durante a tomada): a ponta ruidosa era
  medida de novo contra o silêncio da outra e a fala inteira reprovava. A ponta só é medida de
  novo quando o silêncio dela fica a menos de `distancia_maxima_do_pico_para_medir_de_novo_db`
  do pico.
- Fala cortada abrupta no começo, com 0,15 a 0,35 s de silêncio no fim: o recuo do piso
  aceitava como separação um único quadro de pico, e as folgas saíam enormes. A separação passa
  a exigir `minimo_de_quadros_consecutivos_na_separacao` quadros seguidos acima do limiar.
- Os dois limites da ponta medida de novo: nunca abaixo de `pico - top_db`, e sem quadro acima
  do limiar novo a ponta fica onde estava.

Sinais sintéticos (sílabas de harmônicos com envoltória, ruído branco), não é fala. Níveis em dB
relativos ao quadro mais forte, que fica em -12 dBFS.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from src import preprocess   # noqa: E402
from src.config import carregar_config   # noqa: E402

T = 16000


@pytest.fixture(scope="module")
def config():
    return carregar_config()


def _g(db):
    return 10 ** (db / 20)


def _silaba(rng, dur, f0):
    n = int(dur * T)
    t = np.arange(n) / T
    fase = 2 * np.pi * np.cumsum(f0 * (1 + 0.05 * np.sin(2 * np.pi * 3 * t))) / T
    x = sum((1 / k) * np.sin(k * fase + rng.uniform(0, 6)) for k in range(1, 12))
    return x * np.sin(np.pi * np.linspace(0, 1, n)) ** 0.6


def _fala(rng, dur):
    """Sílabas de 0,12 a 0,25 s com vales de 0,02 a 0,07 s; quadro mais forte em -12 dBFS."""
    partes, tot, f0 = [], 0.0, rng.uniform(110, 240)
    while tot < dur:
        d = rng.uniform(0.12, 0.25)
        partes.append(_silaba(rng, d, f0 * rng.uniform(0.9, 1.1)))
        g = rng.uniform(0.02, 0.07)
        partes.append(np.zeros(int(g * T)))
        tot += d + g
    x = np.concatenate(partes)[:int(dur * T)]
    return x * _g(-12) / _niveis_rms(x).max()


def _niveis_rms(x):
    import librosa
    return librosa.feature.rms(y=x, frame_length=2048, hop_length=512)[0]


def _inteira_com_ruido_que_muda(semente, desnivel, mais_alto_no, fim_s, ruido_alto):
    """Fala inteira de 6 s; o ruído muda de nível em degrau a 30 % da fala; `ruido_alto` é o
    nível da ponta mais ruidosa (dB do pico) e a outra fica `desnivel` dB abaixo."""
    rng = np.random.default_rng(semente)
    antes = rng.uniform(0.4, 0.8)
    corpo = _fala(rng, 6.0)
    na, nd = int(antes * T), int(fim_s * T)
    x = np.concatenate([np.zeros(na), corpo, np.zeros(nd)])
    ini, fim = ((ruido_alto, ruido_alto - desnivel) if mais_alto_no == "inicio"
                else (ruido_alto - desnivel, ruido_alto))
    nivel = np.full(x.size, float(fim))
    nivel[:na + int(0.3 * corpo.size)] = ini
    x = x + rng.standard_normal(x.size) * _g(-12 + nivel)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def _cortada_abrupta(semente, dur, fim_s, ruido_db):
    """Fala cortada 0,05 s depois do começo, sem trecho fraco, com `fim_s` de silêncio no fim."""
    rng = np.random.default_rng(semente)
    c = _fala(rng, dur)[int(0.05 * T):]
    x = np.concatenate([c, np.zeros(int(fim_s * T))])
    x = x + rng.standard_normal(x.size) * _g(-12 + ruido_db)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def _vogal_cortada(semente, dur, prof, fim_s, ruido_db):
    """Vogal longa com modulação de amplitude `prof`, cortada 0,05 s depois do começo (sem a
    rampa de entrada), com `fim_s` de silêncio no fim."""
    rng = np.random.default_rng(semente)
    n = int(dur * T)
    t = np.arange(n) / T
    fase = 2 * np.pi * rng.uniform(110, 240) * t
    x = sum((1 / k) * np.sin(k * fase) for k in range(1, 12))
    x = x * (1 - prof * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 5) * t)))
    x = x[int(0.05 * T):] * _g(-12) / _niveis_rms(x).max()
    x = np.concatenate([x, np.zeros(int(fim_s * T))])
    x = x + rng.standard_normal(x.size) * _g(-12 + ruido_db)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def _curta(semente, dur, ruido_db):
    """Fala inteira curta (`dur` s), com 0,25 a 0,5 s antes e 0,4 a 0,8 s depois."""
    rng = np.random.default_rng(semente)
    antes, depois = rng.uniform(0.25, 0.5), rng.uniform(0.4, 0.8)
    x = np.concatenate([np.zeros(int(antes * T)), _fala(rng, dur), np.zeros(int(depois * T))])
    x = x + rng.standard_normal(x.size) * _g(-12 + ruido_db)
    return np.clip(x, -0.99, 0.99).astype(np.float32)


def _passa(r, config):
    m = preprocess.medir_criterios_da_classe_1(r, T, config)
    return not preprocess.reprovacoes_da_classe_1(m, preprocess.criterios_da_classe_1(config))


def test_os_parametros_estao_no_config(config):
    b = config["audio"]["bordas"]
    assert b["distancia_maxima_do_pico_para_medir_de_novo_db"] == 18
    assert b["minimo_de_quadros_consecutivos_na_separacao"] == 8


# Fala inteira com ruído que muda de nível entre as pontas, perto do pico. Passa: a ponta
# ruidosa não é medida de novo contra o silêncio da outra.
@pytest.mark.parametrize("desnivel", [12, 16, 20])
@pytest.mark.parametrize("fim_s", [0.4, 1.0])
@pytest.mark.parametrize("ruido_alto", [-28, -24, -20])
def test_fala_inteira_com_ruido_mais_alto_no_fim_perto_do_pico_passa(
        config, desnivel, fim_s, ruido_alto):
    for semente in range(3):
        assert _passa(_inteira_com_ruido_que_muda(semente, desnivel, "fim", fim_s, ruido_alto),
                      config)


@pytest.mark.parametrize("desnivel", [12, 16, 20])
@pytest.mark.parametrize("ruido_alto", [-28, -24, -20])
def test_fala_inteira_com_ruido_mais_alto_no_comeco_perto_do_pico_passa(
        config, desnivel, ruido_alto):
    for semente in range(3):
        assert _passa(_inteira_com_ruido_que_muda(semente, desnivel, "inicio", 0.4, ruido_alto),
                      config)


def test_ruido_mais_alto_no_comeco_com_fim_longo_ainda_reprova(config):
    # Limite conhecido e declarado na validação: com 1 s de silêncio baixo no
    # fim, o piso cai nesse silêncio, e o ruído do começo, a menos de 30 dB do pico, conta como
    # som. A regra das pontas não age aqui (o começo inteiro já é "fala").
    assert not _passa(_inteira_com_ruido_que_muda(0, 12, "inicio", 1.0, -24), config)


# Fala cortada abrupta no começo com pouco silêncio no fim: reprova.
@pytest.mark.parametrize("dur", [2.0, 4.0, 8.0, 12.0])
@pytest.mark.parametrize("fim_s", [0.15, 0.25, 0.35])
@pytest.mark.parametrize("ruido_db", [-72, -60, -40])
def test_fala_cortada_abrupta_com_pouco_silencio_no_fim_reprova(config, dur, fim_s, ruido_db):
    for semente in range(8):
        assert not _passa(_cortada_abrupta(semente, dur, fim_s, ruido_db), config)


@pytest.mark.parametrize("caso", [(2.0, 0.6, 0.15, -60, 3), (2.0, 0.6, 0.25, -40, 3),
                                  (4.0, 0.6, 0.25, -60, 0), (12.0, 0.6, 0.15, -40, 3)])
def test_vogal_longa_cortada_com_pouco_silencio_no_fim_reprova(config, caso):
    assert not _passa(_vogal_cortada(caso[4], *caso[:4]), config)


def test_o_minimo_vale_tambem_no_percentil_10(config):
    # vogal de 2 s, cortada, 0,25 s de fim: no percentil 10 só quadros soltos passam do limiar
    r = _vogal_cortada(3, 2.0, 0.6, 0.25, -60)
    d = preprocess.folgas_contra_o_piso(r, T, 30, config["audio"]["bordas"])
    assert d["percentil_do_piso_usado"] != 10.0
    assert not _passa(r, config)


def test_um_quadro_de_pico_nao_separa_a_fala(config):
    # o caso da revisão: fala de 8 s cortada, 0,35 s de fim, ruído -72 dBFS; no percentil 5,
    # um só quadro passava do limiar
    r = _cortada_abrupta(6, 8.0, 0.35, -60)
    d = preprocess.folgas_contra_o_piso(r, T, 30, config["audio"]["bordas"])
    assert d["folga_inicio_s"] < 0.1
    assert not _passa(r, config)
    assert preprocess._maior_sequencia([True, False, True, True, True, False]) == 3
    assert preprocess._maior_sequencia([False, False]) == 0


@pytest.mark.parametrize("dur", [0.25, 0.3, 0.4])
def test_fala_inteira_curta_com_ruido_a_30_db_passa(config, dur):
    # o mínimo de quadros seguidos (0,256 s) cabe na fala mais curta que a classe 1 aceita
    for semente in range(4):
        assert _passa(_curta(semente, dur, -30), config)


# Os dois limites da ponta medida de novo (níveis por quadro em dB; pico -10 dB).
def test_a_ponta_do_fim_medida_de_novo_nunca_desce_abaixo_de_pico_menos_top_db(config):
    b = config["audio"]["bordas"]
    db = np.array([-70.0] * 8 + [-10.0] * 20 + [-25.0] * 6 + [-45.0] * 2)
    # o silêncio do fim (-25 dB) está a menos de 18 dB do pico e mais de 10 dB acima do do
    # começo: o fim é medido de novo com o limiar max(-70 + 10, -10 - 30) = -40 dB; os dois
    # quadros a -45 dB ficam fora da fala
    assert preprocess._conferir_as_duas_bordas(db, 8, 27, 10.0, -40.0, b, pico=-10.0) == (
        8, 33, "fim")


def test_a_ponta_do_comeco_medida_de_novo_nunca_desce_abaixo_de_pico_menos_top_db(config):
    b = config["audio"]["bordas"]
    db = np.array([-45.0] * 2 + [-25.0] * 6 + [-10.0] * 20 + [-70.0] * 8)
    assert preprocess._conferir_as_duas_bordas(db, 8, 27, 10.0, -40.0, b, pico=-10.0) == (
        2, 27, "inicio")


@pytest.mark.parametrize("lado", ["inicio", "fim"])
def test_sem_quadro_acima_do_limiar_novo_a_ponta_fica_onde_estava(lado):
    # com o desnível menor que a margem (parâmetros de teste), a ponta mais alta pode não ter
    # quadro acima do limiar novo: ela fica onde estava, não vai a 0
    b = {"quantil_do_silencio_da_borda": 75, "desnivel_maximo_entre_as_bordas_db": 2}
    alta, baixa = [-50.0] * 8, [-55.0] * 8
    db = np.array((alta + [-10.0] * 20 + baixa) if lado == "inicio" else
                  (baixa + [-10.0] * 20 + alta))
    assert preprocess._conferir_as_duas_bordas(db, 8, 27, 10.0, -40.0, b, pico=-10.0) == (
        8, 27, lado)


@pytest.mark.parametrize("silencio_alto, medida", [(-25.0, "inicio"), (-30.0, None)])
def test_so_a_ponta_a_menos_de_18_db_do_pico_e_medida_de_novo(config, silencio_alto, medida):
    b = config["audio"]["bordas"]
    db = np.array([silencio_alto] * 8 + [-10.0] * 20 + [-60.0] * 8)
    assert preprocess._conferir_as_duas_bordas(db, 8, 27, 10.0, -40.0, b, pico=-10.0)[2] == medida


def test_a_validacao_do_par9_tem_as_classes_do_texto_e_mede_os_limiares():
    # O texto da atualização datada diz o que a validação contém; o script tem de conter.
    sys.path.insert(0, str(RAIZ / "scripts"))
    import validacao_das_bordas as v
    familias = {"truncada_comeco_fraco", "truncada_abrupta", "truncada_abrupta_vogal_modulada",
                "inteira_comeco_fraco", "inteira_ruido_desigual", "inteira_rampa_do_microfone"}
    nomes = set(v.CLASSES)
    for f in familias:
        assert any(n.startswith(f + "_") for n in nomes), f
    # truncadas de 2 a 12 s, começo fraco de 0,1 a 0,3 s, 10 a 20 dB abaixo do pico
    for d in ("2.0s", "12.0s"):
        for q in ("0.1s", "0.3s"):
            for db in ("-10dB", "-20dB"):
                assert any(n.startswith("truncada_comeco_fraco_{}_{}_{}".format(d, q, db))
                           for n in nomes)
    assert {"longa_12s_inteira_0.30", "longa_15s_inteira_0.30",
            "longa_12s_truncada_inicio"} <= set(v.CASOS_LONGOS)
    config = carregar_config()
    lim = v.limiares_efetivos(config, 10.0, 10.0, repeticoes=2)
    assert set(lim) == set(v.SNRS_DOS_LIMIARES)
    for valores in lim.values():
        for ponta in ("inicio_s", "fim_s"):
            assert valores[ponta] in v.SILENCIOS_DOS_LIMIARES
            assert valores[ponta] >= 0.1   # nunca abaixo do mínimo de folga do campo 21


def test_sem_separacao_com_o_minimo_vale_o_limiar_relativo_ao_pico(config):
    # som de 0,08 s (menos que os quadros seguidos exigidos) com ruído 25 dB abaixo: nenhum
    # percentil separa; vale pico - top_db, a medida de referência
    import librosa
    rng = np.random.default_rng(1)
    t = np.arange(int(0.08 * T)) / T
    x = np.concatenate([np.zeros(int(0.5 * T)), 0.25 * np.sin(2 * np.pi * 200 * t),
                        np.zeros(int(0.5 * T))])
    r = (x + rng.standard_normal(x.size) * 0.25 / np.sqrt(2) * _g(-25)).astype(np.float32)
    d = preprocess.folgas_contra_o_piso(r, T, 30, config["audio"]["bordas"])
    pico = float(librosa.amplitude_to_db(_niveis_rms(r), ref=1.0, top_db=None).max())
    assert d["piso_separa_o_som"] is False
    assert d["limiar_das_bordas_db"] == pytest.approx(pico - 30)


def test_limiar_efetivo_exige_que_todos_os_silencios_maiores_passem(monkeypatch):
    # o limiar efetivo é o menor silêncio a partir do qual todos os da varredura passam: com
    # 0,10 s passando por acaso e 0,12 s reprovando, o limiar é 0,14 s
    sys.path.insert(0, str(RAIZ / "scripts"))
    import validacao_das_bordas as v
    monkeypatch.setattr(v, "montar", lambda rng, antes, depois, snr: (antes, depois))

    def folgas(par, taxa, top_db, bordas):
        antes, depois = par
        s = min(antes, depois)
        return {"folga_inicio_s": 0.0 if abs(s - 0.12) < 1e-9 else s,
                "folga_fim_s": 0.0 if abs(s - 0.12) < 1e-9 else s}
    monkeypatch.setattr(preprocess, "folgas_contra_o_piso", folgas)
    lim = v.limiares_efetivos(carregar_config(), 10.0, 10.0, repeticoes=1)
    assert all(x == {"inicio_s": 0.14, "fim_s": 0.14} for x in lim.values())


def test_a_saida_da_validacao_traz_os_limiares_efetivos(monkeypatch, tmp_path):
    sys.path.insert(0, str(RAIZ / "scripts"))
    import json
    import validacao_das_bordas as v
    monkeypatch.setattr(v, "rodar_sintetico", lambda *a, **k: {})
    saida = tmp_path / "validacao.json"
    assert v.main(["--repeticoes", "1", "--json", str(saida)]) == 0
    lim = json.loads(saida.read_text(encoding="utf-8"))["limiares_efetivos"]
    assert sorted(int(k) for k in lim) == sorted(v.SNRS_DOS_LIMIARES)
    assert all(x["inicio_s"] is not None and x["fim_s"] is not None for x in lim.values())
