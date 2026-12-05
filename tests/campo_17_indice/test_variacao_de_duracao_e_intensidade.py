"""Variação de duração e de intensidade, descritivas, publicadas ao lado do STI.

Áudio sintético (senoides moduladas, ENG###, tmp_path); vale para o encanamento
e para a definição, não diz nada sobre fala apráxica.
"""
from __future__ import annotations

import copy
import csv
import json

import numpy as np
import pytest

from inconsistencia.variacao import (
    agregar_variacao,
    medidas_da_repeticao,
    variacao_da_frase,
)
from src.config import carregar_config
from conftest import lote_sintetico_sem_escolha_forcada, criterios_da_classe_1_que_nao_reprovam

TAXA = 16000


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    # Esta fixture exercita o encanamento, não os critérios (que têm testes próprios):
    # valores que não reprovam, como no conftest.
    criterios_da_classe_1_que_nao_reprovam(cfg)
    for chave in ("exemplos", "store", "resultados"):
        cfg["caminhos"][chave] = str(tmp_path / chave)
    return lote_sintetico_sem_escolha_forcada(cfg)


def _fala(duracao_s, amplitude, freq_env=3.0):
    t = np.arange(int(duracao_s * TAXA)) / TAXA
    env = 0.6 + 0.4 * np.sin(2 * np.pi * freq_env * t)
    return (amplitude * env * np.sin(2 * np.pi * 180 * t)).astype(np.float64)


def test_duracao_e_intensidade_de_valor_conhecido(config):
    reps = [_fala(1.0, 0.1), _fala(1.0, 0.2), _fala(2.5, 0.1)]
    v = variacao_da_frase(reps, config)
    assert v["duracoes_s"] == pytest.approx([1.0, 1.0, 2.5])
    ddof = int(config["inconsistencia"]["ddof"])
    dp = float(np.std([1.0, 1.0, 2.5], ddof=ddof))
    assert v["dp_duracao_s"] == pytest.approx(dp)
    assert v["cv_duracao"] == pytest.approx(dp / 1.5)
    # dobrar a amplitude = +6,02 dB
    niveis = v["intensidades_dbfs"]
    assert niveis[1] - niveis[0] == pytest.approx(20 * np.log10(2), abs=0.05)
    assert v["dp_intensidade_db"] == pytest.approx(
        float(np.std(niveis, ddof=ddof)))


def test_ganho_constante_do_aparelho_nao_muda_a_variacao(config):
    reps = [_fala(1.0, 0.05), _fala(1.3, 0.2), _fala(0.8, 0.1)]
    a = variacao_da_frase(reps, config)
    b = variacao_da_frase([3.0 * r for r in reps], config)
    assert b["dp_intensidade_db"] == pytest.approx(a["dp_intensidade_db"])
    assert b["cv_duracao"] == pytest.approx(a["cv_duracao"])
    assert b["intensidades_dbfs"][0] - a["intensidades_dbfs"][0] == pytest.approx(
        20 * np.log10(3.0))


def test_repeticoes_iguais_dao_variacao_zero_e_uma_so_e_recusada(config):
    r = _fala(1.0, 0.1)
    v = variacao_da_frase([r, r.copy()], config)
    assert v["cv_duracao"] == pytest.approx(0.0)
    assert v["dp_intensidade_db"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="2\\+"):
        variacao_da_frase([r], config)


def test_arquivo_e_medido_antes_da_normalizacao_de_volume(config, tmp_path):
    """O arquivo é medido antes de a padronização normalizar o pico; depois dela toda
    repetição sairia com o mesmo nível e a variação de intensidade seria
    zero por construção."""
    import soundfile as sf

    caminhos = []
    for i, amp in enumerate((0.05, 0.4)):
        p = tmp_path / "rep{}.wav".format(i)
        sf.write(str(p), _fala(1.0, amp).astype(np.float32), TAXA)
        caminhos.append(p)
    niveis = [medidas_da_repeticao(p, config)["intensidade_dbfs"] for p in caminhos]
    assert niveis[1] - niveis[0] == pytest.approx(20 * np.log10(8), abs=0.3)
    # a padronização padrão continua normalizando (nada mudou para o resto)
    from src.preprocess import preprocessar_arquivo
    assert float(np.abs(preprocessar_arquivo(caminhos[0], config)).max()) == \
        pytest.approx(1.0, abs=1e-6)


def test_agregacao_segue_o_metodo_do_sti(config):
    por_frase = {"a": {"cv_duracao": 0.1, "dp_intensidade_db": 1.0},
                 "b": {"cv_duracao": 0.2, "dp_intensidade_db": 2.0},
                 "c": {"cv_duracao": 0.9, "dp_intensidade_db": 9.0}}
    config["inconsistencia"]["agregacao"] = "mediana"
    ag = agregar_variacao(por_frase, config)
    assert ag["cv_duracao"] == pytest.approx(0.2)
    assert ag["dp_intensidade_db"] == pytest.approx(2.0)
    assert "descritivo" in ag["aviso"]
    config["inconsistencia"]["agregacao"] = "media"
    assert agregar_variacao(por_frase, config)["cv_duracao"] == pytest.approx(0.4)


def test_do_banco_a_saida_oficial_ao_lado_do_sti(config):
    from src import avaliacao_estudo, exportar_acertos
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    from apoio_do_banco import bloco_de_consistencia

    criterios_da_classe_1_que_nao_reprovam(config)
    for frase, freq in (("a", 3.0), ("b", 5.0)):
        bloco_de_consistencia(
            config, "ENG001", frase,
            [_fala(dur, amp, freq).astype(np.float32)
             for dur, amp in ((1.0, 0.1), (1.4, 0.3)) * 3], grupo="engenharia")
    variacao, ausente = exportar_acertos.variacao_do_banco(
        config, ["ENG001", "ENG002"])
    assert set(variacao) == {"ENG001"}
    assert "ENG002" in ausente["ENG002"]  # não some: fica com o motivo
    assert variacao["ENG001"]["por_frase"]["a"]["cv_duracao"] > 0.1

    lote = _lote()
    lote["registros"][0]["participante"] = "ENG001"
    lote["participantes"] = ["ENG001"]
    lote["entradas"] = {"ENG001": lote["entradas"].pop("P001")}
    sti = {"ENG001": {"a": 0.5, "b": 0.7}}
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(
        config, lote, sti=sti, variacao=variacao, variacao_ausente=ausente)
    pasta = saidas["resultados"]
    with open(pasta / "variacao_ao_lado_do_sti.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    assert [(l["pessoa"], l["frase"], l["sti"]) for l in linhas] == [
        ("ENG001", "a", "0.5"), ("ENG001", "b", "0.7")]
    doc = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    decl = doc["metadados"]["variacao_de_duracao_e_intensidade"]
    assert decl["arquivo"] == "variacao_ao_lado_do_sti.csv"
    assert "ENG001" in decl["por_participante"]


def test_sem_variacao_a_saida_declara_por_que(config):
    from src import avaliacao_estudo
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    saidas = avaliacao_estudo.gravar_avaliacao_oficial(config, _lote())
    pasta = saidas["resultados"]
    assert not (pasta / "variacao_ao_lado_do_sti.csv").exists()
    doc = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    assert "P001" in doc["metadados"]["variacao_de_duracao_e_intensidade"]["variacao_ausente"]
