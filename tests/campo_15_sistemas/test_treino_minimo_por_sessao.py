"""As gravações de treino por sessão no exportador (campo 20: a sessão de treino feita).

O exportador conta as gravações de treino válidas de cada frase em cada sessão de treino (1 e
2) e recusa o lote com gravação de treino sem sessão ou fora delas. A exigência de treino por
frase saiu das sensibilidades (campo 23), e com ela a coluna `treino_minimo`.

Dados sintéticos: validam o encanamento, não dizem nada sobre AFI.
"""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ / "tests") not in sys.path:
    sys.path.insert(0, str(RAIZ / "tests"))
sys.path.insert(0, str(RAIZ))

pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


def _an():
    spec = importlib.util.spec_from_file_location(
        "analise_do_estudo", RAIZ / "analise" / "analise_do_estudo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _lote_com_treino_da_frase(pessoa, frase, n_sessao_1, n_sessao_2):
    from tests.campo_15_sistemas.test_exportador_de_acertos import _lote
    lote, _ = _lote()
    lote["entradas"][pessoa] = [
        e for e in lote["entradas"][pessoa]
        if not (e["conjunto"] == "treino" and e["rotulo"] == frase)]
    lote["entradas"][pessoa] += [
        {"arquivo": "x{}_{}.wav".format(s, k), "sha256_audio": "x{}_{}".format(s, k),
         "rotulo": frase, "conjunto": "treino", "grupo": "afi", "sessao": s}
        for s, n in ((1, n_sessao_1), (2, n_sessao_2)) for k in range(n)]
    return lote


def _exportar(lote, tmp_path):
    from src import exportar_acertos
    caminho = exportar_acertos.gravar_acertos_csv(lote, {}, tmp_path)
    with open(caminho, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_a_exigencia_de_treino_saiu_das_chaves_e_do_acertos_csv():
    """Campo 23 (19 itens): a exigência de treino não é mais sensibilidade; nem a chave nem a
    coluna `treino_minimo` existem."""
    an = _an()
    with open(RAIZ / "analise" / "chaves.json", encoding="utf-8") as f:
        congeladas = json.load(f)
    for chave in ("treino_minimo_por_sessao_de_treino", "treino_minimo_por_frase"):
        assert chave not in congeladas and chave not in an.CHAVES
    from src import exportar_acertos
    assert "treino_minimo" not in exportar_acertos.COLUNAS


def test_gravacao_de_treino_sem_sessao_e_recusada_com_motivo(tmp_path):
    from src import exportar_acertos
    lote = _lote_com_treino_da_frase("ENG001", "frase_03", 2, 2)
    del lote["entradas"]["ENG001"][-1]["sessao"]
    with pytest.raises(ValueError, match="não traz a sessão"):
        exportar_acertos.gravar_acertos_csv(lote, {}, tmp_path)
    assert not (tmp_path / "acertos.csv").exists()


def test_gravacao_de_treino_fora_das_sessoes_de_treino_e_recusada(tmp_path):
    from src import exportar_acertos
    lote = _lote_com_treino_da_frase("ENG001", "frase_03", 2, 2)
    lote["entradas"]["ENG001"][-1]["sessao"] = 3
    with pytest.raises(ValueError, match="fora das sessões de treino"):
        exportar_acertos.gravar_acertos_csv(lote, {}, tmp_path)


def test_as_sessoes_de_treino_do_exportador_sao_as_do_config():
    from src import exportar_acertos
    with open(RAIZ / "config.yaml", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    sessoes = config["coleta"]["sessoes"]
    de_treino = tuple(s["numero"] for s in sessoes if s["conjunto"] == "treino")
    assert de_treino == exportar_acertos.SESSOES_DE_TREINO == (1, 2)


def test_as_identidades_do_lote_levam_a_sessao(monkeypatch, tmp_path):
    """O lote real leva a sessão de cada gravação para o exportador contar o
    treino por sessão."""
    from src import avaliacao_estudo, io_store
    wav = tmp_path / "exemplo_0001.wav"
    wav.write_bytes(b"x")
    wav.with_suffix(".json").write_text("{}")
    monkeypatch.setattr(io_store, "listar_exemplos", lambda config, pessoa: [
        {"caminho": wav, "rotulo": "a", "conjunto": "treino", "grupo": "afi",
         "sessao": 2}])
    ids = avaliacao_estudo._identidades_da_populacao({}, ["ENG001"])
    assert ids["ENG001"][0]["sessao"] == 2
