"""A variação do banco na CLI oficial.

`scripts/avaliar_estudo.py` pede a variação ao banco (`variacao_do_banco`) para a
mesma população e a entrega a `gravar_avaliacao_oficial`. Sem `variacao=`, a saída
oficial declararia a variação como "não fornecida" para todos.

Áudio sintético (senoides moduladas, ENG###, tmp_path); prova o encanamento,
não diz nada sobre fala apráxica.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scripts import avaliar_estudo as cli_avaliar
from tests.campo_17_indice.test_variacao_de_duracao_e_intensidade import TAXA, _fala, config  # noqa: F401 (fixture)


def _cli_com_falsos(monkeypatch, cfg, lote, observado):
    monkeypatch.setattr(cli_avaliar, "_git", lambda *_a: "")
    monkeypatch.setattr(cli_avaliar, "carregar_config", lambda _c: cfg)
    monkeypatch.setattr(cli_avaliar, "criar_transcritor", lambda _c: object())
    monkeypatch.setattr(cli_avaliar, "_conferir_divisao_registrada", lambda c, p: None)
    monkeypatch.setattr(cli_avaliar, "_metadados_do_ambiente",
                        lambda: {"git_commit": "abc123"})
    # os executores do campo 22 têm teste próprio (test_escrita_contra_leitura)
    monkeypatch.setattr(cli_avaliar, "_sistemas_do_campo_22", lambda c, t, p: {})
    monkeypatch.setattr(cli_avaliar, "avaliar_estudo_em_lote",
                        lambda c, p, transcritor=None, pontuador_forcado=None,
                        sistemas_do_whisper=None: lote)
    monkeypatch.setattr(cli_avaliar, "sti_do_banco",
                        lambda c, p: ({"ENG001": {"a": 0.5, "b": 0.7}}, {}))


def test_cli_pede_variacao_para_a_mesma_populacao_e_entrega_ao_gravador(
        monkeypatch, tmp_path, config):
    observado = {}
    _cli_com_falsos(monkeypatch, config, {"esquema": "x"}, observado)

    def variacao_do_banco(c, participantes):
        observado["variacao_pedida_para"] = list(participantes)
        return {"P001": {"por_frase": {}, "participante": {}}}, {"P002": "ValueError: x"}

    def gravar(c, lote, metadados=None, sti=None, sti_ausente=None,
               variacao=None, variacao_ausente=None, datas_das_sessoes=None,
               inteligibilidade_no_treino=None,
               entradas_da_h2=None):
        observado.update(variacao=variacao, variacao_ausente=variacao_ausente)
        return {"resultados": tmp_path, "auditoria_protegida": tmp_path / "a.json"}

    monkeypatch.setattr(cli_avaliar, "variacao_do_banco", variacao_do_banco)
    monkeypatch.setattr(cli_avaliar, "gravar_avaliacao_oficial", gravar)
    assert cli_avaliar.main(["P001", "P002"]) == 0
    assert observado["variacao_pedida_para"] == ["P001", "P002"]
    assert observado["variacao"] == {"P001": {"por_frase": {}, "participante": {}}}
    assert observado["variacao_ausente"] == {"P002": "ValueError: x"}


def test_cli_de_ponta_a_ponta_nao_declara_variacao_nao_fornecida(
        monkeypatch, config, capsys):
    """Banco sintético real + gravador real: o CSV sai e a declaração tem origem."""
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    from apoio_do_banco import bloco_de_consistencia
    from conftest import criterios_da_classe_1_que_nao_reprovam

    criterios_da_classe_1_que_nao_reprovam(config)
    for frase, freq in (("a", 3.0), ("b", 5.0)):
        bloco_de_consistencia(
            config, "ENG001", frase,
            [_fala(dur, amp, freq).astype(np.float32)
             for dur, amp in ((1.0, 0.1), (1.4, 0.3)) * 3], grupo="engenharia")
    lote = _lote()
    lote["registros"][0]["participante"] = "ENG001"
    lote["participantes"] = ["ENG001"]
    lote["entradas"] = {"ENG001": lote["entradas"].pop("P001")}   # a entrada segue o participante renomeado
    _cli_com_falsos(monkeypatch, config, lote, {})
    monkeypatch.setattr(cli_avaliar, "inteligibilidade_no_treino", lambda c, p, t: "não pedida")

    assert cli_avaliar.main(["ENG001"]) == 0
    base = Path(config["caminhos"]["resultados"])
    pastas = [p for p in base.iterdir() if p.is_dir()]
    assert len(pastas) == 1, pastas
    pasta = pastas[0]
    doc = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    decl = doc["metadados"]["variacao_de_duracao_e_intensidade"]
    assert decl["arquivo"] == "variacao_ao_lado_do_sti.csv"
    assert decl["origem"] is not None
    assert "ENG001" in decl["por_participante"]
    assert "não fornecida" not in json.dumps(decl, ensure_ascii=False)
    with open(pasta / "variacao_ao_lado_do_sti.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    assert [(l["pessoa"], l["frase"], l["sti"]) for l in linhas] == [
        ("ENG001", "a", "0.5"), ("ENG001", "b", "0.7")]
    assert "Sem variação para" not in capsys.readouterr().out


def test_cli_de_ponta_a_ponta_grava_a_inteligibilidade_com_motivo(monkeypatch, config):
    """Banco só com consistência: a medida de inteligibilidade sai com o motivo, e o
    transcritor (um objeto sem `transcrever`) não é chamado."""
    from src.inteligibilidade import MOTIVO_SEM_GRAVACAO
    from src.io_store import salvar_exemplo
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    for frase, freq in (("a", 3.0), ("b", 5.0)):
        salvar_exemplo(config, "ENG001", _fala(1.0, 0.1, freq).astype(np.float32),
                       TAXA, frase, conjunto="consistencia", grupo="engenharia", sessao=1)
    lote = _lote()
    lote["registros"][0]["participante"] = "ENG001"
    lote["participantes"] = ["ENG001"]
    lote["entradas"] = {"ENG001": lote["entradas"].pop("P001")}
    _cli_com_falsos(monkeypatch, config, lote, {})

    assert cli_avaliar.main(["ENG001"]) == 0
    pasta = [p for p in Path(config["caminhos"]["resultados"]).iterdir() if p.is_dir()][0]
    doc = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    decl = doc["metadados"]["inteligibilidade_no_treino"]
    assert decl["arquivo"] == "inteligibilidade_no_treino.csv" and decl["linhas"] == 1
    with open(pasta / "inteligibilidade_no_treino.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    assert [(l["pessoa"], l["motivo"]) for l in linhas] == [("ENG001", MOTIVO_SEM_GRAVACAO)]
    # o sha256 declarado é o do arquivo gravado, para a análise conferir
    import hashlib
    assert decl["sha256"] == hashlib.sha256(
        (pasta / "inteligibilidade_no_treino.csv").read_bytes()).hexdigest()
