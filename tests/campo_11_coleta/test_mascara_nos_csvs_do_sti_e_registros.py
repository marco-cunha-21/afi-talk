"""Máscara de rótulo livre nos CSVs do STI, ordem do CLI e registros JSONL.

- O rótulo livre de P### (ex.: um nome próprio) não sai cru em
  `variacao_ao_lado_do_sti.csv`; é a mesma máscara usada nas demais saídas.
- STI e variação rodam antes do lote no CLI; uma falha deles não deixa a vez
  do teste anotada sem resultado.
- Linha JSON válida que não é objeto nos registros JSONL não derruba com
  AttributeError.
- Auditoria protegida do mesmo segundo UTC já existente não pendura
  `gravar_avaliacao_oficial` num ciclo sem fim.

Áudio sintético, caminhos temporários, AFI_DADOS temporário.
"""
from __future__ import annotations

import csv
import json
import threading

import pytest

from src import avaliacao_estudo, exportar_acertos, io_store
from src.registro_de_integridade import pasta_do_registro

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import config  # noqa: F401

LIVRE = "Fulana de Tal"
FP = "[fora do padrão]"


def _lote():
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote as lote

    return lote()


def _csv(pasta, nome):
    with open(pasta / nome, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _medida(n):
    return {"n_repeticoes": n, "cv_duracao": 0.1, "dp_duracao_s": 0.01,
            "dp_intensidade_db": 0.5}


# ---------------------------------------------------------------- máscara de rótulo livre


def test_variacao_mascara_rotulo_livre_e_casa_o_sti_pela_frase_original(config):  # noqa: F811
    variacao = {"P001": {"participante": {"n_frases": 2},
                         "por_frase": {"a": _medida(3), LIVRE: _medida(2)}}}
    sti = {"P001": {"a": 0.25, LIVRE: 0.75}}
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(
        config, _lote(), sti=sti, variacao=variacao, variacao_ausente={})
    texto = (saidas["resultados"] / "variacao_ao_lado_do_sti.csv").read_text(encoding="utf-8")
    assert LIVRE not in texto
    linhas = {l["frase"]: l for l in _csv(saidas["resultados"], "variacao_ao_lado_do_sti.csv")}
    assert set(linhas) == {"a", FP}
    # o STI da linha mascarada é o da frase original, não um vazio nem o de outra
    assert float(linhas["a"]["sti"]) == 0.25
    assert float(linhas[FP]["sti"]) == 0.75
    # o dicionário em memória não muda
    assert LIVRE in variacao["P001"]["por_frase"]


# ---------------------------------------------------------------- ordem do CLI


def test_falha_do_sti_no_cli_nao_deixa_o_lote_anotado(monkeypatch, config):  # noqa: F811
    import scripts.avaliar_estudo as cli

    chamadas = []
    monkeypatch.setattr(cli, "_git", lambda *a: "")
    monkeypatch.setattr(cli, "carregar_config", lambda caminho: config)
    monkeypatch.setattr(cli, "_conferir_divisao_registrada", lambda c, p: None)
    monkeypatch.setattr(cli, "criar_transcritor", lambda cfg: None)

    def _sti(cfg, pessoas):
        chamadas.append("sti")
        raise PermissionError("store/integridade sem escrita")

    def _lote_do_cli(*a, **k):
        chamadas.append("lote")
        raise AssertionError("o lote (que anota a vez do teste) rodou antes do STI")

    monkeypatch.setattr(cli, "sti_do_banco", _sti)
    monkeypatch.setattr(cli, "avaliar_estudo_em_lote", _lote_do_cli)
    with pytest.raises(PermissionError):
        cli.main(["P001"])
    assert chamadas == ["sti"]


def test_falha_da_variacao_no_cli_nao_deixa_o_lote_anotado(monkeypatch, config):  # noqa: F811
    import scripts.avaliar_estudo as cli

    chamadas = []
    monkeypatch.setattr(cli, "_git", lambda *a: "")
    monkeypatch.setattr(cli, "carregar_config", lambda caminho: config)
    monkeypatch.setattr(cli, "_conferir_divisao_registrada", lambda c, p: None)
    monkeypatch.setattr(cli, "criar_transcritor", lambda cfg: None)
    monkeypatch.setattr(cli, "sti_do_banco", lambda cfg, p: ({}, {}))

    def _variacao(cfg, pessoas):
        chamadas.append("variacao")
        raise AttributeError("linha estranha no registro")

    monkeypatch.setattr(cli, "variacao_do_banco", _variacao)
    monkeypatch.setattr(cli, "avaliar_estudo_em_lote",
                        lambda *a, **k: chamadas.append("lote"))
    with pytest.raises(AttributeError):
        cli.main(["P001"])
    assert chamadas == ["variacao"]


# ---------------------------------------------------------------- JSONL com linha que não é objeto


@pytest.mark.parametrize("estranha", ["[]", "[1, 2]", '"x"', "null", "3"])
def test_registro_de_ausencias_com_linha_que_nao_e_objeto(config, estranha):  # noqa: F811
    caminho = exportar_acertos.caminho_do_registro_de_ausencias(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(estranha + "\n", encoding="utf-8")
    exportar_acertos._registrar_ausencia(config, "P001", "sti", "motivo", ValueError("x"))
    linhas = caminho.read_text(encoding="utf-8").splitlines()
    assert linhas[0] == estranha
    assert json.loads(linhas[1])["pessoa"] == "P001"


@pytest.mark.parametrize("estranha", ["[]", '"x"', "null", "3"])
def test_registro_de_exclusoes_com_linha_que_nao_e_objeto(config, estranha):  # noqa: F811
    caminho = io_store.caminho_do_registro_de_exclusoes(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(estranha + "\n", encoding="utf-8")
    io_store._registrar_exclusao_na_leitura(config, "P001", "exemplo_0001.wav",
                                            "não abre", ValueError("x"))
    linhas = caminho.read_text(encoding="utf-8").splitlines()
    assert json.loads(linhas[1])["arquivo"] == "exemplo_0001.wav"


@pytest.mark.parametrize("estranha", ["[]", '"x"', "null", "3"])
def test_registro_da_ingestao_com_linha_que_nao_e_objeto_recusa(config, estranha):  # noqa: F811
    caminho = pasta_do_registro(config) / avaliacao_estudo._NOME_DO_REGISTRO_DE_INGESTAO
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(estranha + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="não é um objeto JSON"):
        avaliacao_estudo._reprovadas_na_ingestao(config, "P001", classes=["a"])


# ---------------------------------------------------------------- auditoria do mesmo segundo


def test_auditoria_do_mesmo_segundo_nao_pendura(monkeypatch, config):  # noqa: F811
    from datetime import datetime, timezone

    fixo = datetime(2026, 9, 28, 3, 30, 0, tzinfo=timezone.utc)

    class _Relogio(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixo

    monkeypatch.setattr(avaliacao_estudo, "datetime", _Relogio)
    nome = fixo.strftime("%Y-%m-%d_%H-%M-%S_UTC") + "_avaliacao_oficial"
    protegida = io_store.pasta_store(config) / "transcricoes"
    protegida.mkdir(parents=True, exist_ok=True)
    (protegida / (nome + ".json")).write_text("{}", encoding="utf-8")

    saida = {}

    def _rodar():
        saida["r"] = avaliacao_estudo.gravar_avaliacao_oficial(config, _lote())

    fio = threading.Thread(target=_rodar, daemon=True)
    fio.start()
    fio.join(timeout=60)
    assert not fio.is_alive(), "gravar_avaliacao_oficial pendurou no nome da saída"
    assert saida["r"]["resultados"].name == nome + "_1"
    assert (protegida / (nome + "_1.json")).exists()
    # a auditoria que já existia não foi sobrescrita
    assert (protegida / (nome + ".json")).read_text(encoding="utf-8") == "{}"
