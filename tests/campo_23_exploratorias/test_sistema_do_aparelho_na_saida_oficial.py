"""A saída oficial leva a classe do sistema do aparelho até a análise.

`gravar_avaliacao_oficial` grava `sistema_do_aparelho_por_gravacao.csv` para
os participantes do lote e declara o arquivo no `avaliacao.json`; sem banco
legível, declara o motivo e não grava o arquivo. A identificação bruta do
navegador não sai.

Dados sintéticos (senoides): validam engenharia, não dizem nada sobre aparelho.
"""
import csv
import json

import pytest

from src import avaliacao_estudo, exportar_acertos
from src.io_store import salvar_exemplo

from tests.campo_15_sistemas.test_avaliacao_estudo import _lote
from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import TAXA, _fala, config  # noqa: F401
from tests.campo_23_exploratorias.test_sistema_do_aparelho import UA_ANDROID, UA_IPHONE_SAFARI, _condicoes

pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


def _ler(pasta):
    with open(pasta / exportar_acertos.ARQUIVO_DO_SISTEMA, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_saida_oficial_grava_e_declara_o_sistema_de_cada_gravacao(config):
    salvar_exemplo(config, "P001", _fala(3.0), TAXA, "agua", conjunto="treino",
                   grupo="afi", sessao=1, condicoes=_condicoes(UA_IPHONE_SAFARI))
    salvar_exemplo(config, "P001", _fala(3.0, 0.3), TAXA, "agua", conjunto="treino",
                   grupo="afi", sessao=2, condicoes=_condicoes(UA_ANDROID))
    pasta = avaliacao_estudo.gravar_avaliacao_oficial(config, _lote())["resultados"]

    linhas = _ler(pasta)
    assert sorted(l["sistema"] for l in linhas) == ["android", "ios"]
    assert {l["pessoa"] for l in linhas} == {"P001"}
    bruto = (pasta / exportar_acertos.ARQUIVO_DO_SISTEMA).read_text(encoding="utf-8")
    assert "Mozilla" not in bruto and "iPhone OS" not in bruto and ".wav" not in bruto

    declarado = json.loads((pasta / "avaliacao.json").read_text(
        encoding="utf-8"))["metadados"]["sistema_do_aparelho"]
    assert declarado["arquivo"] == exportar_acertos.ARQUIVO_DO_SISTEMA
    assert declarado["linhas"] == 2


def test_banco_que_falha_declara_o_motivo_sem_gravar_o_arquivo(config, monkeypatch):
    def falha(config, pessoas):
        raise OSError("caminho que não pode sair na declaração")

    monkeypatch.setattr(exportar_acertos, "sistema_do_aparelho_por_gravacao", falha)
    pasta = avaliacao_estudo.gravar_avaliacao_oficial(config, _lote())["resultados"]

    assert not (pasta / exportar_acertos.ARQUIVO_DO_SISTEMA).exists()
    declarado = json.loads((pasta / "avaliacao.json").read_text(
        encoding="utf-8"))["metadados"]["sistema_do_aparelho"]
    assert declarado["arquivo"] is None
    assert "OSError" in declarado["motivo"]
    assert "caminho" not in declarado["motivo"]
