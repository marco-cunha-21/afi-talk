"""Campos 20 e 24: uma parada da análise (erro fora da lista dos motivos registrados, ou outra
recusa com código 3) acontece antes de qualquer resultado ser gravado ou mostrado. Depois dela a
correção é registrada numa atualização datada e a análise roda de novo; para isso, a execução que
parou não pode ter deixado JSON nem figura. A parada é injetada em cada etapa do cálculo, até a
última antes da gravação (o resumo na tela). Dados sintéticos.
"""
import subprocess
import sys
from pathlib import Path

import pytest

from apoio_do_programa import carregar
from insumos_da_avaliacao import gravar_insumos

A = carregar("analise_do_estudo")
P = sys.modules["estudo.principal"]
L = sys.modules["estudo.leitura"]
GERADOR = Path(__file__).resolve().parents[2] / "scripts" / "gerar_dados_sinteticos.py"


@pytest.fixture(scope="module")
def banco(tmp_path_factory):
    d = tmp_path_factory.mktemp("banco")
    subprocess.run([sys.executable, str(GERADOR), str(d), "--cenario", "homogeneo"],
                   check=True, capture_output=True, timeout=300)
    return gravar_insumos(d)


@pytest.fixture()
def com_figura(monkeypatch):
    """O item 13 disponível, com figuras que só registram o arquivo gravado."""
    monkeypatch.setattr(P, "inteligibilidade_e_ganho", lambda *a, **k: {"disponivel": True})

    def figura(bloco, caminho, sistemas=None):
        with open(caminho, "wb") as f:
            f.write(b"\x89PNG\r\n")
        return caminho
    monkeypatch.setattr(P, "figura_inteligibilidade_e_ganho", figura)


def _rodar(banco, saida, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["x", str(banco), str(saida), "--modo", "em_verificacao"])
    return A.main()


def _parar(*_a, **_k):
    raise A.ErroForaDosMotivosRegistrados("1b", RuntimeError("erro injetado"))


ETAPAS = [
    (P, "h1b_na_analise"),
    (P, "h1c_na_analise"),
    (P, "comparacao_secundaria_large_v3"),
    (P, "sensibilidades_da_h1"),
    (P, "servico_plataforma_e_local"),
    (P, "fluxo_de_participantes"),
    (L, "medidas_da_pagina_ao_lado"),
    (P, "sistema_do_aparelho_por_participante"),
    (P, "imprimir_resumo"),
]


def test_sem_parada_grava_o_json_e_as_duas_figuras(banco, tmp_path, monkeypatch, com_figura):
    saida = tmp_path / "saida" / "r.json"
    saida.parent.mkdir()
    assert _rodar(banco, saida, monkeypatch) == 0
    assert sorted(p.name for p in saida.parent.iterdir()) == [
        "r.json", "r_inteligibilidade.png", "r_inteligibilidade_sem_cor.png"]


@pytest.mark.parametrize("modulo, nome", ETAPAS, ids=[n for _m, n in ETAPAS])
def test_a_parada_nao_deixa_resultado_gravado(banco, tmp_path, monkeypatch, capsys, com_figura,
                                              modulo, nome):
    monkeypatch.setattr(modulo, nome, _parar)
    saida = tmp_path / "saida" / "r.json"
    saida.parent.mkdir()
    assert _rodar(banco, saida, monkeypatch) == 3
    assert list(saida.parent.iterdir()) == []
    capturado = capsys.readouterr()
    assert "erro injetado" in capturado.err
    assert "hipótese 1:" not in capturado.out and "JSON:" not in capturado.out


def test_a_recusa_de_conteudo_tambem_nao_grava(banco, tmp_path, monkeypatch, com_figura):
    """Uma recusa com mensagem (`SystemExit` com texto) no fim do cálculo sai com 3 e sem
    arquivo, como o erro fora da lista."""
    def recusa(*_a, **_k):
        raise SystemExit("recusa injetada")
    monkeypatch.setattr(P, "imprimir_resumo", recusa)
    saida = tmp_path / "saida" / "r.json"
    saida.parent.mkdir()
    assert _rodar(banco, saida, monkeypatch) == 3
    assert list(saida.parent.iterdir()) == []
