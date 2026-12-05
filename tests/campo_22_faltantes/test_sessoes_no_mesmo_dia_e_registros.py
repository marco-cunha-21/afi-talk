"""Contagem de sessões abertas no mesmo dia da anterior (campo 22) e os registros do banco
que a alimentam. Sintético."""
import csv
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
from apoio_do_programa import carregar as _carregar  # noqa: E402


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


@pytest.fixture(scope="module")
def ger():
    return _carregar("gerar_dados_sinteticos")


def _escrever(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


# sessões no mesmo dia
def test_sessoes_no_mesmo_dia_conta_e_declara(an, tmp_path):
    assert an.sessoes_no_mesmo_dia(str(tmp_path))["disponivel"] is False
    _escrever(tmp_path / "datas_das_sessoes.csv",
              ["pessoa", "sessao", "primeira_gravacao_em", "ultima_gravacao_em",
               "gravacoes", "gravacoes_sem_data"],
              [{"pessoa": "P001", "sessao": 1, "primeira_gravacao_em": "2026-10-05T10:00:00-03:00",
                "ultima_gravacao_em": "2026-10-05T10:20:00-03:00", "gravacoes": 48, "gravacoes_sem_data": 0},
               {"pessoa": "P001", "sessao": 2, "primeira_gravacao_em": "2026-10-05T18:00:00-03:00",
                "ultima_gravacao_em": "2026-10-05T18:30:00-03:00", "gravacoes": 48, "gravacoes_sem_data": 0},
               {"pessoa": "P001", "sessao": 3, "primeira_gravacao_em": "2026-10-07T09:00:00-03:00",
                "ultima_gravacao_em": "2026-10-07T09:40:00-03:00", "gravacoes": 96, "gravacoes_sem_data": 0},
               {"pessoa": "P002", "sessao": 1, "primeira_gravacao_em": "",
                "ultima_gravacao_em": "", "gravacoes": 48, "gravacoes_sem_data": 48},
               {"pessoa": "P002", "sessao": 2, "primeira_gravacao_em": "2026-10-06T09:00:00-03:00",
                "ultima_gravacao_em": "2026-10-06T09:30:00-03:00", "gravacoes": 48, "gravacoes_sem_data": 0}])
    r = an.sessoes_no_mesmo_dia(str(tmp_path))
    assert r["disponivel"] and r["total"] == 1
    assert r["por_participante"] == {"P001": [2]}
    assert r["pares_de_sessoes_sem_data"] == 1


def test_mesmo_dia_compara_com_o_fim_da_anterior(an, tmp_path):
    """Sessão que atravessa a meia-noite: termina no dia seguinte; a próxima, aberta nesse
    dia, conta (o início da anterior é de outro dia)."""
    _escrever(tmp_path / "datas_das_sessoes.csv",
              ["pessoa", "sessao", "primeira_gravacao_em", "ultima_gravacao_em",
               "gravacoes", "gravacoes_sem_data"],
              [{"pessoa": "P001", "sessao": 1, "primeira_gravacao_em": "2026-10-04T23:50:00-03:00",
                "ultima_gravacao_em": "2026-10-05T00:20:00-03:00", "gravacoes": 48, "gravacoes_sem_data": 0},
               {"pessoa": "P001", "sessao": 2, "primeira_gravacao_em": "2026-10-05T19:00:00-03:00",
                "ultima_gravacao_em": "2026-10-05T19:30:00-03:00", "gravacoes": 48, "gravacoes_sem_data": 0}])
    assert an.sessoes_no_mesmo_dia(str(tmp_path))["por_participante"] == {"P001": [2]}


def test_datas_das_sessoes_do_banco(monkeypatch):
    from src import exportar_acertos, io_store
    exemplos = [{"sessao": 1, "gravado_em": "2026-10-05T10:05:00-03:00"},
                {"sessao": 1, "gravado_em": "2026-10-05T10:00:00-03:00"},
                {"sessao": 1, "gravado_em": None, "sessao_inicio": None},
                {"sessao": 2, "gravado_em": "2026-10-06T09:00:00-03:00"}]
    monkeypatch.setattr(io_store, "listar_exemplos", lambda c, p: exemplos)
    r = exportar_acertos.datas_das_sessoes({}, ["P001"])
    assert r[0]["primeira_gravacao_em"] == "2026-10-05T10:00:00-03:00"
    assert r[0]["ultima_gravacao_em"] == "2026-10-05T10:05:00-03:00"
    assert r[0]["gravacoes"] == 3 and r[0]["gravacoes_sem_data"] == 1
    assert r[1]["sessao"] == 2


