"""Intervalo entre sessões consecutivas (campo 22: "the interval between sessions is
reported"). Sintético."""
import csv

import pytest

from apoio_do_programa import carregar as _carregar

COLUNAS = ["pessoa", "sessao", "primeira_gravacao_em", "ultima_gravacao_em",
           "gravacoes", "gravacoes_sem_data"]


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


def _sessao(pessoa, sessao, primeira, ultima):
    return {"pessoa": pessoa, "sessao": sessao, "primeira_gravacao_em": primeira,
            "ultima_gravacao_em": ultima, "gravacoes": 48,
            "gravacoes_sem_data": 0 if primeira else 48}


def _escrever(pasta, linhas):
    with open(pasta / "datas_das_sessoes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUNAS)
        w.writeheader()
        w.writerows(linhas)


def test_sem_o_arquivo_nao_calcula(an, tmp_path):
    r = an.intervalo_entre_sessoes(str(tmp_path))
    assert r["disponivel"] is False
    assert "datas_das_sessoes.csv" in r["motivo"]


def test_conta_do_fim_da_anterior_ao_comeco_da_seguinte(an, tmp_path):
    """A sessão 1 atravessa a meia-noite (começa dia 4, termina dia 5); a 2 começa dia 8.
    Contado do fim da anterior, são 3 dias; do começo, seriam 4."""
    _escrever(tmp_path, [
        _sessao("P001", 1, "2026-10-04T23:50:00-03:00", "2026-10-05T00:20:00-03:00"),
        _sessao("P001", 2, "2026-10-08T10:00:00-03:00", "2026-10-08T10:30:00-03:00"),
        _sessao("P001", 3, "2026-10-08T18:00:00-03:00", "2026-10-08T18:40:00-03:00"),
    ])
    r = an.intervalo_entre_sessoes(str(tmp_path))
    assert r["disponivel"] is True
    assert r["por_participante"]["P001"] == {
        "2": {"sessao_anterior": 1, "dias": 3},
        "3": {"sessao_anterior": 2, "dias": 0},
    }
    assert r["resumo"] == {"n": 2, "minimo": 0, "mediana": 1.5, "maximo": 3}


def test_sessao_que_falta_liga_a_anterior_feita(an, tmp_path):
    """Sem a sessão 3, o intervalo da 4 conta da 2, e o campo diz qual foi a anterior."""
    _escrever(tmp_path, [
        _sessao("P002", 2, "2026-10-01T09:00:00-03:00", "2026-10-01T09:30:00-03:00"),
        _sessao("P002", 4, "2026-10-11T09:00:00-03:00", "2026-10-11T09:30:00-03:00"),
    ])
    r = an.intervalo_entre_sessoes(str(tmp_path))
    assert r["por_participante"]["P002"] == {"4": {"sessao_anterior": 2, "dias": 10}}


def test_par_sem_data_fica_sem_intervalo_e_e_contado(an, tmp_path):
    _escrever(tmp_path, [
        _sessao("P003", 1, "", ""),
        _sessao("P003", 2, "2026-10-06T09:00:00-03:00", "2026-10-06T09:30:00-03:00"),
    ])
    r = an.intervalo_entre_sessoes(str(tmp_path))
    assert r["por_participante"]["P003"] == {"2": None}
    assert r["pares_de_sessoes_sem_data"] == 1
    assert r["resumo"] is None
