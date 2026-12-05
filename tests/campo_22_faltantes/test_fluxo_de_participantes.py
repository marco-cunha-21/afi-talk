"""O fluxo de participantes da análise: quem fez quais sessões e de onde saiu.

O pré-registro define o participante completo por hipótese (sessões 1, 2, 5 e 6
na hipótese 1; as seis na hipótese 2) e promete que quem não completa aparece no
fluxo, com as sessões feitas e o que elas o impedem de integrar. Estes testes
conferem que o bloco existe no JSON, que a completude segue essa definição, que
cada saída já registrada pelas análises aparece com o motivo, e que a falta do
arquivo de datas fica declarada em vez de virar "completo" ou "incompleto".
"""
import csv
import importlib.util
import json
from pathlib import Path

import pytest

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import config  # noqa: F401 (fixture)

RAIZ = Path(__file__).resolve().parents[2]


def _modulo(caminho, nome):
    spec = importlib.util.spec_from_file_location(nome, caminho)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def an():
    return _modulo(RAIZ / "analise" / "analise_do_estudo.py", "analise_do_estudo")


def _datas(tmp_path, sessoes_por_pessoa):
    with open(tmp_path / "datas_das_sessoes.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "sessao", "primeira_gravacao_em",
                                          "ultima_gravacao_em", "gravacoes",
                                          "gravacoes_sem_data"])
        w.writeheader()
        for pessoa, sessoes in sessoes_por_pessoa.items():
            for s in sessoes:
                w.writerow({"pessoa": pessoa, "sessao": s, "primeira_gravacao_em": "",
                            "ultima_gravacao_em": "", "gravacoes": 1,
                            "gravacoes_sem_data": 1})


LINHAS = [{"pessoa": p} for p in ("P001", "P002", "P004")]
GRUPOS = {"P001": "afi", "P002": "afi", "P004": "tipico"}


def test_completude_por_hipotese_e_saidas_com_motivo(an, tmp_path):
    _datas(tmp_path, {"P001": [1, 2, 3, 4, 5, 6], "P002": [1, 2, 5, 6],
                      "P003": [1, 2], "P004": [1, 2, 3, 4, 5]})
    r = an.fluxo_de_participantes(
        str(tmp_path), LINHAS, GRUPOS, {"P004": "nenhuma frase avaliável, fica fora"},
        {"h2": {"P002": "fora só da H2: sem índice"}})
    assert r["sessoes_disponiveis"] is True and r["motivo"] is None
    p = r["participantes"]
    assert sorted(p) == ["P001", "P002", "P003", "P004"]
    assert p["P001"]["completo"] == {"h1": True, "h2": True}
    assert p["P001"]["saiu_de"] == {}
    assert p["P002"]["completo"] == {"h1": True, "h2": False}
    assert p["P002"]["saiu_de"] == {"h2": "fora só da H2: sem índice"}
    # sem a sessão 6, não completa nenhuma das duas
    assert p["P004"]["completo"] == {"h1": False, "h2": False}
    assert p["P004"]["sessoes_feitas"] == [1, 2, 3, 4, 5]
    assert p["P004"]["saiu_de"] == {
        "analise_principal": "nenhuma frase avaliável, fica fora"}
    assert p["P004"]["grupo"] == "tipico"
    # quem gravou e não tem linha na tabela de acertos não some
    assert "acertos.csv" in p["P003"]["saiu_de"]["todas"]
    assert p["P003"]["completo"] == {"h1": False, "h2": False}
    assert r["definicao_de_completo"] == {"h1": [1, 2, 5, 6], "h2": [1, 2, 3, 4, 5, 6]}


def test_sem_o_arquivo_de_datas_a_completude_fica_indisponivel(an, tmp_path):
    r = an.fluxo_de_participantes(str(tmp_path), LINHAS, GRUPOS, {}, {})
    assert r["sessoes_disponiveis"] is False
    assert "datas_das_sessoes.csv ausente" in r["motivo"]
    for pessoa in ("P001", "P002", "P004"):
        assert r["participantes"][pessoa]["completo"] == {"h1": None, "h2": None}
        assert r["participantes"][pessoa]["sessoes_feitas"] is None


def test_a_analise_grava_o_fluxo_no_json_e_no_stdout(tmp_path):
    pane = _modulo(RAIZ / "tests" / "campo_22_faltantes" / "test_generico_indisponivel_por_pane.py",
                   "teste_da_pane_para_o_fluxo")
    alvo, j, saida = pane._analise_sem_o_generico_de_um_afi(tmp_path)
    fl = j["fluxo_de_participantes"]
    # o gerador sintético não grava as datas: fica declarado
    assert fl["sessoes_disponiveis"] is False
    assert alvo in fl["participantes"]
    saiu = fl["participantes"][alvo]["saiu_de"]
    assert saiu["grupo_tipico"] == j["grupo_tipico"]["fora"][alvo]
    # sem o Genérico o participante sai da hipótese 1, com o motivo
    assert saiu["h1"] == j["h1a"]["fora_e_por_que"][alvo]
    assert "h2" not in saiu
    json.dumps(fl)


def test_as_datas_alcancam_quem_parou_antes_do_teste(monkeypatch):
    """O lote só aceita quem tem as três condições; quem gravou só o treino fica
    fora dele e precisa chegar ao fluxo pelas datas das sessões."""
    from scripts import avaliar_estudo as cli
    from src import io_store

    pedido = {}

    def datas(config, pessoas):
        pedido["pessoas"] = list(pessoas)
        return []

    monkeypatch.setattr(io_store, "listar_participantes",
                        lambda c: ["ENG001", "P001", "P002", "P007"])
    monkeypatch.setattr(cli, "datas_das_sessoes", datas)
    assert cli._datas_das_sessoes_ou_nada({}, ["P001", "P002"]) == []
    assert pedido["pessoas"] == ["P001", "P002", "P007"]
    # lote só de engenharia não puxa participante real
    assert cli._datas_das_sessoes_ou_nada({}, ["ENG001"]) == []
    assert pedido["pessoas"] == ["ENG001"]


def test_quem_parou_com_banco_inconsistente_aparece_com_motivo(an, config, tmp_path):
    """Um envio interrompido deixa o áudio sem o rótulo. Quem está fora do lote só é lido
    pelas datas; o banco recusado vira uma linha com o motivo, e o fluxo lista a pessoa
    sem sessões e sem completude, em vez de ela sumir. Áudio sintético."""
    import numpy as np
    from scripts import avaliar_estudo as cli
    from src import exportar_acertos, io_store

    t = np.arange(int(1.2 * 16000)) / 16000
    fala = (0.3 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    for p in ("P001", "P007"):
        io_store.salvar_exemplo(config, p, fala, 16000, "me_ajuda", conjunto="treino",
                                grupo="afi", sessao=1, gravado_em="2026-10-05T10:00:00-03:00")
    wav = sorted((io_store.pasta_exemplos(config, "P007") / "P007").glob("exemplo_*.wav"))[0]
    wav.with_suffix(".json").unlink()

    datas = cli._datas_das_sessoes_ou_nada(config, ["P001"])
    ilegiveis = [d for d in datas if d["banco_ilegivel"]]
    assert [d["pessoa"] for d in ilegiveis] == ["P007"]
    assert "ValueError" in ilegiveis[0]["banco_ilegivel"]
    assert str(tmp_path) not in ilegiveis[0]["banco_ilegivel"]
    exportar_acertos.gravar_datas_das_sessoes_csv(datas, tmp_path)
    fl = an.fluxo_de_participantes(str(tmp_path), [{"pessoa": "P001"}], {"P001": "afi"}, {}, {})
    p7 = fl["participantes"]["P007"]
    assert p7["sessoes_feitas"] is None
    assert p7["completo"] == {"h1": None, "h2": None}
    assert "não pôde ser lido" in p7["saiu_de"]["todas"]
    assert fl["participantes"]["P001"]["sessoes_feitas"] == [1]
    # a contagem de sessões no mesmo dia ignora a linha sem sessão
    assert an.sessoes_no_mesmo_dia(str(tmp_path))["disponivel"] is True


def test_falha_ao_ler_as_datas_fica_nenhuma_e_nao_lista_vazia(monkeypatch, capsys):
    """Sem as datas, o `avaliacao.json` diz "não fornecidas"; uma lista vazia faria a
    análise ler que ninguém completou."""
    from scripts import avaliar_estudo as cli

    def quebra(config, pessoas):
        raise OSError("disco")

    monkeypatch.setattr(cli, "datas_das_sessoes", quebra)
    assert cli._datas_das_sessoes_ou_nada({}, ["ENG001"]) is None
    assert "datas das sessões não geradas" in capsys.readouterr().out
