"""Campo 16: medidas da página por participante, ao lado do ganho.

A fração das posições de treino gravadas de novo, a distribuição do intervalo entre o fim da
frase-modelo e o começo da gravação (`intervalo_modelo_gravacao_ms`, que a página envia) e a
ajuda além da frase-modelo respondida uma vez por sessão (campo 11). O exportador lê os
sidecars do banco (`src/medidas_da_pagina.py`); a análise põe o arquivo ao lado do ganho
(`estudo/leitura.py:medidas_da_pagina_ao_lado`). Senoides sintéticas, P001, tmp_path.
"""
import csv

import pytest

from apoio_do_banco import config, seno  # noqa: F401
from apoio_do_programa import carregar
from src import io_store, medidas_da_pagina as M

A = carregar("analise_do_estudo")

# sessões seguidas no mesmo instante: o aviso de sessão nova logo depois da anterior
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


def _gravar(cfg, sessao, conjunto, tentativas, intervalo, ajuda):
    condicoes = {"dispositivo": "celular", "ambiente": "quarto", "posicao": "mesa"}
    if tentativas is not None:
        condicoes["tentativas"] = tentativas
    # a ajuda nas condições da gravação (página de antes do relato) não conta mais
    if ajuda is not None:
        condicoes["ajuda_alem_do_modelo"] = "sim"
    io_store.salvar_exemplo(
        cfg, "P001", seno(440.0), 16000, "a", conjunto, grupo="afi", sessao=sessao,
        condicoes=condicoes,
        medidas_da_pagina={"intervalo_modelo_gravacao_ms": intervalo})


@pytest.fixture()
def banco(config):  # noqa: F811
    # sessão 1: 4 posições, 1 regravada; sessão 2: 3 com contagem (2 regravadas) e 1 sem
    for t, i in ((1, 800), (2, 900), (1, 1000), (1, 1100)):
        _gravar(config, 1, "treino", t, i, "nao")
    for t, i, ajuda in ((3, 700, "sim"), (1, None, "nao"), (2, 1200, "nao"),
                        (None, 950, "nao")):
        _gravar(config, 2, "treino", t, i, ajuda)
    # sessão 3: sem relato; não entra na fração de treino
    _gravar(config, 3, "consistencia", 4, 600, None)
    # o relato da sessão (campo 16), como a ingestão o guarda: sessão 1 "nao", sessão 2 "sim"
    for sessao, resposta in ((1, "nao"), (2, "sim"), (2, "nao")):
        io_store.anotar_relato_da_sessao(config, "P001", {
            "pessoa": "P001", "sessao": sessao, "tipo": "relato_da_sessao",
            "ajuda_alem_do_modelo": resposta, "recebido_em": None})
    return config


def test_exportador(banco):
    [linha] = M.medidas_por_participante(banco, ["P001"])
    assert linha["posicoes_de_treino"] == 7
    assert linha["posicoes_de_treino_regravadas"] == 3
    assert linha["fracao_de_posicoes_de_treino_regravadas"] == "0.4286"
    assert linha["posicoes_de_treino_sem_contagem"] == 1
    # intervalos: 800 900 1000 1100 700 1200 950 600 (um sem medida)
    assert linha["intervalo_modelo_gravacao_n"] == 8
    assert linha["intervalo_modelo_gravacao_sem_medida"] == 1
    assert (linha["intervalo_modelo_gravacao_min_ms"],
            linha["intervalo_modelo_gravacao_mediana_ms"],
            linha["intervalo_modelo_gravacao_max_ms"]) == ("600.0", "925.0", "1200.0")
    assert (linha["intervalo_modelo_gravacao_p25_ms"],
            linha["intervalo_modelo_gravacao_p75_ms"]) == ("775.0", "1025.0")
    assert (linha["sessoes_com_ajuda"], linha["sessoes_sem_ajuda"],
            linha["sessoes_sem_resposta_da_ajuda"]) == (1, 1, 1)


def test_da_avaliacao_a_analise(banco, tmp_path):
    M.gravar_csv(M.medidas_por_participante(banco, ["P001"]), tmp_path)
    with open(tmp_path / M.ARQUIVO, encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f))[0]["pessoa"] == "P001"
    r = A.medidas_da_pagina_ao_lado(str(tmp_path), {"P001": {"ganho_contra_o_generico": 0.25}})
    assert r["disponivel"] is True
    p = r["por_participante"]["P001"]
    assert p["fracao_de_posicoes_de_treino_regravadas"] == pytest.approx(3 / 7, abs=1e-4)
    assert p["intervalo_modelo_gravacao_mediana_ms"] == 925.0
    assert p["ganho_contra_o_generico"] == 0.25
    assert A.ARQUIVO_DAS_MEDIDAS_DA_PAGINA in A.arquivos_de_entrada(A.CHAVES)


def test_ausente_ou_malformado_nao_relata_com_o_motivo(tmp_path):
    r = A.medidas_da_pagina_ao_lado(str(tmp_path), {})
    assert (r["disponivel"], r["motivo"]) == (False, "medidas_da_pagina.csv ausente")
    colunas = ("pessoa",) + A.COLUNAS_NUMERICAS_DAS_MEDIDAS_DA_PAGINA
    with open(tmp_path / "medidas_da_pagina.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerow(dict({c: "1" for c in colunas}, pessoa="P001",
                        intervalo_modelo_gravacao_n="muitos"))
    r = A.medidas_da_pagina_ao_lado(str(tmp_path), {})
    assert r["disponivel"] is False and "intervalo_modelo_gravacao_n" in r["motivo"]
    with open(tmp_path / "medidas_da_pagina.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows([dict({c: "1" for c in colunas}, pessoa="P001")] * 2)
    r = A.medidas_da_pagina_ao_lado(str(tmp_path), {})
    assert r == {"disponivel": False, "fonte": "pré-registro, campo 16",
                 "motivo": "medidas_da_pagina.csv: linha 3 participante repetido"}


def test_a_analise_poe_as_medidas_ao_lado_do_ganho_no_resultado(banco, tmp_path, monkeypatch):
    """A execução da análise grava `medidas_da_pagina` no resultado, com o ganho do próprio
    resultado ao lado, e o arquivo entra em `procedencia.entradas`."""
    import json
    import sys

    frases = ["f{:02d}".format(i) for i in range(1, 13)]
    with open(tmp_path / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pessoa", "grupo", "sessao", "frase", "condicao", "acerto", "predito",
                    "sti", "gravacao"])
        for p in ("P001", "P002", "P003"):
            for fr in frases:
                for s in (5, 6):
                    for r in range(3):
                        for c in ("personalizado", "entre_pessoas", "generico"):
                            w.writerow([p, "afi", s, fr, c, int(c == "personalizado" or r == 0),
                                        fr, 10.0 if fr in frases[:8] else "",
                                        "{}_{}_{}".format(fr, s, r)])
    M.gravar_csv(M.medidas_por_participante(banco, ["P001"]), tmp_path)
    saida = tmp_path / "saida.json"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), str(saida), "--modo", "em_verificacao"])
    assert A.main() == 0
    res = json.loads(saida.read_text(encoding="utf-8"))
    m = res["medidas_da_pagina"]
    assert m["disponivel"] is True and set(m["por_participante"]) == {"P001"}
    p = m["por_participante"]["P001"]
    assert p["ganho_contra_o_generico"] == res["por_participante"]["P001"][
        "ganho_contra_o_generico"]
    assert p["posicoes_de_treino_regravadas"] == 3.0
    assert M.ARQUIVO in res["procedencia"]["entradas"]


@pytest.mark.parametrize("valor, esperado", [(1, 1), (3, 3), (0, None), (-1, None),
                                             ("2", 2), (True, None), (None, None)])
def test_fronteira_das_tentativas(valor, esperado):
    """Posição com 0 tentativas, ou sem contagem legível, fica sem contagem (campo 16)."""
    from src import medidas_da_pagina as M
    assert M._tentativas({"tentativas": valor}) == esperado


@pytest.mark.parametrize("valor, esperado", [(0, 0.0), (350, 350.0), (-1, None),
                                             (float("nan"), None), (True, None), ("x", None)])
def test_fronteira_do_intervalo(valor, esperado):
    """Intervalo negativo ou não numérico não entra na distribuição (campo 16)."""
    from src import medidas_da_pagina as M
    assert M._intervalo({"medidas_da_pagina": {"intervalo_modelo_gravacao_ms": valor}}) == esperado
