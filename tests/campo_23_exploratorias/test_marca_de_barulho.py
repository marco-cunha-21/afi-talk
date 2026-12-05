"""Campo 23, item 6, e Protocolo, seção 7: a caixa de barulho da página vale "sim" ou
"nao_marcado", e sem marca é não relatado. Só "sim" conta como barulho, no exportador
(`marcas_do_banco`, que grava o `marcas_por_gravacao.csv`), por uma função só. Sintético."""
from pathlib import Path

from src import exportar_acertos, io_store

SIDECARS = {"a.wav": {"teve_barulho": "sim"}, "b.wav": {"teve_barulho": "nao_marcado"},
            "c.wav": {}, "d.wav": {"teve_barulho": ""}}


def test_so_sim_e_barulho():
    assert io_store.VALORES_DA_MARCA == ("sim", "nao_marcado")
    assert {nome: io_store.barulho_marcado({"condicoes": c}) for nome, c in SIDECARS.items()} \
        == {"a.wav": True, "b.wav": False, "c.wav": False, "d.wav": False}
    assert io_store.barulho_marcado({}) is False


def test_o_exportador_le_a_caixa_pela_mesma_regra(monkeypatch):
    lote = {"registros": [{"participante": "ENG001",
                           "arquivos_teste": [{"arquivo": a} for a in SIDECARS]}]}
    monkeypatch.setattr(exportar_acertos, "marcas_da_escuta", lambda config, pessoas: (
        {"ENG001": {a: {"fala_cortada": False, "incerta": False} for a in SIDECARS}}, ""))
    monkeypatch.setattr(io_store, "listar_exemplos", lambda config, pessoa: [
        {"caminho": Path("/x") / a, "condicoes": c} for a, c in SIDECARS.items()])
    marcas, motivo = exportar_acertos.marcas_do_banco({}, lote)
    assert motivo == ""
    assert {a: m["barulho"] for a, m in marcas["ENG001"].items()} == {
        "a.wav": True, "b.wav": False, "c.wav": False, "d.wav": False}
    linhas = exportar_acertos.linhas_das_marcas_por_gravacao(lote, marcas)
    assert [l["barulho"] for l in linhas] == ["1", "0", "0", "0"]
