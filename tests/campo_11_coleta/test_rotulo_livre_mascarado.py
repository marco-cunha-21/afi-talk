"""Rótulo livre de participante mascarado na saída da avaliação.

O rótulo livre de P### ("Fulana de Tal", que o receptor e `salvar_exemplo`
aceitam) não chega cru ao `avaliacao.json` por nenhum dos 4 caminhos:
`entradas`, `gravacoes_excluidas`, `fluxo_de_gravacoes` e `sti_ausente`.
responsável pela ética. Também:
nome de arquivo cujo prefixo não é código de participante sai como
"[nome fora do padrão]".
Áudio sintético, caminhos temporários.
"""
from __future__ import annotations

import json

import pytest

from src import avaliacao_estudo, exportar_acertos

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import _consistencia, config  # noqa: F401

LIVRE = "Fulana de Tal"
FP = "[fora do padrão]"


def _gravar(config, lote, **kw):
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(config, lote, **kw)
    return (saidas["resultados"] / "avaliacao.json").read_text(encoding="utf-8")


def _lote_com_rotulo_livre():
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    lote = _lote()
    lote["entradas"]["P001"].append({
        "arquivo": "exemplo_0099.wav", "sha256_audio": "c" * 64,
        "rotulo": LIVRE, "conjunto": "treino", "grupo": "afi", "sessao": 1})
    return lote


def test_entradas(config):
    lote = _lote_com_rotulo_livre()
    # nome escrito em forma de chave: a checagem só pela forma deixaria passar
    lote["entradas"]["P001"][1]["rotulo"] = "fulana_de_tal"
    doc = json.loads(_gravar(config, lote))
    assert LIVRE not in json.dumps(doc, ensure_ascii=False)
    assert doc["entradas"]["P001"][-1]["rotulo"] == FP
    assert doc["entradas"]["P001"][1]["rotulo"] == FP
    # frase conhecida (classe do modelo) passa; o lote em memória fica intacto
    assert doc["entradas"]["P001"][0]["rotulo"] == "a"
    assert lote["entradas"]["P001"][-1]["rotulo"] == LIVRE


def test_gravacoes_excluidas(config):
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    lote = _lote()
    lote["registros"][0]["gravacoes_excluidas"] = [{
        "arquivo": "exemplo_0099.wav", "rotulo": LIVRE, "conjunto": "treino",
        "sessao": 1, "classe": 1, "motivo": "falha técnica: não abre"}]
    texto = _gravar(config, lote)
    assert LIVRE not in texto
    doc = json.loads(texto)
    assert doc["registros"][0]["gravacoes_excluidas"][0]["rotulo"] == FP


def test_fluxo_de_gravacoes(config):
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    lote = _lote()
    celula = {"sessao": 1, "conjunto": "treino", "recebidas": 1,
              "excluidas_na_ingestao": 0, "excluidas_na_leitura": 1,
              "fora_da_divisao": 0, "analisadas": 0, "divisao_conhecida": False}
    lote["registros"][0]["fluxo_de_gravacoes"] = [
        {**celula, "rotulo": "b"}, {**celula, "rotulo": LIVRE}]
    texto = _gravar(config, lote)
    assert LIVRE not in texto
    fluxo = json.loads(texto)["registros"][0]["fluxo_de_gravacoes"]
    assert [c["rotulo"] for c in fluxo] == ["b", FP]


def test_frase_de_frases_alvo_passa_mesmo_fora_das_classes(config):
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    lote = _lote()
    lote["entradas"]["P001"][0]["rotulo"] = "me_ajuda"
    doc = json.loads(_gravar(config, lote))
    assert doc["entradas"]["P001"][0]["rotulo"] == "me_ajuda"


@pytest.mark.parametrize("livre", [LIVRE, "fulana_de_tal"])
def test_frase_livre_sem_bloco_valido_sai_mascarada_na_declaracao(config, livre):
    """A frase de rótulo livre com uma repetição fica sem índice; a declaração dos blocos
    sem índice vai ao `avaliacao.json` sem o texto dela."""
    from src import entradas_da_h2
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    _consistencia(config, "P001", "me_ajuda", 6)
    _consistencia(config, "P001", livre, 1)
    sti, ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    assert ausente == {} and set(sti["P001"]) == {"me_ajuda"}
    lote = _lote()
    entradas = entradas_da_h2.entradas_do_banco(config, lote)
    assert [b["frase"] for b in entradas[1]["blocos_sem_indice"]] == [livre]
    texto = _gravar(config, lote, sti=sti, sti_ausente=ausente, entradas_da_h2=entradas)
    assert livre not in texto
    [bloco] = json.loads(texto)["metadados"]["entradas_da_h2"]["blocos_sem_indice"]
    assert bloco["frase"] == FP and bloco["n_gravadas"] == 1


# ------------------------------------------------ nome de arquivo fora do padrão
def test_prefixo_que_nao_e_codigo_fica_fora(config):
    import scripts.ingerir_do_drive as ingestao

    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps({
        "arquivo": "Ana001_s1_a_r01.wav", "pessoa": "ENG001", "sessao": 1, "rotulo": "a",
        "conjunto": "treino", "destino": "reprovada", "classe": 1,
        "travas": ["áudio da classe 1"], "sha256_audio": "0" * 64}) + "\n", encoding="utf-8")
    [f] = avaliacao_estudo._reprovadas_na_ingestao(config, "ENG001")
    assert f["arquivo"] == "[nome fora do padrão]"
