"""A gravação que a ingestão do Drive reprova (classe 1) ou recusa chega ao
resultado, e o fluxo recebidas → excluídas → analisadas sai por sessão,
conjunto e frase (pré-registro, campo 21).

No caminho Drive → ingestão a reprovada não entra no banco; sem este cuidado, o
motivo ficaria só em `ingestao_do_drive.jsonl` e `gravacoes_excluidas` sairia
vazio. Áudio sintético, caminhos temporários, códigos ENG###.
"""
import json

import scripts.ingerir_do_drive as ingestao
from src import avaliacao_estudo as A

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive, config, drive  # noqa: F401


def test_nome_do_registro_e_o_mesmo_nos_dois_lados():
    assert A._NOME_DO_REGISTRO_DE_INGESTAO == ingestao.NOME_DO_REGISTRO


def test_reprovada_e_recusada_chegam_ao_resultado_com_classe_e_motivo(config, drive):
    pasta, silenciosa, errada = drive
    ingestao.ingerir(config, str(pasta), aplicar=True)

    fora = A._reprovadas_na_ingestao(config, "ENG001")
    por_nome = {f["arquivo"]: f for f in fora}
    assert set(por_nome) == {silenciosa.split("/")[-1], errada.split("/")[-1]}
    s = por_nome[silenciosa.split("/")[-1]]
    assert (s["destino"], s["classe"], s["sessao"], s["rotulo"]) == ("reprovada", 1, 1, "a")
    assert s["motivo"]
    assert por_nome[errada.split("/")[-1]]["destino"] == "recusada"
    assert A._reprovadas_na_ingestao(config, "ENG002") == []


def test_fluxo_soma_recebidas_excluidas_e_analisadas(config, drive):
    pasta, silenciosa, _errada = drive
    ingestao.ingerir(config, str(pasta), aplicar=True)
    registro = {"gravacoes_excluidas": [],
                "gravacoes_reprovadas_na_ingestao":
                    A._reprovadas_na_ingestao(config, "ENG001")}
    fluxo = A._fluxo_de_gravacoes(config, "ENG001", registro)
    celula = {(c["sessao"], c["conjunto"], c["rotulo"]): c for c in fluxo}
    a1 = celula[("1", "treino", "a")] if ("1", "treino", "a") in celula else celula[(1, "treino", "a")]
    assert (a1["recebidas"], a1["excluidas_na_ingestao"], a1["analisadas"]) == (2, 1, 1)
    for c in fluxo:
        assert c["recebidas"] == (c["excluidas_na_ingestao"] + c["excluidas_na_leitura"]
                                  + c["analisadas"])
    assert sum(c["analisadas"] for c in fluxo) == 4


def test_reingerir_com_sucesso_tira_da_lista(config, drive):
    pasta, silenciosa, _errada = drive
    ingestao.ingerir(config, str(pasta), aplicar=True)
    caminho = ingestao.caminho_do_registro(config)
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps({"arquivo": silenciosa, "pessoa": "ENG001",
                            "destino": "ingerida"}) + "\n")
    nomes = {f["arquivo"] for f in A._reprovadas_na_ingestao(config, "ENG001")}
    assert silenciosa.split("/")[-1] not in nomes


def test_nome_fora_do_padrao_nao_vai_ao_resultado(config):
    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps({
        "arquivo": "ENG001/sessao_1/Fulana_de_Tal.wav", "pessoa": "ENG001",
        "sessao": 1, "rotulo": "a", "conjunto": "treino", "destino": "reprovada",
        "classe": 1, "motivo": "audio da classe 1: silêncio"}) + "\n", encoding="utf-8")
    [item] = A._reprovadas_na_ingestao(config, "ENG001")
    assert item["arquivo"] == "[nome fora do padrão]"
    assert "Fulana" not in json.dumps(item)
