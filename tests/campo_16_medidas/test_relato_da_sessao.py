"""A ajuda além da frase-modelo, relatada pela família depois da sessão (pré-registro, campo 16:
"whether the adolescent received any help beyond the model phrase"; campo 11: a ajuda de
conforto é permitida e registrada).

O receptor da conta do projeto grava `<pessoa>/sessao_<n>/<pessoa>_s<n>_relato_da_sessao.json`
(coleta, `pagina_coleta/apps_script/Codigo.gs`, `_receberRelato`); a ingestão o guarda no banco
sem outro campo, e as medidas da página o contam por sessão. Áudio sintético, ENG###, tmp_path.
"""
import copy
import hashlib
import io
import json

import numpy as np
import pytest
import soundfile as sf

import scripts.ingerir_do_drive as ingestao
from src import io_store, medidas_da_pagina as M
from src.config import carregar_config
from conftest import lote_sintetico_sem_escolha_forcada


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"] = {"dados": str(tmp_path), "exemplos": str(tmp_path / "exemplos"),
                       "store": str(tmp_path / "store"), "resultados": str(tmp_path / "results")}
    cfg["frases_alvo"] = {"a": "frase a", "b": "frase b"}
    cfg["pictogramas"] = {"a": ["A1"], "b": ["B1"]}
    cfg["coleta"] = {"semente_do_sorteio": "afi", "sessoes": [
        {"numero": 1, "conjunto": "treino", "repeticoes": 1},
        {"numero": 2, "conjunto": "treino", "repeticoes": 1}]}
    return lote_sintetico_sem_escolha_forcada(cfg)


def _wav(freq):
    t = np.arange(8000, dtype=np.float32) / 16000
    borda = np.zeros(3200, dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, np.concatenate([borda, 0.5 * np.sin(2 * np.pi * freq * t), borda]),
             16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _gravacao(pasta, sessao, rotulo, quando, ajuda_nas_condicoes=None):
    destino = pasta / "ENG001" / "sessao_{}".format(sessao)
    destino.mkdir(parents=True, exist_ok=True)
    audio = _wav(300 if rotulo == "a" else 420)
    base = "ENG001_s{}_{}_r01".format(sessao, rotulo)
    (destino / (base + ".wav")).write_bytes(audio)
    condicoes = {"dispositivo": "iPhone 12", "ambiente": "sala", "posicao": "apoiado",
                 "navegador": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_6 like Mac OS X)"}
    if ajuda_nas_condicoes:
        condicoes["ajuda_alem_do_modelo"] = ajuda_nas_condicoes
    (destino / (base + ".json")).write_text(json.dumps({
        "pessoa": "ENG001", "rotulo": rotulo, "sessao": sessao, "repeticao": 1,
        "conjunto": "treino", "grupo": "engenharia", "condicoes": condicoes, "tentativas": 1,
        "motivos_das_regravacoes": [], "recebido_em": quando, "gravado_em": quando,
        "sessao_inicio": quando, "datas_sao_do_recebimento": True,
        "sha256_audio": hashlib.sha256(audio).hexdigest(), "bytes": len(audio)}),
        encoding="utf-8")


def _relato(pasta, sessao, conteudo):
    """O arquivo como `_receberRelato` (Codigo.gs) o grava: `JSON.stringify(..., null, 1)`."""
    destino = pasta / "ENG001" / "sessao_{}".format(sessao)
    destino.mkdir(parents=True, exist_ok=True)
    (destino / "ENG001_s{}_relato_da_sessao.json".format(sessao)).write_text(
        json.dumps(conteudo, indent=1, ensure_ascii=False), encoding="utf-8")


def _do_receptor(sessao, ajuda, **extra):
    return dict({"pessoa": "ENG001", "sessao": sessao, "tipo": "relato_da_sessao",
                 "ajuda_alem_do_modelo": ajuda, "recebido_em": "2026-10-01T13:20:00.000Z"},
                **extra)


@pytest.fixture()
def drive(tmp_path):
    pasta = tmp_path / "drive_baixado"
    for sessao, dia in ((1, "01"), (2, "03")):
        for i, rotulo in enumerate("ab"):
            _gravacao(pasta, sessao, rotulo, "2026-10-{}T13:0{}:00.000Z".format(dia, i),
                      # a resposta nas condições (página antiga) não é lida
                      ajuda_nas_condicoes="sim" if sessao == 1 else None)
    return pasta


def test_relato_entra_no_banco_e_conta_por_sessao(config, drive):
    _relato(drive, 1, _do_receptor(1, "nao", comentario="resfriado"))
    _relato(drive, 2, _do_receptor(2, "sim"))
    linhas = ingestao.ingerir(config, drive, aplicar=True)
    relatos = [l for l in linhas if l.get("tipo") == "relato_da_sessao"]
    assert [l["destino"] for l in relatos] == ["relato_ingerido", "relato_ingerido"]
    guardados = io_store.listar_relatos_da_sessao(config, "ENG001")
    assert [(r["sessao"], r["ajuda_alem_do_modelo"]) for r in guardados] == [
        (1, "nao"), (2, "sim")]
    assert all("comentario" not in r for r in guardados)          # só os campos do registro
    [linha] = M.medidas_por_participante(config, ["ENG001"])
    assert (linha["sessoes_com_ajuda"], linha["sessoes_sem_ajuda"],
            linha["sessoes_sem_resposta_da_ajuda"]) == (1, 1, 0)
    # reingerir a mesma pasta não duplica
    de_novo = ingestao.ingerir(config, drive, aplicar=True)
    assert [l["destino"] for l in de_novo if l.get("tipo") == "relato_da_sessao"] == [
        "relato_ja_ingerido", "relato_ja_ingerido"]


def test_subpastas_lidas_em_ordem_fixa(drive, monkeypatch):
    """A ordem em que o sistema de arquivos lista as subpastas não muda a ordem da ingestão."""
    for sessao in (1, 2):
        _relato(drive, sessao, _do_receptor(sessao, "nao"))
    caminhar = ingestao.os.walk

    def ao_contrario(pasta):
        for raiz, subpastas, arquivos in caminhar(pasta):
            subpastas.sort(reverse=True)
            yield raiz, subpastas, arquivos

    monkeypatch.setattr(ingestao.os, "walk", ao_contrario)
    assert [sessao for _c, _p, sessao in ingestao.relatos_do_drive(drive)] == [1, 2]
    gravacoes = [wav for wav, _meta in ingestao.pares_do_drive(drive)]
    assert gravacoes == sorted(gravacoes)


def test_sessao_sem_relato_fica_sem_resposta(config, drive):
    _relato(drive, 2, _do_receptor(2, "nao"))
    ingestao.ingerir(config, drive, aplicar=True)
    [linha] = M.medidas_por_participante(config, ["ENG001"])
    assert (linha["sessoes_com_ajuda"], linha["sessoes_sem_ajuda"],
            linha["sessoes_sem_resposta_da_ajuda"]) == (0, 1, 1)


@pytest.mark.parametrize("conteudo", [
    _do_receptor(1, "talvez"), _do_receptor(1, "sim", pessoa="ENG002"),
    _do_receptor(2, "sim"), dict(_do_receptor(1, "sim"), tipo="outro")])
def test_relato_fora_da_forma_e_recusado(config, drive, conteudo):
    _relato(drive, 1, conteudo)
    linhas = ingestao.ingerir(config, drive, aplicar=True)
    [relato] = [l for l in linhas if l.get("tipo") == "relato_da_sessao"]
    assert relato["destino"] == "relato_recusado" and relato["travas"]
    assert io_store.listar_relatos_da_sessao(config, "ENG001") == []
