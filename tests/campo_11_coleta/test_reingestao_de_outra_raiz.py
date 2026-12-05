"""Reingerir a mesma cópia do Drive a partir de outra raiz não duplica gravação nem reprovada.

A identidade da ingestão não pode ser o caminho relativo à pasta dada: rodar de
novo apontando para a subpasta da pessoa geraria nomes novos, o banco ganharia a
mesma gravação duas vezes (na mesma pessoa e no mesmo conjunto a duplicata
entraria na UAR do teste sem erro: `recusar_audio_repetido` pula esse caso) e a
reprovada contaria duas vezes no fluxo (4/3/1 em vez de 2/1/1), mudando números
da H1. Áudio sintético, caminhos temporários, ENG###.
"""
import json

import pytest

import scripts.ingerir_do_drive as ingestao
from src import avaliacao_estudo as A, io_store
from src.registro_de_integridade import pasta_do_registro

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive, config, drive  # noqa: F401


def _estado(config):
    exemplos = io_store.listar_exemplos(config, "ENG001")
    fora = A._reprovadas_na_ingestao(config, "ENG001")
    fluxo = A._fluxo_de_gravacoes(config, "ENG001", {
        "gravacoes_excluidas": [], "gravacoes_reprovadas_na_ingestao": fora})
    return len(exemplos), len(fora), sum(c["recebidas"] for c in fluxo)


def test_mesma_copia_por_outra_raiz_nao_duplica(config, drive):
    pasta, _silenciosa, _errada = drive
    ingestao.ingerir(config, str(pasta), aplicar=True)
    antes = _estado(config)
    assert antes == (4, 2, 6)

    linhas = ingestao.ingerir(config, str(pasta / "ENG001"), aplicar=True)
    destinos = sorted(l["destino"] for l in linhas)
    assert "ingerida" not in destinos
    assert destinos.count("ja_ingerida") == 4
    assert _estado(config) == antes

    # e a primeira raiz de novo continua reconhecida
    ingestao.ingerir(config, str(pasta), aplicar=True)
    assert _estado(config) == antes


def _gravar_com_separador_do_windows(config):
    """Reescreve o banco e o registro da ingestão como o Windows os grava: a
    origem das gravações e o arquivo de cada linha do registro com `\\`."""
    pasta = io_store.pasta_exemplos(config, "ENG001") / "ENG001"
    for sidecar in sorted(pasta.glob("exemplo_*.json")):
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        meta["condicoes"][ingestao.ORIGEM_ARQUIVO] = (
            meta["condicoes"][ingestao.ORIGEM_ARQUIVO].replace("/", "\\"))
        sidecar.write_text(json.dumps(meta), encoding="utf-8")
    registro = pasta_do_registro(config) / A._NOME_DO_REGISTRO_DE_INGESTAO
    linhas = [json.loads(l) for l in registro.read_text(encoding="utf-8").splitlines()
              if l.strip()]
    for linha in linhas:
        linha["arquivo"] = linha["arquivo"].replace("/", "\\")
    registro.write_text("".join(json.dumps(l) + "\n" for l in linhas), encoding="utf-8")
    assert all("\\" in e["condicoes"][ingestao.ORIGEM_ARQUIVO]
               for e in io_store.listar_exemplos(config, "ENG001"))


@pytest.mark.parametrize("subpasta", ["", "ENG001"])
def test_banco_gravado_no_windows_reingerido_por_qualquer_raiz(config, drive, subpasta):
    """O banco guarda a origem com o separador de quem ingeriu. Reingerido em
    outro sistema, a mesma gravação tem de continuar 'ja_ingerida' (não
    recusada como mesmo áudio em outra posição) e a mesma reprovada não pode
    contar duas vezes no fluxo nem sair com o nome mascarado."""
    pasta, _silenciosa, _errada = drive
    ingestao.ingerir(config, str(pasta), aplicar=True)
    antes = _estado(config)
    assert antes == (4, 2, 6)
    _gravar_com_separador_do_windows(config)
    reprovadas = ["ENG001_s1_a_r02.wav", "ENG001_s1_b_r02.wav"]
    assert sorted(f["arquivo"] for f in A._reprovadas_na_ingestao(config, "ENG001")) == (
        reprovadas)

    linhas = ingestao.ingerir(config, str(pasta / subpasta), aplicar=True)
    assert not [l for l in linhas
                if l["destino"] == "ingerida"
                or "mesmo áudio em outra posição" in (l.get("travas") or [])]
    assert sum(l["destino"] == "ja_ingerida" for l in linhas) == 4
    assert _estado(config) == antes
    assert sorted(f["arquivo"] for f in A._reprovadas_na_ingestao(config, "ENG001")) == (
        reprovadas)
