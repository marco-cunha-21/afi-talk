"""O exportador grava os arquivos por célula que a H2 lê (campos 17, 18 e 20).

Ida e volta: o que `src.entradas_da_h2` grava (a sessão do bloco e as repetições do bloco)
é lido por `analise.analise_do_estudo.carregar_entradas_da_h2` com os nomes das chaves
congeladas, cada valor no domínio da seção 7. Mutações: coluna renomeada, valor fora do
domínio e nome de arquivo diferente do congelado são pegos.

Ids ENG e blocos sintéticos.
"""
from pathlib import Path

import pytest

from analise import analise_do_estudo as an
from inconsistencia.blocos import MOTIVO_INTERROMPIDO_NA_SESSAO_4, bloco_da_frase
from src import entradas_da_h2 as eh2
from src.exportar_acertos import _gravar_csv


def _exemplo(nome, rotulo, conjunto, sessao):
    return {"caminho": Path(nome), "rotulo": rotulo, "conjunto": conjunto, "sessao": sessao}


def _cenario():
    ex = []
    # F1: 12 repetições na sessão 3
    for i in range(12):
        ex.append(_exemplo("c1_%02d.wav" % i, "F1", "consistencia", 3))
    # F2: 8 na sessão 3 e 4 na sessão 4, em outro dia: o bloco é o das 8 (campo 22)
    for i in range(12):
        ex.append(_exemplo("c2_%02d.wav" % i, "F2", "consistencia", 3 if i < 8 else 4))
    # F3: só 5 repetições na sessão 4: sem índice
    for i in range(5):
        ex.append(_exemplo("c3_%02d.wav" % i, "F3", "consistencia", 4))
    lote = {"registros": [{"participante": "ENG001", "arquivos_teste": []}]}
    return ex, lote


def _blocos(exemplos):
    """A decisão de `bloco_da_frase` para cada frase; a sessão 3 num dia e a 4 em outro."""
    por_frase = {}
    for e in exemplos:
        if e["conjunto"] == "consistencia":
            por_frase.setdefault(e["rotulo"], []).append(
                {"arquivo": e["caminho"].name, "sessao": e["sessao"],
                 "dia": "2026-03-0{}".format(e["sessao"]), "valida": True})
    return {frase: bloco_da_frase(gravacoes) for frase, gravacoes in por_frase.items()}


def _entradas(_tmp_path=None):
    ex, lote = _cenario()
    return eh2.entradas_do_banco({}, lote, blocos_do_banco=lambda c, p: _blocos(ex))


def _por_celula(linhas, medida):
    return {(l["pessoa"], l["frase"]): l["valor"] for l in linhas[medida]}


def test_valores_pela_definicao_da_secao_7(tmp_path):
    linhas, decl = _entradas(tmp_path)
    s = _por_celula(linhas, "sessao_do_bloco")
    assert s == {("ENG001", "F1"): 3, ("ENG001", "F2"): 3}
    r = _por_celula(linhas, "repeticoes_do_bloco")
    assert r == {("ENG001", "F1"): 12, ("ENG001", "F2"): 8}
    # campo 18: a sessão do bloco é a única covariável de célula
    assert set(linhas) == {"sessao_do_bloco", "repeticoes_do_bloco"}
    # a frase sem bloco válido não tem linha; sai na declaração, com o motivo
    assert decl["blocos_sem_indice"] == [
        {"pessoa": "ENG001", "frase": "F3", "sessao": 4, "n_gravadas": 5, "n_validas": 5,
         "motivo": MOTIVO_INTERROMPIDO_NA_SESSAO_4}]
    assert set(decl["nao_gravados"]) == {"indice_marco_de_voz"}


def test_ida_e_volta_pela_leitura_da_analise(tmp_path):
    (tmp_path / "audio").mkdir()
    linhas, _ = _entradas(tmp_path / "audio")
    destino = tmp_path / "saida"
    destino.mkdir()
    gravados = eh2.gravar_entradas_da_h2(linhas, destino, _gravar_csv)
    assert set(gravados) == set(eh2.CHAVES_DOS_ARQUIVOS)
    lido = an.carregar_entradas_da_h2(str(destino), an.CHAVES)
    assert set(lido["covariaveis"]) == {"sessao_do_bloco"}
    assert lido["ausentes"] == {}
    assert lido["covariaveis"]["sessao_do_bloco"][("ENG001", "F1")] == 3.0
    assert lido["covariaveis"]["sessao_do_bloco"][("ENG001", "F2")] == 3.0
    rep, motivo = lido["repeticoes_do_bloco"]
    assert motivo is None and rep == {("ENG001", "F1"): 12.0, ("ENG001", "F2"): 8.0}
    # o critério do marco de voz não é gravado: a análise diz por quê
    assert set(lido["indices_alternativos"]) == {"marco_de_voz"}
    for valores, motivo in lido["indices_alternativos"].values():
        assert valores is None and motivo


def test_nomes_vem_das_chaves_congeladas():
    nomes = eh2.nomes_dos_arquivos()
    for medida, chave in eh2.CHAVES_DOS_ARQUIVOS.items():
        assert nomes[medida] == an.CHAVES[chave]


def test_mutacao_coluna_renomeada_e_pega(tmp_path):
    (tmp_path / "a").mkdir()
    linhas, _ = _entradas(tmp_path / "a")
    destino = tmp_path / "s"
    destino.mkdir()

    def gravar_errado(ls, colunas, d, nome):
        ls = [{"pessoa": l["pessoa"], "frase": l["frase"], "valores": l["valor"]}
              for l in ls]
        return _gravar_csv(ls, ("pessoa", "frase", "valores"), d, nome)
    eh2.gravar_entradas_da_h2(linhas, destino, gravar_errado)
    with pytest.raises(SystemExit):
        an.carregar_entradas_da_h2(str(destino), an.CHAVES)


def test_mutacao_valor_fora_do_dominio_e_pega(tmp_path):
    (tmp_path / "a").mkdir()
    linhas, _ = _entradas(tmp_path / "a")
    linhas["sessao_do_bloco"][0]["valor"] = 5
    destino = tmp_path / "s"
    destino.mkdir()
    eh2.gravar_entradas_da_h2(linhas, destino, _gravar_csv)
    with pytest.raises(SystemExit):
        an.carregar_entradas_da_h2(str(destino), an.CHAVES)


def test_mutacao_nome_diferente_do_congelado_vira_ausente(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    linhas, _ = _entradas(tmp_path / "a")
    destino = tmp_path / "s"
    destino.mkdir()
    monkeypatch.setattr(eh2, "nomes_dos_arquivos",
                        lambda: {m: "outro_" + m + ".csv" for m in eh2.CHAVES_DOS_ARQUIVOS})
    eh2.gravar_entradas_da_h2(linhas, destino, _gravar_csv)
    lido = an.carregar_entradas_da_h2(str(destino), an.CHAVES)
    assert set(lido["ausentes"]) == {"sessao_do_bloco"}


def test_pessoa_sem_banco_nao_some(tmp_path):
    def blocos(c, p):
        raise ValueError("banco")
    lote = {"registros": [{"participante": "ENG009", "arquivos_teste": []}]}
    linhas, decl = eh2.entradas_do_banco({}, lote, blocos_do_banco=blocos)
    assert all(v == [] for v in linhas.values())
    assert "ENG009" in decl["pessoas_fora"]
