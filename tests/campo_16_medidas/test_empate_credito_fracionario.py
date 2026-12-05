"""Empate valendo 1/t, do lado de quem lê os arquivos: análise e exportadores.

Regra: com t frases empatadas na maior nota, a gravação vale 1/t se a
frase-alvo está entre elas e 0 se não está, nas três condições e nos dois
hipóteses 1a e 1c.
fracionário depois que ele sai do motor:

  1. a forma gravada ("0", "1" ou "1/t") e a conferência que recusa o
     incoerente;
  2. a leitura do `acertos.csv` sem truncar, com a UAR usando o 1/t;
  3. a matriz de confusão da análise distribuindo o empate;
  4. as células da H2 somando o crédito;
  5. o `escolha_forcada.csv` do exportador;
  6. a análise inteira (`main`) sobre um CSV sintético com empates;
  7. a chave congelada da política de empate.

Dados sintéticos: validam engenharia, não dizem nada sobre AFI.
"""
import csv
import json
import sys

import numpy as np
import pytest

from analise import analise_do_estudo as an
from scripts import gerar_dados_sinteticos as ger


# 1 · a forma do acerto

@pytest.mark.parametrize("texto,valor", [
    ("0", 0.0), ("1", 1.0), ("1/2", 0.5), ("1/3", 1 / 3), ("1/12", 1 / 12),
    (" 1/4 ", 0.25), (0, 0.0), (1, 1.0), (1 / 3, 1 / 3),
])
def test_ler_acerto_aceita_0_1_e_1_sobre_t(texto, valor):
    assert an.ler_acerto(texto) == pytest.approx(valor)


@pytest.mark.parametrize("texto", [
    "0.5", "0.333", "1/1", "1/13", "2/3", "1/0", "", "-1", "1/x", "2", 0.4, 2,
])
def test_ler_acerto_recusa_o_que_nao_se_confere(texto):
    """Decimal não se distingue de um valor errado; t fora de 2..12 não é
    empate entre frases do banco; numerador diferente de 1 não é a regra."""
    with pytest.raises(ValueError):
        an.ler_acerto(texto)


# 2 · a leitura do acertos.csv

def _dados(semente=3):
    linhas, _c, _v = ger.gerar("homogeneo", semente)
    return ger.como_dicionarios(linhas)


def _gravar(diretorio, linhas, colunas=None):
    colunas = colunas or list(ger.COLUNAS)
    with open(diretorio / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)


def _outra(frase, frases, passo=1):
    return frases[(frases.index(frase) + passo) % len(frases)]


def _plantar_empates(linhas, condicao, cada=5):
    """Transforma uma a cada `cada` gravações da condição num empate: as de
    índice par com a frase-alvo entre 2 empatadas ("1/2"), as de índice ímpar
    com a frase-alvo entre 3 ("1/3"). Devolve as linhas mudadas."""
    frases = sorted({l["frase"] for l in linhas})
    mudadas, k = [], 0
    for l in linhas:
        if (l["condicao"] != condicao
                or l["causa"] not in ("acertou", "predicao_errada")):
            continue
        k += 1
        if k % cada:
            continue
        if len(mudadas) % 2 == 0:
            empatadas = sorted([l["frase"], _outra(l["frase"], frases)])
        else:
            empatadas = sorted([l["frase"], _outra(l["frase"], frases),
                                _outra(l["frase"], frases, 2)])
        l["predito"] = "|".join(empatadas)
        l["acerto"] = "1/{}".format(len(empatadas))
        l["causa"] = "empate_no_topo"
        mudadas.append(l)
    return mudadas


def _uar_esperada(linhas, pessoa, condicao):
    por_frase = {}
    for l in linhas:
        if l["pessoa"] == pessoa and l["condicao"] == condicao and l["causa"] in (
                "acertou", "predicao_errada", "empate_no_topo", "sem_saida",
                "falha_tecnica"):
            por_frase.setdefault(l["frase"], []).append(an.ler_acerto(l["acerto"]))
    return float(np.mean([np.mean(v) for v in por_frase.values()]))


def test_ler_le_a_fracao_sem_truncar_e_a_uar_usa_o_1_sobre_t(tmp_path):
    linhas = _dados()
    mudadas = _plantar_empates(linhas, "generico")
    assert len(mudadas) > 10
    _gravar(tmp_path, linhas)
    lidas = an.ler(str(tmp_path))
    fracoes = sorted({l["acerto"] for l in lidas if 0 < l["acerto"] < 1})
    assert fracoes == pytest.approx([1 / 3, 1 / 2])
    pessoa = mudadas[0]["pessoa"]
    pp = an.por_participante(lidas, [pessoa], an.CHAVES)
    assert pp[pessoa]["uar"]["generico"] == pytest.approx(
        _uar_esperada(linhas, pessoa, "generico"))
    # se o 1/t fosse truncado para 0, a UAR seria outra (o teste distingue)
    truncada = [dict(l, acerto="0") if l in mudadas else l for l in linhas]
    assert _uar_esperada(truncada, pessoa, "generico") != pytest.approx(
        pp[pessoa]["uar"]["generico"])


def test_empate_com_a_frase_alvo_fora_vale_0_e_e_aceito(tmp_path):
    linhas = _dados()
    frases = sorted({l["frase"] for l in linhas})
    [alvo] = [l for l in linhas if l["condicao"] == "personalizado"
              and l["causa"] == "predicao_errada"][:1]
    alvo["predito"] = "|".join(sorted([_outra(alvo["frase"], frases),
                                       _outra(alvo["frase"], frases, 2)]))
    alvo["causa"] = "empate_no_topo"
    alvo["acerto"] = "0"
    _gravar(tmp_path, linhas)
    lidas = an.ler(str(tmp_path))
    assert [l["acerto"] for l in lidas if l["causa"] == "empate_no_topo"] == [0.0]


def _uma_linha_de_empate(linhas):
    return next(l for l in linhas if l["condicao"] == "generico"
                and l["causa"] in ("acertou", "predicao_errada"))


@pytest.mark.parametrize("mudar,trecho", [
    # fração sem as empatadas em `predito`
    (lambda l, o: l.update(acerto="1/2", causa="predicao_errada"), "fracion"),
    # fração com causa de acerto
    (lambda l, o: l.update(acerto="1/2", causa="acertou",
                           predito="|".join(sorted([l["frase"], o]))), "empate_no_topo"),
    # 1/3 com duas empatadas
    (lambda l, o: l.update(acerto="1/3", causa="empate_no_topo",
                           predito="|".join(sorted([l["frase"], o]))), "1/2"),
    # 1/2 com a frase-alvo fora das empatadas
    (lambda l, o: l.update(acerto="1/2", causa="empate_no_topo",
                           predito=o + "|zz_outra"), "teria de ser 0"),
    # acerto 1 no empate
    (lambda l, o: l.update(acerto="1", causa="empate_no_topo",
                           predito="|".join(sorted([l["frase"], o]))), "`acerto = 1`"),
    # causa de empate sem as empatadas
    (lambda l, o: l.update(acerto="0", causa="empate_no_topo", predito=o),
     "empate_no_topo"),
    # decimal
    (lambda l, o: l.update(acerto="0.5", causa="empate_no_topo",
                           predito="|".join(sorted([l["frase"], o]))), "1/t"),
])
def test_leitura_recusa_acerto_incoerente_com_o_empate(tmp_path, mudar, trecho):
    linhas = _dados()
    frases = sorted({l["frase"] for l in linhas})
    l = _uma_linha_de_empate(linhas)
    mudar(l, _outra(l["frase"], frases))
    _gravar(tmp_path, linhas)
    with pytest.raises(SystemExit) as erro:
        an.ler(str(tmp_path))
    assert trecho in str(erro.value)


def test_sem_a_coluna_causa_a_conferencia_pelo_predito_continua(tmp_path):
    """Sem `causa`, ainda se confere o acerto contra as empatadas em `predito`."""
    linhas = _dados()
    frases = sorted({l["frase"] for l in linhas})
    l = _uma_linha_de_empate(linhas)
    l.update(acerto="1/3", predito="|".join(sorted([l["frase"],
                                                   _outra(l["frase"], frases)])))
    colunas = [c for c in ger.COLUNAS if c != "causa"]
    _gravar(tmp_path, linhas, colunas)
    with pytest.raises(SystemExit, match="1/2"):
        an.ler(str(tmp_path))
    l.update(acerto="1/2")
    _gravar(tmp_path, linhas, colunas)
    assert any(x["acerto"] == 0.5 for x in an.ler(str(tmp_path)))
    # fração com uma frase só em `predito`: sem empate registrado, recusa
    l.update(acerto="1/2", predito=l["frase"])
    _gravar(tmp_path, linhas, colunas)
    with pytest.raises(SystemExit, match="fracion"):
        an.ler(str(tmp_path))


# 3 · a matriz de confusão da análise

def test_matriz_da_analise_distribui_o_empate_na_linha_da_frase_alvo():
    base = {"pessoa": "P001", "condicao": "generico", "sessao": 5, "sti": None,
            "causa": "empate_no_topo", "gravacao": "g"}
    linhas = [dict(base, frase="a", predito="a|b|c", acerto=1 / 3, gravacao="g1"),
              dict(base, frase="a", predito="b|c", acerto=0.0, gravacao="g2"),
              dict(base, frase="a", predito="a", acerto=1.0, causa="acertou",
                   gravacao="g3")]
    m = an.matriz_de_confusao(linhas)["generico"]["a"]
    assert m["a"] == pytest.approx(1 / 3 + 1)
    assert m["b"] == pytest.approx(1 / 3 + 1 / 2)
    assert m["c"] == pytest.approx(1 / 3 + 1 / 2)
    assert "a|b|c" not in m and "b|c" not in m, (
        "a lista de empatadas virou uma coluna anônima")
    assert sum(m.values()) == pytest.approx(3.0)


# 4 · as células da H2

def test_celulas_da_h2_somam_o_credito_sem_truncar():
    linhas = _dados()
    _plantar_empates(linhas, "personalizado", cada=2)
    for l in linhas:
        l["acerto"] = an.ler_acerto(l["acerto"])
        l["sessao"] = int(l["sessao"])
        l["sti"] = float(l["sti"]) if l["sti"] not in ("", None) else None
    pessoas = sorted({l["pessoa"] for l in linhas})
    sti = {(l["pessoa"], l["frase"]): l["sti"] for l in linhas if l["sti"] is not None}
    celulas = an._celulas_da_h2(linhas, pessoas, sti, an.CHAVES)
    assert any(abs(c["acertos"] - round(c["acertos"])) > 1e-9 for c in celulas), (
        "a soma de créditos da célula foi truncada para inteiro")
    c = celulas[0]
    esperado = sum(l["acerto"] for l in linhas
                   if l["pessoa"] == c["pessoa"] and l["frase"] == c["frase"]
                   and l["condicao"] == "personalizado"
                   and l["causa"] not in ("falta_de_treino", "gravacao_ausente"))
    assert c["acertos"] == pytest.approx(esperado)


# 5 · o escolha_forcada.csv do exportador

def _lote_forcado(acertos, empates, empatadas):
    from src.escolha_forcada_calibrada import VERSOES
    arquivos = [{"arquivo": "g{}.wav".format(i), "rotulo": r, "sessao": 5}
                for i, r in enumerate(["a", "b", "c"])]
    return {"registros": [{
        "participante": "ENG001", "arquivos_teste": arquivos,
        "escolha_forcada": {
            "verdadeiros": ["a", "b", "c"],
            "versoes": {v: {"acertos": list(acertos), "empates": list(empates),
                            "empatadas": list(empatadas), "falhas": []}
                        for v in VERSOES}}}]}


def test_escolha_forcada_csv_grava_a_fracao_exata():
    from src import exportar_acertos
    linhas, _ = exportar_acertos.linhas_da_escolha_forcada(
        _lote_forcado([1.0, 1 / 3, 0.0], [0, 1, 1], [0, 3, 2]))
    soma = [l for l in linhas if l["versao"] == "soma"]
    assert [(l["acerto"], l["empate"], l["causa"]) for l in soma] == [
        ("1", 0, "acertou"), ("1/3", 1, "empate"), ("0", 1, "empate")]
    assert len(linhas) == 9


@pytest.mark.parametrize("acertos,empates,empatadas", [
    ([1.0, 0.5, 0.0], [0, 1, 1], [0, 3, 2]),     # 1/2 com 3 empatadas
    ([1.0, 0.5, 0.0], [0, 0, 1], [0, 0, 2]),     # fração sem empate
    ([1.0, 1.0, 0.0], [0, 1, 1], [0, 2, 2]),     # 1 no empate
    ([1.0, 0.0, 0.0], [0, 1, 1], [0, 1, 2]),     # empate com uma só empatada
])
def test_escolha_forcada_csv_recusa_acerto_incoerente(acertos, empates, empatadas):
    from src import exportar_acertos
    with pytest.raises(ValueError):
        exportar_acertos.linhas_da_escolha_forcada(
            _lote_forcado(acertos, empates, empatadas))


# 6 · a análise inteira sobre um CSV sintético com empates

def test_main_roda_com_empates_e_publica_a_regra_e_a_taxa(tmp_path, monkeypatch):
    linhas = _dados(semente=11)
    plantadas = {c: len(_plantar_empates(linhas, c, cada=4))
                 for c in ("personalizado", "entre_pessoas", "generico")}
    _gravar(tmp_path, linhas)
    saida = tmp_path / "saida.json"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), str(saida),
                                      "--modo", "em_verificacao"])
    assert an.main() == 0
    res = json.loads(saida.read_text(encoding="utf-8"))
    assert res["chaves"]["empate"] == "credito_fracionario_1_sobre_k"
    bloco = res["empate"]
    assert bloco["regra"] == "credito_fracionario_1_sobre_k"
    for cond, n in plantadas.items():
        assert n > 0
        assert bloco["por_condicao"][cond]["com_empate_no_topo"] == n
        assert bloco["por_condicao"][cond]["com_a_frase_alvo_no_empate"] == n
    pessoa = sorted(res["por_participante"])[0]
    for cond in ("personalizado", "generico"):
        assert res["por_participante"][pessoa]["uar"][cond] == pytest.approx(
            _uar_esperada(linhas, pessoa, cond))
    assert res["procedencia"]["hash_das_chaves"] == an.chaves_congeladas()[1]


def test_main_recusa_politica_de_empate_desconhecida(tmp_path, monkeypatch):
    _gravar(tmp_path, _dados())
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), str(tmp_path / "s.json"),
                                      "--modo", "exploratorio",
                                      "--empate", "empate_conta_como_erro"])
    assert an.main() == 3


# 7 · a chave congelada

def test_a_politica_de_empate_esta_congelada_no_arquivo_e_em_chaves():
    congeladas, _ = an.chaves_congeladas()
    assert congeladas["empate"] == an.CHAVES["empate"] == "credito_fracionario_1_sobre_k"
    assert an.REGRAS_COM_UMA_IMPLEMENTACAO["empate"] == "credito_fracionario_1_sobre_k"
    assert "empate_no_topo" in an.CAUSAS and "empate_no_topo" in ger.CAUSAS
