"""Sorteio registrado do Entre-pessoas igualado (campo 15; anexo, seção 6). Sintético.

Os mesmos doadores em todas as frases de uma sessão; permutação por sorteio e
sessão; segundas gravações na mesma ordem quando faltam doadores; sem mínimo por
célula. O sorteio anterior saiu do programa (campo 23).
"""
import hashlib
from collections import Counter

import numpy as np
import pytest

from src import entre_pessoas_igualado as EI

FRASES = ("a", "b", "c")


def _pool(doadores=("D1", "D2", "D3", "D4"), rep=4, faltando=()):
    pool = []
    for d in doadores:
        for s in (1, 2):
            for f in FRASES:
                if (d, f, s) in faltando:
                    continue
                for r in range(rep):
                    pool.append({"pessoa": d, "arquivo": "{}_s{}_{}_{}.wav".format(d, s, f, r),
                                 "frase": f, "sessao": s})
    return pool


def _contagem(n=2):
    return Counter({(f, s): n for f in FRASES for s in (1, 2)})


def _doadores_por_sessao(pool, indices):
    por = {}
    for i in indices:
        g = pool[i]
        por.setdefault((g["sessao"], g["frase"]), set()).add(g["pessoa"])
    return por


def test_mesmos_doadores_em_todas_as_frases_da_sessao():
    pool = _pool()
    sorteios, _ = EI.sortear_equilibrado(_contagem(2), pool, 20, 20260921, "ALVO")
    for indices in sorteios:
        por = _doadores_por_sessao(pool, indices)
        for s in (1, 2):
            conjuntos = {frozenset(por[(s, f)]) for f in FRASES}
            assert len(conjuntos) == 1, "frases da mesma sessão com vozes diferentes"
            assert len(next(iter(conjuntos))) == 2


def test_permutacao_por_sessao_varia_entre_sessoes_e_sorteios():
    pool = _pool()
    sorteios, _ = EI.sortear_equilibrado(_contagem(2), pool, 20, 20260921, "ALVO")
    pares = set()
    for indices in sorteios:
        por = _doadores_por_sessao(pool, indices)
        pares.add((frozenset(por[(1, "a")]), frozenset(por[(2, "a")])))
    assert len(pares) > 5
    assert any(a != b for a, b in pares)


def test_doador_sem_a_frase_e_pulado_e_o_proximo_da_ordem_entra():
    pool = _pool(faltando={("D1", "a", 1), ("D2", "a", 1)})
    sorteios, _ = EI.sortear_equilibrado(_contagem(2), pool, 20, 7, "ALVO")
    for indices in sorteios:
        por = _doadores_por_sessao(pool, indices)
        assert por[(1, "a")] <= {"D3", "D4"} and len(por[(1, "a")]) == 2


def test_faltando_doadores_vem_segundas_gravacoes_na_mesma_ordem_sem_reposicao():
    pool = _pool(doadores=("D1", "D2"), rep=4)
    sorteios, _ = EI.sortear_equilibrado(_contagem(3), pool, 10, 7, "ALVO")
    for indices in sorteios:
        assert len(indices) == len(set(indices)), "gravação repetida"
        conta = Counter((pool[i]["sessao"], pool[i]["frase"], pool[i]["pessoa"])
                        for i in indices)
        for s in (1, 2):
            for f in FRASES:
                # 3 gravações de 2 doadores: 2 do primeiro da ordem e 1 do segundo
                assert sorted(conta[(s, f, d)] for d in ("D1", "D2")) == [1, 2]
        # o doador com 2 gravações é o mesmo nas três frases da sessão (primeiro da ordem)
        for s in (1, 2):
            primeiros = {d for d in ("D1", "D2") for f in FRASES if conta[(s, f, d)] == 2}
            assert len(primeiros) == 1


def test_quantidade_menor_que_a_pedida_quando_os_doadores_nao_tem():
    pool = _pool(doadores=("D1",), rep=1)
    sorteios, _ = EI.sortear_equilibrado(_contagem(3), pool, 2, 7, "ALVO")
    assert all(len(s) == 6 for s in sorteios)   # 1 por frase e sessão


def test_ordem_de_consumo_do_gerador_esta_fixada():
    pool = _pool(doadores=("D1", "D2", "D3"), rep=2)
    cont = Counter({("a", 1): 2})
    (indices,), entropia = EI.sortear_equilibrado(cont, pool, 1, 20260921, "ALVO")
    rng = np.random.default_rng(np.random.SeedSequence(entropia))
    ordem = [["D1", "D2", "D3"][j] for j in rng.permutation(3)]
    esperado = []
    filas = []
    for d in ordem:
        grav = sorted((i for i, g in enumerate(pool)
                       if g["pessoa"] == d and g["frase"] == "a" and g["sessao"] == 1),
                      key=lambda i: pool[i]["arquivo"])
        filas.append([grav[j] for j in rng.permutation(len(grav))])
    esperado = [filas[0][0], filas[1][0]]
    assert indices == esperado


def test_sem_minimo_por_celula_nas_chaves_e_celula_com_zero_continua():
    p = EI.parametros_congelados()
    assert p["minimo_por_celula"] == 0
    assert p["sorteio"] == EI.SORTEIO_REGISTRADO
    pool = _pool(doadores=("D1",), rep=1, faltando={("D1", "a", 1)})
    celulas = {(c["frase"], c["sessao"]): c for c in EI.celulas_da_rodada(
        _contagem(2), pool, "ALVO", "")}
    assert celulas[("a", 1)]["usadas"] == 0 and "calculavel" not in celulas[("a", 1)]
    assert celulas[("b", 1)]["usadas"] == 1 and celulas[("b", 1)]["reduzidas"] == 1


def test_personalizado_reduzido_vai_ate_zero_na_celula_sem_doador():
    pool = _pool(doadores=("D1",), rep=1, faltando={("D1", "a", 1)})
    celulas = EI.celulas_da_rodada(_contagem(2), pool, "ALVO", "")
    treino = [(f, s) for f in FRASES for s in (1, 2) for _ in range(2)]
    sorteios, _ = EI.sortear_personalizado_reduzido(celulas, treino, 3, 20260921, "ALVO")
    for s in sorteios:
        conta = Counter(treino[i] for i in s)
        assert conta[("a", 1)] == 0 and conta[("b", 1)] == 1


def test_rodada_sem_doador_e_recusada_com_motivo():
    with pytest.raises(ValueError, match="sem doador"):
        from src.config import carregar_config
        EI.rodadas_do_alvo(carregar_config(), "ALVO", _contagem(1), [], {}, {}, [], (12, "knn_k1"),
                           "ck", (12, "knn_k1"), 2, 1, [])


# Sementes do Personalizado reduzido e das dobras da seleção do igualado (Protocolo, seção 6)

def _h(texto):
    return int.from_bytes(hashlib.sha256(texto.encode("utf-8")).digest()[:8], "big")


def test_semente_registrada_do_personalizado_reduzido():
    """Protocolo, seção 6: "the draw of the reduced Personalized system adds those of the text
    'personalizado_reduzido'" à semente do igualado da mesma rodada."""
    esperada = [20260921, _h("P007"), _h("sem:P003"), _h("personalizado_reduzido")]
    assert EI.semente_do_personalizado_reduzido(20260921, "P007", "P003") == esperada
    pool = _pool(doadores=("D1",), rep=1, faltando={("D1", "a", 1)})
    celulas = EI.celulas_da_rodada(_contagem(2), pool, "P007", "P003")
    treino = [(f, s) for f in FRASES for s in (1, 2) for _ in range(2)]
    sorteios, entropia = EI.sortear_personalizado_reduzido(celulas, treino, 3, 20260921,
                                                           "P007", "P003")
    assert entropia == esperada
    # o sorteio sai do gerador dessa semente, célula a célula em ordem de (frase, sessão)
    rng = np.random.default_rng(np.random.SeedSequence(esperada))
    linhas = {}
    for i, c in enumerate(treino):
        linhas.setdefault(c, []).append(i)
    por_celula = {(c["frase"], c["sessao"]): c for c in celulas}
    for s in sorteios:
        esperado = []
        for chave in sorted(por_celula):
            c, disp = por_celula[chave], linhas[chave]
            if c["reduzidas"] > 0:
                if c["usadas"] > 0:
                    esperado += [disp[j] for j in rng.choice(len(disp), size=c["usadas"],
                                                             replace=False)]
            else:
                esperado += disp
        assert s == sorted(esperado)


@pytest.mark.parametrize("sem", ["", "P003"])
def test_semente_registrada_de_cada_dobra_da_selecao_do_igualado(sem, monkeypatch):
    """Protocolo, seção 6: "Each round of the configuration selection of the Matched
    cross-speaker system adds the first eight bytes of the SHA-256 of 'configuracao:' followed
    by the code of whoever is left out"."""
    monkeypatch.setattr(EI, "escolher_configuracao",
                        lambda *a, **k: (12, "knn_k1", "selecionada"))
    pool = _pool(doadores=("D1", "D2", "D3", "P003"), rep=2)
    X = {12: np.zeros((len(pool), 2))}
    _c, _n, _o, dobras = EI.escolher_configuracao_igualada(
        {}, X, pool, _contagem(1), "P007", sem, None, (12, "knn_k1"), 20260921)
    restantes = sorted({"D1", "D2", "D3", "P003"} - {sem})
    assert [d["fora"] for d in dobras] == restantes
    for d in dobras:
        assert d["semente"] == [20260921, _h("P007"), _h("sem:" + sem),
                                _h("configuracao:" + d["fora"])]


def test_as_copias_das_sementes_na_analise_coincidem_com_as_do_programa():
    """`analise/estudo/h1b.py` não importa `src/`: as duas fórmulas copiadas lá têm de dar as
    mesmas sementes que as de `src/entre_pessoas_igualado.py`."""
    from analise.estudo import h1b
    for alvo, sem in (("P001", ""), ("P007", "P003"), ("P012", "P002")):
        assert h1b.semente_do_sorteio_do_igualado(20260921, alvo, sem) == (
            EI.semente_do_sorteio(20260921, alvo, sem))
        assert h1b.semente_do_personalizado_reduzido(20260921, alvo, sem) == (
            EI.semente_do_personalizado_reduzido(20260921, alvo, sem))


# Jackknife do item 8: o completo de cada rodada é refeito sem o deixado de fora

def test_completo_da_rodada_sem_k_nao_usa_k_na_selecao_nem_no_treino(monkeypatch):
    """Campo 23, item 8, e Protocolo, seção 6: "the Matched and the full cross-speaker systems
    are rebuilt without each eligible participant, including in the configuration selection".
    Três doadores; em cada rodada sem k, nenhuma linha de k chega à seleção nem ao treino do
    completo (nem do igualado)."""
    from src import evaluate
    from src.config import carregar_config
    config = carregar_config()
    doadores = ("P002", "P003", "P004")
    pool = _pool(doadores=doadores, rep=2)
    rng = np.random.default_rng(0)
    # a primeira coluna identifica o doador da linha
    X = {c: np.column_stack([[float(doadores.index(g["pessoa"])) for g in pool],
                             rng.normal(size=(len(pool), 3))]) for c in (12, 18)}
    teste = [{"frase": f} for f in FRASES for _ in range(2)]
    X_teste = {c: rng.normal(size=(len(teste), 4)) for c in (12, 18)}
    y_teste = [g["frase"] for g in teste]
    rodada = {"sem": None}
    vistos = []
    original_igualada = EI.escolher_configuracao_igualada
    original_escolher = EI.escolher_configuracao
    original_treino = evaluate.avaliar_treino_teste

    def igualada(*a, **k):
        rodada["sem"] = a[5]
        return original_igualada(*a, **k)

    def escolher(config_usado, X_por_camada, rotulos, pessoas, *a, **k):
        vistos.append((rodada["sem"], "selecao", set(pessoas)))
        return original_escolher(config_usado, X_por_camada, rotulos, pessoas, *a, **k)

    def treino(classificador, X_treino, *a, **k):
        vistos.append((rodada["sem"], "treino",
                       {doadores[int(v)] for v in np.asarray(X_treino)[:, 0]}))
        return original_treino(classificador, X_treino, *a, **k)

    monkeypatch.setattr(EI, "escolher_configuracao_igualada", igualada)
    monkeypatch.setattr(EI, "escolher_configuracao", escolher)
    monkeypatch.setattr(evaluate, "avaliar_treino_teste", treino)
    rodadas = EI.rodadas_do_alvo(config, "P001", _contagem(1), pool, X, X_teste, y_teste,
                                 (12, "knn_k1"), None, (12, "knn_k1"), 2, 20260921,
                                 list(doadores))
    assert [r["sem"] for r in rodadas] == ["", "P002", "P003", "P004"]
    for r in rodadas[1:]:
        assert r["completo"] is not None and r["completo"]["n"] == len(y_teste)
        assert "sem o participante deixado de fora" in r["origem_da_configuracao_do_completo"]
    for k in doadores:
        da_rodada = [(etapa, pessoas) for sem, etapa, pessoas in vistos if sem == k]
        assert {"selecao", "treino"} <= {etapa for etapa, _p in da_rodada}
        for etapa, pessoas in da_rodada:
            assert k not in pessoas, (k, etapa, pessoas)


def test_o_sorteio_anterior_saiu_do_motor():
    for nome in ("sortear_anterior", "semente_do_sorteio_anterior", "sortear",
                 "SORTEIO_ANTERIOR"):
        assert not hasattr(EI, nome), nome
