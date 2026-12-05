# -*- coding: utf-8 -*-
"""A política de empate é uma só, travada nas rotas públicas e não só no miolo.

A regra: com t classes empatadas na maior nota, a gravação vale 1/t se a
verdadeira está entre elas e 0 se não está (`creditos_no_top1`). Testes que
chamam `_resultado` diretamente provam que o miolo aplica a regra; não provam
que as rotas públicas passam por ele. Um esquema que
voltasse a calcular a acurácia à mão (`modelo.predict` contra o rótulo, que é
o desempate alfabético do sklearn) continuaria com toda a suíte verde, e
favoreceria as condições com classificador contra o Genérico, entrando direto
no ganho reportado.

O que este arquivo trava, cada item um modo de regressão distinto:
  1. as cinco rotas (`avaliar_loo`, `avaliar_loso`, `avaliar_treino_teste`,
     `avaliar_transcricao` e o reporte de abstenção) dão o mesmo 1/t ao
     mesmo empate;
  2. a regra está escrita uma vez em `src/evaluate.py`; cópias iguais hoje
     são lugares para divergir amanhã;
  3. o casamento de texto do Genérico, com empate entre duas frases-alvo e
     transcrição não vazia, não credita o acerto inteiro à alfabeticamente
     primeira: cada empatada vale 1/2;
  4. o `acerto` por gravação (a coluna que a análise pré-registrada consome)
     sai de `creditos_no_top1`, não de `predicao == rotulo_verdadeiro`.

Validação de engenharia: probabilidades plantadas e texto plantado. Nada aqui
diz coisa alguma sobre AFI.
"""
import ast
import pathlib

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from src import evaluate
from src.evaluate import (
    avaliar_loo, avaliar_loso, avaliar_transcricao,
    avaliar_treino_teste, creditos_no_top1, curva_de_abstencao, taxa_topk,
)


class EmpatadorTotal(BaseEstimator, ClassifierMixin):
    """Classificador de engenharia que devolve empate total em toda gravação.

    Com kNN de k pequeno e poucas frases, as probabilidades são quantizadas
    em múltiplos de 1/k e o empate de votos é frequente. O kNN do estudo
    (`KNNDesempatePeloMaisProximo`, em `src/classifier.py`) desfaz esse empate
    pelo vizinho mais próximo e só o deixa quando os vizinhos mais próximos das
    empatadas estão à mesma distância. Este classificador planta esse empate
    residual em toda gravação, e o seu `predict` devolve a classe
    alfabeticamente primeira (o `argmax` do numpy sobre probabilidades iguais):
    assim o teste separa a régua do `predict` da régua do crédito 1/t.
    """

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(str(v) for v in y)), dtype=object)
        return self

    def predict(self, X):
        return np.array([self.classes_[0]] * len(X), dtype=object)

    def predict_proba(self, X):
        n = len(self.classes_)
        return np.full((len(X), n), 1.0 / n)


class TranscritorFixo:
    """Devolve sempre o mesmo texto: o empate vem do casamento, não do áudio."""

    def __init__(self, texto):
        self.texto = texto

    def transcrever(self, sinal, taxa):
        return self.texto


# ----------------------------------------------------------------------------
# 1 · as cinco rotas públicas dão o mesmo 1/t ao mesmo empate
# ----------------------------------------------------------------------------
def _banco_de_engenharia():
    rotulos = ["a", "b", "c", "a", "b", "c"]
    X = np.arange(len(rotulos), dtype=float).reshape(-1, 1)
    return X, rotulos


def _banco_desigual():
    """Frases em número desigual: a régua alfabética ("a" sempre) dá 2/8, o
    crédito 1/t dá 1/3 e o empate = erro dá 0, as três réguas se separam."""
    rotulos = ["a", "b", "c", "c", "a", "b", "c", "c"]
    X = np.arange(len(rotulos), dtype=float).reshape(-1, 1)
    return X, rotulos, [1, 1, 1, 1, 2, 2, 2, 2]


def test_as_rotas_de_classificador_dao_1_sobre_t_ao_empate_total():
    """Empate total entre 3 classes: cada gravação vale 1/3, nas três rotas.

    O modo de falha proibido continua o mesmo: empate virar acerto inteiro por
    ordem alfabética (daria 0,25 aqui). Empate = erro daria 0.
    """
    X, rotulos, sessoes = _banco_desigual()

    loo = avaliar_loo(EmpatadorTotal(), X, rotulos)
    loso = avaliar_loso(EmpatadorTotal(), X, rotulos, sessoes)
    tt = avaliar_treino_teste(EmpatadorTotal(), X, rotulos, X, rotulos)

    for nome, resultado in (("loo", loo), ("loso", loso), ("treino_teste", tt)):
        assert resultado["acuracia"] == pytest.approx(1 / 3), (
            "{}: o empate total não valeu 1/3, ou o desempate alfabético voltou "
            "(0,25), ou o empate voltou a ser erro (0)".format(nome)
        )
        assert resultado["uar"] == pytest.approx(1 / 3)
        assert resultado["acertos"] == pytest.approx([1 / 3] * len(rotulos))
    # A matriz distribui o empate: 1/3 em cada coluna da linha da verdadeira,
    # e a diagonal soma o mesmo que os créditos.
    matriz = np.array(loo["matriz_confusao"])
    assert matriz[2] == pytest.approx([4 / 3, 4 / 3, 4 / 3]), (
        "a matriz deu a linha à primeira empatada, ou não distribuiu o empate")
    assert np.trace(matriz) == pytest.approx(sum(loo["acertos"]))


def test_a_rota_da_transcricao_da_1_sobre_2_ao_empate_entre_duas_frases_alvo():
    """O empate do Genérico que não é o da transcrição vazia.

    O caso da transcrição vazia (tudo 0,000, sentinela) é coberto em outro
    lugar. Este é outro: transcrição não vazia, equidistante de duas
    frases-alvo. O casamento devolve a alfabeticamente primeira, mas o acerto
    é 1/2 para cada uma das duas empatadas e 0 para a terceira, e a matriz
    soma 1/2 em cada empatada.
    """
    frases = {"a": "bola", "b": "bala", "c": "mesa"}
    texto = "bela"    # mesma similaridade com "bola" e com "bala"
    from src.transcritor import casar_com_frase_alvo

    rotulo, _sim, ranking = casar_com_frase_alvo(texto, frases)
    assert ranking[0][1] == pytest.approx(ranking[1][1]), (
        "o fixture deixou de ser um empate: {}, reescolha as frases".format(ranking)
    )
    assert rotulo == "a", "o casamento deixou de desempatar por ordem alfabética"

    sinais = [np.zeros(16), np.zeros(16)]
    resultado = avaliar_transcricao(
        sinais, ["b", "c"], frases, TranscritorFixo(texto), 16000
    )
    assert resultado["predicoes"] == ["a", "a"], (
        "a predição deixou de ser a alfabeticamente primeira do empate"
    )
    # "b" empata com "a" no topo: 1/2. "c" fica fora do empate: 0. A régua
    # alfabética daria 0 às duas; empate = erro também; a otimista daria 1/2.
    assert resultado["acertos"] == pytest.approx([0.5, 0.0])
    assert resultado["acuracia"] == pytest.approx(0.25)
    assert resultado["uar"] == pytest.approx(0.25)
    assert resultado["matriz_confusao"][1] == pytest.approx([0.5, 0.5, 0.0]), (
        "a matriz precisa distribuir o empate entre as duas empatadas"
    )
    assert resultado["matriz_confusao"][2] == pytest.approx([0.5, 0.5, 0.0])


def test_a_curva_de_abstencao_usa_a_mesma_regua_no_limiar_zero():
    """Limiar 0,0 é o comportamento atual (o sistema não se cala): cobertura
    1,0 e as mesmas métricas do resultado; se divergirem, há duas réguas."""
    classes = ["a", "b", "c"]
    verdadeiros = ["a", "b", "c", "a"]
    probs = np.array([
        [1 / 3, 1 / 3, 1 / 3],     # empate total
        [0.2, 0.6, 0.2],           # acerta
        [0.5, 0.5, 0.0],           # empate parcial, verdadeiro fora
        [0.9, 0.05, 0.05],         # acerta
    ])
    curva = curva_de_abstencao(verdadeiros, probs, classes)
    no_zero = [ponto for ponto in curva if ponto["limiar"] == 0.0][0]
    resultado = evaluate._resultado("loo", verdadeiros, ["a"] * 4, probs, classes)
    assert no_zero["cobertura"] == pytest.approx(1.0)
    assert no_zero["acuracia_coberta"] == pytest.approx(resultado["acuracia"])
    assert no_zero["uar_coberta"] == pytest.approx(resultado["uar"])


# ----------------------------------------------------------------------------
# 2 · toda rota de avaliação usa o resultado comum
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "rota",
    ["avaliar_loo", "avaliar_loso", "avaliar_treino_teste", "avaliar_transcricao"],
)
def test_toda_rota_de_avaliacao_passa_pelo_resultado_comum(rota):
    """Cada rota pública tem de empacotar por `_resultado`.

    O modo de falha que isto pega: uma rota que volte a calcular a acurácia
    no próprio corpo; a suíte inteira continuaria verde, porque os testes do
    miolo chamam `_resultado` direto.
    """
    arvore = ast.parse(pathlib.Path(evaluate.__file__).read_text(encoding="utf-8"))
    corpo = next(
        no for no in arvore.body
        if isinstance(no, ast.FunctionDef) and no.name == rota
    )
    chamadas = {
        no.func.id for no in ast.walk(corpo)
        if isinstance(no, ast.Call) and isinstance(no.func, ast.Name)
    }
    assert "_resultado" in chamadas, (
        "{} não chama `_resultado`: ou mudou de nome, ou voltou a medir por "
        "conta própria, e medir por conta própria (`predict` contra o rótulo) "
        "desempata pela ordem alfabética do sklearn em vez do posto "
        "pessimista".format(rota)
    )


# ----------------------------------------------------------------------------
# 3 · o `acerto` por gravação não pode vir da predição
# ----------------------------------------------------------------------------
def test_acerto_por_gravacao_diverge_da_predicao_em_empate():
    """A coluna `acerto` do `acertos.csv` (análise pré-registrada) sai daqui.

    Derivá-la de `predicao == rotulo_verdadeiro` colocaria a régua alfabética
    dentro da análise confirmatória, discordando da `uar` do mesmo resultado.
    Este teste torna a divergência visível a quem escrever ou alterar o
    exportador do `acertos.csv`.
    """
    classes = ["a", "b"]
    verdadeiros = ["a", "b"]
    probs = np.array([[0.5, 0.5], [0.5, 0.5]])
    predicoes = ["a", "a"]                       # desempate alfabético

    pela_regua = creditos_no_top1(verdadeiros, probs, classes)
    pela_predicao = [float(p == v) for p, v in zip(predicoes, verdadeiros)]

    assert pela_regua == [0.5, 0.5]
    assert pela_predicao == [1.0, 0.0]
    assert pela_regua != pela_predicao, (
        "se as duas coincidirem neste fixture, o fixture parou de ter empate "
        "e o teste parou de proteger o que dizia proteger"
    )


def test_o_acerto_por_gravacao_reconstroi_a_acuracia_e_a_uar():
    """A régua por gravação e as métricas agregadas são a mesma conta."""
    rng = np.random.default_rng(20260924)
    classes = ["a", "b", "c"]
    # probabilidades quantizadas em 1/3 (o regime do kNN com k=3): empates
    # são a regra, e é nesse regime que as réguas divergiriam se divergissem.
    sorteio = rng.integers(0, 4, size=(60, 3))
    probs = sorteio / np.maximum(sorteio.sum(axis=1, keepdims=True), 1)
    probs[sorteio.sum(axis=1) == 0] = 1 / 3
    verdadeiros = [classes[i] for i in rng.integers(0, 3, size=60)]

    acertos = creditos_no_top1(verdadeiros, probs, classes)
    assert any(0 < a < 1 for a in acertos), "o fixture deixou de ter empate"
    resultado = evaluate._resultado(
        "loo", verdadeiros, ["a"] * 60, probs, classes
    )
    assert resultado["acertos"] == pytest.approx(acertos)
    assert resultado["acuracia"] == pytest.approx(float(np.mean(acertos)))
    recalls = [
        float(np.mean([a for a, v in zip(acertos, verdadeiros) if v == classe]))
        for classe in sorted(set(verdadeiros))
    ]
    assert resultado["uar"] == pytest.approx(float(np.mean(recalls)))


# ----------------------------------------------------------------------------
# 4 · a taxa de empate é publicada junto de toda acurácia
# ----------------------------------------------------------------------------
def test_toda_avaliacao_publica_a_taxa_de_empate():
    """Sem a taxa, a política de desempate é invisível.

    A taxa de empate é publicada junto de toda acurácia: é o que permite ao
    leitor julgar o peso da política. Sem ela, ninguém sabe se a política vale
    0 ou 25 pontos.
    """
    X, rotulos = _banco_de_engenharia()
    sessoes = [1, 1, 1, 2, 2, 2]
    frases = {"a": "bola", "b": "bala", "c": "mesa"}
    resultados = {
        "loo": avaliar_loo(EmpatadorTotal(), X, rotulos),
        "loso": avaliar_loso(EmpatadorTotal(), X, rotulos, sessoes),
        "treino_teste": avaliar_treino_teste(EmpatadorTotal(), X, rotulos, X, rotulos),
        "transcricao": avaliar_transcricao(
            [np.zeros(16), np.zeros(16)], ["a", "b"], frases,
            TranscritorFixo("bela"), 16000,
        ),
    }
    for nome, resultado in resultados.items():
        for campo in ("taxa_de_empate", "n_empates", "empates_com_a_verdadeira_dentro"):
            assert campo in resultado, (
                "{}: {!r} sumiu do resultado, a regra de empate exige a taxa junto de "
                "TODA acurácia, em toda condição".format(nome, campo)
            )
        assert resultado["taxa_de_empate"] == pytest.approx(1.0), (
            "{}: todas as gravações empataram no topo e a taxa não disse "
            "isso".format(nome)
        )
        assert resultado["n_empates"] == resultado["n"]


def test_a_taxa_de_empate_e_so_reporte_e_nao_mexe_nas_metricas():
    """O modo de falha proibido: a taxa alterar o número que ela descreve."""
    classes = ["a", "b", "c"]
    verdadeiros = ["a", "b", "c", "a"]
    probs = np.array([
        [1 / 3, 1 / 3, 1 / 3],
        [0.2, 0.6, 0.2],
        [0.5, 0.5, 0.0],
        [0.9, 0.05, 0.05],
    ])
    resultado = evaluate._resultado("loo", verdadeiros, ["a"] * 4, probs, classes)
    # as métricas continuam sendo as do crédito 1/t
    acertos = creditos_no_top1(verdadeiros, probs, classes)
    assert acertos == pytest.approx([1 / 3, 1.0, 0.0, 1.0])
    assert resultado["acuracia"] == pytest.approx(float(np.mean(acertos)))
    assert resultado["top3"] == pytest.approx(
        taxa_topk(verdadeiros, probs, classes, k=3)
    )
    # 2 das 4 gravações têm topo não único (a 1ª e a 3ª)
    assert resultado["taxa_de_empate"] == pytest.approx(0.5)
    assert resultado["n_empates"] == 2


def test_empates_com_a_verdadeira_dentro_conta_so_onde_a_politica_pesa():
    """O número que responde "a política vale quanto?" nesta avaliação.

    Não é o mesmo que `n_empates`: uma gravação pode empatar no topo sem o
    rótulo verdadeiro estar no empate; aí ela vale 0 por qualquer regra.
    """
    classes = ["a", "b", "c"]
    probs = np.array([
        [0.5, 0.5, 0.0],    # 'a' empata no topo → vale 1/2
        [0.5, 0.5, 0.0],    # 'c' está fora do empate → vale 0
    ])
    resultado = evaluate._resultado("loo", ["a", "c"], ["a", "a"], probs, classes)
    assert resultado["n_empates"] == 2, "as duas gravações têm topo não único"
    assert resultado["empates_com_a_verdadeira_dentro"] == 1, (
        "só a primeira tinha o rótulo verdadeiro no empate; contar a segunda "
        "inflaria o peso da política"
    )
    assert resultado["acertos"] == [0.5, 0.0]
    assert resultado["acuracia"] == pytest.approx(0.25)


# As versões pessimista e otimista são sensibilidade, e têm de parecer uma
#
# A regra que decide é o crédito 1/t. Empate = erro (limite inferior), empate a
# favor da verdadeira (limite superior) e a taxa de empate por sistema são
# relatados só como sensibilidade.

def test_as_versoes_pessimista_e_otimista_saem_em_blocos_proprios_e_rotulados():
    """Os números extremos não podem parecer alternativa legítima à acurácia.

    Dois campos soltos com nome parecido ao lado de `acuracia` são lidos como
    "a outra acurácia". Em bloco próprio, quem for citar o número passa pela
    palavra `sensibilidade` e pela frase que diz que ele não decide.
    """
    classes = ["a", "b", "c"]
    probs = np.array([
        [0.5, 0.5, 0.0],    # 'a' verdadeiro, empatado no topo → a política recusou
        [0.5, 0.5, 0.0],    # 'c' verdadeiro, fora do empate → nada foi recusado
    ])
    r = evaluate._resultado("loo", ["a", "c"], ["a", "a"], probs, classes)

    for nome in ("sensibilidade_pessimista_do_empate",
                 "sensibilidade_otimista_do_empate"):
        bloco = r.get(nome)
        assert bloco, "{} sumiu do resultado".format(nome)
        assert "sensibilidade" in bloco["papel"], (
            "o bloco não se declara sensibilidade, sem isso ele vira "
            "alternativa à acurácia oficial")
        assert "1/t" in bloco["papel"], (
            "o bloco não diz qual regra decide; declarar-se sensibilidade sem "
            "nomear a régua oficial deixa a pergunta aberta")

    # Os números cercam a regra: 0 (empate = erro) <= 0,25 <= 0,5 (a favor)
    assert r["acuracia"] == pytest.approx(0.25)
    assert r["sensibilidade_pessimista_do_empate"]["acuracia"] == pytest.approx(0.0)
    assert r["sensibilidade_otimista_do_empate"]["acuracia"] == pytest.approx(0.5)
    # UAR: 'a' vale 1/2 (0 e 1 nos limites), 'c' vale 0 em qualquer regra
    assert r["uar"] == pytest.approx(0.25)
    assert r["sensibilidade_pessimista_do_empate"]["uar"] == pytest.approx(0.0)
    assert r["sensibilidade_otimista_do_empate"]["uar"] == pytest.approx(0.5)


def test_a_sensibilidade_pessimista_se_declara_limite_inferior():
    classes = ["a", "b"]
    probs = np.array([[0.5, 0.5]])
    r = evaluate._resultado("loo", ["a"], ["a"], probs, classes)
    assert "limite inferior" in r["sensibilidade_pessimista_do_empate"]["nota"]


def test_a_sensibilidade_otimista_se_declara_limite_superior():
    """Ela supõe que todo empate com o rótulo dentro seria resolvido a favor.

    A régua alfabética do sklearn não garante isso: ela acerta por acidente
    do nome da classe. Sem a palavra `LIMITE SUPERIOR` o número seria lido como
    "a acurácia que teríamos com outro desempate", que é afirmação mais forte.
    """
    classes = ["a", "b"]
    probs = np.array([[0.5, 0.5]])
    r = evaluate._resultado("loo", ["a"], ["a"], probs, classes)
    assert "limite superior" in r["sensibilidade_otimista_do_empate"]["nota"]


def test_sem_empate_nenhum_a_sensibilidade_nao_inventa_ganho():
    """Sem empate, otimista e oficial coincidem, e o campo continua lá.

    Campo que some quando o valor é zero faz o leitor achar que a medida não
    foi feita. Zero medido e ausência são coisas diferentes.
    """
    classes = ["a", "b"]
    probs = np.array([[0.9, 0.1], [0.2, 0.8]])
    r = evaluate._resultado("loo", ["a", "b"], ["a", "b"], probs, classes)
    assert r["taxa_de_empate"] == pytest.approx(0.0)
    for nome in ("sensibilidade_pessimista_do_empate",
                 "sensibilidade_otimista_do_empate"):
        assert r[nome]["acuracia"] == pytest.approx(r["acuracia"])
        assert r[nome]["uar"] == pytest.approx(r["uar"])


# ----------------------------------------------------------------------------
# 5 · o empate 1-1-1 do kNN real (k=3)
# ----------------------------------------------------------------------------
def test_o_empate_1_1_1_do_knn_real_k3_e_desempatado_pelo_mais_proximo():
    """Os testes acima usam um classificador de engenharia. Este usa o kNN real
    do projeto, pela fábrica (`criar_knn(3)`).

    Regra: no empate 1-1-1 os três vizinhos são de três frases, e vence a do
    vizinho mais perto. O modo de falha que continua proibido é o desempate
    alfabético; por isso o segundo caso tem a verdadeira "b" mais perto e "a"
    empatada nos votos: pela ordem de `classes_` sairia "a".

    Validação de engenharia: pontos plantados em uma dimensão.
    """
    from src.classifier import criar_knn

    X_treino = np.array([[-1.0], [0.0], [1.0]])
    y_treino = ["c", "a", "b"]

    # caso 1: a verdadeira ("a") é a do vizinho mais próximo
    r = avaliar_treino_teste(criar_knn(3), X_treino, y_treino,
                             np.array([[0.1]]), ["a"])
    assert r["desempate_pelo_vizinho"]["n_empates_de_votos"] == 1
    assert r["desempate_pelo_vizinho"]["n_desfeitos_pelo_vizinho"] == 1
    assert r["n_empates"] == 0, "o empate de votos desfeito não é mais empate no topo"
    assert r["acuracia"] == pytest.approx(1.0)
    assert r["predicoes"] == ["a"]

    # caso 2: a verdadeira ("b") é a mais próxima; a alfabética daria "a"
    r = avaliar_treino_teste(criar_knn(3), X_treino, y_treino,
                             np.array([[0.9]]), ["b"])
    assert r["predicoes"] == ["b"], "o desempate voltou a ser alfabético"
    assert r["acuracia"] == pytest.approx(1.0)
    assert r["uar"] == pytest.approx(1.0)

    # caso 3: a verdadeira ("a") está empatada nos votos mas não é a mais
    # próxima; o desempate dá "b", e isso é erro: o desempate do kNN decide
    # antes do crédito 1/t, que só vale para o empate que sobra
    r = avaliar_treino_teste(criar_knn(3), X_treino, y_treino,
                             np.array([[0.6]]), ["a"])
    assert r["predicoes"] == ["b"]
    assert r["acuracia"] == pytest.approx(0.0)
