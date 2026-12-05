"""Testes da avaliação (src/evaluate.py).

Dados sintéticos com estrutura conhecida: quando os aglomerados são separáveis
sabemos que o LOO deve acertar tudo; quando os rótulos são embaralhados,
sabemos que deve cair para perto do acaso. As métricas são testadas também
contra casos calculados à mão.
"""
import copy

import numpy as np
import pytest

from src.classifier import criar_knn, criar_regressao_logistica
from src.config import carregar_config
from src import evaluate
from src.evaluate import (
    avaliar_loo,
    avaliar_preparo,
    avaliar_treino_teste,
    figura_matriz_confusao,
    taxa_topk,
)

SEED = 42


@pytest.fixture()
def config():
    return copy.deepcopy(carregar_config())


def aglomerados(n_por_classe=6, centros=(0.0, 5.0, -5.0), dim=8, escala=0.4):
    """Embeddings sintéticos com classes bem separadas (estrutura conhecida)."""
    rng = np.random.default_rng(SEED)
    nomes = ["classe_{}".format(i) for i in range(len(centros))]
    X = np.vstack(
        [rng.normal(loc=c, scale=escala, size=(n_por_classe, dim)) for c in centros]
    ).astype(np.float32)
    y = sum([[nome] * n_por_classe for nome in nomes], [])
    return X, y


# ----------------------------------------------------------------------------
# taxa_topk contra casos calculados à mão
# ----------------------------------------------------------------------------
def test_topk_calculado_a_mao():
    classes = ["a", "b", "c", "d"]
    #                a    b    c    d
    probas = [
        [0.70, 0.20, 0.05, 0.05],  # verdadeiro "a": 1º lugar  → conta no top-3
        [0.40, 0.30, 0.20, 0.10],  # verdadeiro "c": 3º lugar  → conta no top-3
        [0.40, 0.30, 0.20, 0.10],  # verdadeiro "d": 4º lugar  → não conta
    ]
    verdadeiros = ["a", "c", "d"]
    assert taxa_topk(verdadeiros, probas, classes, k=3) == pytest.approx(2 / 3)
    assert taxa_topk(verdadeiros, probas, classes, k=1) == pytest.approx(1 / 3)
    assert taxa_topk(verdadeiros, probas, classes, k=4) == pytest.approx(1.0)


def test_topk_com_menos_classes_que_k_e_sempre_um():
    classes = ["a", "b"]
    probas = [[0.9, 0.1], [0.2, 0.8]]
    assert taxa_topk(["a", "a"], probas, classes, k=3) == 1.0


def test_topk_empates_contam_contra_e_independem_do_nome():
    """Posto pessimista: empate na fronteira do k não conta, e o resultado é o
    mesmo seja qual for o nome/posição alfabética da classe (com kNN as
    probabilidades são quantizadas e empates são a regra)."""
    classes = ["a", "b", "c", "d"]
    empatadas = [[0.4, 0.2, 0.2, 0.2]]  # 3 classes empatadas disputando 2 vagas

    assert taxa_topk(["b"], empatadas, classes, k=3) == 0.0
    assert taxa_topk(["c"], empatadas, classes, k=3) == 0.0
    assert taxa_topk(["d"], empatadas, classes, k=3) == 0.0, (
        "'d' não pode vencer o empate só por ordenar depois no alfabeto"
    )
    # 2º lugar estrito conta normalmente
    assert taxa_topk(["b"], [[0.5, 0.3, 0.1, 0.1]], classes, k=3) == 1.0


# ----------------------------------------------------------------------------
# LOO em dados de estrutura conhecida
# ----------------------------------------------------------------------------
def test_loo_acerta_tudo_em_dados_separaveis():
    X, y = aglomerados()
    resultado = avaliar_loo(criar_knn(1), X, y)

    assert resultado["acuracia"] == 1.0
    assert resultado["top3"] == 1.0
    assert resultado["n"] == len(y)
    matriz = np.asarray(resultado["matriz_confusao"])
    assert matriz.sum() == len(y), "cada gravação aparece 1 vez na matriz"
    assert np.trace(matriz) == len(y), "acurácia 1.0 → tudo na diagonal"


def test_loo_com_rotulos_embaralhados_cai_para_o_acaso():
    X, y = aglomerados(n_por_classe=8)
    rng = np.random.default_rng(SEED)
    y_embaralhado = list(rng.permutation(np.asarray(y, dtype=object)))

    resultado = avaliar_loo(criar_knn(1), X, y_embaralhado)

    # 3 classes → acaso ≈ 1/3; sem estrutura, não deve passar muito disso
    assert resultado["acuracia"] < 0.6


def test_loo_e_deterministico(config):
    X, y = aglomerados()
    cfg = config["classificadores"]["regressao_logistica"]
    clf = criar_regressao_logistica(cfg["C"], cfg["max_iter"], SEED)
    a = avaliar_loo(clf, X, y)
    b = avaliar_loo(clf, X, y)
    assert a == b


def test_loo_nao_treina_o_classificador_original():
    """O pipeline passado é um molde: cada dobra usa um clone; o original
    permanece intocado (sem estado aprendido vazando entre avaliações)."""
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    X, y = aglomerados()
    classificador = criar_knn(1)
    avaliar_loo(classificador, X, y)

    with pytest.raises(NotFittedError):
        check_is_fitted(classificador)


def test_loo_knn_com_k_maior_que_o_treino_e_erro_claro():
    X, y = aglomerados(n_por_classe=2)  # 6 gravações → treino por dobra = 5
    with pytest.raises(ValueError, match="k=7"):
        avaliar_loo(criar_knn(7), X, y)


def test_loo_classe_com_um_exemplo_conta_como_erro_sem_quebrar():
    """Classe com 1 exemplo: a dobra que o deixa de fora treina sem a classe.
    A previsão não pode acertá-lo, deve contar contra, não explodir."""
    X, y = aglomerados(n_por_classe=5, centros=(0.0, 5.0))
    X = np.vstack([X, np.full((1, X.shape[1]), 20.0, dtype=np.float32)])
    y = list(y) + ["classe_rara"]

    resultado = avaliar_loo(criar_knn(1), X, y)

    assert resultado["n"] == 11
    indice_rara = resultado["classes"].index("classe_rara")
    matriz = np.asarray(resultado["matriz_confusao"])
    assert matriz[indice_rara, indice_rara] == 0, "impossível acertar a classe de 1 exemplo"
    assert resultado["acuracia"] == pytest.approx(10 / 11)
    # Orientação da matriz (a transposta falha): linha = verdadeiro,
    # coluna = previsto. A rara aconteceu 1 vez (linha soma 1) e não foi
    # prevista (coluna soma 0).
    assert matriz[indice_rara].sum() == 1
    assert matriz[:, indice_rara].sum() == 0


def test_loo_com_menos_de_duas_gravacoes_e_erro():
    with pytest.raises(ValueError, match="pelo menos 2"):
        avaliar_loo(criar_knn(1), np.zeros((1, 4)), ["a"])


def test_loo_com_uma_so_frase_e_erro():
    with pytest.raises(ValueError, match="2 frases"):
        avaliar_loo(criar_knn(1), np.zeros((4, 4)), ["a", "a", "a", "a"])


def test_loo_logistica_com_dobra_de_classe_unica_e_erro_claro(config):
    """2 frases, uma com 1 só gravação: a dobra que a deixa de fora treina
    com uma classe, a regressão logística não aceita, e o erro deve ser
    nosso (PT-BR, com contagem e orientação), não o do sklearn em inglês."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(5, 4)).astype(np.float32)
    y = ["agua", "agua", "agua", "agua", "dor"]
    cfg = config["classificadores"]["regressao_logistica"]

    with pytest.raises(ValueError, match="grave mais exemplos"):
        avaliar_loo(criar_regressao_logistica(cfg["C"], cfg["max_iter"], SEED), X, y)


def test_loo_logistica_com_tres_frases_e_rara_conta_contra(config):
    """Com 3+ frases a dobra sem a rara ainda tem 2 classes: a logística
    roda e a rara conta como erro, espelho do teste do kNN."""
    X, y = aglomerados(n_por_classe=5)
    X = np.vstack([X, np.full((1, X.shape[1]), 20.0, dtype=np.float32)])
    y = list(y) + ["classe_rara"]
    cfg = config["classificadores"]["regressao_logistica"]

    resultado = avaliar_loo(criar_regressao_logistica(cfg["C"], cfg["max_iter"], SEED), X, y)

    indice_rara = resultado["classes"].index("classe_rara")
    matriz = np.asarray(resultado["matriz_confusao"])
    assert matriz[indice_rara, indice_rara] == 0
    assert matriz.sum() == resultado["n"]


def test_top3_maior_que_top1_em_cenario_confundivel():
    """Geometria 1-D calculada à mão (4 frases, kNN k=3): dois pontos da
    classe 'a' vivem na fronteira com 'b' e perdem o top-1 por 2 votos a 1, mas o rótulo verdadeiro fica em 2º lugar estrito e conta no top-3.
    Falha com as trocas 'top3 com k=1' e 'top3 := acuracia'."""
    valores_e_rotulos = [
        (0.00, "a"), (0.10, "a"), (0.62, "a"), (0.66, "a"),
        (0.70, "b"), (0.80, "b"), (0.90, "b"),
        (5.00, "c"), (5.10, "c"), (5.20, "c"),
        (-5.00, "d"), (-5.10, "d"), (-5.20, "d"),
    ]
    X = np.array([[v] for v, _ in valores_e_rotulos], dtype=np.float32)
    y = [rotulo for _, rotulo in valores_e_rotulos]

    resultado = avaliar_loo(criar_knn(3), X, y)

    # três dobras perdem o top-1 por 2 votos a 1 na fronteira a/b:
    #   0.62 → vizinhos 0.66(a), 0.70(b), 0.80(b)  → prevê b (verdadeiro: a)
    #   0.66 → vizinhos 0.62(a), 0.70(b), 0.80(b)  → prevê b (verdadeiro: a)
    #   0.70 → vizinhos 0.66(a), 0.62(a), 0.80(b)  → prevê a (verdadeiro: b)
    # nas três, o rótulo verdadeiro tem p=1/3 (2º lugar estrito) → top-3 acerta.
    assert resultado["acuracia"] == pytest.approx(10 / 13)
    assert resultado["top3"] == 1.0
    assert resultado["top3"] > resultado["acuracia"]


# ----------------------------------------------------------------------------
# Treino/teste (o esquema da condição genérico)
# ----------------------------------------------------------------------------
def test_treino_teste_em_dados_separaveis():
    X, y = aglomerados(n_por_classe=8)
    # pontos diferentes (outra seed) tirados dos mesmos aglomerados, para avaliar
    rng = np.random.default_rng(7)
    X_aval = np.vstack(
        [rng.normal(loc=c, scale=0.4, size=(3, 8)) for c in (0.0, 5.0, -5.0)]
    ).astype(np.float32)
    y_aval = ["classe_0"] * 3 + ["classe_1"] * 3 + ["classe_2"] * 3

    resultado = avaliar_treino_teste(criar_knn(3), X, y, X_aval, y_aval)

    assert resultado["esquema"] == "treino_teste"
    assert resultado["acuracia"] == 1.0
    assert resultado["n"] == 9


def test_treino_teste_nao_treina_o_classificador_original():
    """Espelho do teste do LOO para o outro caminho: o pipeline recebido é um
    molde, a varredura reutiliza o mesmo objeto entre condições."""
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    X, y = aglomerados(n_por_classe=4)
    classificador = criar_knn(1)
    avaliar_treino_teste(classificador, X, y, X[:3], y[:3])

    with pytest.raises(NotFittedError):
        check_is_fitted(classificador)


def test_treino_teste_knn_com_k_maior_que_treino_e_erro_claro():
    X = np.zeros((4, 3), dtype=np.float32)
    y = ["a", "a", "b", "b"]
    with pytest.raises(ValueError, match="k=5"):
        avaliar_treino_teste(criar_knn(5), X, y, X[:2], y[:2])


def test_treino_teste_knn_com_k_igual_ao_treino_roda():
    """Fronteira: k == n_treino é válido e deve executar sem erro."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(4, 3)).astype(np.float32)
    y = ["a", "a", "b", "b"]
    resultado = avaliar_treino_teste(criar_knn(4), X, y, X[:2], y[:2])
    assert resultado["n"] == 2


def test_treino_teste_classe_presente_so_na_avaliacao():
    """Cenário plausível do genérico: o alvo gravou uma frase que os outros
    participantes não têm. Ela deve entrar nas classes, contar como erro e a
    matriz deve somar n, não sumir sem aviso."""
    rng = np.random.default_rng(SEED)
    X_treino = np.vstack([rng.normal(0, 0.3, (4, 3)), rng.normal(5, 0.3, (4, 3))]).astype(np.float32)
    y_treino = ["agua"] * 4 + ["dor"] * 4
    X_aval = np.vstack([rng.normal(0, 0.3, (2, 3)), rng.normal(9, 0.3, (1, 3))]).astype(np.float32)
    y_aval = ["agua", "agua", "so_do_alvo"]

    resultado = avaliar_treino_teste(criar_knn(1), X_treino, y_treino, X_aval, y_aval)

    assert "so_do_alvo" in resultado["classes"]
    matriz = np.asarray(resultado["matriz_confusao"])
    assert matriz.sum() == 3
    indice = resultado["classes"].index("so_do_alvo")
    assert matriz[indice].sum() == 1, "a gravação existe na linha do verdadeiro"
    assert matriz[:, indice].sum() == 0, "impossível ser prevista, não estava no treino"
    assert resultado["acuracia"] == pytest.approx(2 / 3)


def test_avaliar_preparo_despacha_pelos_esquemas():
    X, y = aglomerados()
    sessoes = [1 + (i % 2) for i in range(len(y))]
    preparo_loso = {"esquema": "loso", "X": X, "y": y, "sessoes": sessoes,
                    "condicao": "personalizado", "alvo": "P021"}
    resultado = avaliar_preparo(preparo_loso, criar_knn(1))
    assert resultado["condicao"] == "personalizado"
    assert resultado["alvo"] == "P021"
    assert resultado["esquema"] == "loso"
    assert resultado["acuracia"] == 1.0

    for esquema in ("bootstrap", "loo"):
        with pytest.raises(ValueError, match="desconhecido"):
            avaliar_preparo({"esquema": esquema}, criar_knn(1))


def test_figura_matriz_confusao_gera_arquivo(tmp_path):
    caminho = tmp_path / "matriz.png"
    figura_matriz_confusao([[5, 1], [0, 6]], ["agua", "dor"], caminho)
    assert caminho.exists() and caminho.stat().st_size > 0


# ----------------------------------------------------------------------------
# Esquema "transcricao" (condição genérica, ajuste 3 condições)
# ----------------------------------------------------------------------------
from src.evaluate import avaliar_transcricao  # noqa: E402


class TranscritorPorMarcador:
    """Mock: lê o marcador do sinal (valor constante) → texto controlado."""

    nome = "mock_marcador"

    def __init__(self, textos):
        self.textos = dict(textos)

    def transcrever(self, sinal, taxa):
        return self.textos[int(round(float(np.asarray(sinal)[0])))]


def _sinais_marcados(n):
    return [np.full(50, i, dtype=np.float32) for i in range(n)]


FRASES_TESTE = {"bola": "bola azul", "gato": "gato preto", "sol": "sol amarelo"}


def test_transcricao_avalia_acuracia_pelo_casamento():
    transcritor = TranscritorPorMarcador(
        {0: "bola azul", 1: "bola azul", 2: "sol amarelo"}  # a do meio erra
    )
    resultado = avaliar_transcricao(
        _sinais_marcados(3), ["bola", "gato", "sol"], FRASES_TESTE, transcritor, 16000
    )
    assert resultado["esquema"] == "transcricao"
    assert resultado["n"] == 3
    assert resultado["predicoes"] == ["bola", "bola", "sol"]
    assert abs(resultado["acuracia"] - 2 / 3) < 1e-9
    assert resultado["classes"] == ["bola", "gato", "sol"]


def test_transcricao_matriz_registra_o_casamento_devolvido():
    transcritor = TranscritorPorMarcador({0: "bola azul", 1: "gato preto"})
    resultado = avaliar_transcricao(
        _sinais_marcados(2), ["bola", "gato"], FRASES_TESTE, transcritor, 16000
    )
    posicao = {c: i for i, c in enumerate(resultado["classes"])}
    matriz = np.asarray(resultado["matriz_confusao"])
    assert resultado["acuracia"] == 1.0
    assert matriz[posicao["bola"], posicao["bola"]] == 1
    assert matriz[posicao["gato"], posicao["gato"]] == 1


def test_top3_usa_o_ranking_completo_do_casamento():
    """Verdadeiro em 2º lugar estrito no ranking: o top-1 erra e o top-3
    acerta, só passa se as similaridades de todas as frases entrarem nas
    probabilidades (um one-hot só da vencedora reprovaria aqui)."""
    frases = {"a": "aaaa bbbb", "b": "aaaa bbbc", "c": "zzzz", "d": "yyyy"}
    transcritor = TranscritorPorMarcador({0: "aaaa bbbc", 1: "zzzz"})
    resultado = avaliar_transcricao(
        _sinais_marcados(2), ["a", "c"], frases, transcritor, 16000
    )
    assert resultado["predicoes"][0] == "b", "casamento exato com a frase de b"
    assert abs(resultado["acuracia"] - 0.5) < 1e-9, "verdadeiro em 2º → erro no top-1"
    assert resultado["top3"] == 1.0, "…mas acerto no top-3 pelo ranking completo"


def test_transcritor_fora_do_contrato_e_erro():
    class TranscritorQuebrado:
        nome = "quebrado"

        def transcrever(self, sinal, taxa):
            return None

    with pytest.raises(ValueError, match="contrato"):
        avaliar_transcricao(
            _sinais_marcados(2), ["bola", "gato"], FRASES_TESTE,
            TranscritorQuebrado(), 16000,
        )


def test_transcricao_cobre_o_conjunto_fechado_inteiro():
    """A predição pode cair numa frase-alvo fora da avaliação (como na vida
    real): as classes do resultado cobrem o conjunto fechado inteiro."""
    frases = dict(FRASES_TESTE, extra="frase completamente diferente")
    transcritor = TranscritorPorMarcador({0: "frase completamente diferente", 1: "gato preto"})
    resultado = avaliar_transcricao(
        _sinais_marcados(2), ["bola", "gato"], frases, transcritor, 16000
    )
    assert resultado["predicoes"][0] == "extra"
    assert "extra" in resultado["classes"]
    assert abs(resultado["acuracia"] - 1 / 2) < 1e-9


def test_transcricao_vazia_conta_contra_no_top3():
    """Transcrição vazia empata tudo em 0.0: pelo posto pessimista (empates
    contam contra), com 4+ frases o top-3 não dá o acerto de graça."""
    frases = dict(FRASES_TESTE, extra="outra frase qualquer")
    transcritor = TranscritorPorMarcador({0: "", 1: "gato preto"})
    resultado = avaliar_transcricao(
        _sinais_marcados(2), ["bola", "gato"], frases, transcritor, 16000
    )
    assert resultado["top3"] == 0.5, "o vazio empatado em 4 classes não entra no top-3"
    assert abs(resultado["acuracia"] - 0.5) < 1e-9, (
        "posto pessimista também no top-1: 'bola' não ganha o acerto do vazio "
        "só por ser a primeira em ordem alfabética"
    )


def test_transcricao_exige_duas_frases_e_alinhamento():
    transcritor = TranscritorPorMarcador({0: "bola azul", 1: "bola azul"})
    with pytest.raises(ValueError, match="2 frases"):
        avaliar_transcricao(
            _sinais_marcados(2), ["bola", "bola"], FRASES_TESTE, transcritor, 16000
        )
    with pytest.raises(ValueError, match="difere"):
        avaliar_transcricao(
            _sinais_marcados(3), ["bola", "gato"], FRASES_TESTE, transcritor, 16000
        )
    with pytest.raises(ValueError, match="Não há gravações"):
        avaliar_transcricao([], [], FRASES_TESTE, transcritor, 16000)


def test_avaliar_preparo_despacha_transcricao_sem_classificador():
    transcritor = TranscritorPorMarcador({0: "bola azul", 1: "gato preto"})
    preparo = {
        "condicao": "generico",
        "alvo": "ENG001",
        "esquema": "transcricao",
        "sinais": _sinais_marcados(2),
        "rotulos": ["bola", "gato"],
        "frases_alvo": FRASES_TESTE,
        "transcritor": transcritor,
        "taxa": 16000,
    }
    resultado = avaliar_preparo(preparo)  # nem precisa de classificador
    assert resultado["condicao"] == "generico" and resultado["alvo"] == "ENG001"
    assert resultado["acuracia"] == 1.0


def test_transcricao_registra_transcricoes_e_similaridades_para_auditoria():
    """As transcrições intermediárias e a similaridade do casamento vencedor
    ficam no resultado, alinhadas à ordem das gravações, a evidência de por
    que o genérico casou onde casou."""
    transcritor = TranscritorPorMarcador({0: "bola azul", 1: "gato pret"})
    resultado = avaliar_transcricao(
        _sinais_marcados(2), ["bola", "gato"], FRASES_TESTE, transcritor, 16000
    )
    assert resultado["transcricoes"] == ["bola azul", "gato pret"]
    assert resultado["similaridades"][0] == 1.0, "casamento exato → similaridade 1.0"
    assert 0.0 < resultado["similaridades"][1] < 1.0, "transcrição imperfeita → < 1.0"
    assert len(resultado["similaridades"]) == len(resultado["predicoes"]) == 2
    # o ranking completo por gravação (empate alfabético ≠ casamento confiante)
    assert resultado["rankings"][0][0] == ["bola", 1.0]
    assert len(resultado["rankings"]) == 2
    assert all(len(ranking) == 3 for ranking in resultado["rankings"])


# ----------------------------------------------------------------------------
# A política de empate é a mesma nas três condições (crédito 1/t)
# ----------------------------------------------------------------------------
def test_empate_no_top1_vale_1_sobre_t_em_todos_os_esquemas():
    """Empate total entre 3 classes vale 1/3 por gravação, em todos os esquemas.

    Sem a régua comum, `loo` e `treino_teste` herdariam o desempate alfabético
    implícito do sklearn (argmax devolve o primeiro máximo). Aqui nenhuma
    gravação é de "a": a régua alfabética daria 0, o empate = erro também, e o
    crédito 1/t dá 1/3. A assimetria entre esquemas entraria direto no ganho.
    """
    from src.evaluate import _resultado

    classes = ["a", "b", "c"]
    verdadeiros = ["b", "c", "c"]
    probs = [np.array([1 / 3, 1 / 3, 1 / 3])] * 3
    # o que o sklearn devolveria em empate: sempre a alfabeticamente primeira
    predicoes_argmax = ["a", "a", "a"]

    for esquema in ("loo", "treino_teste", "transcricao"):
        resultado = _resultado(esquema, verdadeiros, predicoes_argmax, probs, classes)
        assert resultado["acuracia"] == pytest.approx(1 / 3), (
            "{}: o empate total não valeu 1/3".format(esquema)
        )
        assert resultado["uar"] == pytest.approx(1 / 3)


def test_sem_empate_a_acuracia_nao_muda():
    """A correção só morde empates: sem empate, o número é o de sempre."""
    from src.evaluate import _resultado

    classes = ["a", "b", "c"]
    verdadeiros = ["a", "b", "c"]
    probs = [
        np.array([0.7, 0.2, 0.1]),   # acerta 'a'
        np.array([0.1, 0.8, 0.1]),   # acerta 'b'
        np.array([0.6, 0.3, 0.1]),   # erra 'c' (previu 'a')
    ]
    predicoes = ["a", "b", "a"]
    resultado = _resultado("loo", verdadeiros, predicoes, probs, classes)
    assert resultado["acuracia"] == pytest.approx(2 / 3)


def test_empate_parcial_no_topo_vale_1_sobre_2_para_as_duas_empatadas():
    """Dois empatados no topo: cada um vale 1/2, o alfabético e o outro."""
    from src.evaluate import _resultado

    classes = ["a", "b", "c"]
    probs = [np.array([0.5, 0.5, 0.0])]
    assert _resultado("loo", ["a"], ["a"], probs, classes)["acuracia"] == pytest.approx(0.5)
    assert _resultado("loo", ["b"], ["a"], probs, classes)["acuracia"] == pytest.approx(0.5)
    # e a classe fora do empate segue errada, como já era
    assert _resultado("loo", ["c"], ["a"], probs, classes)["acuracia"] == pytest.approx(0.0)


def test_matriz_de_confusao_distribui_o_empate_na_linha_da_verdadeira():
    """No empate, a matriz soma 1/t em cada empatada, e a diagonal bate com o acerto.

    Sem empate, a matriz continua mostrando a predição devolvida.
    """
    from src.evaluate import _resultado

    classes = ["a", "b", "c"]
    probs = [np.array([0.5, 0.5, 0.0]),     # 'a' empata com 'b'
             np.array([0.4, 0.3, 0.3]),     # 'c' sem empate, previsto 'a'
             np.array([0.0, 0.5, 0.5])]     # 'a' fora do empate de 'b' e 'c'
    resultado = _resultado("loo", ["a", "c", "a"], ["a", "a", "b"], probs, classes)
    assert resultado["acuracia"] == pytest.approx(0.5 / 3)
    assert resultado["uar"] == pytest.approx((0.25 + 0.0) / 2)
    m = resultado["matriz_confusao"]
    assert m[0] == pytest.approx([0.5, 1.0, 0.5]), (
        "linha de 'a': 1/2 em 'a' e 'b' pela primeira, 1/2 em 'b' e 'c' pela terceira")
    assert m[2] == pytest.approx([1.0, 0.0, 0.0]), "sem empate, a predição devolvida"
    assert sum(m[i][i] for i in range(3)) == pytest.approx(sum(resultado["acertos"]))


def test_as_tres_condicoes_medem_com_a_mesma_regua():
    """Mesmas probabilidades e mesmos rótulos → mesma acurácia nos três esquemas.

    Com desempate alfabético em 'loo'/'treino_teste', este teste falharia contra
    'transcricao' sempre que houvesse empate.
    """
    from src.evaluate import _resultado

    classes = ["a", "b", "c"]
    verdadeiros = ["a", "b", "c", "a"]
    probs = [
        np.array([1 / 3, 1 / 3, 1 / 3]),   # empate total
        np.array([0.2, 0.6, 0.2]),         # acerta
        np.array([0.5, 0.5, 0.0]),         # empate parcial, verdadeiro fora
        np.array([0.9, 0.05, 0.05]),       # acerta
    ]
    predicoes = ["a", "b", "a", "a"]
    acuracias = {
        esquema: _resultado(esquema, verdadeiros, predicoes, probs, classes)["acuracia"]
        for esquema in ("loo", "treino_teste", "transcricao")
    }
    assert len(set(acuracias.values())) == 1, (
        "esquemas divergiram na mesma evidência: {}".format(acuracias)
    )
    # 1/3 (empate total com 'a' dentro) + 1 + 0 (fora do empate) + 1
    assert acuracias["loo"] == pytest.approx((1 / 3 + 2) / 4)


def test_uar_da_o_mesmo_peso_a_cada_frase_observada():
    """Classe majoritária não domina a métrica primária (UAR).

    Há 8/10 acertos na classe ``a`` e 0/2 na classe ``b``. A acurácia bruta é
    2/3, mas a UAR é a média dos recalls (0,8 + 0,0) / 2 = 0,4.
    """
    from src.evaluate import _resultado

    verdadeiros = ["a"] * 10 + ["b"] * 2
    predicoes = ["a"] * 8 + ["b"] * 2 + ["a"] * 2
    probabilidades = [
        np.array([0.9, 0.1]) if previsto == "a" else np.array([0.1, 0.9])
        for previsto in predicoes
    ]
    resultado = _resultado(
        "treino_teste", verdadeiros, predicoes, probabilidades, ["a", "b"]
    )

    assert resultado["acuracia"] == pytest.approx(8 / 12)
    assert resultado["uar"] == pytest.approx(0.4)


def test_uar_nao_inventa_recall_para_classe_ausente_do_teste():
    """Classe existente só no treino não recebe recall zero no teste.

    ``classes`` pode ser a união treino∪teste em ``avaliar_treino_teste``. A
    UAR descreve as frases efetivamente observadas no conjunto avaliado;
    a cobertura de classes é verificada separadamente pela rota comum.
    """
    from src.evaluate import _resultado

    resultado = _resultado(
        "treino_teste",
        ["a", "a"],
        ["a", "a"],
        [np.array([0.9, 0.1]), np.array([0.8, 0.2])],
        ["a", "b"],
    )

    assert resultado["uar"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Transcrição vazia conta como erro e fica contada
# ---------------------------------------------------------------------------
def test_transcricao_vazia_conta_como_erro_e_nao_como_acerto_por_sorte():
    """Transcrição vazia não é creditada à primeira frase alfabética.

    Aqui as três gravações voltam vazias: acurácia e UAR têm de ser **zero**.
    Se a sentinela entrasse no universo de classes, o empate alfabético
    devolveria acerto a uma delas.
    """
    transcritor = TranscritorPorMarcador({0: "", 1: "   ", 2: "..."})
    r = avaliar_transcricao(
        _sinais_marcados(3), ["bola", "gato", "sol"], FRASES_TESTE, transcritor, 16000
    )
    assert r["acuracia"] == 0.0
    assert r["uar"] == 0.0
    assert r["sem_correspondencia"] == 3


def test_a_contagem_de_sem_correspondencia_separa_nao_transcreveu_de_errou():
    """São leituras diferentes, e o número precisa distingui-las.

    "O genérico acertou 33%" não diz se ele errou a frase ou não produziu
    texto nenhum, e a segunda hipótese aponta para o transcritor, não para o
    piso do estudo.
    """
    so_errou = TranscritorPorMarcador(
        {0: "gato preto", 1: "sol amarelo", 2: "bola azul"}  # todas trocadas
    )
    r = avaliar_transcricao(
        _sinais_marcados(3), ["bola", "gato", "sol"], FRASES_TESTE, so_errou, 16000
    )
    assert r["acuracia"] == 0.0
    assert r["sem_correspondencia"] == 0, (
        "errar a frase e não transcrever dão a mesma acurácia e são coisas "
        "diferentes, é esta contagem que as separa"
    )


def test_a_sentinela_nao_entra_no_universo_de_classes():
    """A guarda da avaliação comum recusa comparar matrizes com universos diferentes.

    Pôr a sentinela nas classes derrubaria o genérico da avaliação comum. A
    régua tem de ser a mesma para as três condições.
    """
    from src.transcritor import SEM_CORRESPONDENCIA

    transcritor = TranscritorPorMarcador({0: "", 1: "gato preto", 2: "sol amarelo"})
    r = avaliar_transcricao(
        _sinais_marcados(3), ["bola", "gato", "sol"], FRASES_TESTE, transcritor, 16000
    )
    assert SEM_CORRESPONDENCIA not in r["classes"]
    assert r["classes"] == sorted(FRASES_TESTE)
    assert r["sem_correspondencia"] == 1


# ----------------------------------------------------------------------------
# Abstenção: desligada por padrão; quando ligada, só reporta.
# ----------------------------------------------------------------------------
def test_abstencao_sai_desligada_e_nao_aparece_no_resultado():
    X_treino = [[0.0], [0.0], [1.0], [1.0]]
    y_treino = ["a", "a", "b", "b"]
    resultado = evaluate.avaliar_treino_teste(
        criar_knn(1), X_treino, y_treino,
        [[0.0], [1.0]], ["a", "b"],
    )
    assert "abstencao" not in resultado


def test_ligar_a_abstencao_nao_muda_nenhum_numero_primario():
    """O invariante que separa reporte de decisão."""
    X_treino = [[0.0], [0.0], [1.0], [1.0]]
    y_treino = ["a", "a", "b", "b"]
    argumentos = (criar_knn(1), X_treino, y_treino,
                  [[0.0], [1.0]], ["a", "b"])

    desligada = evaluate.avaliar_treino_teste(*argumentos)
    ligada = evaluate.avaliar_treino_teste(*argumentos, reportar_abstencao=True)

    for chave in ("uar", "acuracia", "top3", "n", "matriz_confusao", "predicoes"):
        assert ligada[chave] == desligada[chave], chave
    assert set(ligada) - set(desligada) == {"abstencao"}
    assert ligada["abstencao"]["limiar_escolhido"] is None, (
        "escolher o limiar aqui fixaria uma escolha que cabe ao pesquisador responsável"
    )


def test_a_curva_comeca_no_comportamento_de_hoje():
    """Limiar 0 é o sistema atual: responde sempre, cobertura 1,0."""
    curva = evaluate.curva_de_abstencao(
        ["a", "b"], [[0.9, 0.1], [0.4, 0.6]], ["a", "b"],
    )
    primeiro = curva[0]
    assert primeiro["limiar"] == 0.0
    assert primeiro["cobertura"] == 1.0
    assert primeiro["n_coberto"] == 2


def test_subir_o_limiar_reduz_cobertura_e_a_metrica_sai_so_das_cobertas():
    """O ponto da curva: calar nas incertas deve melhorar o acerto do resto."""
    verdadeiros = ["a", "b", "a"]
    # a 3ª é uma quase-moeda e está errada; as duas primeiras são confiantes e certas
    probabilidades = [[0.95, 0.05], [0.05, 0.95], [0.48, 0.52]]
    curva = {p["limiar"]: p for p in evaluate.curva_de_abstencao(
        verdadeiros, probabilidades, ["a", "b"])}

    assert curva[0.0]["cobertura"] == 1.0
    assert curva[0.0]["acuracia_coberta"] == pytest.approx(2 / 3)
    assert curva[0.9]["cobertura"] == pytest.approx(2 / 3)
    assert curva[0.9]["acuracia_coberta"] == 1.0, (
        "calar na incerta tinha de deixar só as certas"
    )


def test_cobertura_zero_devolve_none_e_nao_zero():
    """'ninguém foi avaliado' e 'todos erraram' são coisas diferentes."""
    curva = {p["limiar"]: p for p in evaluate.curva_de_abstencao(
        ["a", "b"], [[0.5, 0.5], [0.5, 0.5]], ["a", "b"])}
    assert curva[0.9]["cobertura"] == 0.0
    assert curva[0.9]["n_coberto"] == 0
    assert curva[0.9]["acuracia_coberta"] is None
    assert curva[0.9]["uar_coberta"] is None


def test_o_escore_do_generico_e_rotulado_como_similaridade():
    """No Genérico o escore é similaridade de texto, não probabilidade.

    Ler a curva dele como calibração seria chamar a 'confiança' do casamento de
    probabilidade.
    """
    resultado = evaluate._resultado(
        "transcricao", ["a"], ["a"], [[1.0, 0.0]], ["a", "b"],
        reportar_abstencao=True,
    )
    assert "não é probabilidade calibrada" in resultado["abstencao"]["escore"]


def test_classe_so_no_treino_nao_vira_recall_zero_pelo_caminho_real():
    """O mesmo invariante do teste acima, mas por `avaliar_treino_teste`.

    O teste acima chama `_resultado` direto e não prova nada sobre o caminho que
    o estudo usa; este exercita `avaliar_treino_teste`.
    """
    X_treino = [[0.0], [0.0], [1.0], [1.0], [5.0], [5.0]]
    y_treino = ["a", "a", "b", "b", "so_no_treino", "so_no_treino"]

    resultado = avaliar_treino_teste(criar_knn(1), X_treino, y_treino,
                                     [[0.0], [1.0]], ["a", "b"])

    assert "so_no_treino" in resultado["classes"], (
        "a classe do treino continua no universo, a matriz precisa dela"
    )
    # A UAR é a média de 'a' e 'b' apenas: a classe ausente do conjunto
    # avaliado não tem recall observável, e um zero ali seria inventado.
    assert resultado["uar"] == pytest.approx(1.0)
