"""Classificadores do Personalizado e do Entre-pessoas (campo 15).

Todo classificador é um `Pipeline` do scikit-learn com duas etapas:

    Pipeline([("padronizador", StandardScaler()),
              ("classificador", <vizinho mais próximo ou regressão logística>)])

O `StandardScaler` padroniza cada dimensão para média zero e desvio-padrão um, com a média
e o desvio estimados só nas gravações de treino do classificador. O vizinho mais próximo usa
distância euclidiana; a regressão logística é a do scikit-learn com os parâmetros padrão e
limite de 2.000 iterações; sem convergir nesse limite, vale o último ajuste, com o aviso
registrado (campo 15; `RegressaoLogisticaComAviso` e `registrar_convergencia`). A semente
42 vale para o estado global do numpy (`aplicar_semente_global`, chamada no começo do treino e
do lote oficial) e para os classificadores.

Com mais de um vizinho (bancos de engenharia), `KNNDesempatePeloMaisProximo` resolve o
empate de votos pela frase do vizinho mais próximo entre as empatadas. As fábricas devolvem
instâncias novas, ainda não treinadas.
"""
from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# Quanto o vencedor do desempate ganha (e os perdedores do empate perdem, em partes iguais) no
# vetor de votos.
DELTA_DO_DESEMPATE = 1e-6
# Igualdade numérica de distâncias (ruído de ponto flutuante), não critério científico: relativa
# 1e-9 está ~7 ordens acima do erro de arredondamento de float64 e muito abaixo de qualquer
# diferença real entre embeddings.
TOLERANCIA_DA_DISTANCIA = 1e-9


class KNNDesempatePeloMaisProximo(KNeighborsClassifier):
    """kNN de votos uniformes com desempate pelo vizinho mais próximo."""

    def fit(self, X, y):
        super().fit(X, y)
        # índice da classe de cada exemplo de treino, na ordem de `classes_`
        self._indice_de_classe_ = np.searchsorted(
            self.classes_, np.asarray(y, dtype=self.classes_.dtype))
        return self

    def _desempatar(self, X):
        """(votos desempatados, máscara 'havia empate de votos', máscara 'o empate foi desfeito
        pela distância').
        """
        votos = np.array(super().predict_proba(X), dtype=float, copy=True)
        distancias, vizinhos = self.kneighbors(X)
        classes_viz = self._indice_de_classe_[vizinhos]
        havia = np.zeros(len(votos), dtype=bool)
        desfeito = np.zeros(len(votos), dtype=bool)
        for i, linha in enumerate(votos):
            topo = linha.max()
            empatadas = np.flatnonzero(linha == topo)
            if len(empatadas) < 2:
                continue
            havia[i] = True
            mais_perto = np.array([
                distancias[i][classes_viz[i] == c].min() for c in empatadas])
            menor = mais_perto.min()
            if np.sum(np.isclose(mais_perto, menor, rtol=TOLERANCIA_DA_DISTANCIA,
                                 atol=0.0)) > 1:
                continue   # empate residual: fica, e vale 1/t no acerto
            vencedora = empatadas[int(np.argmin(mais_perto))]
            perdedoras = [c for c in empatadas if c != vencedora]
            linha[vencedora] += DELTA_DO_DESEMPATE
            linha[perdedoras] -= DELTA_DO_DESEMPATE / len(perdedoras)
            desfeito[i] = True
        return votos, havia, desfeito

    def predict_proba(self, X):
        return self._desempatar(X)[0]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def empates_de_votos(self, X):
        """Por gravação, `(havia_empate, desfeito)`."""
        _, havia, desfeito = self._desempatar(X)
        return havia, desfeito


def criar_knn(k):
    """kNN dentro do pipeline padrão. k = quantos vizinhos votam na frase.

    Usa o desempate pelo vizinho mais próximo (`KNNDesempatePeloMaisProximo`).
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(
            "k do kNN deve ser um inteiro >= 1; veio {!r} "
            "(confira classificadores.knn.valores_k no config.yaml).".format(k)
        )
    return Pipeline(
        [
            ("padronizador", StandardScaler()),
            ("classificador", KNNDesempatePeloMaisProximo(n_neighbors=k)),
        ]
    )


def aplicar_semente_global(config):
    """Campo 15 e Protocolo, seção 3: "Seed 42 applies to the numpy global state". Fixa o estado
    global do numpy com a semente do config e a devolve. Os sorteios do igualado usam
    geradores próprios e não dependem dela."""
    semente = int(config["reprodutibilidade"]["seed"])
    np.random.seed(semente)
    return semente


# Registros abertos por `registrar_convergencia`; cada ajuste da regressão logística entra em
# todos os abertos (um treino dentro de uma avaliação conta nas duas).
_REGISTROS_ABERTOS = []

REGRA_DA_CONVERGENCIA = (
    "campo 15: sem convergir em max_iter iterações, vale o último ajuste, com o aviso "
    "registrado")


class RegressaoLogisticaComAviso(LogisticRegression):
    """`LogisticRegression` que guarda o aviso de não convergência (campo 15).

    O ajuste é o do scikit-learn, sem mudança; o `ConvergenceWarning` é capturado, guardado em
    `convergiu_` e `aviso_de_convergencia_`, lançado de novo e anotado nos registros abertos.
    Os outros avisos seguem como vieram.
    """

    def fit(self, X, y, sample_weight=None):
        with warnings.catch_warnings(record=True) as capturados:
            warnings.simplefilter("always")
            super().fit(X, y, sample_weight=sample_weight)
        avisos = [w for w in capturados if issubclass(w.category, ConvergenceWarning)]
        for w in capturados:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        self.convergiu_ = not avisos
        self.aviso_de_convergencia_ = str(avisos[-1].message) if avisos else None
        evento = {"convergiu": self.convergiu_,
                  "n_iter": int(np.max(self.n_iter_)),
                  "max_iter": int(self.max_iter),
                  "aviso": self.aviso_de_convergencia_}
        for registro in _REGISTROS_ABERTOS:
            registro.append(evento)
        return self


@contextmanager
def registrar_convergencia():
    """Junta, numa lista, um evento por ajuste da regressão logística feito dentro do bloco."""
    eventos = []
    _REGISTROS_ABERTOS.append(eventos)
    try:
        yield eventos
    finally:
        # por identidade: duas listas vazias são iguais
        del _REGISTROS_ABERTOS[next(i for i, r in enumerate(_REGISTROS_ABERTOS)
                                    if r is eventos)]


def resumo_da_convergencia(eventos):
    """O que vai ao `modelo.json`, ao `varredura.json` e ao resultado por participante."""
    sem = [e for e in eventos if not e["convergiu"]]
    return {
        "regra": REGRA_DA_CONVERGENCIA,
        "ajustes": len(eventos),
        "ajustes_sem_convergir": len(sem),
        "avisos": sorted({e["aviso"] for e in sem}),
    }


def criar_regressao_logistica(C, max_iter, seed):
    """Regressão logística dentro do pipeline padrão.

    C controla a regularização (menor = mais regularizado); max_iter dá folga para o otimizador
    convergir. Sobre a seed: com o solver padrão (lbfgs) o ajuste já é determinístico por
    natureza e o random_state é ignorado pelo sklearn, ainda assim o fixamos, para que uma
    futura troca de solver (ex.: saga) já nasça com o sorteio preso à seed do config.
    """
    return Pipeline(
        [
            ("padronizador", StandardScaler()),
            (
                "classificador",
                RegressaoLogisticaComAviso(C=C, max_iter=max_iter, random_state=seed),
            ),
        ]
    )


def criar_classificadores(config):
    """Monta o dicionário {nome: pipeline} com todos os classificadores ativos.

    (um por valor em classificadores.knn.valores_k) "regressao_logistica"
    """
    cfg = config["classificadores"]
    seed = config["reprodutibilidade"]["seed"]
    classificadores = {}

    if cfg["knn"]["ativo"]:
        valores_k = cfg["knn"]["valores_k"]
        if not valores_k:
            raise ValueError("classificadores.knn está ativo, mas valores_k está vazio.")
        for k in valores_k:
            classificadores["knn_k{}".format(k)] = criar_knn(k)

    if cfg["regressao_logistica"]["ativo"]:
        classificadores["regressao_logistica"] = criar_regressao_logistica(
            C=cfg["regressao_logistica"]["C"],
            max_iter=cfg["regressao_logistica"]["max_iter"],
            seed=seed,
        )

    if not classificadores:
        raise ValueError(
            "Nenhum classificador ativo no config.yaml, ative ao menos um em "
            "classificadores.* para o pipeline ter o que treinar."
        )
    return classificadores
