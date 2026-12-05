"""Lote oficial sintético, em memória, para os testes de escrita contra leitura do
pré-registro.

Monta registros com o mínimo que o exportador lê (resultados das três condições,
arquivos de teste com sessão, entradas de treino com sessão), com quatro frases,
três gravações de teste por frase (o mínimo da frase avaliável) e acertos
escolhidos por quem chama. Não há áudio de participante nem modelo: os
resultados saem de `evaluate._resultado`, a mesma função do caminho oficial.
Vale para o encanamento entre a avaliação e a análise, não diz nada sobre AFI.
"""
import numpy as np

from src import avaliacao_estudo, evaluate
from src.transcritor import FALHA_DO_TRANSCRITOR, SEM_CORRESPONDENCIA

FRASES = ("a", "b", "c", "d")
TEXTOS = {"a": "agua", "b": "bola", "c": "casa", "d": "dedo"}
REPETICOES = 3
TAXA = 16000


def arquivos_de_teste(pessoa, frases=FRASES, repeticoes=REPETICOES):
    """Gravações de teste na ordem (frase, repetição), sessões 5 e 6 alternadas."""
    saida = []
    for f in frases:
        for r in range(repeticoes):
            saida.append({"indice": len(saida),
                          "arquivo": "{}_s{}_{}_r{:02d}.wav".format(pessoa, 5 + r % 2, f, r),
                          "sha256": "{:064x}".format(len(saida) + 1), "rotulo": f,
                          "sessao": 5 + r % 2})
    return saida


def resultado(verdadeiros, predicoes, classes=FRASES, esquema="treino_teste"):
    """O resultado de `evaluate._resultado` com a predição dada (sem empate).

    Predição sentinela (falha ou transcrição vazia) entra com o vetor zerado,
    como no caminho oficial."""
    classes = list(classes)
    probs = []
    for p in predicoes:
        v = np.zeros(len(classes))
        if p in classes:
            v[classes.index(p)] = 1.0
        probs.append(v)
    saida = evaluate._resultado(esquema, list(verdadeiros), list(predicoes), probs, classes)
    saida["sem_correspondencia"] = sum(1 for p in predicoes if p == SEM_CORRESPONDENCIA)
    saida["n_falhas_do_transcritor"] = sum(1 for p in predicoes if p == FALHA_DO_TRANSCRITOR)
    return saida


def errar(verdadeiros, indices_errados, classes=FRASES):
    """As predições que acertam tudo menos os índices dados (erro = próxima frase)."""
    classes = list(classes)
    return [classes[(classes.index(v) + 1) % len(classes)] if i in indices_errados else v
            for i, v in enumerate(verdadeiros)]


def registro(pessoa, erros_do_personalizado=(), erros_do_generico=(), grupo="afi",
             repeticoes=REPETICOES):
    arquivos = arquivos_de_teste(pessoa, repeticoes=repeticoes)
    verdadeiros = [a["rotulo"] for a in arquivos]
    generico = resultado(verdadeiros, errar(verdadeiros, set(erros_do_generico)),
                         esquema="transcricao")
    generico["transcricoes"] = ["" for _ in verdadeiros]
    generico["similaridades"] = [0.0 for _ in verdadeiros]
    generico["rankings"] = [[] for _ in verdadeiros]
    resultados = {
        "generico": generico,
        "entre_pessoas": resultado(verdadeiros, verdadeiros),
        "personalizado": resultado(verdadeiros,
                                   errar(verdadeiros, set(erros_do_personalizado))),
    }
    return {"participante": pessoa, "grupo": grupo, "resultados": resultados,
            "contrastes_uar": avaliacao_estudo._contrastes_uar(resultados),
            "indisponiveis": {}, "arquivos_teste": arquivos,
            "indices_teste": [a["indice"] for a in arquivos],
            "classes": list(FRASES), "n": len(arquivos), "gravacoes_excluidas": []}


def entradas_de_treino(pessoa, frases=FRASES):
    """Duas gravações de treino por frase em cada sessão de treino."""
    return [{"arquivo": "{}_s{}_{}_t{}.wav".format(pessoa, s, f, k),
             "sha256_audio": "{}{}{}{}".format(pessoa, s, f, k), "rotulo": f,
             "conjunto": "treino", "grupo": "afi", "sessao": s}
            for f in frases for s in (1, 2) for k in range(2)]


def lote(registros):
    return {"esquema": "avaliacao_oficial",
            "participantes": [r["participante"] for r in registros],
            "condicoes": list(avaliacao_estudo.CONDICOES_OFICIAIS),
            "registros": registros,
            "entradas": {r["participante"]: entradas_de_treino(r["participante"])
                         for r in registros}}


def sinal_que_diz(frase, amostras=1600, frases=FRASES):
    """Sinal sintético cuja amplitude codifica a frase que o pontuador falso "ouve"."""
    return np.full(amostras, 0.1 * (list(frases).index(frase) + 1), dtype=np.float32)


class PontuadorFalso:
    """A amplitude do sinal diz qual frase foi dita; a frase dita tem nota -1 e as
    outras -5 (com áudio); diante de silêncio todas têm -2.

    `recusar_audio` recusa todo pedido com áudio (falha em todas as gravações);
    `recusar_silencio` recusa o silêncio (só a calibrada falha)."""

    def __init__(self, textos=TEXTOS, recusar_audio=False, recusar_silencio=False):
        self.por_texto = {t: r for r, t in textos.items()}
        self.ordem = sorted(textos)
        self.recusar_audio = recusar_audio
        self.recusar_silencio = recusar_silencio

    def pontuar(self, sinal, taxa, textos):
        sinal = np.asarray(sinal)
        silencio = not sinal.any()
        if silencio and self.recusar_silencio:
            raise ValueError("silêncio recusado (falso)")
        if not silencio and self.recusar_audio:
            raise ValueError("áudio recusado (falso)")
        dita = None if silencio else self.ordem[
            int(round(float(np.max(np.abs(sinal))) * 10)) - 1]
        saida = []
        for t in textos:
            rotulo = self.por_texto[t.rstrip(".").lower()] if t.rstrip(".").lower() in \
                self.por_texto else None
            nota = -2.0 if dita is None else (-1.0 if rotulo == dita else -5.0)
            saida.append({"log_verossimilhanca": nota,
                          "tokens_pontuados": len(t.split()) + 1})
        return saida
