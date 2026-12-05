"""Avaliação dos classificadores: esquemas, medidas e gravação dos resultados.

1. Esquemas: uma sessão de treino fora de cada vez (as duas rodadas entre as sessões 1 e 2
   da seleção do Personalizado, campo 15), um doador fora de cada vez (seleção do
   Entre-pessoas) e treino e teste fixos (avaliação nas gravações de teste). `avaliar_loo`
   (uma gravação fora de cada vez) não entra na seleção nem na análise. O classificador é
   clonado e treinado de novo em cada rodada.

2. Medidas (campos 16 e 17): UAR, a média simples, entre as frases, da proporção de
   acertos de cada frase; acurácia; acerto entre as três frases de maior nota (usado só no
   desempate da seleção, com o empate contando contra); matriz de confusão. Empate na
   maior nota vale 1/k (`creditos_no_top1`, campo 20).

3. `criar_pasta_resultados` cria `results/<carimbo>_<nome>/`, `gravar_config_usado` guarda
   nela a cópia do config e `figura_matriz_confusao` desenha a matriz de confusão.
"""
from __future__ import annotations

from datetime import datetime
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # gera figuras direto em arquivo (sem janela; funciona em testes)
import matplotlib.pyplot as plt
import numpy as np
import yaml
from sklearn.base import clone

from src.config import RAIZ_PROJETO


class PaneDoTranscritor(Exception):
    """O transcritor falhou em todas as gravações de teste de uma pessoa.

    Nenhuma tentativa de reconhecimento rodou, então não há o que contar como erro: o Genérico
    fica indisponível para essa pessoa, com o motivo. Falha em parte das gravações continua
    contando como erro de reconhecimento.
    """


class PaneDoTranscritorNoAudio(PaneDoTranscritor, ValueError):
    """Pane em que o transcritor rejeitou todos os áudios (todas as falhas ValueError)."""


class PaneDoTranscritorNaInfraestrutura(PaneDoTranscritor, RuntimeError):
    """Pane com alguma falha que não é rejeição de áudio (ponte, modelo, ambiente)."""


# ----------------------------------------------------------------------------
# métricas
# ----------------------------------------------------------------------------
def postos_pessimistas(verdadeiros, probabilidades, classes):
    """Posto do rótulo verdadeiro em cada gravação, com empate contando contra.

    posto = quantas classes têm probabilidade maior ou igual à do rótulo verdadeiro, excluindo
    ele próprio. Posto 0 = acerto no top-1 sem empate.
    """
    posicao = {classe: i for i, classe in enumerate(classes)}
    postos = []
    for rotulo, probs in zip(verdadeiros, np.asarray(probabilidades)):
        p_verdadeiro = probs[posicao[rotulo]]
        postos.append(int(np.sum(probs >= p_verdadeiro) - 1))
    return postos


def marcar_sem_resposta(predicoes, classes):
    """Por gravação, se a predição está fora do universo de classes.

    Predição fora das classes é sentinela de "não houve resposta" (transcrição vazia ou falha do
    transcritor no Genérico, falha da escolha forçada). O vetor dessas gravações é todo zero, o
    que pareceria empate de todas as classes no topo; tratado como empate, daria crédito 1/K a
    quem não respondeu nada. Elas valem 0 e ficam fora da contagem de empates.
    """
    universo = {str(c) for c in classes}
    return [str(p) not in universo for p in predicoes]


def acerto_exato(valor, n_classes):
    """O acerto de uma gravação (1, 0 ou 1/t, com t até o número de frases) como fração exata.

    Frações de denominador até `n_classes` distam mais que 1/n_classes² entre si, e o ponto
    flutuante de 1/t erra menos que isso; a fração mais próxima é a exata.
    """
    return Fraction(float(valor)).limit_denominator(max(1, int(n_classes)))


def media_exata(fracoes):
    """Média de frações em aritmética exata (a ordem da soma não muda o resultado)."""
    fracoes = list(fracoes)
    return sum(fracoes, Fraction(0)) / len(fracoes)


def creditos_no_top1(verdadeiros, probabilidades, classes, sem_resposta=None):
    """Acerto de cada gravação: 1 se a frase pedida tem sozinha a maior nota, 1/k se ela
    empata na maior nota com outras k − 1 frases, 0 nos outros casos e quando o sistema não
    respondeu (campo 20)."""
    probabilidades = np.asarray(probabilidades, dtype=float)
    verdadeiros = list(verdadeiros)
    if sem_resposta is None:
        sem_resposta = [False] * len(verdadeiros)
    if len(sem_resposta) != len(verdadeiros):
        raise ValueError("sem_resposta tem {} marcas para {} gravações.".format(
            len(sem_resposta), len(verdadeiros)))
    posicao = {classe: i for i, classe in enumerate(classes)}
    creditos = []
    for rotulo, probs, calado in zip(verdadeiros, probabilidades, sem_resposta):
        p_verdadeiro = probs[posicao[rotulo]]
        if calado or np.any(probs > p_verdadeiro):
            creditos.append(0.0)
            continue
        creditos.append(1.0 / int(np.sum(probs == p_verdadeiro)))
    return creditos


def empatadas_no_topo(probabilidades, classes, sem_resposta=None):
    """Por gravação, as classes empatadas na maior nota (lista vazia sem empate).

    É o conjunto entre o qual o sorteio implícito de `creditos_no_top1` distribui a gravação; a
    matriz de confusão e o `acertos.csv` usam o mesmo conjunto. Gravação-sentinela não tem
    empate (lista vazia).
    """
    probabilidades = np.asarray(probabilidades, dtype=float)
    if probabilidades.size == 0:
        return []
    if sem_resposta is None:
        sem_resposta = [False] * len(probabilidades)
    saida = []
    for probs, calado in zip(probabilidades, sem_resposta):
        topo = np.flatnonzero(probs == probs.max())
        saida.append([] if calado or len(topo) < 2
                     else [str(classes[i]) for i in topo])
    return saida


def taxa_topk(verdadeiros, probabilidades, classes, k=3):
    """Fração das gravações cujo rótulo verdadeiro está entre os k mais prováveis.

    `probabilidades` tem uma linha por gravação, alinhada à ordem de `classes`.
    """
    verdadeiros = list(verdadeiros)
    if not verdadeiros:
        raise ValueError("Não há gravações para calcular o top-{}.".format(k))
    k_efetivo = min(k, len(classes))
    postos = postos_pessimistas(verdadeiros, probabilidades, classes)
    return sum(1 for posto in postos if posto < k_efetivo) / len(verdadeiros)


def matriz_de_confusao_esperada(verdadeiros, predicoes, probabilidades, classes,
                                sem_resposta=None):
    """Matriz de confusão com o empate distribuído: 1/t para cada empatada.

    Linha = frase verdadeira, coluna = frase respondida. Sem empate, a gravação soma 1 na coluna
    da predição. Com t classes empatadas no topo, soma 1/t em cada uma delas: é a matriz
    esperada se o empate fosse desfeito por sorteio, e a diagonal bate com o crédito do acerto.
    Dar a gravação inteira à primeira empatada faria a matriz carregar o desempate alfabético.
    Gravação-sentinela não entra (não respondeu frase nenhuma); é contada à parte por quem
    chama.
    """
    classes = [str(c) for c in classes]
    posicao = {c: i for i, c in enumerate(classes)}
    matriz = np.zeros((len(classes), len(classes)), dtype=float)
    empatadas = empatadas_no_topo(probabilidades, classes, sem_resposta)
    if sem_resposta is None:
        sem_resposta = [False] * len(verdadeiros)
    for verdadeiro, predicao, grupo, calado in zip(
            verdadeiros, predicoes, empatadas, sem_resposta):
        if calado or str(predicao) not in posicao:
            continue
        linha = posicao[str(verdadeiro)]
        if grupo:
            for c in grupo:
                matriz[linha, posicao[c]] += 1.0 / len(grupo)
        else:
            matriz[linha, posicao[str(predicao)]] += 1.0
    return matriz


def _alinhar_probabilidades(classes_globais, classes_do_modelo, probs):
    """Reordena as probabilidades de um modelo para a ordem global de classes.

    Numa dobra do LOO o modelo pode não conhecer alguma classe (ex.: classe com 1 só exemplo,
    deixado de fora); a probabilidade dela vira 0, a ausência conta contra o modelo, como deve
    ser.
    """
    alinhado = np.zeros(len(classes_globais), dtype=float)
    posicao = {classe: i for i, classe in enumerate(classes_globais)}
    for classe, p in zip(classes_do_modelo, probs):
        alinhado[posicao[classe]] = float(p)
    return alinhado


def _empates_de_votos(modelo, X):
    """`(havia_empate_de_votos, desfeito)` por linha, ou `None`.

    Só o kNN do projeto (`KNNDesempatePeloMaisProximo`) tem o método; os demais classificadores
    devolvem `None` e o bloco do reporte não sai.
    """
    estimador = modelo.steps[-1][1] if hasattr(modelo, "steps") else modelo
    if not hasattr(estimador, "empates_de_votos"):
        return None
    Xt = modelo[:-1].transform(X) if hasattr(modelo, "steps") else X
    havia, desfeito = estimador.empates_de_votos(Xt)
    return [bool(h) for h in havia], [bool(d) for d in desfeito]


def _juntar_empates(acumulado, novo):
    if novo is None:
        return None
    if acumulado is None:
        return [list(novo[0]), list(novo[1])]
    acumulado[0].extend(novo[0])
    acumulado[1].extend(novo[1])
    return acumulado


def _bloco_do_desempate(empates_de_votos, n):
    """Taxa de empate de votos do kNN antes e depois do desempate.

    `antes` = gravações em que os votos do kNN empataram no topo; `depois` = as que continuaram
    empatadas (empate residual), que valem 1/t no acerto. É só reporte: não muda acurácia, UAR
    nem top-3 (quem os muda é o próprio classificador, antes daqui).
    """
    havia, desfeito = empates_de_votos
    n_havia = int(sum(havia))
    n_desfeitos = int(sum(desfeito))
    return {
        "regra": ("empate de votos do kNN "
                  "desempatado pelo vizinho mais próximo; o que sobra empatado "
                  "vale 1/t no acerto (t = número de empatadas)"),
        "n_empates_de_votos": n_havia,
        "n_desfeitos_pelo_vizinho": n_desfeitos,
        "n_residuais": n_havia - n_desfeitos,
        "taxa_de_empate_antes": float(n_havia / n) if n else 0.0,
        "taxa_de_empate_depois": float((n_havia - n_desfeitos) / n) if n else 0.0,
    }


def _validar_knn_para_n(classificador, n_treino):
    """kNN com k maior que o treino disponível deve falhar antes, com explicação."""
    estimador = classificador.steps[-1][1] if hasattr(classificador, "steps") else classificador
    k = getattr(estimador, "n_neighbors", None)
    if k is not None and n_treino < k:
        raise ValueError(
            "kNN com k={} precisa de pelo menos {} gravações de treino por dobra; "
            "há {}. Grave mais exemplos ou use um k menor.".format(k, k, n_treino)
        )


def notas_do_top3(modelo, X, classes):
    """Notas por frase usadas no acerto entre as três primeiras opções (top-3).

    Pré-registro, campo 15: a nota de cada frase é a probabilidade na regressão logística e, no
    vizinho mais próximo, menos a menor distância às gravações de treino daquela frase (no
    espaço padronizado do pipeline). Frase sem gravação de treino recebe −inf. Devolve uma lista
    de vetores alinhados a `classes`.
    """
    from sklearn.neighbors import KNeighborsClassifier

    final = modelo[-1] if hasattr(modelo, "steps") else modelo
    X = np.asarray(X)
    if not isinstance(final, KNeighborsClassifier):
        return [_alinhar_probabilidades(classes, modelo.classes_, linha)
                for linha in modelo.predict_proba(X)]
    Xt = modelo[:-1].transform(X) if hasattr(modelo, "steps") else X
    distancias, vizinhos = final.kneighbors(Xt, n_neighbors=final.n_samples_fit_)
    rotulos_do_treino = final.classes_[final._y] if final._y.ndim == 1 else None
    if rotulos_do_treino is None:
        raise ValueError("kNN com saída múltipla não é usado neste estudo")
    saida = []
    for d, v in zip(distancias, vizinhos):
        rot = rotulos_do_treino[v]
        linha = np.full(len(classes), -np.inf)
        for j, c in enumerate(classes):
            m = rot == c
            if m.any():
                linha[j] = -float(d[m].min())
        saida.append(linha)
    return saida


def _resultado(esquema, verdadeiros, predicoes, probabilidades, classes,
               reportar_abstencao=False, empates_de_votos=None, notas_top3=None):
    """Empacota as métricas num dicionário JSON-compatível."""
    verdadeiros = [str(v) for v in verdadeiros]
    predicoes = [str(p) for p in predicoes]
    classes = list(classes)
    probabilidades = np.asarray(probabilidades, dtype=float)
    # As predições-sentinela do Genérico (transcrição vazia, `SEM_CORRESPONDENCIA`; falha do
    # transcritor, `FALHA_DO_TRANSCRITOR`) e a falha da escolha forçada chegam com o vetor todo
    # zero, que seria lido como empate de todas as classes no topo e ganharia 1/K sem resposta
    # nenhuma.
    from src.transcritor import FALHA_DO_TRANSCRITOR, SEM_CORRESPONDENCIA
    calados = marcar_sem_resposta(predicoes, classes)
    creditos = creditos_no_top1(verdadeiros, probabilidades, classes,
                                sem_resposta=calados)
    n_aval = len(verdadeiros)
    matriz = matriz_de_confusao_esperada(verdadeiros, predicoes, probabilidades,
                                         classes, sem_resposta=calados)

    # UAR e acurácia em aritmética exata a partir dos acertos (1, 0 ou 1/t), arredondadas uma
    # vez só no fim: duas configurações com a mesma UAR exata têm o mesmo número, e o empate
    # vai para a acurácia (campo 15), sem depender da ordem das frases na soma.
    def _acuracia_de(valores):
        return float(media_exata(acerto_exato(v, len(classes)) for v in valores))

    def _uar_de(valores):
        # UAR (unweighted average recall), a métrica primária comum. A média inclui as classes
        # que aparecem no conjunto avaliado; uma classe presente só no treino não tem recall
        # observável aqui e não vira zero.
        if not verdadeiros:
            return float("nan")
        exatos = [acerto_exato(v, len(classes)) for v in valores]
        return float(media_exata(
            media_exata(e for rotulo, e in zip(verdadeiros, exatos) if rotulo == classe)
            for classe in sorted(set(verdadeiros))))

    acuracia = _acuracia_de(creditos) if n_aval else 0.0

    uar = _uar_de(creditos)
    extra = {}
    if empates_de_votos is not None:
        extra["desempate_pelo_vizinho"] = _bloco_do_desempate(
            empates_de_votos, len(verdadeiros))
    if reportar_abstencao:
        # Só reporte: `uar`/`acuracia`/`top3` abaixo não mudam; o número primário é sempre o de
        # cobertura total.
        extra["abstencao"] = {
            "curva": curva_de_abstencao(verdadeiros, probabilidades, classes,
                                        sem_resposta=calados),
            "escore": ("similaridade de texto (não é probabilidade calibrada)"
                       if esquema == "transcricao" else "probabilidade do classificador"),
            "limiar_escolhido": None,
            "aviso": (
                "Curva de reporte. O limiar não foi escolhido. "
                "E sobre frases-alvo apenas esta curva mostra "
                "o custo de se calar, não o ganho: o ganho exige gravações de "
                "fala não-alvo."
            ),
        }
    # A taxa de empate sai junto de toda acurácia, para o leitor julgar quanto a política pesa.
    # As sentinelas não são empate (não houve o que desempatar) e são contadas à parte.
    empatadas = empatadas_no_topo(probabilidades, classes, sem_resposta=calados)
    com_empate = [bool(g) for g in empatadas]
    com_a_verdadeira = [bool(g) and v in g for g, v in zip(empatadas, verdadeiros)]
    fora_do_empate = {
        "sem_correspondencia": int(sum(
            1 for p in predicoes if p == SEM_CORRESPONDENCIA)),
        "falha_do_transcritor": int(sum(
            1 for p in predicoes if p == FALHA_DO_TRANSCRITOR)),
        "nota": ("Predições-sentinela: valem 0 no acerto e não entram em "
                 "n_empates, taxa_de_empate, empates_com_a_verdadeira_dentro "
                 "nem nas sensibilidades do empate."),
    }
    # As duas regras extremas, em blocos separados e rotulados.
    pessimistas = [0.0 if g else c for c, g in zip(creditos, com_empate)]
    otimistas = [1.0 if dentro else c for c, dentro in zip(creditos, com_a_verdadeira)]
    sensibilidade_pessimista = {
        "papel": ("sensibilidade, não decide nada. A regra do estudo é o "
                  "crédito 1/t no empate"),
        "acuracia": _acuracia_de(pessimistas) if n_aval else 0.0,
        "uar": _uar_de(pessimistas),
        "nota": ("limite inferior: empate conta como erro, mesmo com o rótulo "
                 "verdadeiro entre as empatadas"),
    }
    sensibilidade_otimista = {
        "papel": ("sensibilidade, não decide nada. A regra do estudo é o "
                  "crédito 1/t no empate"),
        "acuracia": _acuracia_de(otimistas) if n_aval else 0.0,
        "uar": _uar_de(otimistas),
        "nota": ("limite superior: supõe que todo empate com o rótulo "
                 "verdadeiro dentro seria resolvido a favor dele"),
    }
    return {
        "esquema": esquema,
        "n": len(verdadeiros),
        "classes": [str(c) for c in classes],
        "acuracia": acuracia,
        "uar": uar,
        "top3": float(taxa_topk(verdadeiros,
                                probabilidades if notas_top3 is None else notas_top3,
                                classes, k=3)),
        "regra_do_empate": ("crédito 1/t: com t frases empatadas no topo, a "
                            "gravação vale 1/t se a verdadeira está entre elas "
                            "e 0 se não está"),
        "taxa_de_empate": float(np.mean(com_empate)) if com_empate else 0.0,
        "n_empates": int(sum(com_empate)),
        "empates_com_a_verdadeira_dentro": int(sum(com_a_verdadeira)),
        "sentinelas_fora_do_empate": fora_do_empate,
        "sensibilidade_pessimista_do_empate": sensibilidade_pessimista,
        "sensibilidade_otimista_do_empate": sensibilidade_otimista,
        "matriz_confusao": matriz.tolist(),
        "verdadeiros": verdadeiros,
        "predicoes": predicoes,
        # O acerto por gravação que a acurácia e a UAR acima já usaram (1, 0 ou 1/t), e as
        # classes empatadas no topo de cada gravação.
        "acertos": [float(c) for c in creditos],
        "empatadas_no_topo": empatadas,
        **extra,
    }


# ----------------------------------------------------------------------------
# abstenção: desligada por padrão; só descreve
# ----------------------------------------------------------------------------
LIMIARES_DE_ABSTENCAO = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def curva_de_abstencao(verdadeiros, probabilidades, classes,
                       limiares=LIMIARES_DE_ABSTENCAO, sem_resposta=None):
    """Cobertura × acerto quando o sistema pode se calar.

    O sistema sempre responde: o casamento devolve sempre a frase mais próxima e o
    classificador sempre um vizinho. Num auxílio de comunicação doméstico, quase tudo que o
    microfone ouve não é frase-alvo; a curva mostra quanto cada condição acerta quando pode
    deixar de responder.
    """
    verdadeiros = [str(v) for v in verdadeiros]
    probabilidades = np.asarray(probabilidades, dtype=float)
    if probabilidades.size == 0:
        return []
    posicao = {classe: i for i, classe in enumerate(classes)}
    faltando = sorted(set(verdadeiros) - set(posicao))
    if faltando:
        raise ValueError(
            "curva_de_abstencao: os rótulos {} não estão entre as classes "
            "conhecidas {}.".format(faltando, sorted(posicao))
        )
    topos = probabilidades.max(axis=1)
    acertos = creditos_no_top1(verdadeiros, probabilidades, classes,
                               sem_resposta=sem_resposta)

    curva = []
    for limiar in limiares:
        cobertos = [i for i, topo in enumerate(topos) if topo >= limiar]
        n = len(cobertos)
        if n == 0:
            curva.append({
                "limiar": float(limiar), "cobertura": 0.0, "n_coberto": 0,
                "acuracia_coberta": None, "uar_coberta": None,
            })
            continue
        acuracia = float(np.mean([acertos[i] for i in cobertos]))
        rotulos_cobertos = sorted({verdadeiros[i] for i in cobertos})
        recalls = [
            float(np.mean([acertos[i] for i in cobertos if verdadeiros[i] == classe]))
            for classe in rotulos_cobertos
        ]
        curva.append({
            "limiar": float(limiar),
            "cobertura": float(n / len(verdadeiros)),
            "n_coberto": n,
            "acuracia_coberta": acuracia,
            "uar_coberta": float(np.mean(recalls)),
        })
    return curva


# ----------------------------------------------------------------------------
# avaliação
# ----------------------------------------------------------------------------
def avaliar_loo(classificador, X, rotulos):
    """Leave-one-out: treina em n-1 gravações, testa na restante, n vezes.

    O `classificador` recebido não é treinado: cada dobra usa um clone novo. Retorna o
    dicionário de métricas de _resultado (esquema "loo").
    """
    X = np.asarray(X)
    rotulos = [str(r) for r in rotulos]
    n = len(rotulos)
    if n < 2:
        raise ValueError("LOO precisa de pelo menos 2 gravações; há {}.".format(n))
    if X.shape[0] != n:
        raise ValueError(
            "Quantidade de embeddings ({}) difere da de rótulos ({}).".format(X.shape[0], n)
        )
    _validar_knn_para_n(classificador, n - 1)

    classes = sorted(set(rotulos))
    if len(classes) < 2:
        raise ValueError(
            "A avaliação precisa de pelo menos 2 frases diferentes; há apenas "
            "{!r}. Um classificador de uma classe só não discrimina nada.".format(classes[0])
        )

    predicoes, probabilidades = [], []
    empates = None
    for i in range(n):
        mascara = np.ones(n, dtype=bool)
        mascara[i] = False

        modelo = clone(classificador)  # dobra nova, modelo novo, sem memória
        try:
            modelo.fit(X[mascara], np.asarray(rotulos, dtype=object)[mascara])
        except ValueError as erro:
            contagem = {classe: rotulos.count(classe) for classe in classes}
            raise ValueError(
                "A dobra {} do LOO falhou ao treinar. Contagem por frase: {}. "
                "Isso costuma acontecer quando uma frase tem 1 única gravação "
                "e o classificador exige 2+ classes no treino (ex.: regressão "
                "logística), grave mais exemplos dessa frase ou use kNN. "
                "Erro original: {}".format(i, contagem, erro)
            ) from erro

        predicoes.append(modelo.predict(X[i : i + 1])[0])
        probabilidades.append(
            _alinhar_probabilidades(classes, modelo.classes_, modelo.predict_proba(X[i : i + 1])[0])
        )
        empates = _juntar_empates(empates, _empates_de_votos(modelo, X[i : i + 1]))

    return _resultado("loo", rotulos, predicoes, probabilidades, classes,
                      empates_de_votos=empates)


def avaliar_loso(classificador, X, rotulos, sessoes):
    """Leave-one-session-out: deixa de fora uma sessão inteira por vez."""
    X = np.asarray(X)
    rotulos = [str(r) for r in rotulos]
    sessoes = [str(s) for s in sessoes]
    n = len(rotulos)

    if X.shape[0] != n:
        raise ValueError(
            "Quantidade de embeddings ({}) difere da de rótulos ({}).".format(X.shape[0], n)
        )
    if len(sessoes) != n:
        raise ValueError(
            "Quantidade de sessões ({}) difere da de gravações ({}). O vetor de "
            "sessões precisa estar na mesma ordem das gravações.".format(len(sessoes), n)
        )

    distintas = sorted(set(sessoes))
    if len(distintas) < 2:
        raise ValueError(
            "O LOSO precisa de pelo menos 2 sessões diferentes entre as gravações "
            "avaliadas; há {} ({!r}). Não se deixa uma sessão de fora de um "
            "conjunto que tem uma sessão só, é aritmeticamente impossível, não é "
            "falta de implementação. Grave em outro dia/ambiente e registre a "
            "sessão (campo `sessao` do sidecar) antes de usar "
            "este esquema.".format(
                len(distintas), distintas
            )
        )

    classes = sorted(set(rotulos))
    if len(classes) < 2:
        raise ValueError(
            "A avaliação precisa de pelo menos 2 frases diferentes; há apenas "
            "{!r}. Um classificador de uma classe só não discrimina nada.".format(classes[0])
        )

    rotulos_np = np.asarray(rotulos, dtype=object)
    sessoes_np = np.asarray(sessoes, dtype=object)

    predicoes, probabilidades, verdadeiros, notas_top3 = [], [], [], []
    empates = None
    for sessao in distintas:
        fora = sessoes_np == sessao
        dentro = ~fora
        n_treino = int(dentro.sum())
        if n_treino == 0:
            raise ValueError(
                "A dobra da sessão {!r} deixaria o treino vazio, todas as "
                "gravações são dessa sessão.".format(sessao)
            )

        classes_treino = sorted(set(rotulos_np[dentro]))
        if len(classes_treino) < 2:
            raise ValueError(
                "Ao deixar a sessão {!r} de fora, o treino fica com uma frase só "
                "({!r}). Isso quer dizer que as frases não estão distribuídas "
                "entre as sessões: cada sessão gravou frases diferentes. O LOSO "
                "não é aplicável a esse desenho, cada sessão precisa conter "
                "todas as frases.".format(sessao, classes_treino[0])
            )

        _validar_knn_para_n(classificador, n_treino)

        modelo = clone(classificador)  # dobra nova, modelo novo, sem memória
        try:
            modelo.fit(X[dentro], rotulos_np[dentro])
        except ValueError as erro:
            contagem = {c: list(rotulos_np[dentro]).count(c) for c in classes_treino}
            raise ValueError(
                "A dobra da sessão {!r} falhou ao treinar. Contagem por frase no "
                "treino: {}. Erro original: {}".format(sessao, contagem, erro)
            ) from erro

        indices_fora = np.flatnonzero(fora)
        predicoes.extend(modelo.predict(X[indices_fora]))
        probabilidades.extend(_alinhar_probabilidades(classes, modelo.classes_, linha)
                              for linha in modelo.predict_proba(X[indices_fora]))
        verdadeiros.extend(rotulos[i] for i in indices_fora)
        notas_top3.extend(notas_do_top3(modelo, X[indices_fora], classes))
        empates = _juntar_empates(empates, _empates_de_votos(modelo, X[fora]))

    resultado = _resultado("loso", verdadeiros, predicoes, probabilidades, classes,
                           empates_de_votos=empates, notas_top3=notas_top3)
    resultado["n_sessoes"] = len(distintas)
    resultado["sessoes"] = distintas
    return resultado


def avaliar_entre_os_outros(classificador, X, rotulos, pessoas, agregacao="agrupada",
                            treino_da_dobra=None):
    """Seleção do Entre-pessoas sem o alvo.

    Recebe só as gravações de treino dos outros participantes do grupo do alvo. Deixa uma pessoa
    inteira de fora por vez, treina nas demais e prevê a que ficou de fora. Nenhum rótulo nem
    gravação do alvo entra aqui: se a camada/classificador do Entre-pessoas fosse escolhida pela
    UAR nas gravações de treino rotuladas do próprio alvo, o controle ficaria adaptado à pessoa.
    """
    X = np.asarray(X)
    rotulos = [str(r) for r in rotulos]
    pessoas = [str(p) for p in pessoas]
    n = len(rotulos)
    if X.shape[0] != n or len(pessoas) != n:
        raise ValueError(
            "Embeddings ({}), rótulos ({}) e pessoas ({}) descrevem as mesmas "
            "gravações e precisam do mesmo comprimento.".format(X.shape[0], n, len(pessoas))
        )

    distintas = sorted(set(pessoas))
    if len(distintas) < 2:
        raise ValueError(
            "A seleção do Entre-pessoas sem o alvo deixa uma outra pessoa "
            "de fora por vez e precisa de pelo menos 2 outras pessoas do grupo; "
            "há {} ({!r}).".format(len(distintas), distintas)
        )

    classes = sorted(set(rotulos))
    if len(classes) < 2:
        raise ValueError(
            "A avaliação precisa de pelo menos 2 frases diferentes; há apenas "
            "{!r}. Um classificador de uma classe só não discrimina nada.".format(classes[0])
        )

    rotulos_np = np.asarray(rotulos, dtype=object)
    pessoas_np = np.asarray(pessoas, dtype=object)

    predicoes, probabilidades, verdadeiros, notas_top3 = [], [], [], []
    empates = None
    for pessoa in distintas:
        fora = pessoas_np == pessoa
        dentro = ~fora
        if treino_da_dobra is not None:
            indices = [int(i) for i in treino_da_dobra[pessoa]]
            if any(not 0 <= i < n or not dentro[i] for i in indices):
                raise ValueError(
                    "O treino da dobra que deixa {!r} de fora traz gravação fora das "
                    "outras pessoas.".format(pessoa))
            dentro = np.zeros(n, dtype=bool)
            dentro[indices] = True
        n_treino = int(dentro.sum())
        classes_treino = sorted(set(rotulos_np[dentro]))
        if len(classes_treino) < 2:
            raise ValueError(
                "Ao deixar {!r} de fora, o treino da seleção do Entre-pessoas fica "
                "com uma frase só ({!r}).".format(pessoa, classes_treino)
            )

        _validar_knn_para_n(classificador, n_treino)

        modelo = clone(classificador)  # dobra nova, modelo novo, sem memória
        try:
            modelo.fit(X[dentro], rotulos_np[dentro])
        except ValueError as erro:
            contagem = {c: list(rotulos_np[dentro]).count(c) for c in classes_treino}
            raise ValueError(
                "A dobra que deixa {!r} de fora falhou ao treinar. Contagem por "
                "frase no treino: {}. Erro original: {}".format(pessoa, contagem, erro)
            ) from erro

        # em lote: as previsões de cada linha não dependem das outras (o mesmo resultado da
        # chamada linha a linha, sem o custo de uma busca por linha)
        indices_fora = np.flatnonzero(fora)
        predicoes.extend(modelo.predict(X[indices_fora]))
        probabilidades.extend(_alinhar_probabilidades(classes, modelo.classes_, linha)
                              for linha in modelo.predict_proba(X[indices_fora]))
        verdadeiros.extend(rotulos[i] for i in indices_fora)
        notas_top3.extend(notas_do_top3(modelo, X[indices_fora], classes))
        empates = _juntar_empates(empates, _empates_de_votos(modelo, X[fora]))

    resultado = _resultado("entre_os_outros", verdadeiros, predicoes, probabilidades,
                           classes, empates_de_votos=empates, notas_top3=notas_top3)
    resultado["n_pessoas_da_selecao"] = len(distintas)
    resultado["pessoas_da_selecao"] = distintas
    if agregacao == "media_por_pessoa":
        # Em verificação: a nota é a média das UARs de cada colega deixado de fora (a UAR dele:
        # recall médio nas frases que ele tem). A UAR agrupada continua no resultado,
        # rotulada.
        pessoa_de = [p for p in distintas for _ in range(int((pessoas_np == p).sum()))]
        uars, exatas = {}, {}
        for p in distintas:
            idx = [i for i, q in enumerate(pessoa_de) if q == p]
            v = [verdadeiros[i] for i in idx]
            pr = [predicoes[i] for i in idx]
            exatas[p] = media_exata(
                media_exata(Fraction(int(a == c)) for a, c in zip(pr, v) if c == classe)
                for classe in sorted(set(v)))
            uars[p] = float(exatas[p])
        resultado["uar_agrupada"] = resultado["uar"]
        resultado["uar_por_pessoa"] = uars
        resultado["uar"] = float(media_exata(exatas.values()))
        resultado["agregacao_da_selecao"] = "media_por_pessoa"
    elif agregacao != "agrupada":
        raise ValueError("agregação desconhecida: {!r}".format(agregacao))
    return resultado


def avaliar_treino_teste(classificador, X_treino, y_treino, X_aval, y_aval,
                         reportar_abstencao=False, classes=None):
    """Treina uma vez no conjunto de treino e avalia noutro conjunto disjunto.

    É o esquema da condição 'entre_pessoas' (treino: outros participantes; avaliação: o
    participante-alvo, o controle do estudo). Retorna métricas (esquema "treino_teste").
    `classes` acrescenta ao universo as frases do conjunto de respostas que não estão no treino
    nem na avaliação (campo 21); elas têm probabilidade zero e não são preditas.
    """
    y_treino = [str(y) for y in y_treino]
    y_aval = [str(y) for y in y_aval]
    if not y_treino or not y_aval:
        raise ValueError("Treino e avaliação precisam ambos de ao menos 1 gravação.")
    if len(set(y_treino)) < 2:
        raise ValueError(
            "O treino precisa de pelo menos 2 frases diferentes; há apenas "
            "{!r}. Um classificador de uma classe só não discrimina nada.".format(
                sorted(set(y_treino))[0]
            )
        )
    _validar_knn_para_n(classificador, len(y_treino))

    classes = sorted(set(y_treino) | set(y_aval) | {str(c) for c in (classes or ())})
    modelo = clone(classificador)
    try:
        modelo.fit(np.asarray(X_treino), np.asarray(y_treino, dtype=object))
    except ValueError as erro:
        contagem = {classe: y_treino.count(classe) for classe in sorted(set(y_treino))}
        raise ValueError(
            "O treino da condição falhou. Contagem por frase no treino: {}. "
            "Erro original: {}".format(contagem, erro)
        ) from erro

    predicoes = list(modelo.predict(np.asarray(X_aval)))
    probabilidades = [
        _alinhar_probabilidades(classes, modelo.classes_, linha)
        for linha in modelo.predict_proba(np.asarray(X_aval))
    ]
    return _resultado("treino_teste", y_aval, predicoes, probabilidades, classes,
                      reportar_abstencao=reportar_abstencao,
                      empates_de_votos=_empates_de_votos(modelo, np.asarray(X_aval)),
                      notas_top3=notas_do_top3(modelo, np.asarray(X_aval), classes))


def avaliar_transcricao(sinais, rotulos, frases_alvo, transcritor, taxa,
                        reportar_abstencao=False):
    """Avalia o caminho do genérico: transcreve cada gravação e casa o texto com a frase-alvo mais
    próxima do conjunto fechado (src/transcritor.py).

    Não há treino nem classificador: a referência são as frases-alvo escritas. As
    "probabilidades" reportadas são as similaridades de texto do casamento, alinhadas às
    classes: medida de proximidade determinística, não probabilidade calibrada.
    """
    from src.transcritor import (
        FALHA_DO_TRANSCRITOR, SEM_CORRESPONDENCIA,
        casar_com_frase_alvo, contagem_de_erros, taxa_de_erro_de_palavra, taxas_somadas,
    )

    rotulos = [str(r) for r in rotulos]
    if not rotulos:
        raise ValueError("Não há gravações para avaliar na condição genérica.")
    if len(sinais) != len(rotulos):
        raise ValueError(
            "Quantidade de sinais ({}) difere da de rótulos ({}).".format(
                len(sinais), len(rotulos)
            )
        )
    if len(set(rotulos)) < 2:
        raise ValueError(
            "A avaliação precisa de pelo menos 2 frases diferentes; há apenas "
            "{!r}. Uma condição avaliada numa única frase não discrimina "
            "nada.".format(sorted(set(rotulos))[0])
        )

    # a matriz de confusão cobre o conjunto fechado inteiro: o casamento pode devolver qualquer
    # frase-alvo, não só as presentes na avaliação. As três condições precisam do mesmo universo
    # de classes, e `_validar_resultado_comum` recusa universos diferentes.
    classes = sorted(set(rotulos) | set(str(r) for r in frases_alvo))
    predicoes, probabilidades = [], []
    transcricoes, similaridades, rankings, wers = [], [], [], []
    contagens = []
    falhas = []
    for indice, (sinal, rotulo_verdadeiro) in enumerate(zip(sinais, rotulos)):
        transcreveu, texto, motivos = _transcrever_com_repeticao(
            transcritor, sinal, taxa)
        if not transcreveu:
            # Falha persistente = erro do Genérico nesta gravação; o participante continua. A
            # sentinela fica fora das classes, e `_resultado` dá 0 a ela (não é empate).
            falhas.append({
                "indice": indice,
                "tentativas": len(motivos),
                "tipos": [tipo for tipo, _ in motivos],
                "motivo": ("o transcritor falhou nas {} tentativas nesta gravação "
                           "(repete; se persistir, conta como erro). "
                           "Detalhe técnico só na auditoria protegida."
                           .format(len(motivos))),
                "detalhe_protegido": [msg for _, msg in motivos],
            })
            predicoes.append(FALHA_DO_TRANSCRITOR)
            transcricoes.append("")
            similaridades.append(0.0)
            rankings.append([])
            wers.append(None)
            probabilidades.append(np.zeros(len(classes), dtype=float))
            continue
        if not isinstance(texto, str):
            raise ValueError(
                "O transcritor devolveu {!r}, o contrato é "
                "transcrever(sinal, taxa) -> str (texto, possivelmente "
                "vazio).".format(texto)
            )
        predicao, similaridade, ranking = casar_com_frase_alvo(texto, frases_alvo)
        # WER: diagnóstico do Genérico, contra a frase que era para ter sido dita, não contra a
        # que o casamento escolheu.
        wers.append(taxa_de_erro_de_palavra(
            frases_alvo.get(str(rotulo_verdadeiro), ""), texto
        ))
        contagens.append(contagem_de_erros(
            frases_alvo.get(str(rotulo_verdadeiro), ""), texto))
        predicoes.append(predicao)
        transcricoes.append(texto)
        similaridades.append(float(similaridade))
        rankings.append([[rotulo, float(s)] for rotulo, s in ranking])
        # a sentinela sai do vetor de probabilidades junto com as classes: o que sobra é tudo
        # zero, e `_resultado` reconhece a predição-sentinela e dá 0 a ela, que é o
        # comportamento desejado para "não houve o que casar".
        do_universo = [(r, s) for r, s in ranking if r != SEM_CORRESPONDENCIA]
        probabilidades.append(
            _alinhar_probabilidades(
                classes, [r for r, _ in do_universo], [s for _, s in do_universo]
            )
        )

    if falhas and len(falhas) == len(rotulos):
        # Pane total: nenhuma gravação chegou a ser reconhecida. O Genérico fica indisponível
        # para esta pessoa (quem chama registra o motivo); contar tudo como erro daria UAR zero
        # e um ganho que o reconhecimento não produziu.
        tipos = sorted({t for f in falhas for t in f["tipos"]})
        resumos = sorted({m.split(" Log:")[0]
                          for f in falhas for m in f["detalhe_protegido"]})
        classe = (PaneDoTranscritorNoAudio if tipos == ["ValueError"]
                  else PaneDoTranscritorNaInfraestrutura)
        raise classe(
            "O transcritor falhou em todas as {} gravações de teste (depois de "
            "repetir cada uma): nenhuma tentativa de reconhecimento rodou, e o "
            "Genérico fica indisponível para esta pessoa. Se a falha for da "
            "instalação, corrija-a e rode a avaliação de novo. Tipos de falha: {}. "
            "Falhas (sem o log): {}".format(
                len(rotulos), ", ".join(tipos), " | ".join(resumos[:3])))

    # o crédito 1/t no empate vale para todos os esquemas, dentro de _resultado; esta condição
    # segue a regra comum às três.
    resultado = _resultado("transcricao", rotulos, predicoes, probabilidades, classes,
                           reportar_abstencao=reportar_abstencao)
    # auditoria: transcrição intermediária, similaridade do vencedor e o ranking completo do
    # casamento, por gravação: a evidência de por que casou onde casou (empate alfabético fica
    # distinguível de casamento confiante).
    resultado["transcricoes"] = transcricoes
    resultado["similaridades"] = similaridades
    # Quantas gravações o transcritor devolveu vazias. Elas contam como erro e não aparecem na
    # matriz (a sentinela está fora das classes); este campo existe para que não sumam.
    resultado["sem_correspondencia"] = int(
        sum(1 for p in predicoes if p == SEM_CORRESPONDENCIA)
    )
    resultado["rankings"] = rankings
    # As falhas do transcritor, contadas.
    resultado["n_falhas_do_transcritor"] = len(falhas)
    resultado["falhas_do_transcritor"] = falhas
    # WER: diagnóstico da transcrição do Genérico; não entra no ganho (campo 16).
    medidos = [w for w in wers if w is not None]
    somadas = taxas_somadas(contagens)
    resultado["wer"] = {
        # campo 16: erros somados sobre o total de palavras das frases pedidas, com o jiwer, e
        # a fração de transcrições iguais à frase pedida
        "somada": somadas["wer"],
        "fracao_igual_a_frase_pedida": somadas["fracao_igual_a_frase_pedida"],
        "contagens": {k: somadas[k] for k in (
            "erros_de_palavra", "palavras", "iguais_a_frase_pedida", "gravacoes",
            "sem_referencia")},
        "falhas_do_transcritor_fora": len(falhas),
        # a média por gravação continua calculada, rotulada: não é a do registro
        "media": float(np.mean(medidos)) if medidos else None,
        "media_papel": "não registrada: média por gravação; o campo 16 registra a soma",
        "por_gravacao": wers,
        "aviso": (
            "Diagnóstico do Genérico, não é métrica comum, não entra em "
            "ganho e não se compara com a UAR das outras condições."
        ),
    }
    return resultado


# Pane do programa: roda de novo e, se persistir, conta como erro. Duas tentativas = a original
# + uma repetição.
TENTATIVAS_DO_TRANSCRITOR = 2

# O que conta como falha do transcritor: os modos de falha declarados de `TranscritorWhisperX`:
# RuntimeError (a ponte caiu, não respondeu, saiu do protocolo), ValueError (rejeitou o áudio) e
# OSError (pipe quebrado, processo que não sobe).
FALHAS_DO_TRANSCRITOR = (RuntimeError, ValueError, OSError)


def _transcrever_com_repeticao(transcritor, sinal, taxa):
    """`(True, texto, [])` no sucesso; `(False, None, [(tipo, mensagem), ...])` se falhou em todas
    as `TENTATIVAS_DO_TRANSCRITOR`. O sucesso é um booleano à parte: um transcritor que devolve
    `None` violou o contrato (erro de código, levanta adiante), não "falhou numa gravação".
    """
    motivos = []
    for _ in range(TENTATIVAS_DO_TRANSCRITOR):
        try:
            return True, transcritor.transcrever(sinal, taxa), []
        except FALHAS_DO_TRANSCRITOR as erro:
            motivos.append((type(erro).__name__, str(erro)))
    return False, None, motivos


def avaliar_preparo(preparo, classificador=None):
    """Porta única: recebe o preparo de uma condição (conditions.py) e avalia.

    Despacha pelo esquema declarado no preparo: "loso" (personalizado: deixa uma sessão de
    treino inteira de fora); "entre_os_outros" (entre_pessoas na seleção: cada outro
    participante do grupo sai uma vez, sem o alvo), "treino_teste" (treina num conjunto e
    avalia em outro) ou "transcricao" (generico; não usa classificador). O resultado carrega
    condição e alvo junto.
    """
    if preparo["esquema"] == "loso":
        resultado = avaliar_loso(
            classificador, preparo["X"], preparo["y"], preparo["sessoes"]
        )
    elif preparo["esquema"] == "entre_os_outros":
        # Seleção do Entre-pessoas só com os outros participantes.
        resultado = avaliar_entre_os_outros(
            classificador, preparo["X"], preparo["y"], preparo["pessoas"],
            agregacao=preparo.get("agregacao", "agrupada"),
        )
    elif preparo["esquema"] == "treino_teste":
        resultado = avaliar_treino_teste(
            classificador,
            preparo["X_treino"],
            preparo["y_treino"],
            preparo["X_aval"],
            preparo["y_aval"],
        )
    elif preparo["esquema"] == "transcricao":
        resultado = avaliar_transcricao(
            preparo["sinais"],
            preparo["rotulos"],
            preparo["frases_alvo"],
            preparo["transcritor"],
            preparo["taxa"],
        )
    else:
        raise ValueError("Esquema de avaliação desconhecido: {!r}.".format(preparo["esquema"]))

    resultado["condicao"] = preparo.get("condicao")
    resultado["alvo"] = preparo.get("alvo")
    return resultado


# ----------------------------------------------------------------------------
# figura e gravação rastreável
# ----------------------------------------------------------------------------
def _rotulo_da_celula(valor):
    """Inteiro sem casas; fração com duas casas."""
    return ("{:d}".format(int(round(valor))) if abs(valor - round(valor)) < 1e-9
            else "{:.2f}".format(valor))


def figura_matriz_confusao(matriz, classes, caminho):
    """Grava a matriz de confusão como figura (contagens anotadas, PT-BR).

    A célula pode ter fração (o empate soma 1/t em cada empatada); inteiro sai sem casas e
    fração sai com duas, para que meio acerto não vire zero na figura.
    """
    matriz = np.asarray(matriz, dtype=float)
    figura, eixo = plt.subplots(figsize=(1.2 * len(classes) + 3, 1.0 * len(classes) + 2.5))
    imagem = eixo.imshow(matriz, cmap="Blues")
    figura.colorbar(imagem, ax=eixo, fraction=0.046)

    eixo.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    eixo.set_yticks(range(len(classes)), classes)
    eixo.set_xlabel("Frase prevista")
    eixo.set_ylabel("Frase verdadeira")
    eixo.set_title("Matriz de confusão")

    limiar = matriz.max() / 2 if matriz.max() > 0 else 0.5
    for linha in range(matriz.shape[0]):
        for coluna in range(matriz.shape[1]):
            eixo.text(
                coluna,
                linha,
                _rotulo_da_celula(matriz[linha, coluna]),
                ha="center",
                va="center",
                color="white" if matriz[linha, coluna] > limiar else "black",
            )

    figura.tight_layout()
    figura.savefig(caminho, dpi=150)
    plt.close(figura)


def criar_pasta_resultados(config, nome=None):
    """Cria results/<timestamp>[_nome]/ sem sobrescrever nada (sufixo em colisão)."""
    base = Path(config["caminhos"]["resultados"])
    if not base.is_absolute():
        base = RAIZ_PROJETO / base

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    nome_base = timestamp + ("_" + nome if nome else "")
    pasta = base / nome_base
    contador = 1
    while pasta.exists():  # duas gravações no mesmo segundo não se atropelam
        pasta = base / "{}_{}".format(nome_base, contador)
        contador += 1
    pasta.mkdir(parents=True)
    return pasta


def gravar_config_usado(config, pasta):
    """Grava a cópia exata do config na pasta de resultados (auditabilidade)."""
    with open(pasta / "config_usado.yaml", "w", encoding="utf-8") as arquivo:
        yaml.safe_dump(config, arquivo, allow_unicode=True, sort_keys=False)


