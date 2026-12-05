#!/usr/bin/env python3
"""Verificação da regra dos dois métodos da hipótese 1b (campo 18; Protocolo, seção 8). Sintético.

    python scripts/verificar_regra_dois_metodos.py <saida.json> [--mundos ...] [--n ...] \\
        [--replicas 2000] [--piloto 2000] [--criterio taxa_observada_5] [--retomar]
    python scripts/verificar_regra_dois_metodos.py <saida.json> --juntar <parte.json> ...
    python scripts/verificar_regra_dois_metodos.py - --identidade

Cada célula (mundo × N; mundos da semente 20261005: vetores de 16 dimensões, 12 frases, 4 + 4
gravações de treino e 3 + 3 de teste por frase) usa as funções do programa: a escolha entre
as quatro configurações, o igualado com 20 sorteios e o Personalizado reduzido onde faltar
doador, as rodadas do jackknife, o acerto 1/k e `teste_da_h1b_dois_metodos`, sobre os ganhos
menos o ganho verdadeiro da célula, estimado num piloto. Cada célula grava, no piloto e nas
réplicas, as configurações escolhidas do Personalizado e do igualado, as rodadas com o reduzido
(`exercicio_no_piloto`, `exercicio_nas_replicas`) e os ajustes da regressão logística que não
convergiram (`convergencia_da_regressao_logistica`). Nesses mundos os doadores têm sempre as gravações do alvo, e o reduzido não é
acionado (Protocolo, seção 8: a regra dos dois métodos é o que se verifica, e o reduzido tem
testes próprios); com as camadas iguais, a camada escolhida é sempre a 12. O resultado é gravado a cada célula;
`--retomar` reaproveita as células gravadas e continua a célula interrompida do último ponto
(a cada 10 estudos, com o estado do gerador). As sementes de uma célula não dependem das
outras: as células podem rodar em processos separados, e `--juntar` reúne os resultados
(mesmos arquivos, escolhas e parâmetros; sem célula repetida).

Identidade (Protocolo, seção 8): o SHA-256 de cada arquivo de código da árvore que a verificação
carrega, recolhido de `sys.modules` pela própria execução, depois de um estudo pequeno que
carrega também o que o caminho das células importa tarde; o SHA-256 dos valores do config.yaml
que ela lê, anotados pela própria execução (`ConfigLido`); e as versões de Python, numpy, scipy
e scikit-learn. O resultado grava a identidade (`sha256`), e o ponto de retomada de cada célula também; depois de cada célula, a execução para (código 3,
sem gravar a célula) se carregou código ou leu valor fora da identidade ou se um arquivo dela
mudou; e `--retomar` recusa resultado ou ponto de retomada de outra identidade. `--identidade`
só a imprime.

Critério registrado (campo 18), o padrão: 2.000 réplicas por célula, e a regra reprova se, em
alguma célula nula, a taxa de rejeição a 4% observada passar de 5%. `--criterio wilson_4`
(limite inferior de Wilson 95% acima de 4%, com 500 réplicas) é um critério
alternativo, não registrado; o resultado grava o critério aplicado.

Escolhas declaradas no Protocolo, seção 8, e gravadas no resultado: `--camadas iguais` (as
"camadas" 12 e 18 recebem os mesmos vetores, e a escolha da camada vira empate decidido pela
ordem da lista) e `--sementes registro` (piloto com SeedSequence([20261120, célula, 0]),
réplicas com SeedSequence([20261120, célula, 1])). São os padrões.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time

# Todo arquivo aberto para leitura por este processo, a partir daqui (inclusive o código que os
# imports e os carregamentos por spec leem): os que ficam na árvore entram na identidade.
ABERTOS = set()


def _anotar_aberto(evento, argumentos):
    if evento == "open" and argumentos:
        caminho, modo = argumentos[0], (argumentos[1] if len(argumentos) > 1 else "r")
        if isinstance(caminho, (str, os.PathLike)) and not any(
                c in str(modo or "r") for c in "wax+"):
            ABERTOS.add(os.path.abspath(os.fspath(caminho)))


sys.addaudithook(_anotar_aberto)

import numpy as np  # noqa: E402

# uma thread por processo: as buscas de vizinhos são pequenas, e o paralelismo do sklearn só
# acrescenta custo de despacho
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
except ImportError:  # sem threadpoolctl, segue com o padrão (mais lento)
    pass

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(AQUI)
sys.path.insert(0, os.path.join(RAIZ, "simulacoes", "entre_pessoas"))
sys.path.insert(0, os.path.join(RAIZ, "analise"))
sys.path.insert(0, AQUI)
sys.path.insert(0, RAIZ)

import gerador as G  # noqa: E402
from estudo import chaves as C  # noqa: E402
from estudo import h1b as H  # noqa: E402
from src import entre_pessoas_igualado as EI  # noqa: E402
from src import evaluate, selecao  # noqa: E402
from src.classifier import (  # noqa: E402
    criar_classificadores, registrar_convergencia, resumo_da_convergencia)
from src.config import carregar_config  # noqa: E402

SEMENTE = 20261120
SEMENTE_DOS_MUNDOS = 20261005
ALFA = 0.04
NS = (3, 5, 8, 12)
CAMADAS = (12, 18)


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def reprova_pela_taxa_observada(rejeicoes, replicas, limite=0.05):
    """Critério do campo 18: reprova se a taxa de rejeição observada passar de 5 %."""
    return bool(replicas and rejeicoes / replicas > limite)


def reprova_pelo_limite_de_wilson(rejeicoes, replicas, alfa=ALFA):
    """Critério alternativo, não registrado: reprova se o limite inferior de
    Wilson 95 % da taxa de rejeição passar de 4 %.
    """
    inferior = wilson(rejeicoes, replicas)[0]
    return bool(inferior is not None and inferior > alfa)


CRITERIO_REGISTRADO = "taxa_observada_5"
REPLICAS_REGISTRADAS = 2000
PILOTO_REGISTRADO = 2000

CRITERIOS = {
    "taxa_observada_5": (reprova_pela_taxa_observada,
                         "reprovada se, em alguma célula nula, a taxa de rejeição a 4% "
                         "observada passar de 5% (campo 18)"),
    "wilson_4": (reprova_pelo_limite_de_wilson,
                 "reprovada se, em alguma célula nula, o limite inferior de Wilson 95% da taxa "
                 "de rejeição a 4% passar de 4% (critério alternativo, não registrado)"),
}


def _sha256_de(caminho):
    with open(caminho, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


class Estudo:
    """Um estudo sintético com as funções do programa."""

    def __init__(self, config, Xtr, Xte, camadas):
        self.config = config
        self.N = Xtr.shape[0]
        self.pessoas = ["S{:02d}".format(i) for i in range(self.N)]
        self.y_tr = [str(c) for c in G.YTR]
        self.s_tr = [int(s) + 1 for s in G.STR]
        self.y_te = [str(c) for c in G.YTE]
        if camadas != "iguais":
            raise ValueError("--camadas só implementa 'iguais'")
        self.Xtr = {p: {c: Xtr[i] for c in CAMADAS} for i, p in enumerate(self.pessoas)}
        self.Xte = {p: {c: Xte[i] for c in CAMADAS} for i, p in enumerate(self.pessoas)}
        self.grade = selecao.grade_do_config(config)
        self.checkpoint = None
        self.padrao = (int(self.grade[0]["camada"]), str(self.grade[0]["classificador"]))
        self.classif = criar_classificadores(config)
        # quantas vezes cada peça foi exercida neste estudo (gravado por célula)
        self.exercicio = _exercicio_vazio()

    def personalizado(self, p):
        """Escolha registrada (UAR juntada, desempate) e treino em todo o treino."""
        linhas = []
        for ponto in self.grade:
            r = evaluate.avaliar_loso(self.classif[ponto["classificador"]],
                                      self.Xtr[p][ponto["camada"]], self.y_tr, self.s_tr)
            linhas.append({"camada": ponto["camada"], "classificador": ponto["classificador"],
                           "checkpoint": None, "uar": r["uar"], "acuracia": r["acuracia"],
                           "top3": r["top3"]})
        melhor = sorted(linhas, key=selecao.chave_de_ordenacao_na_grade(self.grade))[0]
        camada, nome = int(melhor["camada"]), str(melhor["classificador"])
        chave = "{}/{}".format(camada, nome)
        escolhidas = self.exercicio["configuracoes_escolhidas"]
        escolhidas[chave] = escolhidas.get(chave, 0) + 1
        r = evaluate.avaliar_treino_teste(self.classif[nome], self.Xtr[p][camada], self.y_tr,
                                          self.Xte[p][camada], self.y_te)
        return {"camada": camada, "classificador": nome, "acertos": r["acertos"],
                "modelo": self.classif[nome], "X_treino": self.Xtr[p][camada],
                "y_treino": self.y_tr, "arquivos": ["{}_{}".format(p, i)
                                                    for i in range(len(self.y_tr))],
                "celulas": list(zip(self.y_tr, self.s_tr)),
                "X_teste": self.Xte[p][camada]}

    def rodadas(self, alvo, pers, jackknife):
        outros = [q for q in self.pessoas if q != alvo]
        pool = [{"pessoa": q, "arquivo": "{}_{}".format(q, i), "frase": self.y_tr[i],
                 "sessao": self.s_tr[i]} for q in outros for i in range(len(self.y_tr))]
        X_pool = {c: np.vstack([self.Xtr[q][c] for q in outros]) for c in CAMADAS}
        contagem = EI.contagem_do_alvo(self.y_tr, self.s_tr)
        return EI.rodadas_do_alvo(
            self.config, alvo, contagem, pool, X_pool, self.Xte[alvo], self.y_te,
            self.padrao, self.checkpoint, self.padrao, 20, C.SEMENTE,
            outros if jackknife else [], personalizado=pers,
            com_completo=False)

    @staticmethod
    def _uar(acertos, y):
        por = {}
        for a, f in zip(acertos, y):
            por.setdefault(f, []).append(float(a))
        return float(np.mean([np.mean(v) for v in por.values()]))

    def ganho_da_rodada(self, rodada, pers):
        igual = np.mean([s["acertos"] for s in rodada["sorteios"]], axis=0)
        red = rodada.get("personalizado_reduzido")
        do_igualado = self.exercicio.setdefault("configuracoes_do_igualado", {})
        cfg = rodada.get("configuracao") or {}
        chave = "{}/{}".format(cfg.get("camada"), cfg.get("classificador"))
        do_igualado[chave] = do_igualado.get(chave, 0) + 1
        self.exercicio["rodadas"] += 1
        self.exercicio["rodadas_com_personalizado_reduzido"] += int(bool(red))
        ap = (np.mean([s["acertos"] for s in red["sorteios"]], axis=0) if red
              else np.asarray(pers["acertos"], dtype=float))
        return self._uar(ap, self.y_te) - self._uar(igual, self.y_te)

    def ganhos(self, jackknife):
        """({pessoa: ganho}, {k: ganho médio dos outros sem k} ou None)."""
        ganho, sem = {}, {}
        for p in self.pessoas:
            pers = self.personalizado(p)
            for rodada in self.rodadas(p, pers, jackknife):
                g = self.ganho_da_rodada(rodada, pers)
                if rodada["sem"] == "":
                    ganho[p] = g
                else:
                    sem.setdefault(rodada["sem"], {})[p] = g
        if not jackknife:
            return ganho, None
        medias = {k: float(np.mean([v for q, v in sem[k].items() if q != k]))
                  for k in self.pessoas}
        return ganho, medias


def _exercicio_vazio():
    return {"configuracoes_escolhidas": {}, "configuracoes_do_igualado": {}, "rodadas": 0,
            "rodadas_com_personalizado_reduzido": 0}


def _convergencia_vazia():
    return {"ajustes": 0, "ajustes_sem_convergir": 0, "estudos_com_aviso": 0, "avisos": []}


def _somar_convergencia(total, eventos):
    """Soma ao total da célula os ajustes da regressão logística de um estudo (campo 15)."""
    r = resumo_da_convergencia(eventos)
    total["ajustes"] += r["ajustes"]
    total["ajustes_sem_convergir"] += r["ajustes_sem_convergir"]
    total["estudos_com_aviso"] += int(r["ajustes_sem_convergir"] > 0)
    total["avisos"] = sorted(set(total["avisos"]) | set(r["avisos"]))


def gerar(par, mu, N, rng, config, camadas):
    Xtr, Xte = G.falantes(par, mu, N, rng)
    return Estudo(config, Xtr, Xte, camadas)


PARAMETROS_DA_CELULA = ("mundo", "N", "replicas", "piloto", "camadas", "indice")


def _ler_ponto(caminho, identidade):
    """O ponto de retomada gravado em `caminho`, se for da mesma célula e da mesma identidade.
    De outra célula (outros parâmetros), não serve e é ignorado; da mesma célula com outra
    identidade (código ou config mudou), a retomada é recusada (ValueError)."""
    if not caminho or not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8") as f:
        ponto = json.load(f)
    gravada = ponto.get("identidade") or {}
    if gravada == identidade:
        return ponto
    if all(gravada.get(k) == identidade.get(k) for k in PARAMETROS_DA_CELULA):
        raise ValueError(
            "o ponto de retomada {} é de outra identidade (difere em: {}); restaure os "
            "arquivos ou comece numa saída nova".format(caminho, ", ".join(
                diferencas_de_identidade(gravada, identidade))))
    return None


def _gravar_ponto(caminho, ponto):
    temporario = caminho + ".tmp"
    with open(temporario, "w", encoding="utf-8") as f:
        json.dump(ponto, f)
    os.replace(temporario, caminho)


def celula(config, mundo, N, replicas, piloto, camadas, indice, ponto_de_retomada=None,
           a_cada=10, identidade=None):
    """Uma célula: o piloto estima o ganho verdadeiro, e as réplicas contam as rejeições.

    Com `ponto_de_retomada`, grava a cada `a_cada` estudos o estado do gerador e o que já foi
    contado; uma execução interrompida continua de onde parou com os mesmos números.
    """
    idm = list(G.MUNDOS).index(mundo)
    par = G.MUNDOS[mundo]
    mu = G.centros(np.random.SeedSequence([SEMENTE_DOS_MUNDOS, 99, idm]))
    identidade = dict(identidade or {}, mundo=mundo, N=N, replicas=replicas, piloto=piloto,
                      camadas=camadas, indice=indice)
    ponto = _ler_ponto(ponto_de_retomada, identidade) or {
        "identidade": identidade, "fase": "piloto", "medias_do_piloto": [], "estado": None,
        "rejeicoes": 0, "degenerados": 0, "feitas": 0, "segundos_piloto": 0.0,
        "segundos_replicas": 0.0, "exercicio": _exercicio_vazio(),
        "exercicio_no_piloto": _exercicio_vazio(),
        "convergencia": {"piloto": _convergencia_vazia(), "replicas": _convergencia_vazia()}}
    # ponto gravado antes de o piloto ter contagem própria
    ponto.setdefault("exercicio_no_piloto", _exercicio_vazio())

    def _somar(est, destino="exercicio"):
        total = ponto[destino]
        for k in ("rodadas", "rodadas_com_personalizado_reduzido"):
            total[k] += est.exercicio[k]
        for grupo in ("configuracoes_escolhidas", "configuracoes_do_igualado"):
            somadas = total.setdefault(grupo, {})
            for k, v in est.exercicio.get(grupo, {}).items():
                somadas[k] = somadas.get(k, 0) + v

    def _gerador(fase):
        rng = np.random.default_rng(np.random.SeedSequence([SEMENTE, indice, fase]))
        if ponto["estado"] is not None:
            rng.bit_generator.state = ponto["estado"]
        return rng

    def _guardar(rng, i):
        if ponto_de_retomada and i % a_cada == 0:
            ponto["estado"] = rng.bit_generator.state
            _gravar_ponto(ponto_de_retomada, ponto)

    if ponto["fase"] == "piloto":
        rng, t0 = _gerador(0), time.time()
        while len(ponto["medias_do_piloto"]) < piloto:
            with registrar_convergencia() as eventos:
                est = gerar(par, mu, N, rng, config, camadas)
                ganhos = est.ganhos(jackknife=False)[0]
            _somar(est, "exercicio_no_piloto")
            _somar_convergencia(ponto["convergencia"]["piloto"], eventos)
            ponto["medias_do_piloto"].append(float(np.mean(list(ganhos.values()))))
            ponto["segundos_piloto"] += time.time() - t0
            t0 = time.time()
            _guardar(rng, len(ponto["medias_do_piloto"]))
        ponto.update(fase="replicas", estado=None)
    th = float(np.mean(ponto["medias_do_piloto"])) if piloto else 0.0
    rng, t1 = _gerador(1), time.time()
    while ponto["feitas"] < replicas:
        with registrar_convergencia() as eventos:
            est = gerar(par, mu, N, rng, config, camadas)
            g, medias = est.ganhos(jackknife=True)
        _somar(est)
        _somar_convergencia(ponto["convergencia"]["replicas"], eventos)
        r = H.teste_da_h1b_dois_metodos({k: v - th for k, v in g.items()},
                                        {k: v - th for k, v in medias.items()}, alfa=ALFA)
        if r["status"] != "calculado":
            ponto["degenerados"] += 1
        else:
            ponto["rejeicoes"] += int(bool(r["passou"]))
        ponto["feitas"] += 1
        ponto["segundos_replicas"] += time.time() - t1
        t1 = time.time()
        _guardar(rng, ponto["feitas"])
    rej, t_piloto, t_rep = ponto["rejeicoes"], ponto["segundos_piloto"], ponto["segundos_replicas"]
    return {"mundo": mundo, "N": N, "indice_da_celula": indice, "replicas": replicas,
            "piloto": piloto, "ganho_verdadeiro_estimado": th, "rejeicoes_a_4pct": rej,
            "degenerados_sem_veredito": ponto["degenerados"],
            "exercicio_no_piloto": ponto["exercicio_no_piloto"],
            "exercicio_nas_replicas": ponto["exercicio"],
            "convergencia_da_regressao_logistica": ponto["convergencia"],
            "taxa": rej / replicas if replicas else None, "wilson95": wilson(rej, replicas),
            "segundos_piloto": t_piloto, "segundos_replicas": t_rep,
            "segundos_por_estudo_do_piloto": t_piloto / piloto if piloto else None,
            "segundos_por_replica": t_rep / replicas if replicas else None}


class ConfigLido(dict):
    """O config.yaml que anota cada caminho lido (chave a chave; um bloco percorrido inteiro, por
    `items`, `keys`, `values`, iteração, `len` ou cópia, fica anotado inteiro). A identidade leva
    só os valores lidos: mudar o que a verificação não lê (as bordas da fala cortada em `audio`,
    o checkpoint da escolha forçada em `condicoes.whisper_forcado`) não muda a identidade."""

    def __init__(self, dados, caminho=(), lidos=None):
        super().__init__(dados)
        self.caminho = caminho
        self.lidos = lidos if lidos is not None else set()

    def _valor(self, chave, valor):
        if isinstance(valor, dict) and not isinstance(valor, ConfigLido):
            return ConfigLido(valor, self.caminho + (chave,), self.lidos)
        self.lidos.add(self.caminho + (chave,))
        return valor

    def __getitem__(self, chave):
        return self._valor(chave, dict.__getitem__(self, chave))

    def get(self, chave, padrao=None):
        if dict.__contains__(self, chave):
            return self[chave]
        self.lidos.add(self.caminho + (chave,))
        return padrao

    def __contains__(self, chave):
        self.lidos.add(self.caminho + (chave,))
        return dict.__contains__(self, chave)

    def _inteiro(self):
        self.lidos.add(self.caminho)

    def __bool__(self):
        # `config.get(...) or {}` só pergunta se o bloco está vazio
        self.lidos.add(self.caminho + (NAO_VAZIO,))
        return dict.__len__(self) > 0

    def items(self):
        self._inteiro()
        return dict.items(self)

    def keys(self):
        self._inteiro()
        return dict.keys(self)

    def values(self):
        self._inteiro()
        return dict.values(self)

    def __iter__(self):
        self._inteiro()
        return dict.__iter__(self)

    def __len__(self):
        self._inteiro()
        return dict.__len__(self)

    def copy(self):
        self._inteiro()
        return dict(dict.items(self))

    def __deepcopy__(self, memo):
        import copy
        self._inteiro()
        return copy.deepcopy(dict(dict.items(self)), memo)

    def __reduce__(self):
        self._inteiro()
        return (dict, (dict(dict.items(self)),))

    def __eq__(self, outro):
        self._inteiro()
        return dict.__eq__(self, outro)

    __hash__ = None

    def __repr__(self):
        self._inteiro()
        return dict.__repr__(self)

    def setdefault(self, chave, padrao=None):
        self.lidos.add(self.caminho + (chave,))
        return dict.setdefault(self, chave, padrao)

    def pop(self, chave, *padrao):
        self.lidos.add(self.caminho + (chave,))
        return dict.pop(self, chave, *padrao)


AUSENTE = "<ausente>"
NAO_VAZIO = "<não vazio>"


def _no_caminho(dados, caminho):
    # sem passar pelos métodos do ConfigLido, que anotariam a própria conferência como leitura
    if caminho and caminho[-1] == NAO_VAZIO:
        bloco = _no_caminho(dados, caminho[:-1])
        return dict.__len__(bloco) > 0 if isinstance(bloco, dict) else AUSENTE
    for chave in caminho:
        if not isinstance(dados, dict) or not dict.__contains__(dados, chave):
            return AUSENTE
        dados = dict.__getitem__(dados, chave)
    return dados


def identidade_do_config(config):
    """{nome: valor} da parte do config.yaml na identidade: os caminhos lidos e o SHA-256 do JSON
    canônico (chaves ordenadas) de {caminho: valor} dos caminhos lidos."""
    lidos = sorted(getattr(config, "lidos", set()), key=lambda c: [str(x) for x in c])
    valores = {"/".join(str(x) for x in c): _no_caminho(config, c) for c in lidos}
    texto = json.dumps(valores, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                       default=str)
    return {CHAVE_DOS_CAMINHOS: "; ".join(valores) or "(nenhum)",
            CHAVE_DO_CONFIG: hashlib.sha256(texto.encode("utf-8")).hexdigest()}


CHAVE_DO_CONFIG = "config.yaml (valores lidos)"
CHAVE_DOS_CAMINHOS = "config.yaml (caminhos lidos)"
CHAVE_DAS_VERSOES = "versões (python, numpy, scipy, scikit-learn)"


def versoes():
    """As versões de Python e das bibliotecas que decidem os números da verificação."""
    import scipy
    import sklearn
    return {CHAVE_DAS_VERSOES: ", ".join((platform.python_version(), np.__version__,
                                          scipy.__version__, sklearn.__version__))}


# Fora da identidade, dentro da árvore: o config.yaml (entra pelos valores lidos, `ConfigLido`),
# os caches de bytecode, os ambientes virtuais e as pastas ocultas, e o que a própria execução
# grava (`EXCLUIDOS`, a saída e os pontos de retomada). Os arquivos saem da própria execução
# (`sys.modules` e `ABERTOS`), nunca de uma lista escrita à mão.
FORA_DA_IDENTIDADE = ("config.yaml",)
EXCLUIDOS = []


def modulos_da_arvore():
    """{caminho relativo à raiz: SHA-256} de cada arquivo da árvore que este processo carregou
    como módulo (`sys.modules`, e este arquivo) ou abriu para leitura (`ABERTOS`: código
    carregado por spec, dados), fora de `FORA_DA_IDENTIDADE`, `EXCLUIDOS`, caches de bytecode,
    ambientes virtuais e pastas ocultas."""
    raiz, raiz_real = os.path.abspath(RAIZ), os.path.realpath(RAIZ)
    saida = {}
    # este arquivo entra sempre: carregado por spec (testes) ele não fica em sys.modules
    arquivos = [os.path.abspath(__file__)] + [getattr(m, "__file__", None)
                                              for m in list(sys.modules.values())]
    excluidos = [os.path.abspath(e) for e in EXCLUIDOS]
    arquivos += sorted(a for a in set(ABERTOS)
                       if os.path.isfile(a) and not any(a.startswith(e) for e in excluidos))
    for arquivo in arquivos:
        # módulo sem arquivo (ou com nome de arquivo que não existe, como os que alguns pacotes
        # criam em memória) não tem conteúdo a conferir
        if not arquivo or not os.path.isabs(arquivo) or not os.path.isfile(arquivo):
            continue
        real = os.path.realpath(arquivo)
        # a pertença vale pelo caminho como foi carregado (um link para fora da árvore continua
        # sendo o módulo da árvore) ou pelo caminho resolvido; o hash é o do conteúdo
        relativo = os.path.relpath(os.path.abspath(arquivo), raiz)
        if relativo.startswith(".."):
            relativo = os.path.relpath(real, raiz_real)
        partes = relativo.split(os.sep)
        if (relativo.startswith("..") or "/".join(partes) in FORA_DA_IDENTIDADE
                or "__pycache__" in partes or "site-packages" in partes
                or any(p.startswith(".") for p in partes)):
            continue
        saida["/".join(partes)] = _sha256_de(real)
    return dict(sorted(saida.items()))


def aquecer(config):
    """Roda um estudo de cada fase de uma célula pequena (N = 3, sem gravar nada), para que os
    módulos que o caminho das células importa só quando chega a eles (por exemplo,
    `src/transcritor.py`, de dentro de `src/evaluate.py`) já estejam carregados, e os valores do
    config.yaml que elas leem já estejam anotados, quando a identidade é calculada."""
    celula(config, list(G.MUNDOS)[0], 3, 1, 1, "iguais", 0)


def identidade(config, aquecida=False):
    """A identidade que o resultado e os pontos de retomada gravam e que a retomada confere
    (Protocolo, seção 8): o
    SHA-256 de cada arquivo de código da árvore carregado pela verificação e o dos valores do
    config.yaml que ela lê, registrados pela própria execução depois de `aquecer`, e as versões
    de Python, numpy, scipy e scikit-learn. `config` tem de ser um `ConfigLido`, o mesmo que as
    células recebem depois."""
    if not isinstance(config, ConfigLido):
        raise TypeError("a identidade precisa do ConfigLido que as células usam")
    if not aquecida:
        aquecer(config)
    return dict(modulos_da_arvore(), **identidade_do_config(config), **versoes())


class IdentidadeMudou(RuntimeError):
    """Um módulo da árvore foi carregado depois de a identidade ser calculada, ou um arquivo da
    identidade mudou no disco durante a execução."""


def conferir_identidade(hashes, config=None):
    """Para (IdentidadeMudou) se este processo carregou código da árvore que não está em
    `hashes`, se algum arquivo de `hashes` mudou no disco ou se as células leram do config.yaml
    um valor fora da identidade. Chamada depois de cada célula, antes de gravá-la."""
    agora = modulos_da_arvore()
    fora = sorted(set(agora) - set(hashes))
    mudados = sorted(k for k in agora if k in hashes and agora[k] != hashes[k])
    problemas = []
    if fora:
        problemas.append("carregados depois da identidade: {}".format(", ".join(fora)))
    if mudados:
        problemas.append("mudaram no disco: {}".format(", ".join(mudados)))
    if config is not None and identidade_do_config(config)[CHAVE_DO_CONFIG] != hashes.get(
            CHAVE_DO_CONFIG):
        problemas.append("valores do config.yaml lidos fora da identidade: {}".format(
            identidade_do_config(config)[CHAVE_DOS_CAMINHOS]))
    if problemas:
        raise IdentidadeMudou(
            "a identidade da verificação não cobre o que rodou: {}; a célula não foi gravada. "
            "Se o código mudou, restaure-o; se a célula usa código ou valor que o estudo do "
            "aquecimento (`aquecer`) não alcança, faça o aquecimento alcançá-lo".format(
                "; ".join(problemas)))


def diferencas_de_identidade(gravada, atual):
    """Os nomes (arquivos, valores do config ou versões) em que duas identidades diferem."""
    gravada, atual = gravada or {}, atual or {}
    return sorted(k for k in set(gravada) | set(atual) if gravada.get(k) != atual.get(k))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("saida")
    ap.add_argument("--juntar", nargs="+", metavar="PARTE",
                    help="reúne resultados de células rodadas em separado e aplica o critério")
    ap.add_argument("--camadas", choices=["iguais"], default="iguais",
                    help="como as camadas 12 e 18 viram vetores sintéticos (Protocolo, seção 8)")
    ap.add_argument("--sementes", choices=["registro"], default="registro",
                    help="derivação das sementes do piloto e das réplicas (Protocolo, seção 8)")
    ap.add_argument("--criterio", choices=sorted(CRITERIOS), default=CRITERIO_REGISTRADO,
                    help="critério de reprovação (padrão: o registrado no campo 18)")
    ap.add_argument("--mundos", nargs="+", default=list(G.MUNDOS))
    ap.add_argument("--n", nargs="+", type=int, default=list(NS))
    ap.add_argument("--replicas", type=int, default=REPLICAS_REGISTRADAS)
    ap.add_argument("--piloto", type=int, default=PILOTO_REGISTRADO)
    ap.add_argument("--retomar", action="store_true",
                    help="reaproveita as células já gravadas em <saida> com os mesmos parâmetros "
                         "e a mesma identidade; com identidade diferente, recusa")
    ap.add_argument("--identidade", action="store_true",
                    help="só imprime a identidade (JSON) e sai; <saida> é ignorada")
    a = ap.parse_args(argv)
    if a.juntar:
        try:
            saida = juntar(a.saida, a.juntar, a.criterio)
        except ValueError as erro:
            ap.error(str(erro))
        print("resultado:", saida["resultado"])
        return 0
    registrado = _como_registrada(a.replicas, a.piloto, a.mundos, a.n, a.criterio)
    EXCLUIDOS[:] = [a.saida]       # a saída e os pontos de retomada (<saida>.celula_*)
    config = ConfigLido(carregar_config())
    hashes = identidade(config)
    if a.identidade:
        print(json.dumps(hashes, indent=1, ensure_ascii=False))
        return 0
    try:
        prontas = _celulas_ja_gravadas(a, hashes) if a.retomar else {}
    except ValueError as erro:
        ap.error(str(erro))
    planejadas = [(mundo, N) for mundo in G.MUNDOS for N in NS
                  if mundo in a.mundos and N in a.n]
    celulas = []
    for indice, (mundo, N) in enumerate((m, n) for m in G.MUNDOS for n in NS):
        if (mundo, N) not in planejadas:
            continue
        r = prontas.get((mundo, N))
        reaproveitada = r is not None
        if r is None:
            ponto = "{}.celula_{}.retomada".format(a.saida, indice)
            try:
                r = celula(config, mundo, N, a.replicas, a.piloto, a.camadas, indice,
                           ponto_de_retomada=ponto if a.retomar else None, identidade=hashes)
            except ValueError as erro:
                ap.error(str(erro))
            try:
                conferir_identidade(hashes, config)
            except IdentidadeMudou as erro:
                print("Erro: {}".format(erro), file=sys.stderr)
                return 3
            if os.path.exists(ponto):
                os.remove(ponto)
        celulas.append(r)
        print("{} N={}: {}/{} rejeições, Wilson {} ({:.1f} s){}".format(
            mundo, N, r["rejeicoes_a_4pct"], a.replicas,
            ["{:.4f}".format(x) for x in r["wilson95"]] if r["wilson95"][0] is not None
            else None, r["segundos_piloto"] + r["segundos_replicas"],
            ", reaproveitada" if reaproveitada else ""), flush=True)
        _gravar(a, celulas, hashes, registrado, parcial=len(celulas) < len(planejadas))
    saida = _gravar(a, celulas, hashes, registrado, parcial=False)
    print("resultado:", saida["resultado"])
    return 0


def _como_registrada(replicas, piloto, mundos, ns, criterio=CRITERIO_REGISTRADO):
    return (replicas == REPLICAS_REGISTRADAS and piloto == PILOTO_REGISTRADO
            and criterio == CRITERIO_REGISTRADO and set(mundos) == set(G.MUNDOS)
            and set(ns) == set(NS))


def juntar(saida, partes, criterio=CRITERIO_REGISTRADO):
    """Reúne em `saida` as células de vários resultados e aplica o critério.

    Recusa (ValueError) partes de arquivos do programa, escolhas, sementes, réplicas ou piloto
    diferentes, parte ainda parcial e célula repetida. Faltando célula, o resultado é parcial.
    """
    lidas = []
    for caminho in partes:
        with open(caminho, encoding="utf-8") as f:
            lidas.append((caminho, json.load(f)))
    chaves = ("sha256", "escolhas_declaradas", "semente", "semente_dos_mundos")
    ref_caminho, ref = lidas[0]
    celulas, vistas = [], {}
    for caminho, parte in lidas:
        if parte.get("parcial"):
            raise ValueError("{} é parcial: a execução dessa parte não terminou".format(caminho))
        for k in chaves:
            if parte.get(k) != ref.get(k):
                raise ValueError("{} e {} diferem em {!r}".format(ref_caminho, caminho, k))
        for c in parte["celulas"]:
            chave = (c["mundo"], c["N"])
            if chave in vistas:
                raise ValueError("célula {} N={} em {} e em {}".format(
                    c["mundo"], c["N"], vistas[chave], caminho))
            vistas[chave] = caminho
            celulas.append(c)
    if len({(c["replicas"], c["piloto"]) for c in celulas}) != 1:
        raise ValueError("as partes não têm o mesmo número de réplicas e de estudos do piloto")
    import argparse
    a = argparse.Namespace(saida=saida, camadas=ref["escolhas_declaradas"]["camadas"],
                           sementes=ref["escolhas_declaradas"]["sementes"],
                           replicas=celulas[0]["replicas"], piloto=celulas[0]["piloto"],
                           criterio=criterio)
    ordem = [(m, n) for m in G.MUNDOS for n in NS]
    celulas.sort(key=lambda c: ordem.index((c["mundo"], c["N"])))
    completas = len(vistas) == len(ordem)
    registrado = _como_registrada(a.replicas, a.piloto, [m for m, _ in vistas],
                                  [n for _, n in vistas], criterio) and completas
    return _gravar(a, celulas, ref["sha256"], registrado, parcial=not completas,
                   partes=[os.path.basename(p) for p in partes])


def _celulas_ja_gravadas(a, hashes):
    """{(mundo, N): célula} de um resultado anterior em `a.saida`, se ele foi gravado com as
    mesmas escolhas e o mesmo número de réplicas e de estudos do piloto. Gravado com outra
    identidade, recusa (ValueError)."""
    if not os.path.exists(a.saida):
        return {}
    with open(a.saida, encoding="utf-8") as f:
        anterior = json.load(f)
    declaradas = anterior.get("escolhas_declaradas") or {}
    if anterior.get("sha256") != hashes:
        raise ValueError(
            "{} foi gravado com outra identidade (difere em: {}); a retomada só reaproveita "
            "células da mesma identidade: restaure os arquivos ou comece numa saída nova".format(
                a.saida, ", ".join(diferencas_de_identidade(anterior.get("sha256"), hashes))))
    if (declaradas.get("camadas"), declaradas.get("sementes")) != (a.camadas, a.sementes):
        return {}
    return {(c["mundo"], c["N"]): c for c in anterior.get("celulas", [])
            if c["replicas"] == a.replicas and c["piloto"] == a.piloto}


def _gravar(a, celulas, hashes, registrado, parcial, partes=None):
    """Grava o resultado com as células feitas até aqui. Parcial, não tem veredito."""
    criterio = getattr(a, "criterio", CRITERIO_REGISTRADO)
    reprova, texto_do_criterio = CRITERIOS[criterio]
    for c in celulas:
        c["reprova"] = reprova(c["rejeicoes_a_4pct"], c["replicas"])
    reprovada = any(c["reprova"] for c in celulas)
    if parcial:
        resultado = "parcial"
    elif not registrado:
        resultado = "nao_conclusiva_execucao_reduzida"
    else:
        resultado = "reprovada" if reprovada else "aprovada"
    saida = {
        "SINTETICO": True,
        "parcial": parcial,
        "completa_como_registrada": registrado and not parcial,
        "aviso": ("execução reduzida: não serve como verificação registrada" if not registrado
                  else "execução com os parâmetros registrados"),
        "resultado": resultado,
        "criterio": criterio,
        "texto_do_criterio": texto_do_criterio,
        "escolhas_declaradas": {"camadas": a.camadas, "sementes": a.sementes,
                                "onde": "Protocolo, seção 8"},
        "leituras_da_execucao": [
            "estudo degenerado (erro-padrão zero, sem veredito) conta como não rejeição "
            "no denominador das réplicas",
            "os sorteios do igualado de cada estudo sintético usam a semente do estudo "
            "(estudo.chaves.SEMENTE) com os mesmos códigos S00, S01...; a ordem dos "
            "doadores se repete entre as réplicas, e os vetores mudam",
            "nesses mundos o Personalizado reduzido não é exercido: a contagem por célula está "
            "em exercicio_no_piloto e exercicio_nas_replicas, e o reduzido tem testes próprios "
            "(Protocolo, seção 8)",
            "o aviso de não convergência da regressão logística é contado por célula, no "
            "piloto e nas réplicas, e não muda nenhum ajuste (campo 15)"],
        "semente": SEMENTE, "semente_dos_mundos": SEMENTE_DOS_MUNDOS,
        "celulas": celulas,
        "sha256": hashes,
        "python": platform.python_version(), "numpy": np.__version__,
    }
    if partes:
        saida["juntado_de"] = partes
    temporario = a.saida + ".tmp"
    with open(temporario, "w", encoding="utf-8") as f:
        json.dump(saida, f, ensure_ascii=False, indent=1)
    os.replace(temporario, a.saida)
    return saida


if __name__ == "__main__":
    sys.exit(main())
