"""Banco sintético de três participantes do grupo com AFI para os casos de dados faltantes.

Monta o banco, a varredura e os modelos, roda o lote oficial e grava a saída que a análise lê.
Os testes dos campos 15, 21 e 22 tornam mudas (classe 1 na leitura) as gravações que o caso
pede, ou deixam um participante só com as sessões de treino.

Senoides e wav2vec minúsculo aleatório, tudo em tmp_path: vale para o encanamento, não diz
nada sobre AFI. Cada gravação muda tem um comprimento próprio: duas mudas iguais em conjuntos
diferentes seriam o mesmo áudio, que o lote recusa (`recusar_audio_repetido`). No caminho real
a ingestão tira o silêncio digital antes de o áudio entrar no banco.
"""
import copy
import json

import numpy as np
import soundfile as sf
import yaml

from conftest import (banco_sintetico_com_grade_rasa,
                      criterios_da_classe_1_que_nao_reprovam)
from apoio_do_banco import ESCOLHA, FREQUENCIAS, fabrica_extrator_minusculo, seno

from src import avaliacao_estudo, io_store
from src.config import carregar_config
from src.pipeline import treinar_para_pessoa

PESSOAS = ["P001", "P002", "P003"]
PLANO = [(1, "treino", {"grave": 2, "media": 2, "aguda": 2}),
         (2, "treino", {"grave": 2, "media": 2, "aguda": 2}),
         (3, "consistencia", {"grave": 1, "media": 1, "aguda": 1}),
         (4, "consistencia", {"grave": 1, "media": 1, "aguda": 1}),
         (5, "teste", {"grave": 2, "media": 2, "aguda": 2}),
         (6, "teste", {"grave": 2, "media": 2, "aguda": 2})]
SO_TREINO = PLANO[:2]
GENERICO = {"condicao": "generico", "checkpoint": None, "camada": None,
            "classificador": "casamento_de_texto"}


class TranscritorPelaFrequencia:
    def transcrever(self, sinal, taxa):
        espectro = np.abs(np.fft.rfft(sinal))
        freq = np.fft.rfftfreq(len(sinal), d=1 / taxa)[int(np.argmax(espectro))]
        return min(FREQUENCIAS, key=lambda k: abs(FREQUENCIAS[k] - freq))


def montar(tmp_path, mudas=lambda pessoa, exemplo: False, planos=None, pessoas=PESSOAS,
           avaliados=None, populacao=None, grupos=None):
    """Banco, varredura e modelos. `mudas(pessoa, exemplo)` diz que gravação fica muda depois de
    salva; `planos` troca o plano de um participante; `avaliados` são os que recebem modelo (o
    padrão é todos). A população da varredura é todo o banco (por padrão todos são do grupo com
    AFI e têm treino válido): os avaliados e os doadores. `populacao` troca essa lista;
    `grupos` troca o grupo de um participante ("afi" é o padrão)."""
    config = copy.deepcopy(carregar_config())
    banco_sintetico_com_grade_rasa(config)
    criterios_da_classe_1_que_nao_reprovam(config)
    for chave in ("exemplos", "store", "resultados"):
        config["caminhos"][chave] = str(tmp_path / chave)
    config["frases_alvo"] = {r: r for r in FREQUENCIAS}
    config["pictogramas"] = {r: [r] for r in FREQUENCIAS}
    planos = planos or {}
    i = 0
    for p in pessoas:
        for sessao, conjunto, reps in planos.get(p, PLANO):
            for rotulo, n in reps.items():
                for _ in range(n):
                    io_store.salvar_exemplo(config, p, seno(FREQUENCIAS[rotulo],
                                                            amplitude=0.3 + 0.003 * i),
                                            16000, rotulo, conjunto,
                                            grupo=(grupos or {}).get(p, "afi"),
                                            sessao=sessao)
                    i += 1
    k = 0
    for p in pessoas:
        for exemplo in io_store.listar_exemplos(config, p):
            if mudas(p, exemplo):
                k += 1
                sf.write(exemplo["caminho"], np.zeros(8000 + 16 * k, dtype=np.float32), 16000,
                         subtype="PCM_16")
    avaliados = list(avaliados or pessoas)
    populacao = sorted(populacao or pessoas)
    pasta_sel = tmp_path / "results" / "sel"
    pasta_sel.mkdir(parents=True)
    (pasta_sel / "config_usado.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (pasta_sel / "varredura.json").write_text(json.dumps({
        "melhores": {"personalizado": {**ESCOLHA, "condicao": "personalizado"},
                     "entre_pessoas": {**ESCOLHA, "condicao": "entre_pessoas"},
                     "generico": GENERICO},
        "metadados": {"participantes_da_varredura": populacao}}), encoding="utf-8")
    for p in avaliados:
        saida = treinar_para_pessoa(config, p, escolha=ESCOLHA,
                                    fabrica_extrator=fabrica_extrator_minusculo,
                                    participantes=populacao)
        caminho = saida["pasta_modelo"] / "modelo.json"
        meta = json.loads(caminho.read_text(encoding="utf-8"))
        meta["varredura"] = str(pasta_sel)
        caminho.write_text(json.dumps(meta), encoding="utf-8")
    return config


def lote(config, pessoas=PESSOAS):
    return avaliacao_estudo.avaliar_estudo_em_lote(
        config, pessoas, fabrica_extrator=fabrica_extrator_minusculo,
        transcritor=TranscritorPelaFrequencia())


def linhas_da_analise(config, lote_):
    """Grava a saída oficial e devolve as linhas do `acertos.csv` lidas pela análise."""
    from analise.estudo import leitura

    saidas = avaliacao_estudo.gravar_avaliacao_oficial(config, lote_)
    return leitura.ler(str(saidas["resultados"])), saidas["resultados"]
