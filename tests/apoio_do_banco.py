"""Banco sintético de apoio aos testes: senoides, um extrator minúsculo e um modelo treinado.

Tudo com senoides sintéticas e um wav2vec minúsculo injetado: nenhum download, nenhum dado
real, e a pasta de dados do projeto não é tocada (tudo em tmp_path).
"""
import copy

import numpy as np
import pytest
import torch

from conftest import banco_sintetico_com_grade_rasa, criterios_da_classe_1_que_nao_reprovam
from conftest import banco_sintetico_so_personalizado
from src import io_store
from src.config import carregar_config
from src.embeddings import ExtratorEmbeddings, obter_pooling
from src.pipeline import treinar_para_pessoa

SEED = 42
FREQUENCIAS = {"grave": 220.0, "media": 880.0, "aguda": 3000.0}
ESCOLHA = {"checkpoint": "ckpt_teste", "camada": 1, "classificador": "knn_k1"}


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    banco_sintetico_com_grade_rasa(cfg)  # ver conftest: extrator com poucas camadas
    banco_sintetico_so_personalizado(cfg)  # ver conftest: uma voz, sem transcritor
    # Esta fixture exercita o encanamento, não os critérios (que têm testes próprios):
    # valores que não reprovam, como no conftest.
    criterios_da_classe_1_que_nao_reprovam(cfg)
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def seno(freq, duracao_s=0.5, taxa=16000, amplitude=0.5):
    t = np.linspace(0.0, duracao_s, int(taxa * duracao_s), endpoint=False)
    return (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def fabrica_extrator_minusculo(config, checkpoint):
    """wav2vec2 minúsculo local (3 camadas → 4 estados), p/ qualquer nome."""
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    torch.manual_seed(SEED)
    cfg = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=3, num_attention_heads=2, intermediate_size=64
    )
    extrator = ExtratorEmbeddings(
        checkpoint,
        dispositivo="cpu",
        modelo=Wav2Vec2Model(cfg),
        extrator_features=Wav2Vec2FeatureExtractor(),
    )
    return extrator, obter_pooling(config["embeddings"]["pooling"])


def fabrica_extrator_raso(config, checkpoint):
    """1 camada → 2 estados: simula um extrator diferente do usado no treino."""
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    torch.manual_seed(SEED)
    cfg = Wav2Vec2Config(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=2, intermediate_size=64
    )
    extrator = ExtratorEmbeddings(
        checkpoint,
        dispositivo="cpu",
        modelo=Wav2Vec2Model(cfg),
        extrator_features=Wav2Vec2FeatureExtractor(),
    )
    return extrator, obter_pooling(config["embeddings"]["pooling"])


# ordem das sessões do fixture, consecutivas, e na ordem do protocolo
SESSAO_DE_CADA_CONJUNTO = ("treino", "consistencia", "teste")


def popular(config, pessoa="ENG001", plano=None, grupo="engenharia"):
    """Popula o banco com conjuntos explícitos (controle total da divisão).

    `plano` = {rotulo: [conjunto, ...]}, um conjunto por gravação daquela
    frase. Default assimétrico: o multiset de rótulos do treino
    ({grave:3, media:2, aguda:2}) difere do do teste ({grave:1, media:2,
    aguda:1}), então avaliar no treino ≠ avaliar no teste (n e `verdadeiros`
    mudam), um vazamento treino→teste é detectado, não mascarado por dados
    simétricos. Treino e teste têm as 3 frases → matriz informativa.
    Amplitudes variam para não gerar sinais idênticos.
    """
    if plano is None:
        plano = {
            "grave": ["treino", "treino", "treino", "teste"],
            "media": ["treino", "treino", "teste", "teste"],
            "aguda": ["treino", "treino", "teste"],
        }
    # Uma frase tem um conjunto por sessão: treino e teste da mesma frase no
    # mesmo momento de registro é o vazamento que o protocolo proíbe.
    # A ordem espelha o protocolo: treino primeiro, teste em sessão posterior.
    # As sessões são consecutivas porque o io_store recusa buraco na numeração
    # (ela é a unidade que o LOSO deixa de fora); por isso só os conjuntos que o
    # plano usa recebem sessão, e "consistencia" ausente não consome a sessão 2.
    usados = [c for c in SESSAO_DE_CADA_CONJUNTO
              if any(c in conjuntos for conjuntos in plano.values())]
    i = 0
    for sessao, conjunto_da_sessao in enumerate(usados, start=1):
        for rotulo, conjuntos in plano.items():
            freq = FREQUENCIAS[rotulo]
            for conjunto in conjuntos:
                if conjunto != conjunto_da_sessao:
                    continue
                salvar = seno(freq, amplitude=0.35 + 0.03 * i)
                io_store.salvar_exemplo(
                    config, pessoa, salvar, 16000, rotulo, conjunto,
                    grupo=grupo, sessao=sessao,
                )
                i += 1


def treinar(config, pessoa="ENG001", fabrica=fabrica_extrator_minusculo, escolha=ESCOLHA):
    return treinar_para_pessoa(config, pessoa, escolha=escolha, fabrica_extrator=fabrica)


# ----------------------------------------------------------------------------
# Fiação: acha os índices certos e chama a avaliação existente
# ----------------------------------------------------------------------------


def bloco_de_consistencia(config, pessoa, frase, sinais, grupo="afi", sessao=3, taxa=16000):
    """Grava `sinais` como as repetições do bloco da frase na sessão 3 (ou 4).

    O banco só aceita as sessões em ordem; as anteriores que faltarem recebem uma gravação
    de treino da mesma frase.
    """
    feitas = len(io_store.sessoes_do_participante(config, pessoa))
    for anterior in range(feitas + 1, sessao):
        io_store.salvar_exemplo(config, pessoa, sinais[0], taxa, frase, conjunto="treino",
                                grupo=grupo, sessao=anterior)
    return [io_store.salvar_exemplo(config, pessoa, sinal, taxa, frase,
                                    conjunto="consistencia", grupo=grupo, sessao=sessao)
            for sinal in sinais]
