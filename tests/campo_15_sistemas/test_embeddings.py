"""Testes de `src/embeddings.py` em dois níveis.

1. Testes rápidos (rodam sempre): usam um Wav2Vec2 minúsculo criado localmente
   com pesos aleatórios, zero download. Eles validam a nossa lógica: shapes,
   congelamento, pooling, seleção de camadas, determinismo.

2. Validação real (roda com AFI_TESTES_REAIS=1): baixa o checkpoint XLSR-53
   (~1,2 GB na primeira vez) e confere os números reais da arquitetura
   (25 estados, H=1024) contra o transformers instalado.
"""
import copy
import os

import numpy as np
import pytest
import torch

from src.config import carregar_config
from src.embeddings import (
    ESTRATEGIAS_POOLING,
    EstrategiaPooling,
    ExtratorEmbeddings,
    PoolingMedia,
    criar_extrator,
    detectar_dispositivo,
    obter_pooling,
    resolver_camadas,
)
from src.preprocess import preprocessar_sinal

TAXA = 16000


def seno(freq=440.0, duracao_s=1.0, taxa=TAXA, amplitude=0.5):
    """Mesmo áudio sintético padrão dos testes da padronização (repetido aqui:
    cada arquivo de teste é autossuficiente)."""
    t = np.linspace(0.0, duracao_s, int(taxa * duracao_s), endpoint=False)
    return (amplitude * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture()
def config():
    return copy.deepcopy(carregar_config())


@pytest.fixture(scope="module")
def extrator_minusculo():
    """Wav2Vec2 pequeno com pesos aleatórios, criado sem download.

    3 camadas de transformer (→ 4 estados ocultos) e H=32: o bastante para
    validar toda a mecânica de extração sem depender de rede.
    """
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    torch.manual_seed(42)  # pesos aleatórios, porém reprodutíveis entre execuções
    cfg = Wav2Vec2Config(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=64,
    )
    modelo = Wav2Vec2Model(cfg)
    extrator_features = Wav2Vec2FeatureExtractor()  # padrão: 16 kHz, normaliza

    return ExtratorEmbeddings(
        "(modelo-local-de-teste)",
        dispositivo="cpu",  # CPU nos testes: determinismo e velocidade
        modelo=modelo,
        extrator_features=extrator_features,
    )


# ----------------------------------------------------------------------------
# Propriedades e shapes, o contrato da fase
# ----------------------------------------------------------------------------
def test_n_estados_e_dimensao(extrator_minusculo):
    assert extrator_minusculo.n_estados == 4, "3 camadas + saída convolucional = 4 estados"
    assert extrator_minusculo.dim == 32


def test_extrair_estados_devolve_l_t_h(extrator_minusculo):
    estados = extrator_minusculo.extrair_estados(seno(), TAXA)
    assert estados.ndim == 3
    L, T, H = estados.shape
    assert L == 4
    assert T > 10, "1 s de áudio deve virar dezenas de frames"
    assert H == 32
    assert estados.dtype == np.float32


def test_extrair_com_media_devolve_um_vetor_por_camada(extrator_minusculo):
    pooling = obter_pooling("media")

    todas = extrator_minusculo.extrair(seno(), TAXA, pooling, camadas="all")
    assert todas.shape == (4, 32)
    assert todas.dtype == np.float32

    duas = extrator_minusculo.extrair(seno(), TAXA, pooling, camadas=[0, 2])
    assert duas.shape == (2, 32)
    # a seleção deve pegar as camadas pedidas
    assert np.allclose(duas[0], todas[0]) and np.allclose(duas[1], todas[2])


def test_pooling_media_e_matematicamente_a_media():
    frames = np.arange(12, dtype=np.float32).reshape(4, 3)  # (T=4, H=3) conhecido
    resultado = PoolingMedia().aplicar(frames)
    assert np.allclose(resultado, frames.mean(axis=0))
    assert resultado.shape == (3,)


def test_extracao_e_deterministica(extrator_minusculo):
    pooling = obter_pooling("media")
    a = extrator_minusculo.extrair(seno(), TAXA, pooling)
    b = extrator_minusculo.extrair(seno(), TAXA, pooling)
    assert np.array_equal(a, b), "modo eval + inference_mode → saída idêntica"


# ----------------------------------------------------------------------------
# O congelamento, decisão metodológica protegida por código
# ----------------------------------------------------------------------------
def test_extrator_esta_de_fato_congelado(extrator_minusculo):
    # Inspeção direta do modelo (oráculo independente, a propriedade
    # esta_congelado poderia mentir e um teste circular não perceberia):
    assert not extrator_minusculo.modelo.training
    assert all(not p.requires_grad for p in extrator_minusculo.modelo.parameters())
    # ... e a propriedade concorda com a inspeção independente
    assert extrator_minusculo.esta_congelado
    # ... e continua tudo congelado depois de usado
    extrator_minusculo.extrair_estados(seno(duracao_s=0.5), TAXA)
    assert not extrator_minusculo.modelo.training
    assert extrator_minusculo.esta_congelado


def test_congelamento_resiste_a_train_externo(extrator_minusculo):
    """Sabotagem: código externo chama .train() (reativaria dropout/SpecAugment).
    A extração deve re-impor o modo eval e continuar determinística."""
    pooling = obter_pooling("media")
    antes = extrator_minusculo.extrair(seno(), TAXA, pooling)

    extrator_minusculo.modelo.train()  # sabotagem deliberada

    depois = extrator_minusculo.extrair(seno(), TAXA, pooling)
    assert np.array_equal(antes, depois), "a extração deve re-impor eval e ficar idêntica"
    assert extrator_minusculo.esta_congelado, "o invariante deve estar restaurado"


def test_congelado_false_e_rejeitado():
    with pytest.raises(ValueError, match="congelado"):
        ExtratorEmbeddings("qualquer", congelado=False)


def test_config_congelado_false_e_rejeitado_na_montagem(config):
    config["embeddings"]["congelado"] = False
    with pytest.raises(ValueError, match="congelado"):
        criar_extrator(config)


# ----------------------------------------------------------------------------
# Interface de pooling e seleção de camadas
# ----------------------------------------------------------------------------
def test_pooling_desconhecido_e_erro_com_opcoes():
    with pytest.raises(ValueError, match="media"):
        obter_pooling("dtw")


def test_registro_de_pooling_e_extensivel():
    """Prova o ponto de extensão: uma estratégia nova entra só pelo registro."""

    class PoolingPrimeiroFrame(EstrategiaPooling):
        nome = "primeiro_frame"

        def aplicar(self, frames):
            return np.asarray(frames, dtype=np.float32)[0]

    ESTRATEGIAS_POOLING[PoolingPrimeiroFrame.nome] = PoolingPrimeiroFrame
    try:
        estrategia = obter_pooling("primeiro_frame")
        frames = np.arange(6, dtype=np.float32).reshape(2, 3)
        assert np.allclose(estrategia.aplicar(frames), frames[0])
    finally:
        del ESTRATEGIAS_POOLING[PoolingPrimeiroFrame.nome]  # não vaza p/ outros testes


def test_resolver_camadas_all_e_lista():
    assert resolver_camadas("all", 4) == [0, 1, 2, 3]
    assert resolver_camadas([0, 3], 4) == [0, 3]


def test_resolver_camadas_indices_invalidos():
    with pytest.raises(ValueError, match="inválido"):
        resolver_camadas([4], 4)
    with pytest.raises(ValueError, match="inválido"):
        resolver_camadas([-1], 4)


def test_resolver_camadas_rejeita_string_numerica():
    """'24' iterada como string viraria [2, 4], experimento sem aviso
    errado. Tem que ser erro barulhento."""
    with pytest.raises(ValueError, match="lista"):
        resolver_camadas("24", 25)


def test_ordem_das_camadas_ancorada_no_proprio_transformers(extrator_minusculo):
    """Oráculo independente: o último estado de extrair_estados tem que ser o
    last_hidden_state oficial do modelo (falha se alguém inverte ou permuta
    a ordem das camadas, a varredura reporta por índice)."""
    sinal = seno()
    estados = extrator_minusculo.extrair_estados(sinal, TAXA)

    entradas = extrator_minusculo.extrator_features(sinal, sampling_rate=TAXA, return_tensors="pt")
    with torch.inference_mode():
        saida = extrator_minusculo.modelo(entradas.input_values)
    ultimo_oficial = saida.last_hidden_state.squeeze(0).float().numpy()

    assert np.allclose(estados[-1], ultimo_oficial, atol=1e-6), "estado -1 = última camada"
    assert not np.allclose(estados[0], ultimo_oficial, atol=1e-3), "estado 0 não é a última"


def test_taxa_errada_e_rejeitada(extrator_minusculo):
    with pytest.raises(ValueError, match="16000"):
        extrator_minusculo.extrair_estados(seno(taxa=8000), 8000)


# ----------------------------------------------------------------------------
# Dispositivo e integração com a padronização do áudio
# ----------------------------------------------------------------------------
def test_dispositivo_auto_segue_a_prioridade_cuda_mps_cpu():
    # o esperado é derivado dos flags reais do torch nesta máquina, igualdade
    # exata, não pertencimento a um conjunto (que aceitaria qualquer resposta)
    esperado = (
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    assert detectar_dispositivo("auto").type == esperado
    assert detectar_dispositivo("cpu").type == "cpu"


def test_dispositivo_indisponivel_e_rejeitado():
    algum_testado = False
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match="cuda"):
            detectar_dispositivo("cuda")
        algum_testado = True
    if not torch.backends.mps.is_available():
        with pytest.raises(ValueError, match="mps"):
            detectar_dispositivo("mps")
        algum_testado = True
    if not algum_testado:
        pytest.skip("máquina tem cuda E mps disponíveis, nada indisponível a testar")


def test_checkpoint_fp16_carrega_em_float32(tmp_path, extrator_minusculo):
    """transformers 5.x carrega na precisão do checkpoint por padrão ('auto').
    Um checkpoint fp16 (comum em modelos publicados) tem que virar float32 no
    nosso extrator, a aritmética deve ser idêntica entre checkpoints."""
    destino = tmp_path / "mini-fp16"
    copy.deepcopy(extrator_minusculo.modelo).half().save_pretrained(destino)
    extrator_minusculo.extrator_features.save_pretrained(destino)

    extrator = ExtratorEmbeddings(str(destino), dispositivo="cpu")

    assert next(extrator.modelo.parameters()).dtype == torch.float32
    estados = extrator.extrair_estados(seno(duracao_s=0.5), TAXA)
    assert estados.dtype == np.float32
    assert np.isfinite(estados).all()


def test_integracao_da_padronizacao_com_a_extracao(extrator_minusculo, config):
    """A saída real do preprocess entra direto no extrator (elo entre as fases)."""
    taxa = config["audio"]["taxa_amostragem"]
    bruto = np.concatenate([np.zeros(taxa // 2, np.float32), seno(taxa=taxa)])

    limpo = preprocessar_sinal(bruto, taxa, config)
    embeddings = extrator_minusculo.extrair(limpo, taxa, obter_pooling(config["embeddings"]["pooling"]))

    assert embeddings.shape == (4, 32)
    assert np.isfinite(embeddings).all()


# ----------------------------------------------------------------------------
# Nível 2: validação real contra o checkpoint XLSR-53 (transformers instalado)
# ----------------------------------------------------------------------------
@pytest.mark.skipif(
    os.environ.get("AFI_TESTES_REAIS") != "1",
    reason="baixa ~1,2 GB do checkpoint; rode com AFI_TESTES_REAIS=1",
)
def test_xlsr53_real_arquitetura_shapes_e_congelamento(config):
    extrator, pooling = criar_extrator(config)

    # Os números da arquitetura, lidos do modelo carregado:
    assert extrator.n_estados == 25, "XLSR-53: 24 camadas de transformer + 1 = 25 estados"
    assert extrator.dim == 1024, "XLSR-53 é 'large': H=1024"
    assert extrator.esta_congelado

    sinal = seno(taxa=config["audio"]["taxa_amostragem"])
    embeddings = extrator.extrair(
        sinal,
        config["audio"]["taxa_amostragem"],
        pooling,
        camadas=config["embeddings"]["camadas"],
    )

    assert embeddings.shape == (25, 1024)
    assert embeddings.dtype == np.float32
    assert np.isfinite(embeddings).all()
