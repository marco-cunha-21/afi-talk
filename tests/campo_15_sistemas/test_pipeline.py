"""Testes da função-cola.

O fio inteiro é exercitado com senoides bem separadas (220/880/3000 Hz) e um
wav2vec minúsculo injetado, nenhum download, nenhum dado real, e o data/ do
projeto não é tocado (tudo em tmp_path).
"""
import copy
import json

import numpy as np
import pytest
import soundfile as sf
import torch

from conftest import banco_sintetico_com_grade_rasa, criterios_da_classe_1_que_nao_reprovam
from conftest import banco_sintetico_so_personalizado
from src.config import carregar_config
from src.embeddings import ExtratorEmbeddings, obter_pooling
from src.io_store import carregar_classificador, listar_exemplos, salvar_exemplo
from src.pipeline import (
    ExtratorComCache,
    Reconhecedor,
    reconhecer_arquivo,
    reconhecer_sinal,
    treinar_para_pessoa,
)
from src.splits import montar_divisao

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

SEED = 42
FREQUENCIAS = {"grave": 220.0, "media": 880.0, "aguda": 3000.0}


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
    """Fábrica injetável: wav2vec2 minúsculo local (sem download), p/ qualquer nome."""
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


def popular_banco(config, pessoa="ENG001", n_por_classe=4):
    """Grava uma repetição de cada frase por sessão.

    Uma frase tem um único conjunto por sessão: gravar as `n` repetições da mesma
    frase numa sessão só faria todas caírem no mesmo conjunto, e não haveria
    teste.
    """
    rotulos = []
    for i in range(n_por_classe):
        for rotulo, freq in FREQUENCIAS.items():
            salvar_exemplo(
                config, pessoa, seno(freq, amplitude=0.4 + 0.05 * i), 16000, rotulo,
                grupo="engenharia", sessao=i + 1,
            )
            rotulos.append(rotulo)
    return rotulos


ESCOLHA = {"checkpoint": "ckpt_teste", "camada": 1, "classificador": "knn_k1"}


# ----------------------------------------------------------------------------
# Treino
# ----------------------------------------------------------------------------
def test_treinar_com_escolha_explicita_usa_so_o_conjunto_de_treino(config):
    """Sem circularidade no modelo de uso diário: o classificador pessoal
    treina apenas nos exemplos marcados 'treino' nos sidecars (a fonte de
    verdade); teste e consistência ficam para o estudo, e os metadados
    registram quais índices entraram."""
    popular_banco(config)
    saida = treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
    )

    conjuntos = [e["conjunto"] for e in listar_exemplos(config, "ENG001")]
    divisao = montar_divisao(conjuntos)
    meta = saida["metadados"]
    assert meta["conjunto_de_treino"] == "treino"
    assert meta["indices_treino"] == divisao["treino"]
    assert meta["n_treino"] == len(divisao["treino"]) == 6, (
        "4 por classe com a sugestão 60/20/20 → 2 de treino por classe"
    )
    assert meta["classes"] == sorted(FREQUENCIAS)
    assert meta["checkpoint"] == "ckpt_teste" and meta["camada"] == 1
    assert meta["varredura"] is None, "com escolha explícita não há varredura"
    assert meta["audio"] == config["audio"], (
        "as políticas de padronização do treino ficam guardadas (o Reconhecedor compara)"
    )
    assert meta["divisao"] == divisao, (
        "a divisão completa usada fica nos metadados, o split é posicional e "
        "o estudo precisa auditar que gravação caiu em que conjunto"
    )

    # persistiu: dá para recarregar do disco
    modelo, meta_disco = carregar_classificador(config, "ENG001")
    assert meta_disco["classificador"] == "knn_k1"
    assert (saida["pasta_modelo"] / "config_usado.yaml").exists()


def test_treinar_sem_escolha_roda_a_varredura_e_referencia_a_pasta(config):
    """escolha=None → o código escolhe: a varredura roda, a vencedora do
    personalizado é usada e a pasta results/ fica nos metadados do modelo."""
    popular_banco(config)
    saida = treinar_para_pessoa(
        config,
        "ENG001",
        metadados={"dados": "sinteticos"},
        fabrica_extrator=fabrica_extrator_minusculo,
    )

    assert saida["varredura"] is not None
    assert (saida["varredura"] / "config_usado.yaml").exists()
    assert not (saida["varredura"] / "relatorio.txt").exists()
    assert (saida["varredura"] / "varredura.json").exists()
    meta = saida["metadados"]
    assert meta["varredura"] == str(saida["varredura"])
    assert meta["metadados"] == {"dados": "sinteticos"}

    with open(saida["varredura"] / "varredura.json", encoding="utf-8") as f:
        gravado = json.load(f)
    vencedora = gravado["melhores"]["personalizado"]
    assert (meta["checkpoint"], meta["camada"], meta["classificador"]) == (
        vencedora["checkpoint"], vencedora["camada"], vencedora["classificador"],
    ), "o modelo treinado usa a configuração vencedora da varredura"


def test_treino_respeita_conjuntos_explicitos_atipicos(config):
    # uma sessão por posição do padrão: a mesma frase não pode ter treino
    # e teste no mesmo momento de registro, e é isso que torna o padrão "atípico"
    # legítimo em vez de vazamento.
    padrao = ["treino", "treino", "treino", "teste"]
    for i, conjunto in enumerate(padrao):
        for rotulo, freq in FREQUENCIAS.items():
            salvar_exemplo(
                config, "ENG001", seno(freq, amplitude=0.4 + 0.05 * i), 16000,
                rotulo, conjunto=conjunto, grupo="engenharia", sessao=i + 1,
            )

    saida = treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
    )
    assert saida["metadados"]["n_treino"] == 9, "3 de 4 por classe marcados 'treino'"
    # as gravações são feitas sessão a sessão (todas as frases de cada sessão
    # juntas), então o teste ocupa as três últimas posições.
    assert saida["metadados"]["divisao"]["teste"] == [9, 10, 11]
    assert saida["metadados"]["divisao"]["consistencia"] == []


def test_escolha_sem_chaves_e_erro(config):
    popular_banco(config)
    with pytest.raises(ValueError, match="checkpoint"):
        treinar_para_pessoa(
            config, "ENG001", escolha={"camada": 1},
            fabrica_extrator=fabrica_extrator_minusculo,
        )


def test_classificador_fora_do_config_e_erro(config):
    popular_banco(config)
    escolha = dict(ESCOLHA, classificador="svm_magico")
    with pytest.raises(ValueError, match="svm_magico"):
        treinar_para_pessoa(
            config, "ENG001", escolha=escolha, fabrica_extrator=fabrica_extrator_minusculo
        )


def test_knn_maior_que_o_treino_e_erro_sem_persistir(config):
    popular_banco(config, n_por_classe=2)  # 6 exemplos → treino 1+1+1 = 3
    escolha = dict(ESCOLHA, classificador="knn_k5")
    with pytest.raises(ValueError, match="k=5"):
        treinar_para_pessoa(
            config, "ENG001", escolha=escolha, fabrica_extrator=fabrica_extrator_minusculo
        )
    with pytest.raises(FileNotFoundError):
        carregar_classificador(config, "ENG001")


def test_treino_com_uma_so_frase_e_erro(config):
    for i in range(4):
        salvar_exemplo(config, "ENG001", seno(220 + 10 * i), 16000, "unica", grupo="engenharia")
    with pytest.raises(ValueError, match="2 frases"):
        treinar_para_pessoa(
            config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
        )


def test_embeddings_corrompidos_derrubam_o_treino(config):
    """NaN vindo da extração não pode virar modelo treinado sem aviso."""
    popular_banco(config)

    class ExtratorNaN:
        checkpoint = "ckpt_teste"
        n_estados = 4
        dim = 8

        def extrair(self, sinal, taxa, pooling, camadas="all"):
            return np.full((4, 8), np.nan, dtype=np.float32)

    def fabrica_nan(config_, checkpoint):
        return ExtratorNaN(), obter_pooling(config_["embeddings"]["pooling"])

    # match na mensagem própria (PT-BR): o erro cru do sklearn também fala em
    # NaN, não serviria para provar que a barreira do pipeline existe
    with pytest.raises(ValueError, match="corrompida"):
        treinar_para_pessoa(config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_nan)


def test_camada_da_escolha_fora_do_checkpoint_e_erro(config):
    popular_banco(config)
    escolha = dict(ESCOLHA, camada=9)  # o extrator minúsculo tem 4 estados (0..3)
    with pytest.raises(ValueError, match="camada 9|A camada 9"):
        treinar_para_pessoa(
            config, "ENG001", escolha=escolha, fabrica_extrator=fabrica_extrator_minusculo
        )


# ----------------------------------------------------------------------------
# Cache transparente de embeddings
# ----------------------------------------------------------------------------
def test_cache_evita_reextracao(config):
    """Segundo treino com o mesmo banco: zero novas passadas pelo extrator."""
    popular_banco(config)
    chamadas = []

    def fabrica_contadora(config_, checkpoint):
        extrator, pooling = fabrica_extrator_minusculo(config_, checkpoint)
        extrair_original = extrator.extrair

        def extrair_contado(*args, **kwargs):
            chamadas.append(1)
            return extrair_original(*args, **kwargs)

        extrator.extrair = extrair_contado
        return extrator, pooling

    treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_contadora
    )
    assert len(chamadas) == 12, "primeiro treino extrai as 12 gravações"

    treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_contadora
    )
    assert len(chamadas) == 12, "segundo treino vem inteiro do cache"


def test_cache_nao_atende_pooling_diferente(config):
    """Pedido com pooling diferente do declarado não usa o cache (delegado)."""
    extrator, pooling = fabrica_extrator_minusculo(config, "ckpt")
    com_cache = ExtratorComCache(config, extrator, "outra_estrategia")
    sinal = seno(220)
    com_cache.extrair(sinal, 16000, pooling, camadas="all")

    from src.io_store import carregar_embedding_do_cache, chave_de_embedding

    assert carregar_embedding_do_cache(
        config, "ckpt", "outra_estrategia", chave_de_embedding(sinal)
    ) is None, "pooling declarado ≠ pooling recebido: nada pode ser cacheado"


def test_cache_com_forma_errada_e_reextraido_e_corrigido(config):
    """Cache de outro modelo (forma diferente) não é servido: re-extrai e
    regrava por cima, auto-reparo, sem erro e sem resultado errado."""
    from src.io_store import (
        carregar_embedding_do_cache,
        chave_de_embedding,
        gravar_embedding_no_cache,
    )

    extrator, pooling = fabrica_extrator_minusculo(config, "ckpt")
    com_cache = ExtratorComCache(config, extrator, pooling.nome)
    sinal = seno(220)
    chave = chave_de_embedding(sinal)
    gravar_embedding_no_cache(
        config, "ckpt", pooling.nome, chave, np.zeros((2, 3), dtype=np.float32)
    )

    estados = com_cache.extrair(sinal, 16000, pooling, camadas="all")
    assert estados.shape == (extrator.n_estados, extrator.dim)
    corrigido = carregar_embedding_do_cache(config, "ckpt", pooling.nome, chave)
    assert corrigido.shape == (extrator.n_estados, extrator.dim), "cache corrigido no disco"


class ExtratorGradiente:
    """Stub em que cada camada carrega um múltiplo distinto de uma medida do
    sinal (cruzamentos por zero ≈ frequência): a camada i vale medida×(i+1).
    Serve para provar qual camada foi usada, no treino e no reconhecimento."""

    checkpoint = "ckpt_teste"
    n_estados = 4
    dim = 8

    def extrair(self, sinal, taxa, pooling, camadas="all"):
        medida = float(np.mean(np.abs(np.diff(np.sign(sinal)))))
        tudo = np.stack(
            [np.full(self.dim, medida * (i + 1), dtype=np.float32) for i in range(self.n_estados)]
        )
        if camadas == "all":
            return tudo
        return tudo[[int(c) for c in camadas]]


def fabrica_gradiente(config, checkpoint):
    return ExtratorGradiente(), obter_pooling(config["embeddings"]["pooling"])


def test_treino_extrai_a_camada_declarada(config):
    """O X do treino tem que vir da camada da escolha, não de outra: com o
    ExtratorGradiente, a média aprendida pelo StandardScaler denuncia a camada."""
    popular_banco(config)
    saida = treinar_para_pessoa(
        config, "ENG001", escolha=dict(ESCOLHA, camada=2), fabrica_extrator=fabrica_gradiente
    )
    medias = saida["modelo"].named_steps["padronizador"].mean_
    # treino balanceado (2 por classe) → média do scaler = (camada+1) × média
    # das medidas das 3 frequências; camada 2 → fator 3 (camada 0 daria 1×,
    # camada 3 daria 4×, o rtol de 15% separa qualquer troca)
    medidas = [float(np.mean(np.abs(np.diff(np.sign(seno(f)))))) for f in FREQUENCIAS.values()]
    esperada = 3.0 * float(np.mean(medidas))
    assert np.allclose(medias, esperada, rtol=0.15), (
        "média do scaler {} longe da esperada {}, o X do treino não veio da "
        "camada 2".format(float(medias.mean()), esperada)
    )


def test_reconhecimento_extrai_a_camada_do_treino(config):
    """Reconhecer com camada diferente da do treino seria sem aviso
    errado: com o ExtratorGradiente, treinamos na camada 2 e uma gravação nova
    só é classificada certo se o reconhecimento extrair a mesma camada."""
    popular_banco(config)
    treinar_para_pessoa(
        config, "ENG001", escolha=dict(ESCOLHA, camada=2), fabrica_extrator=fabrica_gradiente
    )
    reconhecedor = Reconhecedor(config, "ENG001", fabrica_extrator=fabrica_gradiente)
    for rotulo, freq in FREQUENCIAS.items():
        resultado = reconhecedor.reconhecer_sinal(seno(freq, duracao_s=0.7), 16000)
        assert resultado["frase"] == rotulo, (
            "classificação errada indica camada errada na extração do reconhecimento"
        )


# ----------------------------------------------------------------------------
# Reconhecimento ponta a ponta
# ----------------------------------------------------------------------------
def test_reconhecedor_ponta_a_ponta_acerta_as_tres_frases(config):
    popular_banco(config)
    treinar_para_pessoa(config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo)

    reconhecedor = Reconhecedor(config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo)
    for rotulo, freq in FREQUENCIAS.items():
        # gravação nova: duração diferente de tudo que está no banco
        resultado = reconhecedor.reconhecer_sinal(seno(freq, duracao_s=0.7), 16000)

        assert resultado["frase"] == rotulo
        assert 0.0 < resultado["confianca"] <= 1.0
        probs = resultado["probabilidades"]
        assert set(probs) == set(FREQUENCIAS)
        assert abs(sum(probs.values()) - 1.0) < 1e-6
        valores = list(probs.values())
        assert valores == sorted(valores, reverse=True), "probabilidades em ordem"
        assert next(iter(probs)) == resultado["frase"]
        assert resultado["pessoa"] == "ENG001"
        assert resultado["classificador"] and resultado["checkpoint"]


def test_arquivo_e_sinal_dao_o_mesmo_resultado(config, tmp_path):
    """As duas portas de entrada passam pela mesma padronização → resultado idêntico."""
    popular_banco(config)
    treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
    )
    reconhecedor = Reconhecedor(config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo)

    sinal = seno(880, duracao_s=0.6)
    caminho = tmp_path / "nova_gravacao.wav"
    sf.write(caminho, sinal, 16000, subtype="FLOAT")

    por_sinal = reconhecedor.reconhecer_sinal(sinal, 16000)
    por_arquivo = reconhecedor.reconhecer_arquivo(caminho)
    assert por_sinal == por_arquivo


def test_reconhecedor_sem_modelo_e_erro_que_orienta(config):
    with pytest.raises(FileNotFoundError, match="treine primeiro"):
        Reconhecedor(config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo)


def test_pooling_do_modelo_diferente_do_config_e_erro(config):
    popular_banco(config)
    saida = treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
    )
    caminho_meta = saida["pasta_modelo"] / "modelo.json"
    meta = json.loads(caminho_meta.read_text(encoding="utf-8"))
    meta["pooling"] = "dtw_futuro"
    caminho_meta.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="re-treine"):
        Reconhecedor(config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo)


def test_extrator_sem_a_camada_do_treino_e_erro(config):
    """Modelo treinado na camada 3; extrator carregado só tem estados 0..1, reconhecer assim seria sem aviso errado, então é erro de construção."""
    popular_banco(config)
    treinar_para_pessoa(
        config, "ENG001", escolha=dict(ESCOLHA, camada=3),
        fabrica_extrator=fabrica_extrator_minusculo,
    )
    with pytest.raises(ValueError, match="não corresponde"):
        Reconhecedor(config, "ENG001", fabrica_extrator=fabrica_extrator_raso)


def test_politica_de_audio_mudada_apos_o_treino_e_erro(config):
    """Mudar a padronização depois do treino desloca a distribuição de entrada em
    silêncio (train/serve skew), mesma classe do pooling trocado: erro de
    construção, com instrução de re-treinar ou restaurar o config."""
    popular_banco(config)
    treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
    )
    config["audio"]["cortar_silencio"]["top_db"] = 60
    with pytest.raises(ValueError, match="Re-treine"):
        Reconhecedor(config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo)


def test_cache_e_compartilhado_entre_varredura_e_treino(config):
    """escolha=None roda varredura E treino: as gravações são extraídas uma
    vez, o treino reaproveita do cache o que a varredura extraiu."""
    popular_banco(config)
    chamadas = []

    def fabrica_contadora(config_, checkpoint):
        extrator, pooling = fabrica_extrator_minusculo(config_, checkpoint)
        extrair_original = extrator.extrair

        def extrair_contado(*args, **kwargs):
            chamadas.append(1)
            return extrair_original(*args, **kwargs)

        extrator.extrair = extrair_contado
        return extrator, pooling

    treinar_para_pessoa(config, "ENG001", fabrica_extrator=fabrica_contadora)
    assert len(chamadas) == 12, (
        "12 gravações = 12 extrações no total; mais que isso significa que o "
        "treino re-extraiu o que a varredura acabou de extrair"
    )


def test_funcoes_de_conveniencia_equivalem_ao_reconhecedor(config, tmp_path):
    popular_banco(config)
    treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
    )
    sinal = seno(880, duracao_s=0.6)
    caminho = tmp_path / "nova_gravacao.wav"
    sf.write(caminho, sinal, 16000, subtype="FLOAT")

    esperado = Reconhecedor(
        config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo
    ).reconhecer_sinal(sinal, 16000)
    assert reconhecer_sinal(
        config, "ENG001", sinal, 16000, fabrica_extrator=fabrica_extrator_minusculo
    ) == esperado
    assert reconhecer_arquivo(
        config, "ENG001", caminho, fabrica_extrator=fabrica_extrator_minusculo
    ) == esperado

    with pytest.raises(FileNotFoundError, match="não encontrado"):
        reconhecer_arquivo(
            config, "ENG001", tmp_path / "nao_existe.wav",
            fabrica_extrator=fabrica_extrator_minusculo,
        )


def test_treino_vazio_e_erro_que_orienta(config):
    """Todos os exemplos marcados teste/consistência: o erro diz a causa real
    (nenhuma gravação marcada 'treino'), não um 'tem só a frase None'."""
    for rotulo, freq in FREQUENCIAS.items():
        salvar_exemplo(config, "ENG001", seno(freq), 16000, rotulo, conjunto="teste", grupo="engenharia", sessao=1)
    for rotulo, freq in FREQUENCIAS.items():
        salvar_exemplo(config, "ENG001", seno(freq * 1.1), 16000, rotulo, conjunto="consistencia", grupo="engenharia", sessao=2)

    with pytest.raises(ValueError, match="Nenhuma gravação de 'ENG001'"):
        treinar_para_pessoa(
            config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
        )


def test_frase_fora_do_treino_fica_no_universo_e_e_declarada(config):
    """Frase com gravações no banco mas nenhuma no treino continua no conjunto de
    respostas (campo 21): o treino segue com as outras, o modelo guarda a frase em
    `classes` e a nomeia em `frases_sem_treino_valido`, e o classificador não a
    prediz. Antes o treino abortava; o registro manda treinar sem ela e contar o
    teste dela como erro (caso de ponta a ponta em
    `campo_21_exclusao/test_frase_sem_treino_valido.py`)."""
    popular_banco(config)  # 3 frases com exemplos de treino
    for i in range(3):
        salvar_exemplo(config, "ENG001", seno(5000 + 100 * i), 16000, "nova", conjunto="teste", grupo="engenharia")

    saida = treinar_para_pessoa(
        config, "ENG001", escolha=ESCOLHA, fabrica_extrator=fabrica_extrator_minusculo
    )
    assert "nova" in saida["metadados"]["classes"]
    assert saida["metadados"]["frases_sem_treino_valido"] == ["nova"]
    assert "nova" not in [str(c) for c in saida["modelo"].classes_]


def test_retrocompat_params_novos_tem_default_historico(config):
    """Os parâmetros opcionais (transcritor, participantes) têm padrão
    retrocompatível: um chamador que não os passa carrega só [pessoa] e não
    constrói transcritor. Prova: com dois participantes no banco e entre_pessoas
    ativo, participantes=None carrega só o alvo → entre_pessoas fica indisponível
    (se carregasse todos, ela rodaria). E, sem generico ativo, transcritor=None
    não é tocado."""
    popular_banco(config, "ENG001")
    popular_banco(config, "ENG005")
    config["condicoes"]["ativas"] = ["personalizado", "entre_pessoas"]  # Sem genérico

    # chamada sem transcritor e sem participantes
    saida = treinar_para_pessoa(
        config, "ENG001", fabrica_extrator=fabrica_extrator_minusculo
    )

    gravado = json.load(open(saida["varredura"] / "varredura.json", encoding="utf-8"))
    entre = [linha for linha in gravado["linhas"] if linha.get("condicao") == "entre_pessoas"]
    assert entre, "entre_pessoas foi tentada"
    assert all(linha["status"] == "indisponivel" for linha in entre), (
        "participantes=None → só [ENG001] carregado → entre_pessoas indisponível "
        "(comportamento histórico preservado)"
    )
    assert "personalizado" in gravado["melhores"], "o personalizado segue rodando como antes"
