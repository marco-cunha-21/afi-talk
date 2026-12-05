"""Testes da persistência (src/io_store.py): banco de exemplos, conjuntos, cache e modelos.

Tudo roda em tmp_path: o data/ real do projeto não é tocado pelos testes.
"""
import copy
import json
import warnings

import numpy as np
import pytest
import soundfile as sf
import yaml

import src.io_store as io_store
from src.classifier import criar_knn
from src.config import carregar_config
from src.io_store import (
    sha256_do_arquivo,
    carregar_banco_de_sinais,
    carregar_classificador,
    carregar_embedding_do_cache,
    chave_de_embedding,
    gravar_embedding_no_cache,
    listar_exemplos,
    listar_participantes,
    salvar_classificador,
    grupo_do_participante,
    salvar_exemplo,
    sessoes_do_participante,
    validar_nome_de_pessoa,
)
from src.preprocess import AudioInvalido
from conftest import criterios_da_classe_1_que_nao_reprovam

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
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


def test_salvar_e_listar_roundtrip(config):
    salvar_exemplo(config, "ENG001", seno(220), 16000, "me_ajuda", grupo="engenharia")
    salvar_exemplo(config, "ENG001", seno(880), 16000, "vem_aqui", grupo="engenharia")
    salvar_exemplo(config, "ENG001", seno(440), 16000, "me_ajuda", grupo="engenharia")

    exemplos = listar_exemplos(config, "ENG001")
    assert [e["numero"] for e in exemplos] == [1, 2, 3]
    assert [e["rotulo"] for e in exemplos] == ["me_ajuda", "vem_aqui", "me_ajuda"]
    assert all(e["caminho"].exists() for e in exemplos)
    assert all(e["taxa_origem"] == 16000 for e in exemplos)
    # dentro de uma sessão, uma frase tem um único conjunto
    assert [e["conjunto"] for e in exemplos] == ["treino", "treino", "treino"]
    assert listar_participantes(config) == ["ENG001"]


def test_numeracao_continua_entre_sessoes(config):
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", grupo="engenharia")
    salvar_exemplo(config, "ENG001", seno(330), 16000, "b", grupo="engenharia")
    # "outra sessão": nada em memória, a numeração vem do disco
    caminho = salvar_exemplo(config, "ENG001", seno(440), 16000, "a", grupo="engenharia")
    assert caminho.stem == "exemplo_0003"


def test_nomes_de_pessoa_invalidos_sao_rejeitados(config):
    for nome in ("", "  ", "a/b", "a\\b", "..", ".oculto", " fulana"):
        with pytest.raises(ValueError):
            validar_nome_de_pessoa(nome)
        with pytest.raises(ValueError):
            salvar_exemplo(config, nome, seno(220), 16000, "a", grupo="engenharia")


def test_rotulo_e_taxa_invalidos_sao_rejeitados(config):
    with pytest.raises(ValueError, match="rótulo"):
        salvar_exemplo(config, "ENG001", seno(220), 16000, "   ", grupo="engenharia")
    with pytest.raises(ValueError, match="rótulo"):
        salvar_exemplo(config, "ENG001", seno(220), 16000, None, grupo="engenharia")
    with pytest.raises(ValueError, match="taxa_origem"):
        salvar_exemplo(config, "ENG001", seno(220), 0, "a", grupo="engenharia")
    with pytest.raises(ValueError, match="taxa_origem"):
        salvar_exemplo(config, "ENG001", seno(220), 16000.0, "a", grupo="engenharia")


def test_audio_invalido_nao_deixa_rastro_no_disco(config, tmp_path):
    """A validação do pré-processamento roda antes de gravar: exemplo rejeitado = zero bytes."""
    silencio = np.zeros(16000, dtype=np.float32)
    with pytest.raises(AudioInvalido):
        salvar_exemplo(config, "ENG001", silencio, 16000, "a", grupo="engenharia")
    pasta = tmp_path / "exemplos_engenharia" / "ENG001"
    assert not pasta.exists() or not any(pasta.iterdir()), (
        "áudio rejeitado não pode deixar arquivo para trás"
    )


def test_banco_inconsistente_e_erro_barulhento(config, tmp_path):
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", grupo="engenharia")
    pasta = tmp_path / "exemplos_engenharia" / "ENG001"

    # .wav sem .json (áudio sem rótulo)
    (pasta / "exemplo_0002.wav").write_bytes((pasta / "exemplo_0001.wav").read_bytes())
    with pytest.raises(ValueError, match="exemplo_0002"):
        listar_exemplos(config, "ENG001")
    (pasta / "exemplo_0002.wav").unlink()

    # .json sem .wav (rótulo sem áudio)
    (pasta / "exemplo_0009.json").write_text('{"rotulo": "x"}', encoding="utf-8")
    with pytest.raises(ValueError, match="exemplo_0009"):
        listar_exemplos(config, "ENG001")


def test_carregar_banco_no_formato_da_varredura(config):
    """O banco carregado é o sinais_por_pessoa que a varredura consome,
    com cada áudio padronizado pelo pré-processamento (16 kHz, float32, 1-D)."""
    salvar_exemplo(config, "ENG004", seno(220, taxa=16000), 16000, "a", grupo="engenharia")
    salvar_exemplo(config, "ENG004", seno(880, duracao_s=1.0, taxa=44100), 44100, "b", grupo="engenharia")
    salvar_exemplo(config, "ENG003", seno(440), 16000, "a", grupo="engenharia")

    banco = carregar_banco_de_sinais(config)
    assert sorted(banco) == ["ENG003", "ENG004"]
    assert banco["ENG004"]["rotulos"] == ["a", "b"]
    assert banco["ENG004"]["conjuntos"] == ["treino", "treino"], (
        "os conjuntos explícitos dos sidecars viajam junto com o banco"
    )
    assert banco["ENG003"]["conjuntos"] == ["treino"]
    for dados in banco.values():
        assert len(dados["sinais"]) == len(dados["rotulos"]) == len(dados["conjuntos"])
        for sinal in dados["sinais"]:
            assert sinal.dtype == np.float32 and sinal.ndim == 1
            assert np.abs(sinal).max() <= 1.0

    # o exemplo de 44.1 kHz foi reamostrado: ~1s a 16 kHz (com corte de pontas)
    assert 12000 < len(banco["ENG004"]["sinais"][1]) <= 16000

    so_eng004 = carregar_banco_de_sinais(config, ["ENG004"])
    assert sorted(so_eng004) == ["ENG004"]


def test_banco_vazio_e_erros_claros(config):
    assert listar_participantes(config) == []
    with pytest.raises(ValueError, match="grave"):
        carregar_banco_de_sinais(config)
    with pytest.raises(ValueError, match="'fantasma'"):
        listar_exemplos(config, "fantasma")


# ----------------------------------------------------------------------------
# Atribuição fixa e explícita de conjuntos (fonte de verdade nos sidecars)
# ----------------------------------------------------------------------------
def test_conjunto_explicito_e_respeitado_e_persistido(config, tmp_path):
    """Quem grava decide: o conjunto passado explicitamente vai ao sidecar
    como está; a sugestão automática não o sobrepõe."""
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", conjunto="consistencia", grupo="engenharia")
    assert listar_exemplos(config, "ENG001")[0]["conjunto"] == "consistencia"

    meta = json.loads(
        (tmp_path / "exemplos_engenharia" / "ENG001" / "exemplo_0001.json").read_text(encoding="utf-8")
    )
    assert meta["conjunto"] == "consistencia", "o rótulo explícito é gravado no sidecar"


def test_conjunto_invalido_nao_deixa_rastro(config, tmp_path):
    with pytest.raises(ValueError, match="[Cc]onjunto inválido"):
        salvar_exemplo(config, "ENG001", seno(220), 16000, "a", conjunto="validacao", grupo="engenharia")
    pasta = tmp_path / "exemplos_engenharia" / "ENG001"
    assert not pasta.exists() or not any(pasta.iterdir())


def test_exemplos_novos_nao_movem_os_antigos(config):
    """A propriedade central da atribuição fixa: crescer o banco não
    redistribui os conjuntos das gravações antigas (a coleta real é irregular:
    sessões e dias variam por criança e por frase)."""
    for i in range(3):
        salvar_exemplo(config, "ENG001", seno(220 + 50 * i), 16000, "a", grupo="engenharia")
    antes = [e["conjunto"] for e in listar_exemplos(config, "ENG001")]

    for i in range(5):
        salvar_exemplo(config, "ENG001", seno(600 + 50 * i), 16000, "a", grupo="engenharia")
    depois = [e["conjunto"] for e in listar_exemplos(config, "ENG001")]
    assert depois[:3] == antes, "gravações antigas jamais mudam de conjunto"


def test_sugestao_repete_o_conjunto_da_frase_dentro_da_sessao(config):
    """Seis gravações da mesma frase na mesma sessão ficam todas no mesmo conjunto."""
    for i in range(6):
        salvar_exemplo(config, "ENG001", seno(220 + 40 * i), 16000, "a", grupo="engenharia")
    conjuntos = [e["conjunto"] for e in listar_exemplos(config, "ENG001")]
    assert conjuntos == ["treino"] * 6


def test_sugestao_volta_a_estratificar_quando_a_sessao_muda(config):
    """Sem este teste, um `sugerir_conjunto` que devolvesse sempre "treino" passaria
    tão bem quanto o correto.
    """
    for sessao in (1, 2, 3):
        salvar_exemplo(
            config, "ENG001", seno(220 + 40 * sessao), 16000, "a",
            grupo="engenharia", sessao=sessao,
        )
    conjuntos = [e["conjunto"] for e in listar_exemplos(config, "ENG001")]
    assert conjuntos == ["treino", "teste", "treino"], (
        "uma gravação por sessão → a sugestão volta a alternar, sem violar a separação de etapas"
    )


def test_sidecar_sem_conjunto_e_erro_claro(config, tmp_path):
    """Sidecar de versão antiga (sem 'conjunto') é banco inconsistente: erro
    que nomeia o arquivo, não um sorteio para preencher."""
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", grupo="engenharia")
    sidecar = tmp_path / "exemplos_engenharia" / "ENG001" / "exemplo_0001.json"
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    del meta["conjunto"]
    sidecar.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="exemplo_0001.*conjunto"):
        listar_exemplos(config, "ENG001")

    meta["conjunto"] = "validacao"  # valor estranho também é erro claro
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="conjunto inválido"):
        listar_exemplos(config, "ENG001")


# ----------------------------------------------------------------------------
# Cache de embeddings
# ----------------------------------------------------------------------------
def test_cache_roundtrip_e_chaves_por_conteudo(config):
    sinal_a, sinal_b = seno(220), seno(880)
    chave_a, chave_b = chave_de_embedding(sinal_a), chave_de_embedding(sinal_b)
    assert chave_a != chave_b, "sinais diferentes → chaves diferentes"
    assert chave_a == chave_de_embedding(sinal_a.copy()), "mesmo conteúdo → mesma chave"

    estados = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert carregar_embedding_do_cache(config, "ckpt/x", "media", chave_a) is None
    gravar_embedding_no_cache(config, "ckpt/x", "media", chave_a, estados)
    lido = carregar_embedding_do_cache(config, "ckpt/x", "media", chave_a)
    assert np.array_equal(lido, estados)

    # checkpoint e pooling entram na chave do cache (pastas separadas)
    assert carregar_embedding_do_cache(config, "outro_ckpt", "media", chave_a) is None
    assert carregar_embedding_do_cache(config, "ckpt/x", "outra", chave_a) is None


def test_cache_corrompido_vira_ausencia(config, tmp_path):
    chave = chave_de_embedding(seno(220))
    caminho = gravar_embedding_no_cache(
        config, "ckpt", "media", chave, np.zeros((3, 4), dtype=np.float32)
    )
    caminho.write_bytes(b"isto nao e um npy")
    assert carregar_embedding_do_cache(config, "ckpt", "media", chave) is None

    with pytest.raises(ValueError, match="forma"):
        gravar_embedding_no_cache(config, "ckpt", "media", chave, np.zeros(5))


# ----------------------------------------------------------------------------
# Classificador persistido
# ----------------------------------------------------------------------------
def _pessoa_de_engenharia(config, pessoa="ENG001"):
    """Põe a pessoa no banco antes de persistir modelo para ela.

    `salvar_classificador` recusa quem não tem gravação: sem isso, um nome
    arbitrário criaria store/modelos/<nome>/ sem passar por validação nenhuma.
    Os testes de persistência precisam da gravação mínima, e o invariante que isso
    fixa é verdadeiro em produção: não existe modelo treinado para quem não tem
    exemplo.
    """
    salvar_exemplo(config, pessoa, seno(300), 16000, "a", grupo="engenharia", sessao=1)
    return pessoa


def _metadados_completos(config):
    return {
        "checkpoint": "ckpt",
        "camada": 1,
        "classificador": "knn_k1",
        "pooling": "media",
        "classes": ["a", "b"],
        "audio": copy.deepcopy(config["audio"]),
    }


def test_salvar_e_carregar_classificador_roundtrip(config):
    _pessoa_de_engenharia(config)
    rng = np.random.default_rng(42)
    X = np.vstack([rng.normal(0, 1, (5, 4)), rng.normal(8, 1, (5, 4))])
    y = np.asarray(["a"] * 5 + ["b"] * 5, dtype=object)
    modelo = criar_knn(1)
    modelo.fit(X, y)

    pasta = salvar_classificador(config, "ENG001", modelo, _metadados_completos(config))
    assert (pasta / "modelo.joblib").exists()
    with open(pasta / "config_usado.yaml", encoding="utf-8") as f:
        assert yaml.safe_load(f) == config, "a cópia do config tem que ser exata (auditoria)"

    recarregado, metadados = carregar_classificador(config, "ENG001")
    assert metadados["pessoa"] == "ENG001"
    assert metadados["camada"] == 1 and metadados["classes"] == ["a", "b"]
    novo = rng.normal(8, 1, (3, 4))
    assert list(recarregado.predict(novo)) == list(modelo.predict(novo))
    assert np.allclose(recarregado.predict_proba(novo), modelo.predict_proba(novo))


def test_carregar_sem_treinar_e_erro_que_orienta(config):
    with pytest.raises(FileNotFoundError, match="treine primeiro"):
        carregar_classificador(config, "ENG001")


def test_salvar_sem_metadados_obrigatorios_e_erro(config):
    _pessoa_de_engenharia(config)
    modelo = criar_knn(1)
    incompletos = _metadados_completos(config)
    del incompletos["camada"], incompletos["pooling"]
    with pytest.raises(ValueError, match="camada.*pooling|pooling.*camada"):
        salvar_classificador(config, "ENG001", modelo, incompletos)


def test_modelo_json_adulterado_e_erro_ao_carregar(config):
    _pessoa_de_engenharia(config)
    rng = np.random.default_rng(0)
    modelo = criar_knn(1)
    modelo.fit(rng.normal(size=(4, 3)), np.asarray(["a", "a", "b", "b"], dtype=object))
    pasta = salvar_classificador(config, "ENG001", modelo, _metadados_completos(config))

    meta = json.loads((pasta / "modelo.json").read_text(encoding="utf-8"))
    del meta["checkpoint"]
    (pasta / "modelo.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint"):
        carregar_classificador(config, "ENG001")


# ----------------------------------------------------------------------------
# Robustez: órfãos, rejeições, colisões de cache e metadados
# ----------------------------------------------------------------------------
def _modelo_treinado(seed=0):
    rng = np.random.default_rng(seed)
    modelo = criar_knn(1)
    modelo.fit(rng.normal(size=(4, 3)), np.asarray(["a", "a", "b", "b"], dtype=object))
    return modelo


def test_pessoa_so_com_rotulos_orfaos_aparece_e_o_banco_erra_alto(config, tmp_path):
    """Pessoa cujos .wav sumiram (restando .json) não pode sumir do banco em
    silêncio: ela é listada e o carregamento falha com erro explícito."""
    salvar_exemplo(config, "ENG003", seno(220), 16000, "a", grupo="engenharia")
    pasta_orfa = tmp_path / "exemplos_engenharia" / "ENG004"
    pasta_orfa.mkdir(parents=True)
    (pasta_orfa / "exemplo_0001.json").write_text('{"rotulo": "x"}', encoding="utf-8")

    assert listar_participantes(config) == ["ENG003", "ENG004"], (
        "banco inconsistente aparece na listagem, sumir sem aviso perderia "
        "uma participante do estudo"
    )
    with pytest.raises(ValueError, match="exemplo_0001"):
        carregar_banco_de_sinais(config)


def test_sidecar_ilegivel_e_erro_que_nomeia_o_arquivo(config, tmp_path):
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", grupo="engenharia")
    (tmp_path / "exemplos_engenharia" / "ENG001" / "exemplo_0001.json").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="exemplo_0001.json"):
        listar_exemplos(config, "ENG001")


def test_numeracao_nao_recicla_numero_de_rotulo_orfao(config, tmp_path):
    """Reciclar o número de um órfão sobrescreveria o rótulo antigo e apagaria
    a evidência da inconsistência; o número fica reservado."""
    salvar_exemplo(config, "ENG001", seno(220), 16000, "rotulo_antigo", grupo="engenharia")
    (tmp_path / "exemplos_engenharia" / "ENG001" / "exemplo_0001.wav").unlink()

    caminho = salvar_exemplo(config, "ENG001", seno(330), 16000, "rotulo_novo", grupo="engenharia")
    assert caminho.stem == "exemplo_0002"

    meta = json.loads(
        (tmp_path / "exemplos_engenharia" / "ENG001" / "exemplo_0001.json").read_text(encoding="utf-8")
    )
    assert meta["rotulo"] == "rotulo_antigo", "o rótulo órfão fica intacto"
    with pytest.raises(ValueError, match="exemplo_0001"):
        listar_exemplos(config, "ENG001")


def test_audio_persistido_e_o_original_sem_a_padronizacao(config):
    """O .wav do banco é o sinal original (mono float, taxa original): sem
    resample, sem corte de silêncio, sem normalização. As políticas do
    pré-processamento são aplicadas na leitura e por isso valem também para
    exemplos antigos."""
    original = seno(440, duracao_s=0.8, taxa=44100, amplitude=0.3)
    com_silencio = np.concatenate(
        [np.zeros(4410, dtype=np.float32), original, np.zeros(4410, dtype=np.float32)]
    )
    caminho = salvar_exemplo(config, "ENG001", com_silencio, 44100, "a", grupo="engenharia")

    gravado, taxa = sf.read(caminho, dtype="float32")
    assert taxa == 44100, "taxa original preservada (sem resample na escrita)"
    assert len(gravado) == len(com_silencio), "sem corte de silêncio na escrita"
    assert np.allclose(gravado, com_silencio, atol=1e-6), "conteúdo idêntico"
    assert abs(float(np.abs(gravado).max()) - 0.3) < 1e-6, "sem normalização na escrita"


def test_exemplo_antigo_rejeitado_por_politica_nova_nomeia_o_arquivo(config):
    """Config mudou depois da gravação: o erro precisa dizer qual exemplo de
    quem foi rejeitado; uma mensagem que só pedisse nova gravação orientaria errado.
    A gravação rejeitada sai do banco com classe e motivo; o erro só vem quando
    não sobra nenhuma, e ainda nomeia o arquivo e a pessoa."""
    from src.preprocess import AudioInvalido

    salvar_exemplo(config, "ENG001", seno(300, duracao_s=0.3), 16000, "a", grupo="engenharia")
    config["audio"]["duracao_minima_s"] = 0.5
    with pytest.raises(AudioInvalido, match=r"'ENG001'.*exemplo_0001\.wav"):
        carregar_banco_de_sinais(config, ["ENG001"])


def test_cache_nao_colide_entre_checkpoints_com_slug_igual(config):
    """'org/modelo' e 'org_modelo' caem na mesma pasta pelo slug; a chave
    calculada por hash com o nome cru garante que um não recebe o cache do outro."""
    chave = chave_de_embedding(seno(220))
    gravar_embedding_no_cache(
        config, "org/modelo", "media", chave, np.ones((3, 4), dtype=np.float32)
    )
    assert carregar_embedding_do_cache(config, "org_modelo", "media", chave) is None
    assert carregar_embedding_do_cache(config, "org/modelo", "media", chave) is not None


def test_gravacao_interrompida_no_re_treino_e_recusada(config):
    """Falha entre o joblib e o json deixa modelo novo com metadados antigos;
    sem o vínculo por hash isso vira reconhecimento errado sem aviso."""
    _pessoa_de_engenharia(config)
    pasta = salvar_classificador(config, "ENG001", _modelo_treinado(0), _metadados_completos(config))
    json_antigo = (pasta / "modelo.json").read_text(encoding="utf-8")

    salvar_classificador(config, "ENG001", _modelo_treinado(7), _metadados_completos(config))
    (pasta / "modelo.json").write_text(json_antigo, encoding="utf-8")  # a falha simulada

    with pytest.raises(ValueError, match="não correspondem"):
        carregar_classificador(config, "ENG001")


def test_store_pela_metade_nao_e_mascarado_como_treine_primeiro(config):
    _pessoa_de_engenharia(config)
    pasta = salvar_classificador(config, "ENG001", _modelo_treinado(), _metadados_completos(config))

    (pasta / "modelo.json").unlink()
    with pytest.raises(ValueError, match="[Ss]tore inconsistente.*modelo.json"):
        carregar_classificador(config, "ENG001")

    salvar_classificador(config, "ENG001", _modelo_treinado(), _metadados_completos(config))
    (pasta / "modelo.joblib").unlink()
    with pytest.raises(ValueError, match="[Ss]tore inconsistente.*modelo.joblib"):
        carregar_classificador(config, "ENG001")


def test_salvar_de_novo_sobrescreve_o_modelo_ativo(config):
    """Há um modelo ativo por pessoa: re-treinar tem que substituir
    o que o carregamento devolve, modelo e metadados."""
    _pessoa_de_engenharia(config)
    salvar_classificador(config, "ENG001", _modelo_treinado(0), _metadados_completos(config))

    novo = criar_knn(3)
    rng = np.random.default_rng(1)
    novo.fit(rng.normal(size=(6, 3)), np.asarray(["a"] * 3 + ["b"] * 3, dtype=object))
    meta_novo = _metadados_completos(config)
    meta_novo["camada"] = 7
    salvar_classificador(config, "ENG001", novo, meta_novo)

    recarregado, meta = carregar_classificador(config, "ENG001")
    assert meta["camada"] == 7
    assert recarregado.named_steps["classificador"].n_neighbors == 3


def test_sugestao_conta_os_explicitos_e_o_sidecar_registra_a_origem(config, tmp_path):
    """Explícito e sugestão convivem no mesmo banco: a contagem da sugestão vê
    os exemplos atribuídos explicitamente, e o sidecar registra a origem de
    cada atribuição (auditoria: deliberado ≠ automático)."""
    for i in range(4):
        salvar_exemplo(config, "ENG001", seno(220 + 30 * i), 16000, "a", conjunto="treino", grupo="engenharia")
    # Em sessão nova: na sessão 1 a frase já está em "treino", e a sugestão
    # repetiria esse conjunto dentro da mesma sessão em vez de estratificar.
    salvar_exemplo(config, "ENG001", seno(400), 16000, "a", grupo="engenharia", sessao=2)

    exemplos = listar_exemplos(config, "ENG001")
    assert exemplos[4]["conjunto"] == "teste", (
        "com 4 'treino' explícitos, o maior déficit da classe é do teste"
    )
    metas = [
        json.loads(
            (tmp_path / "exemplos_engenharia" / "ENG001" / "exemplo_000{}.json".format(i)).read_text(
                encoding="utf-8"
            )
        )
        for i in range(1, 6)
    ]
    assert [m["conjunto_origem"] for m in metas] == ["explicito"] * 4 + ["sugerido"]


# ----------------------------------------------------------------------------
# Grupo do participante (afi / típico / engenharia)
# ----------------------------------------------------------------------------
def test_primeira_gravacao_de_pessoa_nova_exige_grupo(config):
    from src.io_store import salvar_exemplo

    with pytest.raises(ValueError, match="é novo no banco e precisa de um grupo"):
        # sem grupo=: é o que este teste verifica
        salvar_exemplo(config, "ENG006", seno(440), 16000, "vamos_conversar", "treino")


def test_grupo_invalido_e_recusado_nomeando_os_aceitos(config):
    from src.io_store import salvar_exemplo

    with pytest.raises(ValueError, match="Grupo inválido"):
        salvar_exemplo(config, "P021", seno(440), 16000, "vamos_conversar", "treino", grupo="controle")


def test_grupo_e_gravado_no_sidecar_e_lido_de_volta(config):
    from src.io_store import listar_exemplos, salvar_exemplo

    salvar_exemplo(config, "P001", seno(440), 16000, "vamos_conversar", "treino", grupo="afi")
    exemplo = listar_exemplos(config, "P001")[0]
    assert exemplo["grupo"] == "afi"
    meta = json.loads(exemplo["caminho"].with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["grupo"] == "afi"


def test_gravacao_seguinte_herda_o_grupo_sem_repetir(config):
    from src.io_store import listar_exemplos, salvar_exemplo

    salvar_exemplo(config, "P001", seno(440), 16000, "vamos_conversar", "treino", grupo="afi")
    # sem grupo=: a segunda gravação herda o da pessoa
    salvar_exemplo(config, "P001", seno(440), 16000, "quero_pausa", "treino")
    assert [e["grupo"] for e in listar_exemplos(config, "P001")] == ["afi", "afi"]


def test_pessoa_nao_pode_trocar_de_grupo(config):
    """Uma pessoa pertence a um grupo; trocar corromperia o entre-pessoas."""
    from src.io_store import salvar_exemplo

    salvar_exemplo(config, "P001", seno(440), 16000, "vamos_conversar", "treino", grupo="afi")
    with pytest.raises(ValueError, match="já está registrado no grupo 'afi'"):
        salvar_exemplo(config, "P001", seno(440), 16000, "quero_pausa", "treino", grupo="tipico")


def test_sidecar_sem_grupo_e_banco_inconsistente(config):
    """Sidecar de versão antiga gera erro explícito, nomeando o arquivo e o conserto."""
    from src.io_store import listar_exemplos, salvar_exemplo

    salvar_exemplo(config, "P001", seno(440), 16000, "vamos_conversar", "treino", grupo="afi")
    sidecar = listar_exemplos(config, "P001")[0]["caminho"].with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    del meta["grupo"]
    sidecar.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="está sem as chaves"):
        listar_exemplos(config, "P001")


def test_grupo_invalido_no_sidecar_e_banco_inconsistente(config):
    from src.io_store import listar_exemplos, salvar_exemplo

    salvar_exemplo(config, "P001", seno(440), 16000, "vamos_conversar", "treino", grupo="afi")
    sidecar = listar_exemplos(config, "P001")[0]["caminho"].with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["grupo"] = "controle"
    sidecar.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(ValueError, match="grupo inválido"):
        listar_exemplos(config, "P001")


def test_banco_de_sinais_carrega_o_grupo_por_participante(config):
    from src.io_store import carregar_banco_de_sinais, salvar_exemplo

    for rotulo in ("vamos_conversar", "quero_pausa"):
        salvar_exemplo(config, "P001", seno(440), 16000, rotulo, "treino", grupo="afi")
        salvar_exemplo(config, "P090", seno(440), 16000, rotulo, "treino", grupo="tipico")
    banco = carregar_banco_de_sinais(config, ["P001", "P090"])
    assert banco["P001"]["grupo"] == "afi"
    assert banco["P090"]["grupo"] == "tipico"


# ----------------------------------------------------------------------------
# Sessão de gravação: a unidade que o LOSO deixa de fora
# ----------------------------------------------------------------------------
def test_primeira_gravacao_entra_na_sessao_1(config):
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    exemplos = listar_exemplos(config, "P001")
    assert exemplos[0]["sessao"] == 1
    assert exemplos[0]["sessao_inicio"], "o timestamp da sessão é gravado automaticamente"


def test_gravacoes_seguintes_continuam_na_mesma_sessao_por_default(config):
    for i in range(3):
        salvar_exemplo(config, "P001", seno(300 + 50 * i), 16000, "a", "treino", grupo="afi")
    sessoes = [e["sessao"] for e in listar_exemplos(config, "P001")]
    assert sessoes == [1, 1, 1], (
        "o default é continuar a sessão, começar sessão nova tem de ser ato explícito"
    )


def test_sessao_nova_e_explicita_e_incrementa(config):
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    with pytest.warns(UserWarning, match="exige etapas separadas no tempo"):
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino", sessao=2)
    sessoes = [e["sessao"] for e in listar_exemplos(config, "P001")]
    assert sessoes == [1, 2]


def test_sessao_com_buraco_na_numeracao_e_recusada(config):
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    with pytest.raises(ValueError, match="a próxima só pode ser 2, veio 5"):
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino", sessao=5)


def test_sessao_invalida_e_recusada_nomeando_o_esperado(config):
    for ruim in (0, -1, "duas", 1.5, True):
        with pytest.raises(ValueError, match="sessão"):
            salvar_exemplo(
                config, "P{:03d}".format(abs(hash(str(ruim))) % 97), seno(300), 16000, "a",
                grupo="afi", sessao=ruim,
            )


def test_sessao_nova_logo_apos_a_anterior_avisa_mas_nao_bloqueia(config):
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    with pytest.warns(UserWarning, match="protocolo exige etapas separadas no tempo"):
        caminho = salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino", sessao=2)
    assert caminho.exists(), "avisou, mas gravou, não bloqueia"


def test_sidecar_antigo_sem_sessao_e_lido_como_sessao_1(config):
    """Retrocompatibilidade: sidecar sem `sessao` vira sessão 1, que é o que ele
    de fato é (coleta sem sessão registrada). Não inventa informação e não exige
    migração destrutiva. Consequência: banco antigo tem uma sessão, logo o LOSO
    nele tem uma dobra, isto é, não existe."""
    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    del meta["sessao"], meta["sessao_inicio"]
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    exemplos = listar_exemplos(config, "P001")
    assert exemplos[0]["sessao"] == 1
    assert exemplos[0]["sessao_inicio"] is None, "não inventa timestamp que não foi coletado"


def test_banco_de_sinais_carrega_as_sessoes_por_gravacao(config):
    """O vetor de sessões é o que um LeaveOneGroupOut consumiria.
    Assimétrico: 2 gravações na sessão 1 e 1 na sessão 2; se o
    código confundir 'sessão' com 'índice da gravação', o vetor denuncia."""
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    salvar_exemplo(config, "P001", seno(350), 16000, "b", "treino")
    with pytest.warns(UserWarning):
        salvar_exemplo(config, "P001", seno(400), 16000, "c", "treino", sessao=2)

    banco = carregar_banco_de_sinais(config, ["P001"])
    assert banco["P001"]["sessoes"] == [1, 1, 2]
    assert len(banco["P001"]["sessoes"]) == len(banco["P001"]["sinais"]), (
        "uma sessão por gravação, na mesma ordem, é o que o LOSO exige"
    )


# ----------------------------------------------------------------------------
def test_condicoes_sao_gravadas_e_lidas_de_volta(config):
    cond = {"dispositivo": "iPhone 13", "ambiente": "quarto", "ruidos": "ventilador"}
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi", condicoes=cond)
    assert listar_exemplos(config, "P001")[0]["condicoes"] == cond


def test_condicoes_ausentes_viram_bloco_vazio_nao_erro(config):
    """Deixar em branco é permitido: o campo entra vazio, não inventado."""
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    assert listar_exemplos(config, "P001")[0]["condicoes"] == {}


def test_condicoes_aceitam_campo_que_nao_esta_na_lista_provisoria(config):
    """Se o código recusasse chave desconhecida, acrescentar um campo depois exigiria alterar o
    motor; aceitar chaves livres evita isso.
    """
    cond = {"posicao_do_microfone": "20 cm", "hora_do_dia": "manha", "qualquer_campo_novo": 7}
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi", condicoes=cond)
    assert listar_exemplos(config, "P001")[0]["condicoes"] == cond


def test_condicoes_com_forma_errada_sao_recusadas(config):
    with pytest.raises(ValueError, match="dicionário"):
        salvar_exemplo(
            config, "P001", seno(300), 16000, "a", grupo="afi", condicoes="iPhone"
        )


def test_condicoes_com_valor_aninhado_sao_recusadas(config):
    """Sidecar precisa continuar legível por humano; valor aninhado o polui."""
    with pytest.raises(ValueError, match="use texto ou número"):
        salvar_exemplo(
            config, "P001", seno(300), 16000, "a", grupo="afi",
            condicoes={"ambiente": {"sala": "com eco"}},
        )


def test_banco_de_sinais_carrega_as_condicoes_por_gravacao(config):
    """Assimétrico: a 1ª gravação tem condições, a 2ª não; se o código repetir a
    mesma condição para todas, isto denuncia."""
    salvar_exemplo(
        config, "P001", seno(300), 16000, "a", "treino", grupo="afi",
        condicoes={"dispositivo": "iPhone"},
    )
    salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino")
    banco = carregar_banco_de_sinais(config, ["P001"])
    assert banco["P001"]["condicoes"] == [{"dispositivo": "iPhone"}, {}]


# ----------------------------------------------------------------------------
# Trocas no código: sessão herdada e sidecar sem condições
# ----------------------------------------------------------------------------
def test_default_continua_na_sessao_atual_e_nao_volta_para_a_primeira(config):
    """Falha com a troca `sessao = ultima if ultima >= 1 else 1` → `sessao = 1`.

    Com todas as gravações na sessão 1, as duas versões dariam o mesmo resultado
    (fixture simétrica mascarando o defeito). Aqui a pessoa já está na sessão 2 e
    grava com o padrão: tem de continuar na 2. Se voltasse para a 1, gravações de
    dias diferentes seriam fundidas numa sessão só, e o LOSO passaria a deixar de
    fora um grupo que mistura os dois dias.
    """
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    with pytest.warns(UserWarning):
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino", sessao=2)
    # agora o padrão: sem passar sessao
    salvar_exemplo(config, "P001", seno(500), 16000, "c", "treino")
    salvar_exemplo(config, "P001", seno(600), 16000, "a", "treino")

    sessoes = [e["sessao"] for e in listar_exemplos(config, "P001")]
    assert sessoes == [1, 2, 2, 2], (
        "o default é continuar a sessão atual (2), não voltar para a primeira"
    )


def test_sidecar_antigo_sem_condicoes_e_lido_como_bloco_vazio(config):
    """Falha com a troca `setdefault("condicoes", {})` → `None`.

    Remover só `sessao` e `sessao_inicio` do sidecar deixaria `condicoes`
    presente, e o `setdefault` não seria exercitado. Aqui `condicoes` também sai.
    """
    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    del meta["condicoes"]
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    exemplos = listar_exemplos(config, "P001")
    assert exemplos[0]["condicoes"] == {}, (
        "sidecar antigo sem 'condicoes' vira bloco vazio, não None, None quebraria "
        "a validação de forma e tornaria o banco antigo ilegível"
    )
    banco = carregar_banco_de_sinais(config, ["P001"])
    assert banco["P001"]["condicoes"] == [{}]


def test_sidecar_antigo_sem_nenhum_dos_campos_novos_ainda_e_legivel(config):
    """A borda completa: sidecar sem sessão, sem sessao_inicio e sem condições
    ao mesmo tempo."""
    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    for chave in ("sessao", "sessao_inicio", "condicoes"):
        del meta[chave]
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    exemplo = listar_exemplos(config, "P001")[0]
    assert (exemplo["sessao"], exemplo["sessao_inicio"], exemplo["condicoes"]) == (1, None, {})
    # e gravar em cima dele continua funcionando (herda grupo e sessão)
    salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino")
    assert [e["sessao"] for e in listar_exemplos(config, "P001")] == [1, 1]


def test_sessao_antiga_sem_timestamp_nao_recebe_data_inventada(config):
    """Falha com o código que troca a leitura do início da sessão por `... or agora`.

    Cenário: participante com gravações antigas (sidecar sem `sessao_inicio`).
    Grava-se mais uma continuando a sessão. O início da sessão tem de permanecer
    None: `None` significa "não coletado", e registrar a data atual afirmaria que
    a sessão antiga é de hoje, no campo que o módulo declara ser a evidência de
    separação temporal exigida pelo protocolo e a covariável de hora do dia.

    Com `sessoes.get(sessao) or agora`, gravações da mesma sessão ficariam com
    `sessao_inicio` diferentes, sem nada denunciar.
    """
    c1 = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    c2 = salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino")
    for c in (c1, c2):
        sc = c.with_suffix(".json")
        meta = json.loads(sc.read_text(encoding="utf-8"))
        del meta["sessao"], meta["sessao_inicio"]
        sc.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    assert sessoes_do_participante(config, "P001") == {1: None}
    salvar_exemplo(config, "P001", seno(500), 16000, "c", "treino")   # continua a sessão 1

    assert sessoes_do_participante(config, "P001") == {1: None}, (
        "o início da sessão antiga tem de continuar None, não se inventa data"
    )
    inicios = [e["sessao_inicio"] for e in listar_exemplos(config, "P001")]
    assert inicios == [None, None, None], (
        "gravações da mesma sessão não podem ter `sessao_inicio` diferentes"
    )


def test_sessao_nova_apos_sessao_sem_timestamp_avisa_que_nao_pode_verificar(config):
    """A guarda não pode sumir sem aviso: se a sessão anterior não tem timestamp,
    o intervalo é inverificável, e o código diz isso em vez de passar calado."""
    c1 = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sc = c1.with_suffix(".json")
    meta = json.loads(sc.read_text(encoding="utf-8"))
    del meta["sessao_inicio"]
    sc.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with pytest.warns(UserWarning, match="não foi possível verificar o intervalo"):
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino", sessao=2)


def test_pessoa_com_grupos_diferentes_nos_sidecars_e_erro_nos_dois_caminhos(config):
    """Os dois guards de `len(grupos) > 1` precisam de teste: sem eles, o grupo
    do participante ficaria arbitrário (o `set.pop()` devolve qualquer um).

    O estado é alcançável: a mensagem de erro do próprio `salvar_exemplo` instrui
    "corrija os sidecars já gravados", e corrigir metade produz isto.
    """
    c1 = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino")
    # edição à mão em uma das gravações, o caso realista
    sc = c1.with_suffix(".json")
    meta = json.loads(sc.read_text(encoding="utf-8"))
    meta["grupo"] = "tipico"
    sc.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="tem gravações em grupos diferentes"):
        grupo_do_participante(config, "P001")
    with pytest.raises(ValueError, match="tem gravações em grupos diferentes"):
        carregar_banco_de_sinais(config, ["P001"])


def test_intervalo_longo_entre_sessoes_nao_avisa(config):
    """Exercita o limiar do aviso de intervalo: com as duas sessões gravadas no
    mesmo instante, o delta seria ~0, o aviso sempre dispararia e um código que
    zerasse o limiar sobreviveria.

    Aqui o `sessao_inicio` da sessão 1 é recuado à mão para muito antes do limiar:
    o aviso não deve disparar.
    """
    import datetime as dt

    c1 = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sc = c1.with_suffix(".json")
    meta = json.loads(sc.read_text(encoding="utf-8"))
    antigo = dt.datetime.now().astimezone() - dt.timedelta(days=3)
    meta["sessao_inicio"] = antigo.isoformat(timespec="seconds")
    sc.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with warnings.catch_warnings(record=True) as capturados:
        warnings.simplefilter("always")
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino", sessao=2)
    mensagens = [str(a.message) for a in capturados]
    assert not [m for m in mensagens if "separadas no tempo" in m], (
        "com 3 dias de intervalo o aviso de sessão-nova-logo-após não deve disparar: "
        "avisar sempre é o mesmo que não avisar"
    )


def test_sessao_nao_volta_atras(config):
    """Falha com o código que só olha para cima na guarda de numeração. Voltar para
    uma sessão anterior gravaria a gravação de hoje dentro de uma sessão antiga,
    misturando momentos de registro dentro da unidade que o LOSO deixa de fora, e
    sem como auditar depois: não há timestamp por gravação."""
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino", sessao=2)
        salvar_exemplo(config, "P001", seno(500), 16000, "c", "treino", sessao=3)
    with pytest.raises(ValueError, match="sessão não volta atrás"):
        salvar_exemplo(config, "P001", seno(600), 16000, "a", "treino", sessao=1)


def test_sessao_inicio_sem_fuso_no_sidecar_e_erro_que_nomeia_o_arquivo(config):
    """Falha com o código que remove a validação de fuso. Sem ela, um timestamp sem
    fuso (o que sai de edição à mão) faria a subtração de datetimes estourar em
    `TypeError: can't subtract offset-naive and offset-aware`, cru e em inglês,
    bloqueando qualquer gravação nova daquele participante."""
    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["sessao_inicio"] = "2026-08-09T10:00:00"          # sem fuso
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="sem fuso horário"):
        listar_exemplos(config, "P001")
    # e o erro nomeia o arquivo, como a convenção do projeto exige
    try:
        listar_exemplos(config, "P001")
    except ValueError as erro:
        assert sidecar.name in str(erro)


def test_continuar_sessao_antiga_avisa(config):
    """Falha com as trocas no aviso espelho (sessão continuada muito depois do início).

    O padrão é continuar a sessão atual, o que é ergonomicamente certo. Mas com
    ele uma gravação de hoje entraria na sessão de dias atrás sem que nada
    dissesse nada, e o sidecar passaria a afirmar que treino e teste vieram do
    mesmo momento de registro, o oposto do que o protocolo exige.
    """
    import datetime as dt

    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    antigo = dt.datetime.now().astimezone() - dt.timedelta(days=2)
    meta["sessao_inicio"] = antigo.isoformat(timespec="seconds")
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with pytest.warns(UserWarning, match="deveria ser uma sessão nova"):
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino")   # padrão: continua


def test_continuar_sessao_recente_nao_avisa(config):
    """Falha com o código que zera o limiar: com o limiar zerado o aviso dispararia
    sempre, e avisar sempre é o mesmo que não avisar."""
    import datetime as dt

    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    # 1 hora atrás, não "segundos": com delta 0 a comparação `atraso > limiar` é
    # falsa mesmo com o limiar zerado, e o código que zera o limiar sobreviveria.
    # O teste tem de ficar entre 0 e o limiar.
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    ha_uma_hora = dt.datetime.now().astimezone() - dt.timedelta(hours=1)
    meta["sessao_inicio"] = ha_uma_hora.isoformat(timespec="seconds")
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with warnings.catch_warnings(record=True) as capturados:
        warnings.simplefilter("always")
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino")   # 1 h depois
    assert not [str(a.message) for a in capturados if "sessão nova" in str(a.message)], (
        "continuar uma sessão começada há 1 h é o caso normal (limiar 6 h), não avisa"
    )


# ----------------------------------------------------------------------------
# Trocas no código: início da sessão, migração de timestamps e tipos no sidecar
def test_sessao_inicio_e_o_mais_antigo_da_sessao_nao_o_primeiro_arquivo(config):
    """Falha com as trocas que escolhem o início da sessão errado.

    `sessoes_do_participante` resolve várias gravações da mesma sessão escolhendo
    o menor `sessao_inicio`: o início da sessão é quando ela começou. Duas
    variantes erradas passariam sem teste: guardar o primeiro sidecar lido (ordem
    de nome de arquivo) e guardar o mais tarde.

    Não é detalhe: este campo é a evidência de que as sessões são separadas no
    tempo, como exige o protocolo, e é a base do intervalo entre sessões.
    Registrar o início mais tarde encolhe o intervalo medido, na direção de fazer
    as etapas parecerem mais próximas do que foram, o que o protocolo proíbe.

    Fixture deliberadamente assimétrica: o primeiro arquivo na ordem de nome
    recebe o horário mais tarde. Com todas as gravações no mesmo instante, os dois
    essas trocas acertariam por acidente.

    O estado é alcançável: sidecar editado à mão (o que as mensagens do projeto
    instruem quando um grupo está errado) e banco antigo ganhando timestamp aos poucos.
    """
    caminhos = [
        salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi"),
        salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino"),
        salvar_exemplo(config, "P001", seno(500), 16000, "c", "treino"),
    ]
    horarios = [
        "2026-08-09T12:00:00-03:00",   # exemplo_0001: o mais tarde
        "2026-08-09T10:00:00-03:00",   # exemplo_0002: o começo real da sessão
        "2026-08-09T11:00:00-03:00",
    ]
    for caminho, horario in zip(caminhos, horarios):
        sidecar = caminho.with_suffix(".json")
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        meta["sessao_inicio"] = horario
        sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    assert sessoes_do_participante(config, "P001") == {1: "2026-08-09T10:00:00-03:00"}, (
        "o início da sessão é o menor timestamp das suas gravações, nem o do primeiro "
        "arquivo lido, nem o mais tarde"
    )


def test_sessao_inicio_real_prevalece_sobre_o_nao_coletado_da_mesma_sessao(config):
    """Banco em migração: parte das gravações da sessão não tem `sessao_inicio`
    e parte já tem. `None` significa "não coletado"; a sessão tem de reportar o
    timestamp que existe, não o buraco do primeiro arquivo lido.

    Fixa o caso `anterior is None` da resolução: sem ela, a primeira gravação
    (sem timestamp) fixaria None para a sessão inteira e a separação temporal
    ficaria inauditável mesmo havendo evidência gravada no arquivo seguinte.
    """
    c1 = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    c2 = salvar_exemplo(config, "P001", seno(400), 16000, "b", "treino")

    sc1 = c1.with_suffix(".json")                      # o antigo é o primeiro lido
    meta1 = json.loads(sc1.read_text(encoding="utf-8"))
    del meta1["sessao_inicio"]
    sc1.write_text(json.dumps(meta1, ensure_ascii=False), encoding="utf-8")

    sc2 = c2.with_suffix(".json")
    meta2 = json.loads(sc2.read_text(encoding="utf-8"))
    meta2["sessao_inicio"] = "2026-08-09T10:00:00-03:00"
    sc2.write_text(json.dumps(meta2, ensure_ascii=False), encoding="utf-8")

    assert sessoes_do_participante(config, "P001") == {1: "2026-08-09T10:00:00-03:00"}, (
        "timestamp que existe prevalece sobre o None de gravação não coletada"
    )


def test_sessao_inicio_nao_texto_no_sidecar_e_erro_que_nomeia_o_arquivo(config):
    """Falha com o código que remove a checagem de tipo do `sessao_inicio`.

    O campo pode não ser texto nenhum: um número de época, que é o que sai de
    exportador ou de edição apressada. Sem esta checagem o `fromisoformat` estoura
    em `TypeError` cru, em inglês, sem dizer qual arquivo, o mesmo problema que a
    validação de fuso elimina, por outro caminho.
    """
    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["sessao_inicio"] = 1754740800                 # época, não texto ISO
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="'sessao_inicio' que não é texto"):
        listar_exemplos(config, "P001")
    try:
        listar_exemplos(config, "P001")
    except ValueError as erro:
        assert sidecar.name in str(erro), "o erro tem de nomear o arquivo"


def test_condicoes_nao_dicionario_no_sidecar_e_erro_que_nomeia_o_arquivo(config):
    """Falha com o código que remove a checagem de tipo de `condicoes`.

    O bloco de condições viaja aberto do sidecar até a varredura. Se ele deixa de
    ser dicionário, a quebra apareceria longe daqui, dentro da varredura, sem
    dizer qual arquivo a causou. Validar na leitura mantém a regra do projeto de
    que banco inconsistente é erro que nomeia o arquivo.
    """
    caminho = salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi")
    sidecar = caminho.with_suffix(".json")
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    meta["condicoes"] = "iPhone 13"                    # texto, não {campo: valor}
    sidecar.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(ValueError, match="'condicoes' que não é um dicionário"):
        listar_exemplos(config, "P001")
    try:
        listar_exemplos(config, "P001")
    except ValueError as erro:
        assert sidecar.name in str(erro), "o erro tem de nomear o arquivo"


# ----------------------------------------------------------------------------
# O identificador de participante real é código, não nome
# ----------------------------------------------------------------------------
def test_participante_real_recusa_nome_e_a_mensagem_explica_por_que(config):
    """Um nome real vira pasta no disco e entra em todos os sidecars, e daí em
    todo backup feito desde então. A recusa tem de dizer isso, não só barrar."""
    for nome, grupo in (("Fulano Silva", "afi"), ("ENG001", "afi"), ("ENG005", "tipico")):
        with pytest.raises(ValueError) as erro:
            salvar_exemplo(config, nome, seno(300), 16000, "a", grupo=grupo, sessao=1)
        mensagem = str(erro.value)
        # a frase exata, não substring frouxa que casaria com mensagem vizinha
        assert "tem de ser identificado por código, não por nome" in mensagem
        assert "planilha clínica" in mensagem, "a mensagem tem de dizer ONDE mora a chave"
        assert "engenharia" in mensagem, "e tem de indicar a saída para voz de engenharia"


def test_participante_real_aceita_o_codigo(config):
    """O lado oposto: a trava que barra tudo é tão inútil quanto a que não barra
    nada. Códigos de três dígitos passam."""
    for codigo, grupo in (("P001", "afi"), ("P002", "tipico"), ("P100", "afi")):
        caminho = salvar_exemplo(
            config, codigo, seno(300), 16000, "a", "treino", grupo=grupo, sessao=1
        )
        assert caminho.exists()


def test_engenharia_continua_aceitando_nome_livre(config):
    """Voz de engenharia não tem identidade a proteger, e as fixtures da suíte
    dependem disso. Barrar aqui seria falso positivo."""
    for nome in ("ENG001", "ENG008", "ENG007", "ENG002"):
        caminho = salvar_exemplo(
            config, nome, seno(300), 16000, "a", grupo="engenharia", sessao=1
        )
        assert caminho.exists()


def test_a_trava_vale_tambem_quando_o_grupo_e_herdado(config):
    """O grupo pode vir do sidecar em vez do argumento. A trava roda depois da
    resolução, então o caminho herdado é coberto; sem isso, bastaria omitir
    grupo= na segunda gravação para escapar."""
    salvar_exemplo(config, "P007", seno(300), 16000, "a", "treino", grupo="afi", sessao=1)
    # segunda gravação sem grupo=: ele é herdado, e o caminho legítimo não é barrado
    caminho = salvar_exemplo(config, "P007", seno(310), 16000, "b", "treino", sessao=1)
    assert caminho.exists()

    # Registrar como 'engenharia' com nome livre e depois virar 'afi' também é
    # barrado, antes, pela guarda de grupo: uma pessoa pertence a um grupo.
    salvar_exemplo(config, "ENG009", seno(300), 16000, "a", grupo="engenharia", sessao=1)
    with pytest.raises(ValueError, match="pertence a um grupo"):
        salvar_exemplo(config, "ENG009", seno(310), 16000, "b", grupo="afi", sessao=1)


def test_o_codigo_nao_revela_o_grupo(config):
    """O mesmo formato P### vale para AFI e para típico: o identificador vira
    nome de pasta, e um prefixo por grupo diria a quem olhasse o disco quem tem
    AFI e quem é controle, sem abrir arquivo nenhum.
    """
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi", sessao=1)
    salvar_exemplo(config, "P002", seno(300), 16000, "a", "treino", grupo="tipico", sessao=1)
    assert grupo_do_participante(config, "P001") == "afi"
    assert grupo_do_participante(config, "P002") == "tipico"

    # e o prefixo por grupo (P/T), que revelaria o grupo, é recusado
    for antigo in ("T001", "T01", "P01"):
        with pytest.raises(ValueError):
            salvar_exemplo(config, antigo, seno(300), 16000, "a", grupo="tipico", sessao=1)


def test_a_quarta_porta_tambem_recusa_nome_real(config):
    """salvar_classificador cria store/modelos/<pessoa>/ e é pública: um nome real
    chegaria ao disco por ela sem passar pelo banco. Trava que cobre só a gravação
    é proteção declarada e não exercida."""
    from sklearn.dummy import DummyClassifier

    from src.io_store import METADADOS_OBRIGATORIOS, salvar_classificador

    modelo = DummyClassifier(strategy="most_frequent").fit([[0.0], [1.0]], ["a", "b"])
    meta = {c: "x" for c in METADADOS_OBRIGATORIOS}
    # a pessoa está no banco como 'afi'; o nome real tem de ser recusado ali também
    salvar_exemplo(config, "P011", seno(300), 16000, "a", "treino", grupo="afi", sessao=1)
    salvar_exemplo(config, "ENG010", seno(300), 16000, "a", grupo="engenharia", sessao=1)

    # engenharia passa: é voz de engenharia, e está no banco
    salvar_classificador(config, "ENG010", modelo, meta)
    # e o código do estudo passa
    salvar_classificador(config, "P011", modelo, meta)

    # Pessoa que não está no banco é recusada: sem isso,
    # salvar_classificador(config, "P999", …) criaria store/modelos/P999/
    # sem que nada tivesse validado o nome.
    with pytest.raises(ValueError, match="Não há gravações"):
        salvar_classificador(config, "P999", modelo, meta)


@pytest.mark.parametrize("nome", ["../P001", "P001/../../x", ".oculta", ""])
def test_arquivo_de_tomadas_nao_guardadas_recusa_nome_fora_da_forma(config, nome):
    """As funções do arquivo de tomadas não guardadas constroem caminho com
    `pessoa`: nome que escaparia da pasta de exemplos é recusado antes de
    qualquer caminho. A forma P###/ENG### é conferida pela ingestão."""
    import src.io_store as io

    for chamada in (lambda: io.caminho_das_tomadas_nao_guardadas(config, nome),
                    lambda: io.listar_tomadas_nao_guardadas(config, nome),
                    lambda: io.anotar_tomada_nao_guardada(config, nome, {})):
        with pytest.raises(ValueError):
            chamada()


@pytest.mark.parametrize("nome", ["Fulana Silva", "p001", "P0001", "ENG01", "fulano"])
def test_anotar_tomada_nao_guardada_recusa_nome_livre_sem_criar_pasta(config, nome):
    """A escrita do arquivo de tomadas não guardadas cria a pasta da pessoa: nome
    fora da forma P###/ENG### é recusado antes, e nenhuma pasta aparece."""
    import src.io_store as io

    with pytest.raises(ValueError, match="P### ou ENG###"):
        io.anotar_tomada_nao_guardada(config, nome, {})
    assert not (io.pasta_exemplos(config, nome) / nome).exists()


def test_anotar_tomada_nao_guardada_aceita_os_dois_codigos(config):
    import src.io_store as io

    for nome in ("P001", "ENG001"):
        io.anotar_tomada_nao_guardada(config, nome, {"tentativas": 2})
        assert io.listar_tomadas_nao_guardadas(config, nome) == [{"tentativas": 2}]


# ----------------------------------------------------------------------------
# O original é imutável
# ----------------------------------------------------------------------------
def test_o_sidecar_registra_o_sha256_do_audio(config):
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi", sessao=1)
    exemplo = listar_exemplos(config, "P001")[0]
    meta = json.loads(exemplo["caminho"].with_suffix(".json").read_text(encoding="utf-8"))
    assert len(meta["sha256_audio"]) == 64
    assert meta["sha256_audio"] == sha256_do_arquivo(exemplo["caminho"])


def test_arquivo_solto_na_pasta_nao_e_sobrescrito(config):
    """O que de fato protege contra sobrescrita é `_proximo_numero`, que reserva o
    número de qualquer exemplo_*.wav ou .json presente, inclusive de um arquivo
    que apareceu sem passar por aqui.

    A guarda `if caminho_wav.exists()` em salvar_exemplo não é alcançável por esta
    via: ela é defesa em profundidade contra uma mudança futura em
    _proximo_numero, não a proteção em uso.
    """
    salvar_exemplo(config, "P001", seno(300), 16000, "a", "treino", grupo="afi", sessao=1)
    pasta = listar_exemplos(config, "P001")[0]["caminho"].parent
    intruso = pasta / "exemplo_0002.wav"
    intruso.write_bytes(b"conteudo que nao pode sumir")

    salvar_exemplo(config, "P001", seno(310), 16000, "b", "treino", grupo="afi", sessao=1)

    # o arquivo solto continua intacto: a gravação nova foi para o 0003
    assert intruso.read_bytes() == b"conteudo que nao pode sumir"
    assert (pasta / "exemplo_0003.wav").exists()


# ----------------------------------------------------------------------------
# O original é imutável: áudio e sidecar
#
# A guarda de sobrescrita em `salvar_exemplo` cobre os dois arquivos, mas o
# fluxo normal não a atinge: `_proximo_numero` já reserva o número de qualquer
# `exemplo_*` presente. Estes testes a alcançam pelo único caminho que a torna
# alcançável, o contador e o disco divergirem, simulado com
# `_proximo_numero` fixado. É o cenário real: arquivo restaurado à mão,
# sincronização, dois processos.
def _colide_o_contador(monkeypatch, numero=1):
    monkeypatch.setattr(io_store, "_proximo_numero", lambda pasta: numero)


def test_sobrescrita_do_audio_e_recusada(config, monkeypatch):
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", "treino", grupo="engenharia")
    _colide_o_contador(monkeypatch)
    with pytest.raises(ValueError, match="o original não é sobrescrito"):
        salvar_exemplo(config, "ENG001", seno(330), 16000, "b", "treino")


def test_sobrescrita_do_sidecar_e_recusada_mesmo_sem_o_audio(config, monkeypatch):
    """O sidecar sozinho também é original.

    Ele carrega `conjunto`, `sessao` e `grupo`, atribuídos na entrada e não
    recalculados. Perdê-lo sem aviso destruiria a divisão anti-circularidade
    sem tocar em um único byte de áudio.
    """
    caminho = salvar_exemplo(
        config, "ENG001", seno(220), 16000, "a", "treino", grupo="engenharia"
    )
    caminho.unlink()                      # sobra só o .json
    assert caminho.with_suffix(".json").exists()
    _colide_o_contador(monkeypatch)
    with pytest.raises(ValueError, match="o original não é sobrescrito"):
        salvar_exemplo(config, "ENG001", seno(330), 16000, "b", "treino")


def test_a_recusa_de_sobrescrita_nao_barra_o_caminho_legitimo(config):
    """O lado oposto: sem colisão, gravar duas vezes tem de funcionar.

    Uma guarda que recusasse sempre seria indistinguível de uma correta enquanto
    ninguém gravasse duas vezes."""
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", "treino", grupo="engenharia")
    salvar_exemplo(config, "ENG001", seno(330), 16000, "b", "treino")
    assert len(listar_exemplos(config, "ENG001")) == 2


# ----------------------------------------------------------------------------
# Um conjunto por (frase, sessão)
#
# A regra tem dois lados: a sugestão automática não pode gerar a violação
# (alternar treino → teste dentro da sessão) e a entrada a recusa quando vem
# explícita. A bateria cobre o que a regra recusa e o que ela não pode recusar.
#
# `consistencia` entra na regra: o bloco de uma frase fica inteiro dentro de
# uma sessão, e o protocolo não deixa a consistência compartilhar
# etapa com o treino. Uma frase, numa sessão, serve a um propósito.
@pytest.mark.parametrize("primeiro, segundo", [
    ("treino", "teste"),
    ("teste", "treino"),
    ("treino", "consistencia"),
    ("consistencia", "teste"),
])
def test_a_mesma_frase_nao_muda_de_conjunto_dentro_da_sessao(
    config, primeiro, segundo
):
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", primeiro, grupo="engenharia")
    with pytest.raises(ValueError) as erro:
        salvar_exemplo(config, "ENG001", seno(330), 16000, "a", segundo)
    mensagem = str(erro.value)
    assert "já está em {!r}".format(primeiro) in mensagem
    assert "como {!r} na mesma sessão".format(segundo) in mensagem
    assert "etapas diferentes" in mensagem and "sessão nova" in mensagem, (
        "a mensagem tem de dizer a regra e a saída, não só recusar"
    )
    assert len(listar_exemplos(config, "ENG001")) == 1, "nada foi gravado"


def test_a_mesma_frase_muda_de_conjunto_em_sessao_nova(config):
    """Lado oposto 1: é isto que o protocolo exige, treino numa
    sessão e teste em outra. Uma trava que recusasse aqui quebraria o desenho."""
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", "treino", grupo="engenharia")
    salvar_exemplo(config, "ENG001", seno(330), 16000, "a", "teste", sessao=2)
    assert [e["conjunto"] for e in listar_exemplos(config, "ENG001")] == ["treino", "teste"]


def test_frases_diferentes_convivem_na_mesma_sessao(config):
    """Lado oposto 2: a regra é por (frase, sessão), não por sessão.

    Uma sessão inteira pode ter treino de uma frase e teste de outra; a regra do protocolo fala
    da mesma frase. Recusar aqui tornaria a coleta impraticável."""
    salvar_exemplo(config, "ENG001", seno(220), 16000, "a", "treino", grupo="engenharia")
    salvar_exemplo(config, "ENG001", seno(330), 16000, "b", "teste")
    assert [e["conjunto"] for e in listar_exemplos(config, "ENG001")] == ["treino", "teste"]


def test_a_sugestao_nao_produz_a_violacao_sozinha(config):
    """A violação apareceria no comportamento padrão, não só num caso de borda.

    Quem só clicasse "salvar" repetidas vezes na mesma sessão receberia treino →
    teste → treino da mesma frase, sem escolher nada."""
    for i in range(5):
        salvar_exemplo(config, "ENG001", seno(220 + 30 * i), 16000, "a", grupo="engenharia")
    por_sessao = {}
    for e in listar_exemplos(config, "ENG001"):
        por_sessao.setdefault(e["sessao"], set()).add(e["conjunto"])
    assert all(len(c) == 1 for c in por_sessao.values()), (
        "a sugestão automática pôs mais de um conjunto da mesma frase numa "
        "sessão: {}".format(por_sessao)
    )


# O código de participante tem três dígitos fixos, com zeros à esquerda
# preservados.

def test_o_codigo_de_participante_tem_tres_digitos():
    """`P0001` seria pasta diferente de `P001`.

    Para a planilha clínica os dois são a mesma pessoa; para o disco, não.
    Comprimento fixo é o que torna o código comparável sem normalização.
    """
    from src.io_store import validar_codigo_de_participante

    # o que passa
    assert validar_codigo_de_participante("P001", "afi") == "P001"
    assert validar_codigo_de_participante("P999", "tipico") == "P999"
    # zero à esquerda preservado: não vira 1
    assert validar_codigo_de_participante("P007", "afi") == "P007"

    # o que não passa
    for ruim in ("P0001", "P01", "P1", "P00001"):
        with pytest.raises(ValueError, match="três dígitos"):
            validar_codigo_de_participante(ruim, "afi")


def test_o_codigo_de_engenharia_tambem_tem_tres_digitos_fixos():
    """A mesma regra vale para `ENG###`, por um motivo próprio.

    Se engenharia e participante tivessem formatos de comprimento diferente, uma
    listagem de pastas deixaria de ser comparável, e é na listagem
    de pastas que os dois não podem se confundir.
    """
    from src.io_store import validar_codigo_de_participante

    assert validar_codigo_de_participante("ENG001", "engenharia") == "ENG001"
    for ruim in ("ENG0001", "ENG1", "ENG01"):
        with pytest.raises(ValueError, match="três dígitos"):
            validar_codigo_de_participante(ruim, "engenharia")


def test_gravacao_de_participante_sem_conjunto_e_recusada(config):
    """Campo 07: o conjunto de uma gravação de participante é o da sessão e vem com o envio;
    a divisão posicional vale só para o banco de engenharia."""
    with pytest.raises(ValueError, match="chegou sem o conjunto"):
        salvar_exemplo(config, "P001", seno(300), 16000, "a", grupo="afi")
    caminho = salvar_exemplo(config, "ENG001", seno(300), 16000, "a", grupo="engenharia")
    assert caminho.exists()
