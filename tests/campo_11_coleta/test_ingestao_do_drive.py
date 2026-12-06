"""A ingestão do Drive escreve no banco.

Uma pasta "baixada do Drive" é montada com o formato do sidecar o receptor do Drive (Apps Script)
(áudio sintético, caminhos temporários, códigos ENG###). A ingestão tem de:
entrar pela porta do receptor Python, manter a data do recebimento, reconhecer o
que já entrou, registrar cada arquivo com destino e motivo, e deixar o banco
legível pela análise.
"""
import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import scripts.ingerir_do_drive as ingestao
from src import io_store
from src.config import carregar_config
from conftest import lote_sintetico_sem_escolha_forcada
from src.exportar_acertos import datas_das_sessoes

RAIZ = Path(__file__).resolve().parents[2]
COND_OK = {"dispositivo": "celular A", "ambiente": "quarto",
           "houve_ruido": "não", "houve_intercorrencia": "não"}


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"] = {
        "dados": str(tmp_path), "exemplos": str(tmp_path / "exemplos"),
        "store": str(tmp_path / "store"), "resultados": str(tmp_path / "results"),
    }
    cfg["frases_alvo"] = {"a": "frase a", "b": "frase b"}
    cfg["pictogramas"] = {"a": ["A1"], "b": ["B1"]}
    cfg["coleta"] = {# sorteio exige semente registrada; "afi" era o padrão antigo
                    "semente_do_sorteio": "afi", "sessoes": [
        {"numero": 1, "conjunto": "treino", "repeticoes": 2},
        {"numero": 2, "conjunto": "teste", "repeticoes": 2},
    ]}
    return lote_sintetico_sem_escolha_forcada(cfg)


def _wav(freq, silencio=False):
    t = np.arange(8000, dtype=np.float32) / 16000
    sinal = np.zeros_like(t) if silencio else (0.5 * np.sin(2 * np.pi * freq * t))
    borda = np.zeros(3200, dtype=np.float32)
    sinal = np.concatenate([borda, sinal, borda])
    buf = io.BytesIO()
    sf.write(buf, sinal.astype(np.float32), 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _no_drive(pasta, pessoa, sessao, rotulo, rep, conjunto, quando, silencio=False,
              freq=300):
    """Um par .wav + .json como o receptor do Drive (Apps Script) grava."""
    destino = pasta / pessoa / "sessao_{}".format(sessao)
    destino.mkdir(parents=True, exist_ok=True)
    base = "{}_s{}_{}_r{:02d}".format(pessoa, sessao, rotulo, rep)
    audio = _wav(freq, silencio)
    (destino / (base + ".wav")).write_bytes(audio)
    sidecar = {
        "pessoa": pessoa, "rotulo": rotulo, "sessao": sessao, "repeticao": rep,
        "conjunto": conjunto, "grupo": "engenharia", "condicoes": dict(COND_OK),
        "tentativas": 1, "motivos_das_regravacoes": None, "pre_rolagem_ms": None,
        "pre_rolagem_medida_ms": None, "recebido_em": quando, "gravado_em": quando,
        "sessao_inicio": quando, "datas_sao_do_recebimento": True,
        "sha256_audio": hashlib.sha256(audio).hexdigest(), "bytes": len(audio),
    }
    (destino / (base + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")
    return "{}/sessao_{}/{}.wav".format(pessoa, sessao, base)


@pytest.fixture()
def drive(tmp_path):
    pasta = tmp_path / "drive_baixado"
    # fora de ordem no disco: a ingestão ordena por sessão e data
    _no_drive(pasta, "ENG001", 2, "a", 1, "teste", "2026-10-03T13:00:00.000Z", freq=500)
    _no_drive(pasta, "ENG001", 2, "b", 1, "teste", "2026-10-03T13:01:00.000Z", freq=550)
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=300)
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z", freq=350)
    silenciosa = _no_drive(pasta, "ENG001", 1, "a", 2, "treino",
                           "2026-10-01T13:02:00.000Z", silencio=True)
    errada = _no_drive(pasta, "ENG001", 1, "b", 2, "teste", "2026-10-01T13:03:00.000Z",
                       freq=380)
    return pasta, silenciosa, errada


def test_sem_aplicar_so_relata_e_nao_escreve(config, drive):
    pasta, silenciosa, _ = drive
    linhas = ingestao.ingerir(config, pasta, aplicar=False)
    por = {l["arquivo"]: l for l in linhas}
    assert por[silenciosa]["destino"] == "reprovada" and por[silenciosa]["classe"] == 1
    assert io_store.listar_participantes(config) == []
    assert not ingestao.caminho_do_registro(config).exists()


def test_aplicar_escreve_no_banco_com_a_data_do_recebimento(config, drive):
    pasta, silenciosa, errada = drive
    linhas = ingestao.ingerir(config, pasta, aplicar=True)
    destinos = {l["arquivo"]: l["destino"] for l in linhas}
    assert destinos[silenciosa] == "reprovada"
    assert destinos[errada] == "recusada"
    assert sorted(destinos.values()).count("ingerida") == 4

    exemplos = io_store.listar_exemplos(config, "ENG001")
    assert [(e["sessao"], e["rotulo"], e["conjunto"]) for e in exemplos] == [
        (1, "a", "treino"), (1, "b", "treino"), (2, "a", "teste"), (2, "b", "teste")]
    assert all(e["grupo"] == "engenharia" for e in exemplos)
    datas = {d["sessao"]: d["primeira_gravacao_em"][:10]
             for d in datas_das_sessoes(config, ["ENG001"])}
    assert datas == {1: "2026-10-01", 2: "2026-10-03"}, (
        "a data é a do recebimento no Drive, não a da ingestão")

    banco = io_store.carregar_banco_de_sinais(config, ["ENG001"])["ENG001"]
    assert banco["conjuntos"] == ["treino", "treino", "teste", "teste"]
    assert banco["gravacoes_excluidas"] == []

    registro = ingestao.caminho_do_registro(config)
    assert oct(registro.stat().st_mode & 0o777) == "0o600"
    gravadas = [json.loads(t) for t in registro.read_text().splitlines()]
    assert len(gravadas) == 6
    motivo = next(l["motivo"] for l in gravadas if l["arquivo"] == errada)
    assert "pelo protocolo" in motivo


def test_ingerir_de_novo_nao_duplica(config, drive):
    pasta, *_ = drive
    ingestao.ingerir(config, pasta, aplicar=True)
    segunda = ingestao.ingerir(config, pasta, aplicar=True)
    assert sorted(l["destino"] for l in segunda).count("ja_ingerida") == 4
    assert len(io_store.listar_exemplos(config, "ENG001")) == 4


def test_mesmo_nome_com_outro_audio_e_recusado(config, drive):
    pasta, *_ = drive
    ingestao.ingerir(config, pasta, aplicar=True)
    alvo = "ENG001/sessao_1/ENG001_s1_a_r01.wav"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=777)
    linha = next(l for l in ingestao.ingerir(config, pasta, aplicar=True)
                 if l["arquivo"] == alvo)
    assert linha["destino"] == "recusada" and "imutável" in linha["motivo"]


def test_audio_trocado_no_drive_e_reprovado(config, drive):
    pasta, *_ = drive
    alvo = pasta / "ENG001/sessao_1/ENG001_s1_a_r01.wav"
    alvo.write_bytes(_wav(999))
    linha = next(l for l in ingestao.ingerir(config, pasta)
                 if l["arquivo"] == "ENG001/sessao_1/ENG001_s1_a_r01.wav")
    assert linha["destino"] == "reprovada" and "sha256: diverge" in linha["motivo"]


@pytest.mark.parametrize("chave", [
    ingestao.ORIGEM_ARQUIVO,
    ingestao.ORIGEM_SHA256,
    ingestao.ORIGEM_SIDECAR_REFEITO,
    "origem_drive_qualquer_outra",
])
@pytest.mark.parametrize("valor", ["Fulana Isca", "", False, None])
def test_chave_de_procedencia_forjada_nas_condicoes_e_recusada(config, tmp_path, chave,
                                                               valor):
    """As condições são texto livre copiado pelo receptor. Uma chave
    `origem_drive_*` vinda nelas passaria por procedência quando a ingestão não
    põe a mesma chave por cima (sem a marca de sidecar refeito). Qualquer chave
    com o prefixo, e não só as que a ingestão usa hoje, é recusada, com qualquer
    valor, inclusive vazio ou falso; o motivo no registro nomeia a chave sem
    repetir o valor, e nada entra no banco."""
    from src import receptor

    pasta = tmp_path / "drive_baixado"
    forjada = _no_drive(pasta, "ENG001", 1, "a", 1, "treino",
                        "2026-10-01T13:00:00.000Z", freq=300)
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z", freq=350)
    _preencher_medidas(pasta, forjada, condicoes=dict(COND_OK, **{chave: valor}))

    por = {l["arquivo"]: l for l in ingestao.ingerir(config, pasta, aplicar=True)}
    assert por[forjada]["destino"] != "ingerida", por[forjada]
    assert chave in por[forjada]["motivo"]
    assert "Fulana" not in por[forjada]["motivo"]
    assert [e["rotulo"] for e in io_store.listar_exemplos(config, "ENG001")] == ["b"]
    for constante in (ingestao.ORIGEM_ARQUIVO, ingestao.ORIGEM_SHA256,
                      ingestao.ORIGEM_SIDECAR_REFEITO):
        assert constante.startswith(receptor.PREFIXO_DA_ORIGEM), constante


def test_varias_chaves_de_procedencia_forjadas_sao_todas_nomeadas(config, tmp_path):
    """Com mais de uma chave forjada, o motivo nomeia todas: quem lê o registro
    da ingestão precisa saber tudo o que veio errado, não só a primeira."""
    pasta = tmp_path / "drive_baixado"
    forjada = _no_drive(pasta, "ENG001", 1, "a", 1, "treino",
                        "2026-10-01T13:00:00.000Z", freq=300)
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z", freq=350)
    chaves = [ingestao.ORIGEM_ARQUIVO, ingestao.ORIGEM_SIDECAR_REFEITO,
              "origem_drive_qualquer_outra"]
    _preencher_medidas(pasta, forjada,
                       condicoes=dict(COND_OK, **{c: "Fulana Isca" for c in chaves}))

    por = {l["arquivo"]: l for l in ingestao.ingerir(config, pasta, aplicar=True)}
    assert por[forjada]["destino"] != "ingerida", por[forjada]
    for c in chaves:
        assert c in por[forjada]["motivo"], c
    assert "Fulana" not in por[forjada]["motivo"]
    assert [e["rotulo"] for e in io_store.listar_exemplos(config, "ENG001")] == ["b"]


def test_a_ordem_vem_da_sessao_e_da_data_nao_da_listagem(config, drive, monkeypatch):
    """A ordem do disco não é garantida; sessão 2 antes da 1 seria recusada."""
    pasta, *_ = drive
    original = ingestao.pares_do_drive
    monkeypatch.setattr(ingestao, "pares_do_drive",
                        lambda p: list(reversed(original(p))))
    linhas = ingestao.ingerir(config, pasta, aplicar=True)
    assert sorted(l["destino"] for l in linhas).count("ingerida") == 4


def _preencher_medidas(pasta, arquivo, **campos):
    sidecar = (pasta / arquivo).with_suffix(".json")
    dados = json.loads(sidecar.read_text(encoding="utf-8"))
    dados.update(campos)
    sidecar.write_text(json.dumps(dados), encoding="utf-8")


def test_medidas_da_pagina_do_sidecar_chegam_ao_banco(config, tmp_path):
    """Pré-rolagem, folga, cauda, saturação e ficha do ambiente que o sidecar do
    Drive guarda chegam ao sidecar do banco, com os mesmos nomes e o mesmo
    filtro do receptor (texto livre da falha vira classe; campo desconhecido
    da ficha não passa; tipo errado vira None e fica declarado)."""
    pasta = tmp_path / "drive_baixado"
    quando = "2026-10-01T13:00:00.000Z"
    com = _no_drive(pasta, "ENG001", 1, "a", 1, "treino", quando, freq=300)
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino",
                    "2026-10-01T13:01:00.000Z", freq=350)
    ficha = {"silencio_ms": 3000, "silencio_medido_ms": 2990,
             "ruido_rms_dbfs": -52.5, "ruido_pico_dbfs": -40.0,
             "sinal_nulo": False, "limiar_de_ruido_dbfs": -45,
             "ruido_acima_do_limiar": False, "taxa_do_contexto": 48000,
             "configuracoes_do_microfone": {"echoCancellation": False,
                                            "autoGainControl": False,
                                            "label": "AirPods de Fulano"},
             "entrada_de_audio": "nao_bluetooth", "avisos": ["ruido_alto", "x"],
             "falha": "a medida do ambiente não foi feita: Permission denied",
             "rotulo": "AirPods de Fulano"}
    _preencher_medidas(pasta, com, pre_rolagem_ms=1000, pre_rolagem_medida_ms=1012,
                       folga_apos_modelo_ms=600, folga_apos_modelo_medida_ms=611,
                       cauda_ms=500, cauda_medida_ms="537", saturacao_pico=0.98,
                       saturacao_fracao_no_teto=0.0, ambiente_da_sessao=ficha)

    linhas = ingestao.ingerir(config, pasta, aplicar=True)
    assert sorted(l["destino"] for l in linhas) == ["ingerida", "ingerida"]
    por_rotulo = {e["rotulo"]: json.loads(e["caminho"].with_suffix(".json")
                                          .read_text(encoding="utf-8"))
                  for e in io_store.listar_exemplos(config, "ENG001")}

    m = por_rotulo["a"]["medidas_da_pagina"]
    assert (m["pre_rolagem_ms"], m["pre_rolagem_medida_ms"]) == (1000, 1012)
    assert (m["folga_apos_modelo_ms"], m["folga_apos_modelo_medida_ms"]) == (600, 611)
    assert m["cauda_ms"] == 500 and m["cauda_medida_ms"] is None
    assert m["descartados"] == ["cauda_medida_ms"]
    assert (m["saturacao_pico"], m["saturacao_fracao_no_teto"]) == (0.98, 0.0)
    a = m["ambiente_da_sessao"]
    assert a["ruido_rms_dbfs"] == -52.5 and a["taxa_do_contexto"] == 48000
    assert a["entrada_de_audio"] == "nao_bluetooth" and a["avisos"] == ["ruido_alto"]
    assert a["falha"] == "permissao_negada"
    assert a["configuracoes_do_microfone"]["autoGainControl"] is False
    assert a["configuracoes_do_microfone"]["sampleRate"] is None
    texto = json.dumps(por_rotulo["a"], ensure_ascii=False)
    assert "Fulano" not in texto and "label" not in texto

    # sidecar do Drive com os campos nulos: chega nulo, não inventado
    vazio = por_rotulo["b"]["medidas_da_pagina"]
    assert all(vazio[c] is None for c in (
        "pre_rolagem_ms", "folga_apos_modelo_ms", "cauda_ms", "saturacao_pico",
        "ambiente_da_sessao"))
    assert vazio["descartados"] == []


def test_listar_exemplos_devolve_o_carimbo_de_cada_gravacao(config, tmp_path):
    """O instante de cada gravação vem do carimbo dela, não do início da sessão:
    uma sessão que atravessa a meia-noite tem gravações em dois dias."""
    from datetime import datetime

    pasta = tmp_path / "drive_baixado"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T23:50:00.000Z", freq=300)
    segunda = _no_drive(pasta, "ENG001", 1, "b", 1, "treino",
                        "2026-10-02T00:10:00.000Z", freq=350)
    # o início da sessão no sidecar do Drive é o da primeira gravação dela
    _preencher_medidas(pasta, segunda, sessao_inicio="2026-10-01T23:50:00.000Z")
    ingestao.ingerir(config, pasta, aplicar=True)

    exemplos = io_store.listar_exemplos(config, "ENG001")
    chaves_antigas = {"numero", "caminho", "rotulo", "conjunto", "grupo", "sessao",
                      "sessao_inicio", "condicoes", "taxa_origem"}
    assert all(set(e) == chaves_antigas | {"gravado_em"} for e in exemplos)
    dia = {e["rotulo"]: datetime.fromisoformat(e["gravado_em"]) for e in exemplos}
    assert (dia["b"] - dia["a"]).total_seconds() == 20 * 60
    inicio = {e["rotulo"]: e["sessao_inicio"] for e in exemplos}
    assert inicio["a"] == inicio["b"]
    assert exemplos[1]["gravado_em"] != exemplos[1]["sessao_inicio"]


def _gravar_wav(caminho, sinal):
    buf = io.BytesIO()
    sf.write(buf, sinal.astype(np.float32), 16000, format="WAV", subtype="PCM_16")
    audio = buf.getvalue()
    caminho.write_bytes(audio)
    sidecar = json.loads(caminho.with_suffix(".json").read_text(encoding="utf-8"))
    sidecar.update(sha256_audio=hashlib.sha256(audio).hexdigest(), bytes=len(audio))
    caminho.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")


def test_saturacao_e_fala_cortada_reprovam_na_ingestao_e_contam_na_conferencia(
        config, tmp_path):
    """Campos 11 e 21: a conferência técnica depois da sessão conta saturação e fala
    cortada como classe 1; com duas numa sessão, a família recebe a orientação."""
    import scripts.conferencia_tecnica as conferencia
    cfg = copy.deepcopy(config)
    cfg["audio"]["criterios_da_classe_1"] = copy.deepcopy(
        carregar_config()["audio"]["criterios_da_classe_1"])
    pasta = tmp_path / "drive"
    quando = "2026-10-01T12:00:00.000Z"
    saturada = pasta / _no_drive(pasta, "ENG001", 1, "a", 1, "treino", quando)
    cortada = pasta / _no_drive(pasta, "ENG001", 1, "b", 1, "treino", quando)
    _no_drive(pasta, "ENG001", 1, "a", 2, "treino", quando)
    t = np.arange(8000, dtype=np.float32) / 16000
    tom = 0.5 * np.sin(2 * np.pi * 300 * t)
    borda = np.zeros(3200, dtype=np.float32)
    _gravar_wav(saturada, np.concatenate([borda, np.clip(4 * tom, -1, 1), borda]))
    _gravar_wav(cortada, np.concatenate([tom, borda]))      # fala encostada no começo
    linhas = ingestao.ingerir(cfg, pasta, aplicar=True)
    por_arquivo = {l["arquivo"]: l for l in linhas}
    for alvo in (saturada, cortada):
        linha = por_arquivo[str(alvo.relative_to(pasta))]
        assert linha["destino"] == "reprovada" and linha["classe"] == 1, linha
    boa = por_arquivo["ENG001/sessao_1/ENG001_s1_a_r02.wav"]
    assert boa["destino"] == "ingerida", boa
    resumo = conferencia.conferir(linhas, {"ENG001": {1: 3}}, limite=2)
    assert resumo[0]["classe_1"] == 2 and resumo[0]["orientar"] is True


def test_hash_divergente_e_classe_1(config, drive):
    """Campo 21: hash diferente do registrado é falha de integridade, classe 1."""
    pasta, *_ = drive
    alvo = pasta / "ENG001/sessao_1/ENG001_s1_a_r01.wav"
    alvo.write_bytes(_wav(999))
    linha = next(l for l in ingestao.ingerir(config, pasta)
                 if l["arquivo"] == "ENG001/sessao_1/ENG001_s1_a_r01.wav")
    assert linha["destino"] == "reprovada" and linha["classe"] == 1


def test_mais_de_20_mib_e_classe_1(config, tmp_path, monkeypatch):
    """Campo 21: o arquivo acima do limite de tamanho é classe 1, com e sem --aplicar."""
    from src import receptor

    pasta = tmp_path / "drive_baixado"
    grande = _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z")
    monkeypatch.setattr(receptor, "TAMANHO_MAXIMO_BYTES", 1024)
    for aplicar in (False, True):
        linha = next(l for l in ingestao.ingerir(config, pasta, aplicar=aplicar)
                     if l["arquivo"] == grande)
        assert (linha["destino"], linha["classe"], linha["travas"]) == (
            "reprovada", 1, ["áudio da classe 1"]), linha
    assert io_store.listar_participantes(config) == []


@pytest.mark.parametrize("antes, depois", [
    ("2026-10-01T13:00:00Z", "2026-10-01T13:00:00.500Z"),            # com e sem milissegundos
    ("2026-10-01T13:00:00.000Z", "2026-10-01T10:00:30-03:00"),       # fusos diferentes
    ("2026-10-01T13:00:00.000Z", "2026-10-01T13:05:00.000Z"),
])
@pytest.mark.parametrize("primeiro_no_disco", ["antes", "depois"])
def test_a_primeira_que_chegou_e_a_do_instante_e_nao_a_do_texto(config, tmp_path, antes,
                                                               depois, primeiro_no_disco):
    """Campo 21: vale a primeira que chegou. Dois carimbos válidos escritos de formas
    diferentes são comparados como instantes, em qualquer ordem de leitura da pasta."""
    pasta = tmp_path / "drive_baixado"
    na_frente = pasta / "0"              # "0/..." vem antes de "ENG001/..." na listagem
    pasta_a, pasta_b = (na_frente, pasta) if primeiro_no_disco == "antes" else (pasta, na_frente)
    a = _no_drive(pasta_a, "ENG001", 1, "a", 1, "treino", antes, freq=300)
    b = _no_drive(pasta_b, "ENG001", 1, "a", 1, "treino", depois, freq=420)
    a, b = (("0/" + a, b) if primeiro_no_disco == "antes" else (a, "0/" + b))
    por = {l["arquivo"]: l for l in ingestao.ingerir(config, pasta, aplicar=False)}
    assert por[a]["destino"] == "aprovada", por[a]
    assert por[b]["destino"] == "recusada" and por[b]["classe"] == 1, por[b]


def test_carimbo_ilegivel_ou_sem_fuso_fica_depois_dos_legiveis():
    legivel = ingestao._instante("2026-10-01T23:59:59.999Z")
    for ruim in ("2026-10-01T13:00:00", "ontem", "", None):
        assert legivel < ingestao._instante(ruim), ruim
    assert ingestao._instante("2026-10-01T13:00:00Z") == ingestao._instante(
        "2026-10-01T10:00:00.000-03:00")
