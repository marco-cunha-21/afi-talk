"""Campo 21: de gravações diferentes para a mesma posição, vale a primeira que chegou, em toda
sessão; as outras não são guardadas. O receptor da conta do projeto (coleta-afi) guarda a primeira
e registra as outras (`<base>.tomada_nao_guardada_<k>.json`). Se a pasta do Drive ainda assim
trouxer outra gravação com outro áudio para uma posição já tomada (no banco ou antes na pasta, na
ordem do recebimento), a ingestão a recusa como falha de integridade (classe 1).

Áudio sintético, caminhos temporários, ENG###.
"""
from pathlib import Path

import scripts.ingerir_do_drive as ingestao
from analise.estudo import pendencias
from src import avaliacao_estudo as A, io_store

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive, config  # noqa: F401

RAIZ = Path(__file__).resolve().parents[2]
TRAVA = "posição já tem gravação com outro áudio"


def test_ingestao_declara_a_regra_da_primeira_em_toda_sessao():
    doc = " ".join(ingestao.__doc__.split())
    assert "guarda o primeiro, em qualquer sessão" in doc
    assert "vale a primeira que chegou, em toda sessão" in doc
    assert "última" not in doc and "ainda não aplica" not in doc
    assert ingestao.TRAVA_DA_POSICAO_TOMADA == TRAVA
    assert TRAVA in A._TRAVAS_DA_INGESTAO


def test_mapa_do_registro_e_pendencias_sem_a_ultima_tomada():
    mapa = (RAIZ / "docs" / "osf_map.md").read_text(encoding="utf-8")
    linha = [l for l in mapa.splitlines() if l.startswith("| 11, 21 | Of different recordings")]
    assert len(linha) == 1
    assert "the first to arrive counts in every session" in linha[0]
    assert "last take" not in mapa and "last-take" not in mapa
    assert "ultima_tomada_nas_sessoes_1_e_2" not in pendencias.PECAS_SEM_IMPLEMENTACAO
    assert "ultima_tomada_nas_sessoes_1_e_2" not in pendencias.PENDENCIAS_POSSIVEIS


def _por_nome(linhas):
    return {l["arquivo"]: l for l in linhas}


def test_outra_gravacao_na_mesma_posicao_que_chega_depois_e_recusada(config, tmp_path):
    pasta = tmp_path / "drive_baixado"
    primeira = _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z",
                         freq=300)
    # outra cópia da pasta (nome que vem antes no disco), com outro áudio e recebida depois
    depois = "0/" + _no_drive(pasta / "0", "ENG001", 1, "a", 1, "treino",
                              "2026-10-01T13:05:00.000Z", freq=420)
    linhas = _por_nome(ingestao.ingerir(config, str(pasta), aplicar=True))
    assert linhas[primeira]["destino"] == "ingerida"
    assert linhas[depois]["destino"] == "recusada"
    assert linhas[depois]["classe"] == 1 and linhas[depois]["travas"] == [TRAVA]
    assert primeira in linhas[depois]["motivo"]
    assert len(io_store.listar_exemplos(config, "ENG001")) == 1
    fora = A._reprovadas_na_ingestao(config, "ENG001")
    assert [(f["arquivo"], f["motivo"], f["classe"]) for f in fora] == [
        ("ENG001_s1_a_r01.wav", TRAVA, 1)]


def test_vale_a_ordem_do_recebimento_e_nao_a_do_disco(config, tmp_path):
    pasta = tmp_path / "drive_baixado"
    depois = _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:05:00.000Z",
                       freq=420)
    antes = "0/" + _no_drive(pasta / "0", "ENG001", 1, "a", 1, "treino",
                             "2026-10-01T13:00:00.000Z", freq=300)
    linhas = _por_nome(ingestao.ingerir(config, str(pasta), aplicar=True))
    assert linhas[antes]["destino"] == "ingerida"
    assert linhas[depois]["destino"] == "recusada" and linhas[depois]["travas"] == [TRAVA]


def test_a_reprovada_que_chega_antes_nao_toma_a_posicao(config, tmp_path):
    """A primeira a chegar, silenciosa (classe 1) ou sem carimbo, não barra a gravação válida
    que vem depois para a mesma posição."""
    pasta = tmp_path / "drive_baixado"
    silenciosa = "0/" + _no_drive(pasta / "0", "ENG001", 1, "a", 1, "treino",
                                  "2026-10-01T13:00:00.000Z", silencio=True)
    valida = _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:05:00.000Z",
                       freq=420)
    linhas = _por_nome(ingestao.ingerir(config, str(pasta), aplicar=True))
    assert linhas[silenciosa]["destino"] == "reprovada"
    assert linhas[valida]["destino"] == "ingerida"


def test_a_sem_carimbo_ou_recusada_por_outra_trava_nao_toma_a_posicao(config, tmp_path):
    """Sem carimbo (vai à frente na ordem), recusada pelo receptor ou com o áudio de outra
    posição: nenhuma toma a posição; a válida que vem depois entra."""
    import json
    pasta = tmp_path / "drive_baixado"
    sem_carimbo = "0/" + _no_drive(pasta / "0", "ENG001", 1, "a", 1, "treino", "", freq=300)
    recusada = "1/" + _no_drive(pasta / "1", "ENG001", 1, "a", 1, "treino",
                                "2026-10-01T13:01:00.000Z", freq=330)
    sidecar = (pasta / recusada).with_suffix(".json")
    dados = json.loads(sidecar.read_text(encoding="utf-8"))
    dados["tentativas"] = 0              # o receptor recusa contagem menor que 1
    sidecar.write_text(json.dumps(dados), encoding="utf-8")
    # o mesmo áudio já chegou antes noutra posição (frase b)
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T12:59:00.000Z", freq=360)
    outra = "2/" + _no_drive(pasta / "2", "ENG001", 1, "a", 1, "treino",
                             "2026-10-01T13:02:00.000Z", freq=360)
    valida = _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:05:00.000Z",
                       freq=420)
    linhas = _por_nome(ingestao.ingerir(config, str(pasta), aplicar=True))
    assert linhas[sem_carimbo]["destino"] == "reprovada"
    assert linhas[recusada]["travas"] == ["recusada pelo receptor"]
    assert linhas[outra]["travas"] == ["mesmo áudio em outra posição"]
    assert linhas[valida]["destino"] == "ingerida"


def test_vale_tambem_nas_sessoes_3_a_6_e_sem_aplicar(config, tmp_path):
    pasta = tmp_path / "drive_baixado"
    primeira = _no_drive(pasta, "ENG001", 4, "a", 3, "consistencia",
                         "2026-10-05T13:00:00.000Z", freq=300)
    depois = "0/" + _no_drive(pasta / "0", "ENG001", 4, "a", 3, "consistencia",
                              "2026-10-05T13:02:00.000Z", freq=420)
    linhas = _por_nome(ingestao.ingerir(config, str(pasta), aplicar=False))
    assert linhas[primeira]["destino"] == "aprovada"
    assert linhas[depois]["destino"] == "recusada" and linhas[depois]["travas"] == [TRAVA]
    assert io_store.listar_participantes(config) == []


def test_a_primeira_ja_no_banco_tambem_conta_numa_ingestao_seguinte(config, tmp_path):
    pasta = tmp_path / "drive_baixado"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=300)
    ingestao.ingerir(config, str(pasta), aplicar=True)
    # outra pasta, só com a gravação que chegou depois para a mesma posição, noutro caminho
    # (o mesmo caminho com outro áudio cai na trava do sha256 divergente)
    outra = tmp_path / "outra_copia"
    depois = "0/" + _no_drive(outra / "0", "ENG001", 1, "a", 1, "treino",
                              "2026-10-01T13:05:00.000Z", freq=420)
    linhas = _por_nome(ingestao.ingerir(config, str(outra), aplicar=True))
    assert linhas[depois]["destino"] == "recusada" and linhas[depois]["travas"] == [TRAVA]
    assert len(io_store.listar_exemplos(config, "ENG001")) == 1
    # a mesma pasta de novo: a primeira continua já ingerida, e nada muda
    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)
    assert [l["destino"] for l in linhas] == ["ja_ingerida"]


def test_outra_posicao_e_o_mesmo_audio_nao_sao_outra_gravacao(config, tmp_path):
    """Controles: outra repetição, outra sessão ou outro conjunto são posições diferentes; o
    mesmo áudio na mesma posição segue a regra da cópia (não esta trava)."""
    pasta = tmp_path / "drive_baixado"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=300)
    _no_drive(pasta, "ENG001", 1, "a", 2, "treino", "2026-10-01T13:01:00.000Z", freq=420)
    _no_drive(pasta, "ENG001", 2, "a", 1, "teste", "2026-10-03T13:00:00.000Z", freq=440)
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:02:00.000Z", freq=460)
    copia = "0/" + _no_drive(pasta / "0", "ENG001", 1, "a", 1, "treino",
                             "2026-10-01T13:00:00.000Z", freq=300)
    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)
    assert not [l for l in linhas if TRAVA in (l.get("travas") or [])]
    # a cópia e o original: um entra, o outro é a mesma gravação
    assert sorted(_por_nome(linhas)[n]["destino"] for n in (
        copia, "ENG001/sessao_1/ENG001_s1_a_r01.wav")) == ["ingerida", "ja_ingerida"]
    assert len(io_store.listar_exemplos(config, "ENG001")) == 4


def test_posicao_da_gravacao():
    base = {"pessoa": "ENG001", "sessao": 1, "rotulo": "a", "repeticao": 2, "conjunto": "treino"}
    assert ingestao.posicao_da_gravacao(base) == ("ENG001", 1, "a", 2, "treino")
    assert ingestao.posicao_da_gravacao(dict(base, sessao="1", repeticao="02")) == (
        "ENG001", 1, "a", 2, "treino")
    for falta in ({"repeticao": None}, {"sessao": "x"}, {"pessoa": ""}, {"rotulo": None},
                  {"conjunto": 3}, {"repeticao": True}, {"sessao": False}):
        assert ingestao.posicao_da_gravacao(dict(base, **falta)) is None
    ocupadas = {}
    p = ("ENG001", 1, "a", 2, "treino")
    assert ingestao.primeira_por_posicao(ocupadas, None, "x.wav", "1" * 64) is None
    # a consulta não toma a posição
    assert ingestao.primeira_por_posicao(ocupadas, p, "x.wav", "1" * 64) is None
    assert ocupadas == {}
    ocupadas[p] = ("x.wav", "1" * 64)
    assert ingestao.primeira_por_posicao(ocupadas, p, "x.wav", "2" * 64) is None
    assert ingestao.primeira_por_posicao(ocupadas, p, "y.wav", "1" * 64) is None
    assert ingestao.primeira_por_posicao(ocupadas, p, "y.wav", "2" * 64) == "x.wav"
    assert ingestao.primeira_por_posicao(ocupadas, p, "y.wav", None) == "x.wav"
