"""A lista do lote oficial e o motivo de quem não é avaliado no teste.

Registro, campo 20: entra no teste do grupo quem cumpre a elegibilidade; campo 21: "a
participant is excluded only at screening ... never because of performance"; campo 22:
"Participants who leave the main analysis or one of the hypotheses are described alongside
those who remain, with the reason", e a perda de dados pode estar ligada à dificuldade de fala.

Casos: P003 do grupo com AFI, com treino e teste válidos, fora da lista: o lote recusa antes de
anotar e nomeia P003. P003 parou antes do teste: fica fora da lista e doa, sem recusa. P003
gravou as sessões de teste e a ingestão reprovou todas na classe 1: o motivo diz isso e não
"parou antes". Um participante do grupo típico fora da lista sai no relato com grupo e motivo.
"""
import hashlib
import io
import json

import numpy as np
import pytest
import soundfile as sf

import scripts.ingerir_do_drive as ingestao
from apoio_dos_dados_faltantes import SO_TREINO, lote, montar

from analise.estudo.leitura import fluxo_de_participantes
from src import avaliacao_estudo as A
from src import avaliacoes_do_teste

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_lista_que_omite_participante_com_afi_completo_e_recusada_antes_de_anotar(tmp_path):
    config = montar(tmp_path, avaliados=["P001", "P002"])
    with pytest.raises(ValueError, match=r"deixa de fora 1 participante.*\['P003'\]"):
        lote(config, ["P001", "P002"])
    # nada anotado: a execução com a lista certa continua sendo a primeira olhada
    trilha = avaliacoes_do_teste.caminho_da_trilha(config)
    assert not trilha.exists() or not trilha.read_text(encoding="utf-8").strip()


def test_quem_parou_antes_do_teste_fica_fora_da_lista_sem_recusa(tmp_path):
    config = montar(tmp_path, planos={"P003": SO_TREINO}, avaliados=["P001", "P002"])
    resultado = lote(config, ["P001", "P002"])
    assert resultado["doadores_fora_da_lista"] == ["P003"]


def _no_drive_mudo(pasta, pessoa, sessao, rotulo, rep, quando, amostras):
    """Um par .wav + .json como o receptor do Drive grava, com o áudio todo zerado (silêncio digital)."""
    destino = pasta / pessoa / "sessao_{}".format(sessao)
    destino.mkdir(parents=True, exist_ok=True)
    base = "{}_s{}_{}_r{:02d}".format(pessoa, sessao, rotulo, rep)
    buf = io.BytesIO()
    sf.write(buf, np.zeros(amostras, dtype=np.float32), 16000, format="WAV",
             subtype="PCM_16")
    audio = buf.getvalue()
    (destino / (base + ".wav")).write_bytes(audio)
    sidecar = {
        "pessoa": pessoa, "rotulo": rotulo, "sessao": sessao, "repeticao": rep,
        "conjunto": "teste", "grupo": "afi",
        "condicoes": {"dispositivo": "celular A", "ambiente": "quarto",
                      "houve_ruido": "não", "houve_intercorrencia": "não"},
        "tentativas": 1, "motivos_das_regravacoes": None, "pre_rolagem_ms": None,
        "pre_rolagem_medida_ms": None, "recebido_em": quando, "gravado_em": quando,
        "sessao_inicio": quando, "datas_sao_do_recebimento": True,
        "sha256_audio": hashlib.sha256(audio).hexdigest(), "bytes": len(audio),
    }
    (destino / (base + ".json")).write_text(json.dumps(sidecar), encoding="utf-8")


def test_teste_todo_reprovado_na_ingestao_nao_sai_como_quem_parou(tmp_path):
    config = montar(tmp_path, planos={"P003": SO_TREINO}, avaliados=["P001", "P002"])
    pasta = tmp_path / "drive_baixado"
    k = 0
    for sessao, dia in ((5, "2026-12-05"), (6, "2026-12-06")):
        for rotulo in ("grave", "media", "aguda"):
            for rep in (1, 2):
                k += 1
                _no_drive_mudo(pasta, "P003", sessao, rotulo, rep,
                               "{}T13:{:02d}:00.000Z".format(dia, k), 16000 + 160 * k)
    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)
    assert {(l["destino"], l.get("classe")) for l in linhas if l.get("pessoa") == "P003"} == {
        ("reprovada", 1)}

    resultado = lote(config, ["P001", "P002"])
    p003 = resultado["nao_avaliados"]["P003"]
    assert p003["motivo"].startswith("nenhuma gravação de teste válida: todas as gravações "
                                     "de teste recebidas foram reprovadas na classe 1")
    assert "parou antes" not in p003["motivo"]
    assert len([g for g in p003["gravacoes_reprovadas_na_ingestao"]
                if g["conjunto"] == "teste"]) == 12
    assert resultado["populacao_do_banco"]["fora_do_lote"]["P003"] == p003["motivo"]


def test_tipico_fora_da_lista_sai_no_relato_com_grupo_e_motivo(tmp_path):
    pessoas = ["P001", "P002", "P003", "P004"]
    config = montar(tmp_path, pessoas=pessoas, avaliados=["P001", "P002", "P003"],
                    populacao=["P001", "P002", "P003"], grupos={"P004": "tipico"})
    resultado = lote(config, ["P001", "P002", "P003"])
    p004 = resultado["nao_avaliados"]["P004"]
    assert p004["grupo"] == "tipico" and p004["doou_ao_entre_pessoas"] is False
    assert p004["motivo"] == A.MOTIVO_SEM_DECLARACAO
    assert sum(c["recebidas"] for c in p004["fluxo_de_gravacoes"]) == 30

    saidas = A.gravar_avaliacao_oficial(config, resultado)
    fluxo = fluxo_de_participantes(str(saidas["resultados"]), [], {}, {}, {})
    entrada = fluxo["participantes"]["P004"]
    assert entrada["grupo"] == "tipico"
    assert entrada["saiu_de"] == {"avaliacao_no_teste": A.MOTIVO_SEM_DECLARACAO}


def test_com_afi_sem_treino_valido_fora_da_lista_nao_recusa_e_leva_o_motivo(tmp_path):
    """Sem treino válido as sessões de treino não contam como feitas (campo 20) e não há modelo:
    fora da lista, sem recusa, com o motivo calculado."""
    config = montar(tmp_path, mudas=lambda p, e: p == "P003" and e["conjunto"] == "treino",
                    avaliados=["P001", "P002"], populacao=["P001", "P002"])
    resultado = lote(config, ["P001", "P002"])
    assert resultado["doadores_fora_da_lista"] == []
    assert resultado["nao_avaliados"]["P003"]["motivo"] == A.MOTIVO_SEM_TREINO_VALIDO
    assert resultado["nao_avaliados"]["P003"]["grupo"] == "afi"
