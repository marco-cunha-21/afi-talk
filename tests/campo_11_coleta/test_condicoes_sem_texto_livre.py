"""O banco da análise não guarda texto livre da família (pré-registro, campo 11: metadados com o
código do participante, sem nome; Protocolo detalhado, seção 4: "with no free text from the
family").

A gravação entra pela ingestão do Drive com as condições que a página manda; no banco ficam só
categorias. Áudio sintético, códigos ENG###, pastas temporárias.
"""
import copy
import hashlib
import io
import json

import numpy as np
import pytest
import soundfile as sf

import scripts.ingerir_do_drive as ingestao
from src import exportar_acertos as E
from src import io_store
from src.config import carregar_config
from conftest import lote_sintetico_sem_escolha_forcada

DA_PAGINA = {"dispositivo": "celular da mãe", "ambiente": "quarto do irmão",
             "posicao": "apoiado na mesa", "algo_diferente": "resfriado",
             "ajuda_alem_do_modelo": "nao",
             "navegador": "Mozilla/5.0 (Linux; Android 14; K) AppleWebKit/537.36",
             "teve_barulho": "nao_marcado"}
PROIBIDOS = ("mãe", "mae", "irmão", "irmao", "resfriado")


def test_celular_da_mae_e_resfriado_viram_categorias():
    limpas = io_store.condicoes_sem_texto_livre(DA_PAGINA)
    assert limpas["dispositivo"] == io_store.SEM_MARCA_OU_SISTEMA
    assert limpas["ambiente"] == "quarto"
    assert limpas["posicao"] == "apoiado"
    assert limpas["algo_diferente"] == "sim"
    assert limpas["ajuda_alem_do_modelo"] == "nao"
    assert limpas["texto_livre_reduzido"] == "algo_diferente,ambiente,dispositivo,posicao"
    texto = json.dumps(limpas, ensure_ascii=False).lower()
    assert not [p for p in PROIBIDOS if p in texto]


@pytest.mark.parametrize("resposta", [
    "celular da mãe", "iPhone 13 da tia", "iphone13", "Samsung Galaxy A14", "galaxy a54 do pai",
    "Moto G84", "Android", "iPhone e Android", "Redmi Note 12", "xiaomi 11987654321",
    "celular", "iPad", "Apple", "LG K62"])
def test_a_plataforma_do_banco_e_a_da_resposta_inteira(resposta):
    """O sistema, a fonte e o fabricante classificados a partir do que fica no banco são os
    mesmos que a resposta inteira daria (Protocolo, seção 4)."""
    nav = DA_PAGINA["navegador"]
    reduzida = io_store.dispositivo_sem_texto_livre(resposta)
    for chave in ("sistema", "fonte", "sistema_pela_familia", "discordancia"):
        assert (E.sistema_da_gravacao({"dispositivo": reduzida, "navegador": nav})[chave]
                == E.sistema_da_gravacao({"dispositivo": resposta, "navegador": nav})[chave])
    assert (E.aparelho_pela_resposta_da_familia(reduzida)[0]
            == E.aparelho_pela_resposta_da_familia(resposta)[0])
    assert "11987654321" not in reduzida and "tia" not in reduzida and "pai" not in reduzida


@pytest.mark.parametrize("resposta, fica", [
    ("Samsung A14, CPF 123.456.789-00", "samsung a14"),
    ("iphone 11 tel (83) 98765-4321", "iphone 11"),
    ("(62) 99999-1234 moto g84", "moto g84"),
    ("Moto G84 do irmão 12 anos", "moto g84"),
    ("12 anos", io_store.SEM_MARCA_OU_SISTEMA),
    ("Redmi Note 12", "redmi note 12"),
    ("iphone13 e 456", "iphone13"),
    ("Galaxy S23 Ultra", "galaxy s23 ultra"),
    ("Samsung 123 Galaxy 456", "samsung 123 galaxy")])
def test_documento_telefone_e_idade_nao_passam_pelo_filtro_do_aparelho(resposta, fica):
    """Número só logo depois de uma palavra de marca ou linha, e só um por resposta."""
    assert io_store.dispositivo_sem_texto_livre(resposta) == fica


def test_ajuda_em_texto_livre_nao_entra_no_banco():
    limpas = io_store.condicoes_sem_texto_livre(
        dict(DA_PAGINA, ajuda_alem_do_modelo="a avó falou a frase junto"))
    assert "ajuda_alem_do_modelo" not in limpas
    assert "ajuda_alem_do_modelo" in limpas["texto_livre_reduzido"].split(",")
    assert "avó" not in json.dumps(limpas, ensure_ascii=False)


def test_navegador_que_nao_e_identificador_do_navegador_nao_entra():
    limpas = io_store.condicoes_sem_texto_livre(dict(DA_PAGINA, navegador="celular da tia"))
    assert "navegador" not in limpas and "navegador" in limpas["texto_livre_reduzido"]
    assert io_store.condicoes_sem_texto_livre(DA_PAGINA)["navegador"] == DA_PAGINA["navegador"]


def test_chave_fora_da_lista_da_pagina_nao_entra():
    limpas = io_store.condicoes_sem_texto_livre(dict(DA_PAGINA, comentario="resfriado"))
    assert "comentario" not in limpas
    assert "comentario" in limpas["texto_livre_reduzido"].split(",")


def test_respostas_fechadas_da_pagina_passam_iguais():
    da_pagina = dict(DA_PAGINA, dispositivo="iPhone 12", ambiente="sala", posicao="na_mao",
                     algo_diferente="nao")
    limpas = io_store.condicoes_sem_texto_livre(da_pagina)
    assert limpas["dispositivo"] == "iphone 12"
    assert (limpas["ambiente"], limpas["posicao"], limpas["algo_diferente"]) == (
        "sala", "na_mao", "nao")
    assert limpas["texto_livre_reduzido"] == "dispositivo"     # só a caixa e o espaço


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"] = {
        "dados": str(tmp_path), "exemplos": str(tmp_path / "exemplos"),
        "store": str(tmp_path / "store"), "resultados": str(tmp_path / "results"),
    }
    cfg["frases_alvo"] = {"a": "frase a", "b": "frase b"}
    cfg["pictogramas"] = {"a": ["A1"], "b": ["B1"]}
    cfg["coleta"] = {"semente_do_sorteio": "afi", "sessoes": [
        {"numero": 1, "conjunto": "treino", "repeticoes": 2}]}
    return lote_sintetico_sem_escolha_forcada(cfg)


def _wav(freq):
    t = np.arange(8000, dtype=np.float32) / 16000
    borda = np.zeros(3200, dtype=np.float32)
    sinal = np.concatenate([borda, 0.5 * np.sin(2 * np.pi * freq * t), borda])
    buf = io.BytesIO()
    sf.write(buf, sinal.astype(np.float32), 16000, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_ingestao_nao_leva_o_texto_livre_ao_banco(config, tmp_path):
    pasta = tmp_path / "drive_baixado" / "ENG001" / "sessao_1"
    pasta.mkdir(parents=True)
    for i, rotulo in enumerate(("a", "b")):
        audio = _wav(300 + 50 * i)
        base = "ENG001_s1_{}_r01".format(rotulo)
        (pasta / (base + ".wav")).write_bytes(audio)
        quando = "2026-10-01T13:0{}:00.000Z".format(i)
        (pasta / (base + ".json")).write_text(json.dumps({
            "pessoa": "ENG001", "rotulo": rotulo, "sessao": 1, "repeticao": 1,
            "conjunto": "treino", "grupo": "engenharia", "condicoes": DA_PAGINA,
            "tentativas": 1, "motivos_das_regravacoes": [], "recebido_em": quando,
            "gravado_em": quando, "sessao_inicio": quando, "datas_sao_do_recebimento": True,
            "sha256_audio": hashlib.sha256(audio).hexdigest(), "bytes": len(audio),
        }, ensure_ascii=False), encoding="utf-8")
    linhas = ingestao.ingerir(config, tmp_path / "drive_baixado", aplicar=True)
    assert [l["destino"] for l in linhas] == ["ingerida", "ingerida"]
    exemplos = io_store.listar_exemplos(config, "ENG001")
    assert [x["condicoes"]["algo_diferente"] for x in exemplos] == ["sim", "sim"]
    # a impressão do aparelho (com o sal do store) entra pelo caminho da ingestão, igual nas
    # duas gravações da mesma resposta
    sal = io_store.sal_das_impressoes(config)
    assert {x["condicoes"][io_store.CAMPO_DA_IMPRESSAO_DO_APARELHO] for x in exemplos} == {
        io_store.impressao_do_aparelho(DA_PAGINA["dispositivo"], sal)}
    # nada do texto livre em nenhum arquivo do banco (sidecars, registro da ingestão, índices)
    achados = []
    for arquivo in list((tmp_path / "exemplos").rglob("*")) + list((tmp_path / "store").rglob("*")):
        if arquivo.is_file() and arquivo.suffix in (".json", ".jsonl", ".csv", ".txt"):
            texto = arquivo.read_text(encoding="utf-8", errors="replace").lower()
            achados += [(arquivo.name, p) for p in PROIBIDOS if p in texto]
    assert achados == []
