"""Endurecimentos da ingestão e do resultado público.

- Para participante (P###), rótulo e nome do arquivo da reprovada só vão ao
  resultado se o rótulo for frase conhecida: a forma sozinha deixaria
  "fulana_de_tal" passar, e o nome do arquivo aceitaria qualquer texto.
  `$` → `\\Z`; sessão 0 fica fora.
- Sessão "²" passa por `isdigit` e quebra `int`: é recusada antes.
- Sidecar sem `pessoa` não derruba a ingestão com KeyError.
Áudio sintético, caminhos temporários.
"""
import json

import pytest

import scripts.ingerir_do_drive as ingestao
from src import avaliacao_estudo as A

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive, config  # noqa: F401

FP = "[fora do padrão]"


def _registro(config, linhas):
    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    base = {"destino": "reprovada", "classe": 1, "travas": ["áudio da classe 1"],
            "conjunto": "treino"}
    caminho.write_text("".join(
        json.dumps(dict(base, sha256_audio=str(i) * 64, **l)) + "\n"
        for i, l in enumerate(linhas)), encoding="utf-8")


def test_rotulo_e_arquivo_de_participante_so_com_frase_conhecida(config):
    config["frases_alvo"] = {"me_ajuda": "me ajuda"}
    _registro(config, [
        {"arquivo": "P001/sessao_1/P001_s1_me_ajuda_r01.wav", "pessoa": "P001",
         "sessao": 1, "rotulo": "me_ajuda"},
        {"arquivo": "P001/sessao_1/P001_s1_fulana_de_tal_r01.wav", "pessoa": "P001",
         "sessao": 1, "rotulo": "fulana_de_tal"},
        {"arquivo": "P001/sessao_1/P001_s1_Fulana de Tal_r02.wav", "pessoa": "P001",
         "sessao": 1, "rotulo": "a"},
    ])
    fora = A._reprovadas_na_ingestao(config, "P001", classes=["a"])
    assert "fulana" not in json.dumps(fora, ensure_ascii=False).lower()
    pares = sorted((f["arquivo"], f["rotulo"]) for f in fora)
    nome_fp = "[nome fora do padrão]"
    assert pares == [("P001_s1_me_ajuda_r01.wav", "me_ajuda"),
                     (nome_fp, FP), (nome_fp, "a")]


def test_engenharia_fica_so_com_a_forma(config):
    config["frases_alvo"] = {}
    _registro(config, [{"arquivo": "ENG001_s1_grave_r01.wav", "pessoa": "ENG001",
                        "sessao": 1, "rotulo": "grave"}])
    [f] = A._reprovadas_na_ingestao(config, "ENG001")
    assert (f["arquivo"], f["rotulo"]) == ("ENG001_s1_grave_r01.wav", "grave")


@pytest.mark.parametrize("rotulo", ["fulana silva", "fulana\n", "a Fulana", "fulana de tal"])
def test_rotulo_com_espaco_ou_quebra_fica_fora(rotulo):
    assert A._posicao_no_padrao({"sessao": 1, "rotulo": rotulo,
                                 "conjunto": "teste"})["rotulo"] == FP


@pytest.mark.parametrize("nome", ["ENG001_s0_a_r01.wav", "ENG001_s1_a_r01.wav\n",
                                  "ENG001_s1_a b_r01.wav", "", None,
                                  "Fulana Isca ENG001_s1_a_r01.wav",
                                  "ENG001/Fulana ENG001_s1_a_r01.wav",
                                  "ENG001\\Fulana ENG001_s1_a_r01.wav"])
def test_nome_do_arquivo_fora_da_forma(config, nome):
    # vazio e ausente não derrubam a lista; texto antes do código (nome de
    # gente posto à mão na pasta) não chega ao resultado: a forma é ancorada
    # no começo do nome-base
    _registro(config, [{"arquivo": nome, "pessoa": "ENG001", "sessao": 1,
                        "rotulo": "a"}])
    [f] = A._reprovadas_na_ingestao(config, "ENG001")
    assert f["arquivo"] == "[nome fora do padrão]"


@pytest.mark.parametrize("par", [(None, None), ("", ""), ("x/", "y/"),
                                 ("ENG001/", "ENG001\\"), (None, "")],
                         ids=["ausente", "vazio", "so_pasta", "separadores", "misto"])
def test_reprovadas_sem_nome_base_com_o_mesmo_audio_nao_se_fundem(config, par):
    # duas linhas corrompidas sem nome-base e com os mesmos bytes: nada diz que
    # são o mesmo arquivo, e as duas continuam na lista; a linha sem o campo
    # "arquivo" também
    linhas = []
    for nome in par:
        linha = {"pessoa": "ENG001", "sessao": 1, "rotulo": "a"}
        if nome is not None:
            linha["arquivo"] = nome
        linhas.append(linha)
    _registro(config, linhas)
    caminho = ingestao.caminho_do_registro(config)
    texto = caminho.read_text(encoding="utf-8").replace("1" * 64, "0" * 64)
    caminho.write_text(texto, encoding="utf-8")
    fora = A._reprovadas_na_ingestao(config, "ENG001")
    assert [f["arquivo"] for f in fora] == ["[nome fora do padrão]"] * 2


def test_mesmo_arquivo_com_nome_continua_valendo_pela_ultima_linha(config):
    _registro(config, [
        {"arquivo": "ENG001/ENG001_s1_a_r01.wav", "pessoa": "ENG001", "sessao": 1,
         "rotulo": "a"},
        {"arquivo": "ENG001/ENG001_s1_a_r01.wav", "pessoa": "ENG001", "sessao": 1,
         "rotulo": "a", "destino": "guardada"},
    ])
    caminho = ingestao.caminho_do_registro(config)
    texto = caminho.read_text(encoding="utf-8").replace("1" * 64, "0" * 64)
    caminho.write_text(texto, encoding="utf-8")
    assert A._reprovadas_na_ingestao(config, "ENG001") == []


def _registro_cru(config, linhas):
    # sem o sha256 automático de `_registro`: cada linha diz o seu, ou nenhum
    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    base = {"destino": "reprovada", "classe": 1, "travas": ["áudio da classe 1"],
            "conjunto": "treino", "pessoa": "ENG001", "sessao": 1, "rotulo": "a"}
    caminho.write_text("".join(
        (json.dumps(dict(base, **l)) if l is not None else "") + "\n"
        for l in linhas), encoding="utf-8")


def test_mesmo_caminho_sem_nome_base_vale_pela_ultima_linha(config):
    # "x/" duas vezes é o mesmo caminho, logo o mesmo arquivo: uma entrada só,
    # a da última linha; caminhos diferentes com o mesmo sha256 não se juntam
    sha = "0" * 64
    _registro_cru(config, [{"arquivo": "x/", "sha256_audio": sha},
                           {"arquivo": "x/", "sha256_audio": sha}])
    assert len(A._reprovadas_na_ingestao(config, "ENG001")) == 1
    _registro_cru(config, [{"arquivo": "x/", "sha256_audio": sha},
                           {"arquivo": "x/", "sha256_audio": sha, "destino": "guardada"}])
    assert A._reprovadas_na_ingestao(config, "ENG001") == []
    _registro_cru(config, [{"arquivo": "x/", "sha256_audio": sha},
                           {"arquivo": "y/", "sha256_audio": sha, "destino": "guardada"}])
    assert len(A._reprovadas_na_ingestao(config, "ENG001")) == 1


NOME = "ENG001_s1_a_r01.wav"
DA_PESSOA, DA_SESSAO = "ENG001/sessao_1/" + NOME, "sessao_1\\" + NOME


@pytest.mark.parametrize("shas, sobram", [
    (("0" * 64, "0" * 64), 0),     # mesmo áudio, mesmo nome: o mesmo arquivo
    (("0" * 64, "1" * 64), 1),     # mesmo nome, outro áudio: outro arquivo
    ((None, None), 1),             # sem sha256, nada diz que é o mesmo: pelo caminho
    (("0" * 64, None), 1),
    (("", ""), 1),                 # sha256 vazio não é sha256: pelo caminho
], ids=["mesmo_sha", "outro_sha", "sem_sha", "um_sem_sha", "sha_vazio"])
def test_mesmo_nome_em_raizes_diferentes(config, shas, sobram):
    # reprovada lida por uma raiz e guardada pela outra: só sai da lista quando
    # sha256 e nome-base dizem que é o mesmo arquivo
    linhas = []
    for origem, sha, destino in zip((DA_PESSOA, DA_SESSAO), shas, ("reprovada", "guardada")):
        linha = {"arquivo": origem, "destino": destino}
        if sha is not None:
            linha["sha256_audio"] = sha
        linhas.append(linha)
    _registro_cru(config, linhas)
    fora = A._reprovadas_na_ingestao(config, "ENG001")
    assert [f["arquivo"] for f in fora] == [NOME] * sobram


def test_linha_ilegivel_e_apontada_pelo_numero_no_arquivo(config):
    # a contagem começa em 1 e inclui as linhas em branco: é o número que um
    # editor de texto mostra
    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    valida = json.dumps({"arquivo": "ENG001/" + NOME, "pessoa": "ENG001"})
    caminho.write_text("{\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"A linha 1 do registro"):
        A._reprovadas_na_ingestao(config, "ENG001")
    caminho.write_text(valida + "\n\n[1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"A linha 3 do registro"):
        A._reprovadas_na_ingestao(config, "ENG001")


def test_linha_em_branco_no_registro_e_pulada(config):
    _registro_cru(config, [{"arquivo": "ENG001/" + NOME, "sha256_audio": "0" * 64}, None,
                           {"arquivo": "ENG001/ENG001_s1_a_r02.wav", "sha256_audio": "1" * 64}])
    assert len(A._reprovadas_na_ingestao(config, "ENG001")) == 2


def test_ordem_da_lista_nao_depende_da_ordem_do_registro(config):
    # a lista sai igual nas duas ordens do registro; qual ordem ela segue não é
    # conferido aqui (a de hoje é a da chave de cada arquivo, que ninguém fixou)
    linhas = [{"arquivo": "ENG001/ENG001_s1_a_r0{}.wav".format(i), "sha256_audio": c * 64}
              for i, c in ((1, "2"), (2, "0"), (3, "1"))]
    _registro_cru(config, linhas)
    ida = [f["arquivo"] for f in A._reprovadas_na_ingestao(config, "ENG001")]
    _registro_cru(config, linhas[::-1])
    volta = [f["arquivo"] for f in A._reprovadas_na_ingestao(config, "ENG001")]
    assert ida == volta, (ida, volta)
    assert sorted(ida) == ["ENG001_s1_a_r01.wav", "ENG001_s1_a_r02.wav",
                           "ENG001_s1_a_r03.wav"]


@pytest.mark.parametrize("sessao", [0, "0", "²", "1²"])
def test_sessao_zero_ou_nao_ascii_fica_fora_sem_quebrar(sessao):
    assert A._posicao_no_padrao({"sessao": sessao, "rotulo": "a",
                                 "conjunto": "teste"})["sessao"] == FP


def test_sidecar_sem_pessoa_vira_trava_nomeada(config, tmp_path):
    pasta = tmp_path / "drive_baixado"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z")
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z", freq=350)
    sidecar = pasta / "ENG001" / "sessao_1" / "ENG001_s1_b_r01.json"
    dados = json.loads(sidecar.read_text(encoding="utf-8"))
    del dados["pessoa"]
    sidecar.write_text(json.dumps(dados), encoding="utf-8")

    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)

    por = {l["arquivo"].rsplit("/", 1)[-1]: l for l in linhas}
    assert por["ENG001_s1_a_r01.wav"]["destino"] == "ingerida"
    ruim = por["ENG001_s1_b_r01.wav"]
    assert ruim["destino"] == "reprovada" and ruim["travas"] == ["pessoa declarada"]
    assert "pessoa declarada" in A._TRAVAS_DA_INGESTAO
