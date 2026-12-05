"""Classe 2 pela escuta e marcação manual do começo da fala (campos 06, 08, 17 e 21;
Protocolo, seções 1 e 3). Tudo sintético: senoides num banco temporário.
"""
import datetime
import hashlib
import math
import random

import numpy as np
import pytest

import src.conferencia_humana as ch
from apoio_do_banco import config, popular  # noqa: F401
from src import exportar_acertos, io_store

QUANDO = datetime.datetime(2026, 1, 2, 12, 0, tzinfo=datetime.timezone.utc)
SIM_NAO_NAO = {"tem_fala_do_adolescente": "sim", "tem_voz_de_outra_pessoa": "nao",
               "esta_cortada": "nao"}


def _ficha(**mudancas):
    return dict(SIM_NAO_NAO, **mudancas)


# A ficha e a classe (campos 06 e 21)

def test_sem_fala_do_adolescente_e_classe_2():
    assert ch.classe_pela_escuta(_ficha(tem_fala_do_adolescente="nao")) == (2, ch.MOTIVO_SEM_FALA)


def test_voz_de_outra_pessoa_e_classe_2_mesmo_com_fala_do_adolescente():
    assert ch.classe_pela_escuta(_ficha(tem_voz_de_outra_pessoa="sim")) == (
        2, ch.MOTIVO_DA_OUTRA_VOZ)


def test_fala_cortada_pela_escuta_nao_exclui():
    """Campo 21: a marca de fala cortada da escuta é descritiva; só o programa aplica a
    classe 1."""
    assert ch.classe_pela_escuta(_ficha(esta_cortada="sim")) == (None, "")


@pytest.mark.parametrize("respostas", [
    _ficha(tem_fala_do_adolescente="nao"), _ficha(tem_voz_de_outra_pessoa="sim"),
    _ficha(esta_cortada="sim"), _ficha()])
def test_gravacao_incerta_fica_na_analise_principal(respostas):
    classe, motivo = ch.classe_pela_escuta(respostas, incerta=True)
    assert classe is None and motivo == ch.MOTIVO_DA_INCERTA


def test_a_ficha_tem_tres_itens_fechados_e_a_marca_incerta():
    assert ch.ITENS_DA_FICHA == ("tem_fala_do_adolescente", "tem_voz_de_outra_pessoa",
                                 "esta_cortada")
    with pytest.raises(ValueError, match="três itens"):
        ch.registrar_escuta("x", "pesquisador", dict(_ficha(), qualidade="boa"), QUANDO)
    with pytest.raises(ValueError, match="fora de"):
        ch.registrar_escuta("x", "pesquisador", _ficha(esta_cortada="talvez"), QUANDO)
    with pytest.raises(ValueError, match="incerta"):
        ch.registrar_escuta("x", "pesquisador", _ficha(), QUANDO, incerta="sim")
    r = ch.registrar_escuta("x", "pesquisador", _ficha(), QUANDO, incerta=True)
    assert r["incerta"] is True and r["registrado_em"] == "2026-01-02T12:00:00+00:00"


def test_o_ouvinte_ve_so_o_codigo_e_o_audio():
    registro = {"id": "a.wav", "audio": "/x/a.wav", "frase_pedida": "me_ajuda", "sessao": 5,
                "predicao": "vem_aqui", "acerto": 1, "sti": 12.0}
    visto = ch.apresentar_ao_ouvinte(registro, "semente")
    assert set(visto) == set(ch.CAMPOS_VISIVEIS_AO_OUVINTE) == {"id_cego", "audio"}
    assert "a.wav" not in visto["id_cego"]


# Sorteios de 20% (campo 08; Protocolo, seção 3)

def test_texto_da_semente_e_o_do_protocolo():
    assert ch.texto_da_semente("escuta20", "P007") == "afi-2026|escuta20|P007"
    assert ch.texto_da_semente("onset20", "P007") == "afi-2026|onset20|P007"
    with pytest.raises(ValueError):
        ch.texto_da_semente("outro", "P007")


def test_sorteio_de_vinte_por_cento_refeito_de_forma_independente():
    universo = ["g{:03d}.wav".format(i) for i in range(47)]
    registro = ch.sorteio_de_vinte_por_cento("escuta20", "P007", list(reversed(universo)), QUANDO)
    semente = int.from_bytes(hashlib.sha256(b"afi-2026|escuta20|P007").digest()[:8], "big")
    assert registro["semente_inteira"] == semente
    k = math.ceil(0.20 * 47)
    assert registro["n_universo"] == 47 and registro["n_sorteadas"] == k == 10
    assert registro["sorteadas"] == sorted(random.Random(semente).sample(sorted(universo), k))
    assert registro["sha256_do_universo"] == hashlib.sha256(
        "".join(u + "\n" for u in sorted(universo)).encode("utf-8")).hexdigest()
    assert registro["sorteado_em"] == "2026-01-02T12:00:00+00:00"
    # a segunda escuta e a marcação manual têm sementes diferentes
    outro = ch.sorteio_de_vinte_por_cento("onset20", "P007", universo, QUANDO)
    assert outro["semente_inteira"] != semente


def test_sorteio_recusa_identificador_repetido_e_arredonda_para_cima():
    with pytest.raises(ValueError, match="repetidos"):
        ch.sorteio_de_vinte_por_cento("escuta20", "P001", ["a", "a"], QUANDO)
    assert [ch.tamanho_da_amostra(n) for n in (0, 1, 5, 6, 264)] == [0, 1, 1, 2, 53]


# Concordância (campo 06)

def _fichas(ouvinte, respostas_por_codigo):
    return [ch.registrar_escuta(c, ouvinte, r, QUANDO) for c, r in respostas_por_codigo.items()]


def test_kappa_nao_calculavel_quando_o_item_nao_varia():
    a = _fichas("pesquisador", {"c1": _ficha(), "c2": _ficha(esta_cortada="sim"), "c3": _ficha()})
    b = _fichas("segunda_ouvinte", {"c1": _ficha(), "c2": _ficha(), "c3": _ficha()})
    c = ch.concordancia_da_escuta(a, b)
    fala = c["por_item"]["tem_fala_do_adolescente"]
    assert fala["proporcao"] == 1.0 and fala["kappa_de_cohen"] is None
    assert fala["kappa_calculavel"] is False
    cortada = c["por_item"]["esta_cortada"]
    assert cortada["proporcao"] == pytest.approx(2 / 3)


def test_kappa_de_cohen_bate_com_a_conta_a_mao():
    """Campo 06: kappa de Cohen, com o acaso esperado pelas marginais dos dois ouvintes. As
    marginais são desiguais (8 "sim" e 2 "não" contra 6 e 4), para que o acaso calculado só
    com as de um ouvinte dê outro número: po = 8/10, pe = 0,8 × 0,6 + 0,2 × 0,4 = 0,56,
    kappa = 0,24 / 0,44 = 6/11 (com as marginais só do primeiro, 0,375)."""
    primeiro = ["sim"] * 8 + ["nao"] * 2
    segundo = ["sim"] * 6 + ["nao"] * 4
    a = _fichas("pesquisador", {"c%d" % i: _ficha(esta_cortada=v)
                                 for i, v in enumerate(primeiro)})
    b = _fichas("segunda_ouvinte", {"c%d" % i: _ficha(esta_cortada=v)
                                     for i, v in enumerate(segundo)})
    item = ch.concordancia_da_escuta(a, b)["por_item"]["esta_cortada"]
    assert item["proporcao"] == pytest.approx(0.8)
    assert item["kappa_de_cohen"] == pytest.approx(6 / 11)
    # e um caso com o primeiro ouvinte em 2 e 2 (1 e 3 no segundo)
    a = _fichas("pesquisador", {"c%d" % i: _ficha(esta_cortada=v)
                                 for i, v in enumerate(["sim", "sim", "nao", "nao"])})
    b = _fichas("segunda_ouvinte", {"c%d" % i: _ficha(esta_cortada=v)
                                     for i, v in enumerate(["sim", "nao", "nao", "nao"])})
    item = ch.concordancia_da_escuta(a, b)["por_item"]["esta_cortada"]
    po, pe = 3 / 4, (2 / 4) * (1 / 4) + (2 / 4) * (3 / 4)
    assert item["proporcao"] == po
    assert item["kappa_de_cohen"] == pytest.approx((po - pe) / (1 - pe))


def test_item_que_varia_com_concordancia_total_tem_kappa_um():
    """Campo 06: o kappa só é não calculável quando o item não varia nas gravações sorteadas.
    Com o item variando e os dois ouvintes de acordo em todas, o kappa é 1,0."""
    respostas = ["sim", "nao", "sim", "nao"]
    a = _fichas("pesquisador", {"c%d" % i: _ficha(esta_cortada=v)
                                 for i, v in enumerate(respostas)})
    b = _fichas("segunda_ouvinte", {"c%d" % i: _ficha(esta_cortada=v)
                                     for i, v in enumerate(respostas)})
    item = ch.concordancia_da_escuta(a, b)["por_item"]["esta_cortada"]
    assert item["proporcao"] == 1.0
    assert item["kappa_calculavel"] is True
    assert item["kappa_de_cohen"] == pytest.approx(1.0)


# Começo da fala (campo 17)

def test_discordancia_do_inicio_mediana_percentis_e_extremos():
    manual = {"a": 100.0, "b": 220.0, "c": 300.0, "d": 90.0}
    automatico = {"a": 110.0, "b": 200.0, "c": 240.0, "d": 90.0}
    d = ch.discordancia_do_inicio(manual, automatico)
    assert d["por_gravacao_ms"] == {"a": 10.0, "b": 20.0, "c": 60.0, "d": 0.0}
    assert d["mediana_ms"] == 15.0 and d["maximo_ms"] == 60.0
    assert d["casos_extremos"][0] == {"id_cego": "c", "diferenca_ms": 60.0}
    assert set(d["percentis_ms"]) == {"10", "25", "75", "90"}


def test_a_marcacao_manual_so_descreve_a_concordancia():
    """Campo 17: a conferência manual descreve a concordância e não muda o critério; a regra
    que trocava para a marcação manual de todas as gravações saiu."""
    assert not hasattr(ch, "regra_do_limite")


# A escuta no banco: o resultado do participante depende dela (Protocolo, seção 1)

PLANO = {"grave": ["treino", "treino", "consistencia", "teste"],
         "media": ["treino", "treino", "consistencia", "teste"],
         "aguda": ["treino", "treino", "consistencia", "teste"]}


@pytest.fixture()
def banco(config):  # noqa: F811
    config["escuta"] = {"exigir": True}
    popular(config, "P001", plano=PLANO, grupo="afi")
    return config


def _ouvir_todas(cfg, pessoa="P001", especiais=None):
    """O pesquisador ouve todas; `especiais` = {posição: (respostas, incerta)}."""
    itens = ch.preparar_escuta(cfg, pessoa, QUANDO)
    for i, item in enumerate(itens):
        respostas, incerta = (especiais or {}).get(i, (_ficha(), False))
        ch.registrar_escuta_do_participante(cfg, pessoa, item["id_cego"], "pesquisador",
                                            respostas, QUANDO, incerta=incerta)
    return itens


def _arquivo(cfg, pessoa, item):
    return ch._mapa(cfg, pessoa)[item["id_cego"]]


def test_sem_as_fichas_o_banco_do_participante_nao_e_lido(banco):
    with pytest.raises(ch.EscutaIncompleta):
        io_store.carregar_banco_de_sinais(banco, ["P001"])
    itens = ch.preparar_escuta(banco, "P001", QUANDO)
    ch.registrar_escuta_do_participante(banco, "P001", itens[0]["id_cego"], "pesquisador",
                                        _ficha(), QUANDO)
    with pytest.raises(ch.EscutaIncompleta, match="11 gravação"):
        io_store.carregar_banco_de_sinais(banco, ["P001"])


def test_o_resultado_do_participante_espera_o_sorteio_da_segunda_escuta(banco):
    # Campo 08: os 20 % da segunda escuta saem depois da escuta do pesquisador e antes de
    # qualquer resultado sobre o participante.
    _ouvir_todas(banco)
    with pytest.raises(ch.EscutaIncompleta, match="sorteio de 20 % da segunda escuta"):
        io_store.carregar_banco_de_sinais(banco, ["P001"])
    ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    dados = io_store.carregar_banco_de_sinais(banco, ["P001"])["P001"]
    assert dados["escuta"]["aplicada"] is True
    assert dados["escuta"]["sorteio"]["n_sorteadas"] == 3


def test_o_indice_do_participante_espera_o_sorteio_da_marcacao_do_comeco(banco):
    # Campo 08: os 20 % da marcação manual saem antes de qualquer cálculo do índice.
    _ouvir_todas(banco)
    ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    with pytest.raises(ch.EscutaIncompleta, match="marcação manual"):
        exportar_acertos.sti_do_banco(banco, ["P001"])
    ch.sortear_marcacao_do_inicio(banco, "P001", QUANDO)
    sti, ausente = exportar_acertos.sti_do_banco(banco, ["P001"])
    assert set(sti) | set(ausente) == {"P001"}


def test_o_indice_das_gravacoes_de_engenharia_nao_espera_sorteio(config):  # noqa: F811
    config["escuta"] = {"exigir": True}
    popular(config, "ENG001", plano=PLANO, grupo="engenharia")
    sti, ausente = exportar_acertos.sti_do_banco(config, ["ENG001"])
    assert set(sti) | set(ausente) == {"ENG001"}


def test_as_gravacoes_de_engenharia_nao_passam_pela_escuta(config):  # noqa: F811
    config["escuta"] = {"exigir": True}
    popular(config, "ENG001", plano=PLANO, grupo="engenharia")
    dados = io_store.carregar_banco_de_sinais(config, ["ENG001"])["ENG001"]
    assert dados["escuta"]["aplicada"] is False
    assert dados["escuta"]["motivo"] == ch.MOTIVO_ENGENHARIA


def test_a_classe_2_sai_do_banco_e_as_marcas_descritivas_ficam(banco):
    itens = _ouvir_todas(banco, especiais={
        0: (_ficha(tem_voz_de_outra_pessoa="sim"), False),
        1: (_ficha(tem_fala_do_adolescente="nao"), False),
        2: (_ficha(esta_cortada="sim"), False),
        3: (_ficha(tem_voz_de_outra_pessoa="sim"), True),
    })
    nome = [_arquivo(banco, "P001", i) for i in itens]
    ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    dados = io_store.carregar_banco_de_sinais(banco, ["P001"])["P001"]
    fora = {e["arquivo"]: e for e in dados["gravacoes_excluidas"]}
    assert set(fora) == {nome[0], nome[1]}
    assert fora[nome[0]]["classe"] == 2 and fora[nome[0]]["motivo"] == ch.MOTIVO_DA_OUTRA_VOZ
    assert fora[nome[1]]["classe"] == 2 and fora[nome[1]]["motivo"] == ch.MOTIVO_SEM_FALA
    assert len(dados["sinais"]) == 10
    escuta = dados["escuta"]
    assert escuta["aplicada"] is True
    assert escuta["exclusoes_por_voz_de_outra_pessoa"] == 1
    # campo 21: o número por voz de outra pessoa, separado do sem fala, no relato da escuta e
    # no registro do lote; o fluxo separa a classe 2 da classe 1
    assert ch.decisoes_da_escuta(banco, "P001")["exclusoes_por_voz_de_outra_pessoa"] == 1
    from src import avaliacao_estudo as AE
    registro = {"gravacoes_excluidas": dados["gravacoes_excluidas"],
                "gravacoes_reprovadas_na_ingestao": []}
    assert AE._exclusoes_por_voz_de_outra_pessoa(registro) == 1
    fluxo = AE._fluxo_de_gravacoes(banco, "P001", registro, usadas=set(dados["arquivos"]))
    assert sum(c["excluidas_na_leitura_classe_2"] for c in fluxo) == 2
    assert sum(c["excluidas_na_leitura_classe_1"] for c in fluxo) == 0
    assert all(c["excluidas_na_leitura"] == c["excluidas_na_leitura_classe_1"]
               + c["excluidas_na_leitura_classe_2"] for c in fluxo)
    assert escuta["fala_cortada_pela_escuta"] == [nome[2]]
    assert escuta["incertas"] == [nome[3]]
    # as duas marcas que a tabela de sensibilidades lê
    marcas, motivo = exportar_acertos.marcas_da_escuta(banco, ["P001"])
    assert motivo == ""
    assert marcas["P001"][nome[2]] == {"fala_cortada": True, "incerta": False}
    assert marcas["P001"][nome[3]] == {"fala_cortada": False, "incerta": True}


def test_a_contagem_por_voz_de_outra_pessoa_separa_do_sem_fala(banco):
    """Campo 21: o número de exclusões por voz de outra pessoa, por participante. Duas por
    outra voz e uma sem fala: a contagem é 2, no relato da escuta, na leitura do banco e no
    registro do lote."""
    _ouvir_todas(banco, especiais={
        0: (_ficha(tem_voz_de_outra_pessoa="sim"), False),
        1: (_ficha(tem_voz_de_outra_pessoa="sim"), False),
        2: (_ficha(tem_fala_do_adolescente="nao"), False),
    })
    ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    assert ch.decisoes_da_escuta(banco, "P001")["exclusoes_por_voz_de_outra_pessoa"] == 2
    dados = io_store.carregar_banco_de_sinais(banco, ["P001"])["P001"]
    assert dados["escuta"]["exclusoes_por_voz_de_outra_pessoa"] == 2
    from src import avaliacao_estudo as AE
    registro = {"gravacoes_excluidas": dados["gravacoes_excluidas"],
                "gravacoes_reprovadas_na_ingestao": []}
    assert AE._exclusoes_por_voz_de_outra_pessoa(registro) == 2
    fluxo = AE._fluxo_de_gravacoes(banco, "P001", registro, usadas=set(dados["arquivos"]))
    assert sum(c["excluidas_na_leitura_classe_2"] for c in fluxo) == 3


def test_o_sorteio_da_segunda_escuta_espera_a_escuta_de_todas_e_nao_e_refeito(banco):
    itens = ch.preparar_escuta(banco, "P001", QUANDO)
    with pytest.raises(ch.EscutaIncompleta):
        ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    for item in itens:
        ch.registrar_escuta_do_participante(banco, "P001", item["id_cego"], "pesquisador",
                                            _ficha(), QUANDO)
    registro = ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    assert registro["n_universo"] == 12 and registro["n_sorteadas"] == 3
    assert registro["semente_texto"] == "afi-2026|escuta20|P001"
    with pytest.raises(ValueError, match="não é refeito"):
        ch.sortear_segunda_escuta(banco, "P001", QUANDO)


def test_a_segunda_ouvinte_ouve_as_sorteadas_e_toda_incerta(banco):
    itens = ch.preparar_escuta(banco, "P001", QUANDO)
    nome = {i["id_cego"]: _arquivo(banco, "P001", i) for i in itens}
    previsto = ch.sorteio_de_vinte_por_cento("escuta20", "P001", sorted(nome.values()), QUANDO)
    fora_do_sorteio = [c for c, a in sorted(nome.items()) if a not in previsto["sorteadas"]]
    incerta, comum = fora_do_sorteio[0], fora_do_sorteio[1]
    for codigo in nome:
        ch.registrar_escuta_do_participante(banco, "P001", codigo, "pesquisador", _ficha(),
                                            QUANDO, incerta=(codigo == incerta))
    ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    sorteadas, incertas = ch.gravacoes_da_segunda_escuta(banco, "P001")
    assert sorteadas == previsto["sorteadas"] and incertas == [nome[incerta]]
    recebe = {i["id_cego"] for i in ch.apresentar_para_escuta(banco, "P001", "segunda_ouvinte")}
    assert recebe == {c for c, a in nome.items() if a in sorteadas} | {incerta}
    with pytest.raises(ValueError, match="sorteadas ou"):
        ch.registrar_escuta_do_participante(banco, "P001", comum, "segunda_ouvinte", _ficha(),
                                            QUANDO)
    # a segunda ouvinte discorda numa sorteada e na incerta
    for codigo in sorted(recebe):
        ch.registrar_escuta_do_participante(
            banco, "P001", codigo, "segunda_ouvinte",
            _ficha(esta_cortada="sim") if codigo in (incerta, sorted(recebe - {incerta})[0])
            else _ficha(), QUANDO)
    d = ch.decisoes_da_escuta(banco, "P001")
    # a concordância é só das sorteadas; a incerta fora do sorteio é relatada à parte
    assert d["concordancia_nas_sorteadas"]["n"] == 3
    assert d["concordancia_nas_sorteadas"]["por_item"]["esta_cortada"]["proporcao"] == (
        pytest.approx(2 / 3))
    assert d["incertas_fora_do_sorteio"] == {"arquivos": [nome[incerta]],
                                             "com_segunda_escuta": 1}
    assert sorted(x["sorteada"] for x in d["discordancias"]) == [False, True]
    # a segunda escuta não muda a classificação
    assert all(v["classe"] is None for v in d["por_arquivo"].values())


def test_ficha_nao_e_reescrita(banco):
    itens = _ouvir_todas(banco)
    with pytest.raises(ValueError, match="nada foi reescrito"):
        ch.registrar_escuta_do_participante(banco, "P001", itens[0]["id_cego"], "pesquisador",
                                            _ficha(tem_fala_do_adolescente="nao"), QUANDO)


def test_o_sorteio_da_marcacao_manual_e_das_gravacoes_de_consistencia(banco):
    ch.preparar_escuta(banco, "P001", QUANDO)
    registro = ch.sortear_marcacao_do_inicio(banco, "P001", QUANDO)
    consistencia = sorted(e["caminho"].name for e in io_store.listar_exemplos(banco, "P001")
                          if e["sessao"] in ch.SESSOES_DE_CONSISTENCIA)
    assert registro["semente_texto"] == "afi-2026|onset20|P001"
    assert registro["n_universo"] == len(consistencia)
    assert set(registro["sorteadas"]) <= set(consistencia)
    assert registro["n_sorteadas"] == math.ceil(0.20 * len(consistencia))
    with pytest.raises(ValueError, match="não é refeito"):
        ch.sortear_marcacao_do_inicio(banco, "P001", QUANDO)


def test_universo_da_escuta_e_dos_sorteios_e_o_que_passa_pela_classe_1(banco):
    """Campo 06 e Protocolo, seção 3: o universo da escuta e dos dois sorteios de 20 % são as
    gravações guardadas depois da classe 1. Uma gravação de teste (sessão 3) é regravada
    saturada e o limiar registrado de saturação (0,1 %) volta ao config: ela não entra no mapa,
    nem no universo da segunda escuta, nem no da marcação manual."""
    import soundfile as sf
    from src.config import carregar_config
    exemplos = sorted(io_store.listar_exemplos(banco, "P001"), key=lambda e: e["caminho"].name)
    saturada = next(e for e in exemplos if e["sessao"] in ch.SESSOES_DE_CONSISTENCIA)
    sinal, taxa = sf.read(saturada["caminho"], dtype="float32")
    sf.write(saturada["caminho"], np.clip(4.0 * sinal, -1.0, 1.0), taxa, subtype="PCM_16")
    registrado = carregar_config()["audio"]["criterios_da_classe_1"]["saturacao"]
    banco["audio"]["criterios_da_classe_1"]["saturacao"] = registrado
    nome = saturada["caminho"].name
    todas = [e["caminho"].name for e in exemplos]
    de_consistencia = [e["caminho"].name for e in exemplos
                       if e["sessao"] in ch.SESSOES_DE_CONSISTENCIA]

    itens = _ouvir_todas(banco)
    assert nome not in ch._mapa(banco, "P001").values()
    assert len(itens) == len(todas) - 1
    escuta = ch.sortear_segunda_escuta(banco, "P001", QUANDO)
    assert escuta["n_universo"] == len(todas) - 1
    assert nome not in escuta["sorteadas"]
    assert escuta == ch.sorteio_de_vinte_por_cento(
        "escuta20", "P001", sorted(set(todas) - {nome}), QUANDO)
    inicio = ch.sortear_marcacao_do_inicio(banco, "P001", QUANDO)
    assert inicio["n_universo"] == len(de_consistencia) - 1
    assert inicio == ch.sorteio_de_vinte_por_cento(
        "onset20", "P001", sorted(set(de_consistencia) - {nome}), QUANDO)


def test_a_escuta_nao_abre_para_quem_ja_tem_resultado(banco):
    (io_store.pasta_store(banco) / "modelos" / "P001").mkdir(parents=True)
    with pytest.raises(ValueError, match="já existe modelo treinado"):
        ch.preparar_escuta(banco, "P001", QUANDO)


def test_escuta_dispensada_so_pelo_config_e_declarada(config):  # noqa: F811
    config["escuta"] = {"exigir": False}
    popular(config, "P001", plano=PLANO, grupo="afi")
    dados = io_store.carregar_banco_de_sinais(config, ["P001"])["P001"]
    assert dados["escuta"]["aplicada"] is False
    assert dados["escuta"]["motivo"] == ch.MOTIVO_DISPENSADA
    assert ch.escuta_exigida({}) is True and ch.escuta_exigida({"escuta": {}}) is True
