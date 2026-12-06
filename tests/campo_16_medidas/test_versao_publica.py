"""Campo 16: "No characterization data are linked to an adolescent in public reports". A versão
pública de `results/` é uma lista fechada (docs/data_policy.md), e nada nela põe local, quem
acompanha, aparelho, sistema ou ajuda por sessão ao lado de um código. Dados sintéticos.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src import registro_das_sessoes, versao_publica as V
from src import medidas_da_pagina

RAIZ = Path(__file__).resolve().parents[2]


def _csv(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(colunas))
        w.writeheader()
        w.writerows(linhas)


@pytest.fixture()
def avaliacao(tmp_path):
    """Uma pasta de avaliação com as colunas internas (caracterização incluída) e um JSON."""
    pasta = tmp_path / "avaliacao"
    pasta.mkdir()
    _csv(pasta / "sessoes_por_participante.csv", registro_das_sessoes.COLUNAS_DAS_SESSOES,
         [dict({c: "" for c in registro_das_sessoes.COLUNAS_DAS_SESSOES}, pessoa="P001",
               sessao=1, dispositivo="moto g84", ambiente="quarto", posicao="apoiado",
               local="consultorio", acompanhante="fonoaudiologa", algo_diferente="sim",
               mudou_aparelho_ou_comodo_desde_a_sessao_1="nao")])
    _csv(pasta / "medidas_da_pagina.csv", medidas_da_pagina.COLUNAS,
         [dict({c: "1" for c in medidas_da_pagina.COLUNAS}, pessoa="P001", motivo="")])
    _csv(pasta / "sistema_do_aparelho_por_gravacao.csv",
         ("pessoa", "gravacao", "fabricante", "modelo"),
         [{"pessoa": "P001", "gravacao": "g", "fabricante": "motorola", "modelo": "g84"}])
    _csv(pasta / "fala_cortada_nas_sessoes_3_a_6.csv",
         registro_das_sessoes.COLUNAS_DA_FALA_CORTADA,
         [{"pessoa": "P001", "sessao": 3, "frase": "a", "gravacoes_recebidas": 2,
           "reprovadas_por_fala_cortada": 1}])
    figura = tmp_path / "r_inteligibilidade_sem_cor.png"
    figura.write_bytes(b"\x89PNG\r\n")
    (tmp_path / "r_inteligibilidade.png").write_bytes(b"\x89PNG\r\n")
    resultado = {
        "h1a": {"ganho_por_participante": {"P001": 0.2, "P002": 0.1}},
        "medidas_da_pagina": {"disponivel": True, "por_participante": {
            "P001": {"fracao_de_posicoes_de_treino_regravadas": 0.1, "sessoes_com_ajuda": 2,
                     "sessoes_sem_ajuda": 4, "sessoes_sem_resposta_da_ajuda": 0,
                     "ganho_contra_o_generico": 0.2},
            "P002": {"fracao_de_posicoes_de_treino_regravadas": 0.0, "sessoes_com_ajuda": 1,
                     "sessoes_sem_ajuda": 5, "sessoes_sem_resposta_da_ajuda": 0,
                     "ganho_contra_o_generico": 0.1}}},
        "inteligibilidade_e_ganho": {"disponivel": True,
                                     "figura": str(tmp_path / "r_inteligibilidade.png"),
                                     "figura_publica": str(figura)},
        "servico_plataforma_e_local": {"servico": {"registrado": False}}}
    (tmp_path / "r.json").write_text(json.dumps(resultado), encoding="utf-8")
    return pasta, tmp_path / "r.json"


def test_a_versao_publica_e_a_lista_fechada_sem_caracterizacao(avaliacao, tmp_path):
    pasta, resultado = avaliacao
    gravados = V.gravar_versao_publica(pasta, resultado, tmp_path / "publico")
    assert sorted(gravados) == sorted(V.ARQUIVOS_PUBLICOS)
    publico = tmp_path / "publico"
    assert sorted(p.name for p in publico.iterdir()) == sorted(V.ARQUIVOS_PUBLICOS)
    for nome in V.COLUNAS_PUBLICAS:
        with open(publico / nome, encoding="utf-8", newline="") as f:
            colunas = csv.DictReader(f).fieldnames
        assert not set(colunas) & V.CARACTERIZACAO, nome
    j = json.loads((publico / V.JSON_PUBLICO).read_text(encoding="utf-8"))
    por = j["medidas_da_pagina"]["por_participante"]
    assert all(not set(v) & set(V.AJUDA) for v in por.values())
    assert j["medidas_da_pagina"]["ajuda_somada_no_grupo"]["sessoes_com_ajuda"] == 3
    assert "figura" not in j["inteligibilidade_e_ganho"]
    assert j["inteligibilidade_e_ganho"]["figura_publica"] == V.FIGURA_PUBLICA
    texto = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in publico.iterdir())
    for proibido in ("consultorio", "fonoaudiologa", "moto g84", "motorola"):
        assert proibido not in texto


@pytest.mark.parametrize("coluna", ["local", "acompanhante", "dispositivo", "fabricante",
                                    "modelo", "sessoes_com_ajuda", "algo_diferente"])
def test_a_conferencia_recusa_coluna_de_caracterizacao(tmp_path, coluna):
    pasta = tmp_path / "publico"
    pasta.mkdir()
    colunas = list(V.COLUNAS_PUBLICAS["sessoes_por_participante.csv"]) + [coluna]
    _csv(pasta / "sessoes_por_participante.csv", colunas, [{"pessoa": "P001", coluna: "x"}])
    with pytest.raises(V.NaoPublicavel):
        V.conferir_publico(pasta)


def test_a_conferencia_recusa_arquivo_fora_da_lista(tmp_path):
    pasta = tmp_path / "publico"
    pasta.mkdir()
    (pasta / "acertos.csv").write_text("pessoa\nP001\n", encoding="utf-8")
    with pytest.raises(V.NaoPublicavel, match="lista dos arquivos públicos"):
        V.conferir_publico(pasta)


def test_a_conferencia_recusa_caracterizacao_ao_lado_de_codigo_no_json(tmp_path):
    pasta = tmp_path / "publico"
    pasta.mkdir()
    (pasta / V.JSON_PUBLICO).write_text(json.dumps(
        {"x": {"P001": {"ganho": 0.1, "local": "casa"}},
         "y": [{"pessoa": "P002", "sistema": "ios"}]}), encoding="utf-8")
    with pytest.raises(V.NaoPublicavel) as e:
        V.conferir_publico(pasta)
    assert "$.x.P001.local" in str(e.value) and "$.y[0].sistema" in str(e.value)
    # agregados por categoria, sem código, passam
    (pasta / V.JSON_PUBLICO).write_text(json.dumps(
        {"servico_plataforma_e_local": {"servico": {"registrado": False},
                                        "sistema_do_aparelho": {"por_categoria": {
                                            "afi": {"ios": {"n": 4}, "android": {"n": 5},
                                                    "misto": {"suprimida": True},
                                                    "indeterminado": {"suprimida": True}}}}}}),
        encoding="utf-8")
    assert V.conferir_publico(pasta) is True


def test_a_linha_de_comando(avaliacao, tmp_path):
    pasta, resultado = avaliacao
    r = subprocess.run([sys.executable, str(RAIZ / "scripts" / "versao_publica.py"), str(pasta),
                        str(resultado), str(tmp_path / "pub")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, str(RAIZ / "scripts" / "versao_publica.py"), str(pasta),
                        str(resultado), str(tmp_path / "pub")], capture_output=True, text=True)
    assert r.returncode == 3 and "Erro" in r.stderr     # destino já existe


def test_a_analise_grava_a_figura_publica_sem_cor_por_sistema(tmp_path, monkeypatch):
    """A figura do item 13 sai em duas versões: a interna, com a cor pelo sistema do aparelho, e
    a pública, sem ela (`sistemas=None`)."""
    from types import SimpleNamespace

    from apoio_do_programa import carregar
    A = carregar("analise_do_estudo")
    principal = sys.modules["estudo.principal"]
    chamadas = []
    monkeypatch.setattr(principal, "inteligibilidade_e_ganho",
                        lambda *a, **k: {"disponivel": True})
    monkeypatch.setattr(principal, "sistema_do_aparelho_por_participante",
                        lambda *a, **k: {"P001": "ios"})
    monkeypatch.setattr(principal, "figura_inteligibilidade_e_ganho",
                        lambda bloco, caminho, sistemas=None: chamadas.append(
                            (Path(caminho).name, sistemas)) or caminho)
    resultado = {}
    a = SimpleNamespace(dados=str(tmp_path), saida=str(tmp_path / "r.json"), modo="x")
    figuras = A._inteligibilidade_com_figura(resultado, a, {}, [], {})
    assert chamadas == []           # o cálculo não grava nada
    resultado["procedencia"] = {"programa": {"sha256_do_conjunto": "0" * 64}}
    principal._gravar(resultado, a, "1" * 64, figuras)
    assert chamadas == [("r_inteligibilidade.png", {"P001": "ios"}),
                        ("r_inteligibilidade_sem_cor.png", None)]
    assert resultado["inteligibilidade_e_ganho"]["figura_publica"].endswith("_sem_cor.png")
    gravado = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert gravado["inteligibilidade_e_ganho"]["figura"] == str(tmp_path / "r_inteligibilidade.png")


# A conferência é uma lista positiva: código de participante só sob as chaves permitidas.

@pytest.mark.parametrize("json_publico, onde", [
    ({"item14": {"sistema_do_aparelho": {"P001": "ios"}}}, "sistema_do_aparelho"),
    ({"locais": {"P001": "clinica"}}, "locais"),
    ({"ics": {"P001": 3.2}}, "ics"),
    ({"x": [{"participante": "P001", "local": "casa"}]}, "$.x[0].local"),
    ({"local": {"consultorio": ["P004", "P005", "P006"]}}, "lista de códigos"),
    ({"x": [{"participante": "P004", "local": "consultorio"}]}, "$.x[0].local"),
    ({"P004": {"servico_pseudonimizado": "s1", "aparelho": "a14"}}, "mapa código"),
    ({"ganho_por_participante": {"P004": {"aparelho": "a14"}}}, "P004.aparelho"),
    ({"por_participante": {"P004": {"ganho": {"detalhe": {"local": "casa"}}}}},
     "detalhe.local"),
    ({"h1a": {"por_categoria": [{"codigo": "P004", "ganho": 0.1}]}}, "$.h1a.por_categoria[0].codigo"),
    ({"servico_plataforma_e_local": {"entradas": {"sessoes_por_participante.csv": {
        "sha256": "a" * 64}}}}, "SHA-256 de arquivo interno"),
])
def test_a_conferencia_recusa_o_que_a_lista_positiva_nao_permite(tmp_path, json_publico, onde):
    pasta = tmp_path / "publico"
    pasta.mkdir()
    (pasta / V.JSON_PUBLICO).write_text(json.dumps(json_publico), encoding="utf-8")
    with pytest.raises(V.NaoPublicavel) as e:
        V.conferir_publico(pasta)
    assert onde in str(e.value)


@pytest.mark.parametrize("chave", sorted(V.CARACTERIZACAO))
def test_cada_chave_de_caracterizacao_e_recusada_no_bloco_de_participante(tmp_path, chave):
    """Inclusive as que a lista positiva já não aceitaria: cada nome de `CARACTERIZACAO` é
    recusado num bloco de participante permitido e numa linha com código."""
    assert chave not in V.CHAVES_DO_BLOCO_DE_PARTICIPANTE
    assert chave not in V.CHAVES_DA_LINHA_DE_PARTICIPANTE
    achados = V.caracterizacao_ao_lado_de_codigo(
        {"por_participante": {"P001": {"ganho": {chave: 1}}}})
    assert "$.por_participante.P001.ganho.{}".format(chave) in achados
    achados = V.caracterizacao_ao_lado_de_codigo({"l": [{"pessoa": "P001", chave: 1}]})
    assert "$.l[0].{}".format(chave) in achados


def test_a_lista_de_caracterizacao_cobre_o_campo_16():
    for chave in ("local", "acompanhante", "dispositivo", "dispositivo_impressao", "ambiente",
                  "posicao", "fabricante", "modelo", "marca", "sistema", "navegador",
                  "algo_diferente", "servico", "sessoes_com_ajuda", "ajuda_alem_do_modelo",
                  "idade", "sexo", "ics_media"):
        assert chave in V.CARACTERIZACAO, chave


def test_o_hash_dos_arquivos_internos_de_caracterizacao_nao_sai(avaliacao, tmp_path):
    pasta, resultado = avaliacao
    j = json.loads(resultado.read_text(encoding="utf-8"))
    j["procedencia"] = {"entradas": {
        "acertos.csv": {"sha256": "b" * 64, "bytes": 10},
        "sessoes_por_participante.csv": {"sha256": "a" * 64, "bytes": 10},
        "ics.csv": {"sha256": "c" * 64, "bytes": 10}}}
    j["servico_plataforma_e_local"]["sistema_do_aparelho"] = {"entradas": {
        "sistema_do_aparelho_por_gravacao.csv": {"sha256": "d" * 64}}}
    resultado.write_text(json.dumps(j), encoding="utf-8")
    V.gravar_versao_publica(pasta, resultado, tmp_path / "publico")
    texto = (tmp_path / "publico" / V.JSON_PUBLICO).read_text(encoding="utf-8")
    assert "b" * 64 in texto       # o acertos.csv não é caracterização
    for c in "acd":
        assert c * 64 not in texto


def _ics_no_publico(avaliacao, tmp_path, bloco):
    pasta, resultado = avaliacao
    j = json.loads(resultado.read_text(encoding="utf-8"))
    j["escala_de_inteligibilidade_em_contexto"] = bloco
    resultado.write_text(json.dumps(j), encoding="utf-8")
    V.gravar_versao_publica(pasta, resultado, tmp_path / "publico")
    publico = json.loads((tmp_path / "publico" / V.JSON_PUBLICO).read_text(encoding="utf-8"))
    return publico["escala_de_inteligibilidade_em_contexto"]


@pytest.mark.parametrize("n", [1, 2])
def test_a_media_da_ics_de_menos_de_tres_respostas_nao_sai(avaliacao, tmp_path, n):
    """Campo 16: a escala é relatada em agregado. A média de uma ou duas respostas é o valor de
    um participante, ou quase; o n continua público."""
    interno = {"disponivel": True, "por_grupo": {"afi": {"n": n, "media": 2.6667}},
               "fora_do_grupo_com_afi": 0}
    publico = _ics_no_publico(avaliacao, tmp_path, interno)
    resumo = publico["por_grupo"]["afi"]
    assert resumo["n"] == n and resumo["media"] is None
    assert str(V.MINIMO_DA_MEDIA_DA_ICS) in resumo["motivo"]
    assert "2.6667" not in (tmp_path / "publico" / V.JSON_PUBLICO).read_text(encoding="utf-8")
    # o resultado interno fica como a análise gravou
    assert json.loads(avaliacao[1].read_text(encoding="utf-8"))[
        "escala_de_inteligibilidade_em_contexto"] == interno


@pytest.mark.parametrize("bloco", [
    {"disponivel": True, "por_grupo": {"afi": {"n": 3, "media": 3.25}},
     "fora_do_grupo_com_afi": 0},
    {"disponivel": True, "por_grupo": {"afi": {"n": 12, "media": 3.25}},
     "fora_do_grupo_com_afi": 1},
    {"disponivel": True, "por_grupo": {"afi": {"n": 0, "media": None}},
     "fora_do_grupo_com_afi": 0},
    {"disponivel": False, "motivo": "ics.csv ausente"},
])
def test_a_media_da_ics_de_tres_ou_mais_sai_como_esta(avaliacao, tmp_path, bloco):
    assert V.MINIMO_DA_MEDIA_DA_ICS == 3
    assert _ics_no_publico(avaliacao, tmp_path, bloco) == bloco


def test_a_saida_da_analise_sintetica_passa_inteira(tmp_path):
    """A lista positiva aceita o JSON que a análise grava (dados sintéticos com os insumos da
    avaliação): a conferência não recusa o que é legítimo."""
    import os

    from insumos_da_avaliacao import gravar_insumos
    dados = tmp_path / "dados"
    dados.mkdir()
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(dados), "--cenario", "generico_forte"], check=True,
                   capture_output=True, timeout=300)
    gravar_insumos(dados)
    r = subprocess.run([sys.executable, str(RAIZ / "analise" / "analise_do_estudo.py"),
                        str(dados), str(tmp_path / "r.json"), "--modo", "em_verificacao"],
                       capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=str(RAIZ)))
    assert r.returncode == 0, r.stderr[-800:]
    gravados = V.gravar_versao_publica(dados, tmp_path / "r.json", tmp_path / "publico")
    assert V.JSON_PUBLICO in gravados
    j = json.loads((tmp_path / "publico" / V.JSON_PUBLICO).read_text(encoding="utf-8"))
    assert j["h1a"]["ganho_por_participante"]


# Campo 23, item 14: em cada categoria, só o número de participantes ou a marca, com a supressão
# complementar.

def _item_14(resumo):
    return {"servico_plataforma_e_local": {
        "servico": {"registrado": True, "por_categoria": {"afi": {
            "S1": resumo, "S2": {"n": 3}, "S3": {"suprimida": True},
            "S4": {"suprimida": True}}}},
        "sistema_do_aparelho": {"disponivel": False},
        "local_das_sessoes": {"registrado": False}}}


SISTEMA_VALIDO = {"ios": {"n": 4}, "android": {"n": 5}, "misto": {"suprimida": True},
                  "indeterminado": {"suprimida": True}}
LOCAL_VALIDO = {"casa": {"n": 4}, "consultorio": {"suprimida": True},
                "casa_e_consultorio": {"suprimida": True}}


@pytest.mark.parametrize("resumo", [
    {"n": 4, "media": 0.12},
    {"n": 4, "mediana": 0.1},
    {"n": 4, "ganho_contra_o_generico": {"n": 4, "media": 0.12}},
    {"n": 4.0},
    {"n": True},
    {"n": 4, "participantes": 4},
    [4],
    {"n": 2},
    {"n": 4, "suprimida": True},
    {"suprimida": 0.137},
    {"suprimida": False},
    {"menos_de_3": True},
    {},
])
def test_a_conferencia_recusa_no_item_14_qualquer_valor_alem_do_n(tmp_path, resumo):
    pasta = tmp_path / "publico"
    pasta.mkdir()
    (pasta / V.JSON_PUBLICO).write_text(json.dumps(_item_14(resumo)), encoding="utf-8")
    with pytest.raises(V.NaoPublicavel, match="item 14"):
        V.conferir_publico(pasta)


@pytest.mark.parametrize("bloco, valido", [("sistema_do_aparelho", SISTEMA_VALIDO),
                                           ("local_das_sessoes", LOCAL_VALIDO),
                                           ("servico", {"S1": {"n": 3}, "S2": {"n": 4}})])
def test_cada_bloco_do_item_14_e_conferido(bloco, valido):
    primeira = sorted(valido)[0]
    j = {"servico_plataforma_e_local": {bloco: {"por_categoria": {"afi": dict(
        valido, **{primeira: dict(valido[primeira], media=0.1)})}}}}
    assert V.item_14_alem_do_n(j) == [
        "$.servico_plataforma_e_local.{}.por_categoria.afi.{}.media".format(bloco, primeira)]
    j["servico_plataforma_e_local"][bloco]["por_categoria"]["afi"] = dict(valido)
    assert V.item_14_alem_do_n(j) == []
    j["servico_plataforma_e_local"][bloco]["por_categoria"]["afi"] = [3]
    assert V.item_14_alem_do_n(j) == [
        "$.servico_plataforma_e_local.{}.por_categoria.afi".format(bloco)]
    j["servico_plataforma_e_local"][bloco]["por_categoria"] = [3]
    assert V.item_14_alem_do_n(j) == ["$.servico_plataforma_e_local.{}.por_categoria".format(
        bloco)]


def test_o_n_e_a_marca_passam(tmp_path):
    """As chaves e as categorias fixas que a análise grava no item 14 são as que a versão
    pública aceita."""
    from apoio_do_programa import carregar
    A = carregar("analise_do_estudo")
    assert {A.MARCA_DO_ITEM_14, "n"} == V.CHAVES_DA_CATEGORIA_DO_ITEM_14
    assert A.MINIMO_POR_CATEGORIA_DO_ITEM_14 == V.MINIMO_DO_ITEM_14
    assert {k: tuple(v) for k, v in A.CATEGORIAS_FIXAS_DO_ITEM_14.items()} == (
        V.CATEGORIAS_FIXAS_DO_ITEM_14)
    pasta = tmp_path / "publico"
    pasta.mkdir()
    for resumo in ({"n": 4}, {"suprimida": True}):
        (pasta / V.JSON_PUBLICO).write_text(json.dumps(_item_14(resumo)), encoding="utf-8")
        assert V.conferir_publico(pasta) is True


@pytest.mark.parametrize("bloco, categorias, achado", [
    # uma categoria só, sem a marca: é o grupo inteiro
    ("servico", {"S1": {"n": 12}}, "grupo inteiro"),
    # categoria fixa ausente: a ausência diria que ela não tem ninguém e a presença das outras
    ("sistema_do_aparelho", {"android": {"suprimida": True}, "ios": {"suprimida": True}},
     "categoria ausente"),
    ("local_das_sessoes", {"casa": {"suprimida": True}}, "categoria ausente"),
    ("local_das_sessoes", dict(LOCAL_VALIDO, rua={"suprimida": True}), "fora da lista"),
])
def test_a_conferencia_recusa_grupo_fora_da_lista(tmp_path, bloco, categorias, achado):
    j = {"servico_plataforma_e_local": {bloco: {"por_categoria": {"afi": categorias}}}}
    achados = V.item_14_alem_do_n(j)
    assert any(achado in a for a in achados), achados
    pasta = tmp_path / "publico"
    pasta.mkdir()
    (pasta / V.JSON_PUBLICO).write_text(json.dumps(j), encoding="utf-8")
    with pytest.raises(V.NaoPublicavel, match="item 14"):
        V.conferir_publico(pasta)


@pytest.mark.parametrize("item, caminho", [
    ({"media_por_categoria": {"ios": 0.1}}, "$.servico_plataforma_e_local.media_por_categoria"),
    ({"servico": {"registrado": True, "media": 0.1}}, "$.servico_plataforma_e_local.servico.media"),
    ({"servico": [1, 2]}, "$.servico_plataforma_e_local.servico"),
])
def test_chave_nova_no_item_14_e_recusada(item, caminho):
    assert caminho in V.item_14_alem_do_n({"servico_plataforma_e_local": item})
    assert V.item_14_alem_do_n({"servico_plataforma_e_local": [1]}) == [
        "$.servico_plataforma_e_local"]


def test_o_item_14_como_a_analise_o_grava_passa(tmp_path):
    """O bloco inteiro do item 14 gravado pela análise, com as três fontes registradas."""
    import csv as _csv
    from apoio_do_programa import carregar
    A = carregar("analise_do_estudo")
    pessoas = ["P%03d" % i for i in range(1, 9)]
    with open(tmp_path / "servico_por_participante.csv", "w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["pessoa", "servico"])
        w.writeheader()
        w.writerows({"pessoa": p, "servico": "S1" if i < 6 else "S2"}
                    for i, p in enumerate(pessoas))
    with open(tmp_path / "sessoes_por_participante.csv", "w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=["pessoa", "sessao", "local"])
        w.writeheader()
        w.writerows({"pessoa": p, "sessao": 1, "local": "casa"} for p in pessoas)
    _csv_sistema = tmp_path / "sistema_do_aparelho_por_gravacao.csv"
    from src.exportar_acertos import COLUNAS_DO_SISTEMA
    with open(_csv_sistema, "w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=list(COLUNAS_DO_SISTEMA))
        w.writeheader()
        w.writerows(dict({c: "" for c in COLUNAS_DO_SISTEMA}, pessoa=p, gravacao="g" + p,
                         sessao=1, sistema="ios" if i < 4 else "android")
                    for i, p in enumerate(pessoas))
    bloco = A.servico_plataforma_e_local(str(tmp_path), pessoas, {p: "afi" for p in pessoas})
    assert bloco["servico"]["por_categoria"] and bloco["local_das_sessoes"]["por_categoria"]
    assert bloco["sistema_do_aparelho"]["por_categoria"]
    interno = json.loads(json.dumps({"servico_plataforma_e_local": bloco}))
    assert V.supressao_contra_o_total(interno) == []
    assert V.supressao_contra_a_contagem(interno) == []
    # com o total do grupo e a contagem (só do resultado interno), a lista positiva do público
    # os recusa
    assert V.item_14_alem_do_n(interno) == sorted(
        "$.servico_plataforma_e_local.{}.{}".format(b, k) for b in V.BLOCOS_DO_ITEM_14
        for k in ("total_por_grupo", "contagem_por_grupo"))
    resultado = V._sem_total_do_item_14(V._sem_hash_da_caracterizacao(interno))
    assert V.item_14_alem_do_n(resultado) == []
    assert V.caracterizacao_ao_lado_de_codigo(resultado) == []
