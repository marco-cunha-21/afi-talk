"""Campo 23, item 14: a versão pública refaz a regra inteira da supressão a partir da contagem de
cada categoria, que o resultado interno traz (`contagem_por_grupo`) e o público não, e recusa,
antes de criar a pasta, qualquer publicação diferente da que a regra dá: a complementar ausente
em qualquer soma das suprimidas, a complementar posta noutra categoria, uma das empatadas na menor
deixada com o n e um n trocado. A regra da versão pública é escrita sem importar a análise, e a
busca exaustiva mostra que as duas dão o mesmo. Dados sintéticos.
"""
import csv
import itertools
import json

import pytest

from apoio_do_programa import carregar
from src import versao_publica as V

A = carregar("analise_do_estudo")
NOMES = ("c0", "c1", "c2", "c3", "c4")


def _vetores(k, total):
    for corte in itertools.combinations(range(total + k - 1), k - 1):
        anterior, v = -1, []
        for c in corte:
            v.append(c - anterior - 1)
            anterior = c
        v.append(total + k - 2 - anterior)
        yield tuple(v)


def _todos(ks=(1, 2, 3, 4), totais=range(0, 13)):
    for k in ks:
        for total in totais:
            for v in _vetores(k, total):
                yield dict(zip(NOMES[:k], v))


def _tabela(contagem, suprimidas):
    return {c: ({"suprimida": True} if c in suprimidas else {"n": n})
            for c, n in sorted(contagem.items())}


def _interno(tabela, contagem, total="soma", bloco="servico"):
    total = sum(contagem.values()) if total == "soma" else total
    sub = {"registrado": True, "por_categoria": {"afi": tabela},
           "contagem_por_grupo": {"afi": contagem}}
    if total is not None:
        sub["total_por_grupo"] = {"afi": total}
    return {"servico_plataforma_e_local": {bloco: sub}}


def test_a_regra_da_versao_publica_e_a_da_analise():
    casos = 0
    for contagem in _todos(ks=(1, 2, 3, 4, 5)):
        assert V.categorias_suprimidas_do_item_14(contagem) == A.categorias_suprimidas(
            contagem), contagem
        casos += 1
    assert casos > 3000


def test_a_publicacao_da_analise_nunca_e_recusada():
    for contagem in _todos():
        tabela = _tabela(contagem, A.categorias_suprimidas(contagem))
        assert V.supressao_contra_a_contagem(_interno(tabela, contagem)) == [], contagem
        assert V.supressao_contra_o_total(_interno(tabela, contagem)) == [], contagem


def test_toda_outra_escolha_das_suprimidas_e_recusada():
    """Para cada contagem de até quatro categorias e total até 10, todo outro conjunto de
    suprimidas é recusado."""
    casos = 0
    for contagem in _todos(totais=range(0, 11)):
        certa = A.categorias_suprimidas(contagem)
        nomes = sorted(contagem)
        for r in range(len(nomes) + 1):
            for outra in itertools.combinations(nomes, r):
                if set(outra) == certa:
                    continue
                casos += 1
                assert V.supressao_contra_a_contagem(
                    _interno(_tabela(contagem, set(outra)), contagem)), (contagem, outra)
    assert casos > 10000


def test_o_que_o_total_nao_pega_a_contagem_pega():
    """Duas primárias (2 e 2) sem a complementar: as suprimidas somam 4, em duas categorias, e a
    conferência contra o total não acusa; contra a contagem, sim."""
    contagem = {"S1": 2, "S2": 2, "S3": 5, "S4": 6}
    assert A.categorias_suprimidas(contagem) == {"S1", "S2", "S3", "S4"}
    j = _interno(_tabela(contagem, {"S1", "S2"}), contagem)
    assert V.supressao_contra_o_total(j) == []
    falhas = V.supressao_contra_a_contagem(j)
    assert falhas == [
        "$.servico_plataforma_e_local.servico.por_categoria.afi.S3 (suprimida pela regra)",
        "$.servico_plataforma_e_local.servico.por_categoria.afi.S4 (suprimida pela regra)"]


def test_uma_das_empatadas_com_o_n_e_recusada():
    """(5, 5, 2): a regra suprime as três; a regra anterior, só a primeira das duas de 5."""
    contagem = {"casa": 5, "casa_e_consultorio": 5, "consultorio": 2}
    j = _interno(_tabela(contagem, {"casa", "consultorio"}), contagem, bloco="local_das_sessoes")
    assert V.supressao_contra_a_contagem(j) == [
        "$.servico_plataforma_e_local.local_das_sessoes.por_categoria.afi.casa_e_consultorio "
        "(suprimida pela regra)"]


def test_n_trocado_e_recusado():
    contagem = {"S1": 4, "S2": 5}
    tabela = _tabela(contagem, set())
    tabela["S2"] = {"n": 6}
    assert V.supressao_contra_a_contagem(_interno(tabela, contagem)) == [
        "$.servico_plataforma_e_local.servico.por_categoria.afi.S2 (publicada com n = 5 pela "
        "regra)"]


def test_contagem_ausente_invalida_ou_de_outro_lado_e_recusada():
    contagem = {"S1": 4, "S2": 5}
    tabela = _tabela(contagem, set())
    sem = _interno(tabela, contagem)
    del sem["servico_plataforma_e_local"]["servico"]["contagem_por_grupo"]
    assert V.supressao_contra_a_contagem(sem) == [
        "$.servico_plataforma_e_local.servico.contagem_por_grupo (ausente: sem a contagem a "
        "regra não pode ser refeita)"]
    for ruim in ({"S1": 4, "S2": -1}, {"S1": 4, "S2": 5.0}, {"S1": 4, "S2": True},
                 {"S1": "4", "S2": 5}):
        assert any("contagem inválida" in f
                   for f in V.supressao_contra_a_contagem(_interno(tabela, ruim, total=9)))
    for ruim in ({}, None, [4, 5]):
        assert "contagem do grupo inválida" in V.supressao_contra_a_contagem(
            _interno(tabela, ruim, total=9))[0]
    assert "soma 9 e o total do grupo é 10" in V.supressao_contra_a_contagem(
        _interno(tabela, contagem, total=10))[0]
    assert "categoria só de um lado" in V.supressao_contra_a_contagem(
        _interno(tabela, dict(contagem, S3=0)))[0]
    j = _interno(tabela, contagem)
    j["servico_plataforma_e_local"]["servico"]["contagem_por_grupo"] = {"tipico": contagem}
    assert len(V.supressao_contra_a_contagem(j)) == 2
    # sem o total, a contagem ainda refaz a regra
    assert V.supressao_contra_a_contagem(_interno(tabela, contagem, total=None)) == []
    assert V.supressao_contra_a_contagem({"servico_plataforma_e_local": {
        "servico": {"registrado": False}}}) == []
    assert V.supressao_contra_a_contagem({}) == []


def _avaliacao(tmp_path, interno):
    pasta = tmp_path / "avaliacao"
    pasta.mkdir()
    (tmp_path / "r.json").write_text(json.dumps(interno), encoding="utf-8")
    return pasta, tmp_path / "r.json"


def test_a_gravacao_recusa_antes_de_criar_a_pasta(tmp_path):
    contagem = {"S1": 2, "S2": 2, "S3": 5, "S4": 6}
    pasta, r = _avaliacao(tmp_path, _interno(_tabela(contagem, {"S1", "S2"}), contagem))
    with pytest.raises(V.NaoPublicavel, match="não é a que a regra dá"):
        V.gravar_versao_publica(pasta, r, tmp_path / "publico")
    assert not (tmp_path / "publico").exists()


def test_a_gravacao_sem_a_contagem_recusa(tmp_path):
    contagem = {"S1": 4, "S2": 5}
    interno = _interno(_tabela(contagem, set()), contagem)
    del interno["servico_plataforma_e_local"]["servico"]["contagem_por_grupo"]
    pasta, r = _avaliacao(tmp_path, interno)
    with pytest.raises(V.NaoPublicavel, match="contagem_por_grupo"):
        V.gravar_versao_publica(pasta, r, tmp_path / "publico")
    assert not (tmp_path / "publico").exists()


def test_a_contagem_nao_vai_ao_publico(tmp_path):
    contagem = {"ios": 4, "android": 8, "misto": 0, "indeterminado": 0}
    interno = _interno(_tabela(contagem, A.categorias_suprimidas(contagem)), contagem,
                       bloco="sistema_do_aparelho")
    pasta, r = _avaliacao(tmp_path, interno)
    V.gravar_versao_publica(pasta, r, tmp_path / "publico")
    publico = json.loads((tmp_path / "publico" / V.JSON_PUBLICO).read_text(encoding="utf-8"))
    bloco = publico["servico_plataforma_e_local"]["sistema_do_aparelho"]
    assert "contagem_por_grupo" not in bloco and "total_por_grupo" not in bloco
    assert bloco["por_categoria"]["afi"] == {
        "android": {"n": 8}, "ios": {"n": 4}, "misto": {"suprimida": True},
        "indeterminado": {"suprimida": True}}
    # posta de volta no público, a lista positiva a recusa
    bloco["contagem_por_grupo"] = {"afi": contagem}
    (tmp_path / "publico" / V.JSON_PUBLICO).write_text(json.dumps(publico), encoding="utf-8")
    with pytest.raises(V.NaoPublicavel, match="contagem_por_grupo"):
        V.conferir_publico(tmp_path / "publico")


def test_a_analise_grava_a_contagem_de_cada_classificacao(tmp_path):
    """A contagem tem as mesmas categorias da tabela, também as suprimidas e as sem
    participante, e soma o total do grupo na classificação."""
    pessoas = ["P%03d" % i for i in range(1, 13)]
    grupos = {p: ("afi" if i < 9 else "tipico") for i, p in enumerate(pessoas)}
    with open(tmp_path / "servico_por_participante.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "servico"])
        w.writeheader()
        w.writerows({"pessoa": p, "servico": ("S1" if i < 4 else "S2" if i < 8 else "S3")}
                    for i, p in enumerate(pessoas[:11]))
    with open(tmp_path / "sessoes_por_participante.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "sessao", "local"])
        w.writeheader()
        w.writerows({"pessoa": p, "sessao": 1, "local": "casa" if i < 6 else "consultorio"}
                    for i, p in enumerate(pessoas))
    b = A.servico_plataforma_e_local(str(tmp_path), pessoas, grupos)
    assert b["servico"]["contagem_por_grupo"] == {
        "afi": {"S1": 4, "S2": 4, "S3": 1}, "tipico": {"S1": 0, "S2": 0, "S3": 2}}
    assert b["servico"]["total_por_grupo"] == {"afi": 9, "tipico": 2}
    assert b["local_das_sessoes"]["contagem_por_grupo"] == {
        "afi": {"casa": 6, "casa_e_consultorio": 0, "consultorio": 3},
        "tipico": {"casa": 0, "casa_e_consultorio": 0, "consultorio": 3}}
    for nome in ("servico", "local_das_sessoes"):
        assert set(b[nome]["contagem_por_grupo"]["afi"]) == set(b[nome]["por_categoria"]["afi"])
    assert V.supressao_contra_a_contagem({"servico_plataforma_e_local": b}) == []
    assert V.supressao_contra_o_total({"servico_plataforma_e_local": b}) == []
