"""Campo 23, item 14: a versão pública confere a supressão contra o total do grupo na
classificação, que o resultado interno traz (`total_por_grupo`) e o público não. Recusa a
categoria publicada com o grupo inteiro, a soma publicada acima do total e a supressão
complementar ausente (soma das suprimidas de 1 a 3, ou uma categoria suprimida só). Busca
exaustiva sobre os vetores de contagem com 2 a 4 categorias e total de 1 a 12. Dados sintéticos.
"""
import itertools
import json

import pytest

from apoio_do_programa import carregar
from src import versao_publica as V

A = carregar("analise_do_estudo")
NOMES = ("c0", "c1", "c2", "c3")


def _vetores(k, total):
    for corte in itertools.combinations(range(total + k - 1), k - 1):
        anterior, v = -1, []
        for c in corte:
            v.append(c - anterior - 1)
            anterior = c
        v.append(total + k - 1 - anterior - 1)
        yield tuple(v)


def _tabela(contagem, suprimidas):
    return {c: ({"suprimida": True} if c in suprimidas else {"n": n})
            for c, n in sorted(contagem.items())}


def _interno(tabela, total, bloco="servico", contagem=None):
    interno = {"servico_plataforma_e_local": {bloco: {
        "registrado": True, "por_categoria": {"afi": tabela},
        "total_por_grupo": {"afi": total}}}}
    if contagem is not None:
        interno["servico_plataforma_e_local"][bloco]["contagem_por_grupo"] = {"afi": contagem}
    return interno


def _sem_complementar(contagem):
    total = sum(contagem.values())
    return {c for c, n in contagem.items() if n < V.MINIMO_DO_ITEM_14 or n == total}


def _complementar_num_zero(contagem):
    """A complementar puxa uma categoria sem participante, quando há uma ainda publicada."""
    marcadas = _sem_complementar(contagem)
    for c in sorted(marcadas):
        if contagem[c] > 0:
            zeros = [k for k, n in contagem.items() if n == 0 and k not in marcadas]
            if zeros:
                marcadas.add(min(zeros))
    return marcadas


def _todos():
    for k in (2, 3, 4):
        for total in range(1, 13):
            for v in _vetores(k, total):
                yield dict(zip(NOMES[:k], v)), total


def test_a_regra_da_analise_nunca_e_recusada():
    casos = 0
    for contagem, total in _todos():
        tabela = _tabela(contagem, A.categorias_suprimidas(contagem))
        assert V.supressao_contra_o_total(_interno(tabela, total)) == [], (contagem, total)
        casos += 1
    assert casos == 90 + 454 + 1819


def _subtracao_simples_acha_uma(contagem, suprimidas):
    """Com o total e as publicadas, uma categoria suprimida com participantes sai por subtração
    quando é a única suprimida com participantes e alguma categoria é publicada."""
    publicadas = [c for c in contagem if c not in suprimidas]
    com_participantes = [c for c in suprimidas if contagem[c] > 0]
    return bool(publicadas) and len(com_participantes) == 1 and (
        len(suprimidas) == 1 or contagem[com_participantes[0]] <= V.MINIMO_DO_ITEM_14)


@pytest.mark.parametrize("variante", [_sem_complementar, _complementar_num_zero])
def test_sem_a_complementar_a_subtracao_simples_e_recusada(variante):
    recusados = achados = 0
    for contagem, total in _todos():
        suprimidas = variante(contagem)
        falhas = V.supressao_contra_o_total(_interno(_tabela(contagem, suprimidas), total))
        if _subtracao_simples_acha_uma(contagem, suprimidas):
            achados += 1
            assert falhas, (contagem, suprimidas)
        recusados += bool(falhas)
    assert achados > 100 and recusados >= achados


def test_o_grupo_inteiro_publicado_e_recusado():
    for contagem, total in _todos():
        cheia = [c for c, n in contagem.items() if n == total and n >= V.MINIMO_DO_ITEM_14]
        if cheia:
            suprimidas = A.categorias_suprimidas(contagem) - set(cheia)
            falhas = V.supressao_contra_o_total(_interno(_tabela(contagem, suprimidas), total))
            assert any("grupo inteiro" in f for f in falhas), contagem


def test_total_ausente_invalido_ou_de_outro_grupo_e_recusado():
    tabela = _tabela({"S1": 4, "S2": 5}, set())
    sem = {"servico_plataforma_e_local": {"servico": {"registrado": True,
                                                      "por_categoria": {"afi": tabela}}}}
    assert V.supressao_contra_o_total(sem) == [
        "$.servico_plataforma_e_local.servico.total_por_grupo (ausente: sem o total do grupo a "
        "supressão não pode ser conferida)"]
    for total in (True, "9", 9.0, -1, None):
        assert "total do grupo inválido" in V.supressao_contra_o_total(
            _interno(tabela, total))[0]
    j = _interno(tabela, 9)
    j["servico_plataforma_e_local"]["servico"]["total_por_grupo"] = {"tipico": 9}
    assert len(V.supressao_contra_o_total(j)) == 2
    assert V.supressao_contra_o_total(_interno(tabela, 9)) == []
    assert "acima do total" in V.supressao_contra_o_total(_interno(tabela, 8))[0]
    # uma categoria suprimida só, com o resto do total nela
    j = _interno(_tabela({"S1": 4, "S2": 5, "S3": 4}, {"S3"}), 13)
    assert "complementar ausente" in V.supressao_contra_o_total(j)[0]
    # duas primárias (1 e 2) sem a complementar: as suprimidas somam 3, menos que a primária
    # mais a complementar (ao menos 1 + 3)
    j = _interno(_tabela({"S1": 1, "S2": 2, "S3": 5, "S4": 4}, {"S1", "S2"}), 12)
    assert "complementar ausente" in V.supressao_contra_o_total(j)[0]
    j = _interno(_tabela({"S1": 1, "S2": 3, "S3": 5, "S4": 4}, {"S1", "S2"}), 13)
    assert V.supressao_contra_o_total(j) == []
    # bloco sem tabela, ou item ausente: nada a conferir
    assert V.supressao_contra_o_total({"servico_plataforma_e_local": {
        "servico": {"registrado": False}}}) == []
    assert V.supressao_contra_o_total({}) == []


def _avaliacao(tmp_path, interno):
    pasta = tmp_path / "avaliacao"
    pasta.mkdir()
    (tmp_path / "r.json").write_text(json.dumps(interno), encoding="utf-8")
    return pasta, tmp_path / "r.json"


def test_a_gravacao_recusa_antes_de_criar_a_pasta(tmp_path):
    # Android 10, iPhone 2: sem a complementar, o 2 sai do total 12
    interno = _interno(_tabela({"ios": 2, "android": 10, "misto": 0, "indeterminado": 0},
                               {"ios", "misto", "indeterminado"}), 12, "sistema_do_aparelho")
    pasta, r = _avaliacao(tmp_path, interno)
    with pytest.raises(V.NaoPublicavel, match="complementar ausente"):
        V.gravar_versao_publica(pasta, r, tmp_path / "publico")
    assert not (tmp_path / "publico").exists()


def test_a_gravacao_sem_o_total_recusa(tmp_path):
    interno = _interno(_tabela({"S1": 4, "S2": 5}, set()), 9)
    del interno["servico_plataforma_e_local"]["servico"]["total_por_grupo"]
    pasta, r = _avaliacao(tmp_path, interno)
    with pytest.raises(V.NaoPublicavel, match="total_por_grupo"):
        V.gravar_versao_publica(pasta, r, tmp_path / "publico")
    assert not (tmp_path / "publico").exists()


def test_o_total_nao_vai_ao_publico(tmp_path):
    contagem = {"ios": 2, "android": 10, "misto": 0, "indeterminado": 0}
    interno = _interno(_tabela(contagem, A.categorias_suprimidas(contagem)), 12,
                       "sistema_do_aparelho", contagem)
    pasta, r = _avaliacao(tmp_path, interno)
    V.gravar_versao_publica(pasta, r, tmp_path / "publico")
    publico = json.loads((tmp_path / "publico" / V.JSON_PUBLICO).read_text(encoding="utf-8"))
    bloco = publico["servico_plataforma_e_local"]["sistema_do_aparelho"]
    assert "total_por_grupo" not in bloco
    assert bloco["por_categoria"]["afi"] == {c: {"suprimida": True} for c in contagem}
    assert "total_por_grupo" in json.loads(r.read_text(encoding="utf-8"))[
        "servico_plataforma_e_local"]["sistema_do_aparelho"]
    # posto de volta no público, a lista positiva o recusa
    bloco["total_por_grupo"] = {"afi": 12}
    (tmp_path / "publico" / V.JSON_PUBLICO).write_text(json.dumps(publico), encoding="utf-8")
    with pytest.raises(V.NaoPublicavel, match="total_por_grupo"):
        V.conferir_publico(tmp_path / "publico")


def test_a_analise_grava_o_total_de_cada_classificacao(tmp_path):
    """O total é o dos participantes do grupo com categoria na classificação (o local e o
    serviço podem ter menos que o grupo)."""
    import csv
    pessoas = ["P%03d" % i for i in range(1, 9)]
    grupos = {p: ("afi" if i < 6 else "tipico") for i, p in enumerate(pessoas)}
    with open(tmp_path / "servico_por_participante.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "servico"])
        w.writeheader()
        w.writerows({"pessoa": p, "servico": "S1"} for p in pessoas[:5])
    b = A.servico_plataforma_e_local(str(tmp_path), pessoas, grupos)
    assert b["servico"]["total_por_grupo"] == {"afi": 5}
    assert V.supressao_contra_o_total({"servico_plataforma_e_local": b}) == []
