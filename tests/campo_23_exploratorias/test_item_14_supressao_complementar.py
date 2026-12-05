"""Campo 23, item 14, e campo 16: categoria com menos de três participantes ou com o grupo
inteiro sai só com a marca; quando uma categoria com participantes sai só com a marca, a menor das
outras categorias com participantes ainda publicadas, da mesma classificação e do mesmo grupo,
também sai (com empate na menor, todas as empatadas), para que ela não seja obtida subtraindo do
total do grupo as categorias publicadas. O
sistema e o local listam sempre as mesmas categorias, também sem participante, e as sem
participante não puxam a complementar.

O atacante destes testes conhece a regra, as categorias listadas e o total do grupo, e enumera
todas as contagens que dariam a mesma publicação; uma categoria suprimida é recuperável quando
só um valor dela é possível. Dados sintéticos.
"""
import csv
import itertools
from collections import defaultdict

import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")
MARCA = {"suprimida": True}


def _contagens(k, total):
    """Todas as contagens de k categorias (cada uma de 0 a total) que somam `total`."""
    for corte in itertools.combinations(range(total + k - 1), k - 1):
        anterior, v = -1, []
        for c in corte:
            v.append(c - anterior - 1)
            anterior = c
        v.append(total + k - 2 - anterior)
        yield tuple(v)


def _publicacao(contagem):
    suprimidas = A.categorias_suprimidas(contagem)
    return tuple((c, None if c in suprimidas else n) for c, n in sorted(contagem.items()))


def recuperaveis(contagem):
    """{categoria: valor} das categorias suprimidas que o atacante recupera a partir da
    publicação de `contagem` e do total do grupo."""
    nomes = sorted(contagem)
    total = sum(contagem.values())
    alvo = _publicacao(contagem)
    possiveis = defaultdict(set)
    for v in _contagens(len(nomes), total):
        outra = dict(zip(nomes, v))
        if _publicacao(outra) == alvo:
            for c in nomes:
                possiveis[c].add(outra[c])
    return {c: next(iter(vs)) for c, vs in possiveis.items()
            if len(vs) == 1 and dict(alvo)[c] is None}


def _todas_as_recuperaveis(k, total):
    nomes = ["c%d" % i for i in range(k)]
    por = defaultdict(list)
    for v in _contagens(k, total):
        por[_publicacao(dict(zip(nomes, v)))].append(v)
    saida = []
    for pub, vs in por.items():
        fixas = [i for i, (_c, n) in enumerate(pub)
                 if n is None and len({v[i] for v in vs}) == 1]
        if fixas:
            saida += vs
    return saida


def _sistema(pasta, por_pessoa):
    from src.exportar_acertos import COLUNAS_DO_SISTEMA
    with open(pasta / "sistema_do_aparelho_por_gravacao.csv", "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(COLUNAS_DO_SISTEMA))
        w.writeheader()
        w.writerows(dict({c: "" for c in COLUNAS_DO_SISTEMA}, pessoa=p, gravacao="g" + p,
                         sessao=1, sistema=s) for p, s in por_pessoa.items())


# ------------------------------------------------- o caso do autor: Android 10, iPhone 2, total 12

def test_caso_do_autor_com_duas_categorias_as_duas_saem_so_com_a_marca():
    """iPhone (2) sai com a marca; a menor das outras (Android, a única) também; nenhuma das duas
    é recuperável pelo total 12."""
    contagem = {"android": 10, "ios": 2}
    assert A.categorias_suprimidas(contagem) == {"android", "ios"}
    assert recuperaveis(contagem) == {}
    pessoas = ["P%03d" % i for i in range(1, 13)]
    sistema = {p: ("ios" if i < 2 else "android") for i, p in enumerate(pessoas)}
    r = A._n_por_categoria(sistema, pessoas, {p: "afi" for p in pessoas})
    assert r == {"afi": {"android": MARCA, "ios": MARCA}}


def test_caso_do_autor_no_bloco_do_sistema(tmp_path):
    """No bloco do sistema, misto e indeterminado (0) são listados e saem com a marca, sem puxar a
    complementar; o iPhone (2) puxa o Android, a menor das outras com participantes. As quatro
    saem só com a marca, e nenhuma é recuperável."""
    pessoas = ["P%03d" % i for i in range(1, 13)]
    _sistema(tmp_path, {p: ("ios" if i < 2 else "android") for i, p in enumerate(pessoas)})
    b = A.servico_plataforma_e_local(str(tmp_path), pessoas, {p: "afi" for p in pessoas})
    cat = b["sistema_do_aparelho"]["por_categoria"]["afi"]
    assert cat == {"android": MARCA, "ios": MARCA, "misto": MARCA, "indeterminado": MARCA}
    contagem = {"android": 10, "ios": 2, "misto": 0, "indeterminado": 0}
    assert recuperaveis(contagem) == {}


def test_categoria_com_o_grupo_inteiro_sai_so_com_a_marca(tmp_path):
    """Android 12 de 12: Android sai com a marca, e as outras três (0) também; listadas todas,
    a presença da categoria não diz que o grupo inteiro está nela."""
    pessoas = ["P%03d" % i for i in range(1, 13)]
    _sistema(tmp_path, {p: "android" for p in pessoas})
    b = A.servico_plataforma_e_local(str(tmp_path), pessoas, {p: "afi" for p in pessoas})
    cat = b["sistema_do_aparelho"]["por_categoria"]["afi"]
    assert cat == {"android": MARCA, "ios": MARCA, "misto": MARCA, "indeterminado": MARCA}
    assert recuperaveis({"android": 12, "ios": 0, "misto": 0, "indeterminado": 0}) == {}


def test_o_bloco_do_local_lista_as_tres_categorias_pela_analise(tmp_path):
    pessoas = ["P%03d" % i for i in range(1, 9)]
    with open(tmp_path / "sessoes_por_participante.csv", "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "sessao", "local"])
        w.writeheader()
        w.writerows({"pessoa": p, "sessao": 1, "local": "casa"} for p in pessoas)
    b = A.servico_plataforma_e_local(str(tmp_path), pessoas, {p: "afi" for p in pessoas})
    assert b["local_das_sessoes"]["por_categoria"] == {
        "afi": {"casa": MARCA, "consultorio": MARCA, "casa_e_consultorio": MARCA}}


def test_local_com_o_grupo_inteiro_lista_as_tres_categorias():
    pessoas = ["P%03d" % i for i in range(1, 9)]
    r = A._n_por_categoria({p: "casa" for p in pessoas}, pessoas, {p: "afi" for p in pessoas},
                           A.CATEGORIAS_FIXAS_DO_ITEM_14["local_das_sessoes"])
    assert r == {"afi": {"casa": MARCA, "consultorio": MARCA, "casa_e_consultorio": MARCA}}


# ------------------------------------------------- bordas

def test_uma_categoria_so_sai_com_a_marca_e_continua_recuperavel():
    """Uma classificação com uma categoria só (por exemplo, um serviço registrado para todos):
    ela é o grupo inteiro e sai só com a marca; não há outra para a supressão complementar, e
    a presença dela basta para dizer que todos estão nela. Lacuna da regra (pendência para o autor)."""
    pessoas = ["P%03d" % i for i in range(1, 7)]
    r = A._n_por_categoria({p: "S1" for p in pessoas}, pessoas, {p: "afi" for p in pessoas})
    assert r == {"afi": {"S1": MARCA}}
    assert recuperaveis({"S1": 6}) == {"S1": 6}


@pytest.mark.parametrize("contagem", [
    {"S1": 2, "S2": 2, "S3": 1},
    {"S1": 1, "S2": 1},
    {"S1": 2},
    {"ios": 1, "android": 1, "misto": 0, "indeterminado": 0},
])
def test_todas_abaixo_de_tres_saem_so_com_a_marca(contagem):
    assert A.categorias_suprimidas(contagem) == set(contagem)


def test_empate_na_menor_das_outras_suprime_todas_as_empatadas():
    """S3 (1) sai com a marca; S1 e S2 empatam como a menor das outras (4) e saem as duas.
    Nenhuma suprimida é recuperável."""
    contagem = {"S1": 4, "S2": 4, "S3": 1}
    assert A.categorias_suprimidas(contagem) == {"S1", "S2", "S3"}
    pessoas = ["P%03d" % i for i in range(1, 10)]
    servico = {p: ("S1" if i < 4 else "S2" if i < 8 else "S3") for i, p in enumerate(pessoas)}
    assert A._n_por_categoria(servico, pessoas, {p: "afi" for p in pessoas}) == {
        "afi": {"S1": MARCA, "S2": MARCA, "S3": MARCA}}
    assert recuperaveis(contagem) == {}


def test_empate_na_menor_das_outras_nao_depende_do_nome():
    """O empate suprime as empatadas qualquer que seja o nome: trocar os nomes das categorias
    troca só os nomes das suprimidas. Na regra anterior, (5, 5, 2) suprimia só a primeira das
    duas de 5 pela ordem do nome, e a soma das suprimidas (7) devolvia as duas."""
    assert A.categorias_suprimidas({"casa": 5, "casa_e_consultorio": 5, "consultorio": 2}) == {
        "casa", "casa_e_consultorio", "consultorio"}
    assert A.categorias_suprimidas({"a": 3, "b": 3, "c": 1, "d": 5}) == {"a", "b", "c"}
    assert A.categorias_suprimidas({"d": 3, "c": 3, "b": 1, "a": 5}) == {"d", "c", "b"}
    assert A.categorias_suprimidas({"S1": 6, "S2": 4, "S3": 4, "S4": 4, "S5": 1}) == {
        "S2", "S3", "S4", "S5"}


def test_sem_categoria_pequena_nada_e_suprimido():
    assert A.categorias_suprimidas({"S1": 3, "S2": 3, "S3": 6}) == set()


def test_categoria_sem_participante_nao_puxa_a_complementar():
    """S4 (0) sai com a marca e não puxa outra: a conta do total devolveria só um 0, que não diz
    nada de ninguém; puxar suprimiria quase sempre o sistema inteiro (misto e indeterminado)."""
    assert A.categorias_suprimidas({"S1": 5, "S2": 4, "S3": 3, "S4": 0}) == {"S4"}
    assert A.categorias_suprimidas({"ios": 6, "android": 6, "misto": 0,
                                    "indeterminado": 0}) == {"misto", "indeterminado"}


def test_cada_primaria_com_participantes_puxa_uma_categoria_ainda_publicada():
    """S1 (1) e S2 (2): a menor das outras de S1 é S2, já suprimida, o que não impede a conta;
    S1 puxa S3, a menor ainda publicada, e S2 puxa S4. S5 fica com o n."""
    assert A.categorias_suprimidas({"S1": 1, "S2": 2, "S3": 3, "S4": 4, "S5": 5}) == {
        "S1", "S2", "S3", "S4"}


def test_os_grupos_tem_supressao_propria():
    pessoas = ["P%03d" % i for i in range(1, 13)]
    grupos = {p: ("afi" if i < 6 else "tipico") for i, p in enumerate(pessoas)}
    servico = {p: ("S1" if i < 4 or i >= 9 else "S2") for i, p in enumerate(pessoas)}
    r = A._n_por_categoria(servico, pessoas, grupos)
    # afi: S1 4, S2 2 -> as duas suprimidas; típico: S1 3, S2 3 -> as duas com o n
    assert r == {"afi": {"S1": MARCA, "S2": MARCA}, "tipico": {"S1": {"n": 3}, "S2": {"n": 3}}}


def test_o_servico_lista_em_cada_grupo_os_servicos_de_todos(tmp_path):
    """O serviço que só aparece num grupo é listado também no outro, com a marca (0)."""
    pessoas = ["P%03d" % i for i in range(1, 11)]
    with open(tmp_path / "servico_por_participante.csv", "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "servico"])
        w.writeheader()
        w.writerows({"pessoa": p, "servico": "S1" if i < 5 else "S2"}
                    for i, p in enumerate(pessoas))
    grupos = {p: ("afi" if i < 5 else "tipico") for i, p in enumerate(pessoas)}
    b = A.servico_plataforma_e_local(str(tmp_path), pessoas, grupos)
    assert b["servico"]["por_categoria"] == {"afi": {"S1": MARCA, "S2": MARCA},
                                             "tipico": {"S1": MARCA, "S2": MARCA}}


# ------------------------------------------------- busca exaustiva

@pytest.mark.parametrize("total", range(1, 13))
def test_com_duas_categorias_nenhuma_suprimida_e_recuperavel(total):
    assert _todas_as_recuperaveis(2, total) == []


def _com_valor(k, total):
    nomes = ["c%d" % i for i in range(k)]
    return [v for v in _todas_as_recuperaveis(k, total)
            if any(recuperaveis(dict(zip(nomes, v))).values())]


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize("total", range(1, 7))
def test_ate_seis_participantes_nenhum_valor_maior_que_zero_e_recuperavel(k, total):
    """Com três ou quatro categorias e até seis participantes, o atacante que conhece a regra só
    recupera, quando recupera, uma categoria sem ninguém (0)."""
    assert _com_valor(k, total) == []


def test_lacuna_conhecida_da_regra():
    """Com o empate suprimindo todas as empatadas, o atacante que conhece a regra e o total do
    grupo não recupera nenhum valor maior que zero com três ou quatro categorias e 12
    participantes; ainda recupera, em 21 contagens de três categorias e em 82 de quatro, só um
    0, que não diz nada de ninguém. Na regra anterior (empate pela ordem do nome), 1 e 10
    contagens recuperavam um valor maior que zero, por exemplo (5, 5, 2) e (3, 3, 1, 5); agora
    nada delas volta. Este teste prende as contagens."""
    assert len(_todas_as_recuperaveis(3, 12)) == 21
    assert _com_valor(3, 12) == []
    assert len(_todas_as_recuperaveis(4, 12)) == 82
    assert _com_valor(4, 12) == []
    assert recuperaveis({"casa": 5, "casa_e_consultorio": 5, "consultorio": 2}) == {}
    assert recuperaveis({"c0": 3, "c1": 3, "c2": 1, "c3": 5}) == {}


@pytest.mark.parametrize("k", [3, 4])
@pytest.mark.parametrize("total", range(7, 21))
def test_de_sete_a_vinte_participantes_nenhum_valor_maior_que_zero_e_recuperavel(k, total):
    """De 7 a 20 participantes, com três ou quatro categorias, só um 0 volta pela conta."""
    assert _com_valor(k, total) == []
