"""Leave-One-Session-Out (LOSO) contra o viés de seleção por canal.

Validação de engenharia: nenhum número deste arquivo diz nada sobre AFI. Tudo aqui
é vetor sintético construído para ter uma propriedade conhecida. Os testes provam
que a mecânica faz o que promete, não que alguma configuração seja boa para
reconhecer frase comunicativa de adolescentes.

O problema: com todas as gravações vindas de uma sessão só, o LOO premia
sistematicamente as camadas que codificam canal (microfone, sala, minuto) em vez
de conteúdo. Numa varredura com gravações de uma sessão só (o caso descrito em
`_dados_com_canal`), as camadas mais baixas do extrator ficaram perfeitas no LOO e
as mais altas no acaso; a vencedora codificava o timbre médio da gravação, e errou
quando usada com gravações novas.

A solução: tirar a sessão inteira. Quem só decorou o canal falha, porque o canal
da dobra de teste não aparece em treino nenhum.

A unidade é a sessão de gravação (campo `sessao`), não o falante; a sigla não
distingue os dois. A pergunta aqui é "o modelo sobrevive a outro dia e outro
microfone?". Deixar um falante inteiro de fora é outro esquema, com outra pergunta
("o modelo sobrevive a outra pessoa?"): é a lógica do `entre_pessoas` e o esquema
das medições em TORGO.

O sistema seleciona a configuração só pelo LOSO (`condicoes.esquema_de_selecao` no
`config.yaml`); o LOO aparece aqui só como contraste, pela função de avaliação.
"""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from src.conditions import CondicaoIndisponivel, CondicaoPersonalizado
from src.evaluate import avaliar_loso

SEMENTE = 42


def _knn(k=1):
    return KNeighborsClassifier(n_neighbors=k)


def _dados_com_canal(n_sessoes=3, por_frase_por_sessao=2, forca_do_canal=0.0,
                     forca_do_conteudo=1.0, semente=SEMENTE):
    """Vetores sintéticos = conteúdo + canal, com pesos controlados.

    O canal é por bloco (sessão × frase), fiel ao caso medido: 15 gravações
    feitas em 5 minutos, numa sessão só, com cada frase em bloco consecutivo
    (carimbos: `estou_com_dor` 20:27:35 a 20:29:44 · `vamos_conversar`
    20:29:58 a 20:30:53 · `quero_pausa` 20:31:07 a 20:32:00). Dentro de cada bloco,
    microfone, distância e ruído eram quase idênticos; logo o canal correlaciona
    com o rótulo dentro da sessão, e é isso que faz o LOO acertar sem reconhecer
    fala nenhuma.

    Um canal que variasse só por sessão (e não por bloco) não reproduziria o
    problema, porque não carregaria informação sobre a frase.

    Cada gravação é um ponto em 4 dimensões: as 2 primeiras codificam a frase,
    as 2 últimas codificam o bloco. Mexendo nos pesos, fabrica-se o
    caso patológico (só canal) e o saudável (só conteúdo).
    """
    frases = ["vamos_conversar", "quero_pausa", "estou_com_dor"]
    X, y, sessoes = [], [], []
    for sessao in range(1, n_sessoes + 1):
        for indice, frase in enumerate(frases):
            # centro do bloco: muda a cada (sessão, frase). Determinístico e
            # sem relação entre sessões, é o que faz o LOSO ficar sem pista.
            rng_bloco = np.random.default_rng(semente + 1000 * sessao + indice)
            centro_bloco = rng_bloco.normal(0, 10.0, size=2)
            centro_conteudo = np.array([np.cos(indice * 2.1), np.sin(indice * 2.1)]) * 10.0
            rng_ruido = np.random.default_rng(semente + 7 * sessao + indice)
            for _ in range(por_frase_por_sessao):
                ruido = rng_ruido.normal(0, 0.05, size=4)
                X.append(
                    np.concatenate([centro_conteudo * forca_do_conteudo,
                                    centro_bloco * forca_do_canal]) + ruido
                )
                y.append(frase)
                sessoes.append(sessao)
    return np.array(X), y, sessoes


# --------------------------------------------------------------------------
# O teste central: LOSO pune o que o LOO premia
# --------------------------------------------------------------------------

def test_representacao_so_de_canal_engana_o_loo_e_e_pega_pelo_loso():
    """O viés de canal, reproduzido e em miniatura.

    Uma representação que carrega **só canal** e nenhum conteúdo: dentro de uma
    sessão, as gravações de todas as frases são quase idênticas. O LOO, que
    deixa uma gravação de fora, encontra vizinhos da mesma sessão e acerta por
    sorte de rótulo; o LOSO tira a sessão inteira e o classificador fica sem
    nenhuma pista.

    Este é o teste que justifica o esquema existir.
    """
    from src.evaluate import avaliar_loo

    X, y, sessoes = _dados_com_canal(forca_do_canal=1.0, forca_do_conteudo=0.0)

    loo = avaliar_loo(_knn(1), X, y)
    loso = avaliar_loso(_knn(1), X, y, sessoes)

    assert loso["acuracia"] < loo["acuracia"], (
        "numa representação que só carrega canal, o LOSO tem de ficar abaixo do "
        "LOO (LOO={:.3f}, LOSO={:.3f})".format(loo["acuracia"], loso["acuracia"])
    )
    assert loo["acuracia"] - loso["acuracia"] >= 0.3, (
        "a queda do LOO para o LOSO deveria ser grande numa representação só de "
        "canal (LOO={:.3f}, LOSO={:.3f}, queda={:.3f})".format(
            loo["acuracia"], loso["acuracia"], loo["acuracia"] - loso["acuracia"]
        )
    )
    # Não se exige "acaso" aqui. Com 3 blocos por sessão, o bloco
    # deixado de fora às vezes cai perto de um bloco de mesmo rótulo por sorte, e
    # o LOSO fica acima do acaso sem que nada esteja errado. A afirmação que se
    # sustenta é a queda, não o piso. Medido nesta configuração (sintético, 18
    # vetores: 3 sessões × 3 frases × 2, semente 42): LOO 1,000 → LOSO ~0,556.
    # Exigir o acaso (1/3) seria fixar uma coincidência da semente.
    assert loso["acuracia"] < 0.9, (
        "LOSO quase perfeito numa representação sem conteúdo indica que a sessão "
        "de teste vazou para o treino; veio {:.3f}".format(loso["acuracia"])
    )


def test_representacao_de_conteudo_sobrevive_ao_loso():
    """O contraponto, sem ele o teste acima não prova nada.

    Um LOSO que reprovasse tudo também "puniria o canal", e seria inútil. Numa
    representação que carrega conteúdo e nenhum canal, o LOSO tem de ir bem.
    """
    X, y, sessoes = _dados_com_canal(forca_do_canal=0.0, forca_do_conteudo=1.0)
    loso = avaliar_loso(_knn(1), X, y, sessoes)
    assert loso["acuracia"] > 0.9, (
        "conteúdo separável e canal ausente: o LOSO deveria acertar quase tudo; "
        "veio {:.3f}".format(loso["acuracia"])
    )


def test_diferenca_loo_menos_loso_cresce_com_a_forca_do_canal():
    """`LOO − LOSO` quantifica a dependência de canal.

    Aqui se verifica a propriedade que a torna interpretável: ela cresce quando o
    canal pesa mais na representação (banco sintético). Nenhuma análise do estudo
    calcula nem relata essa diferença.
    """
    from src.evaluate import avaliar_loo

    diferencas = []
    for canal in (0.0, 1.0, 4.0):
        X, y, sessoes = _dados_com_canal(forca_do_canal=canal, forca_do_conteudo=1.0)
        loo = avaliar_loo(_knn(1), X, y)
        loso = avaliar_loso(_knn(1), X, y, sessoes)
        diferencas.append(loo["acuracia"] - loso["acuracia"])

    assert diferencas[0] <= diferencas[-1], (
        "a diferença LOO−LOSO deveria crescer com o peso do canal; veio {}".format(
            [round(d, 3) for d in diferencas]
        )
    )


# --------------------------------------------------------------------------
# Mecânica: dobras, cobertura e determinismo
# --------------------------------------------------------------------------

def test_cada_gravacao_e_avaliada_uma_vez_so():
    """Toda gravação entra numa dobra de teste, e em uma só."""
    X, y, sessoes = _dados_com_canal(n_sessoes=3, por_frase_por_sessao=2)
    resultado = avaliar_loso(_knn(1), X, y, sessoes)
    assert int(np.sum(resultado["matriz_confusao"])) == len(y)
    assert resultado["n_sessoes"] == 3


def test_a_sessao_de_teste_nunca_aparece_no_treino():
    """O invariante do esquema, verificado no classificador, não no papel.

    Um kNN com k=1 devolve o vizinho mais próximo. Se a sessão deixada de fora
    ainda estivesse no treino, cada ponto encontraria a si mesmo e a acurácia
    seria 1,000 mesmo com a representação puramente de canal, que é
    o cenário do primeiro teste.
    """
    X, y, sessoes = _dados_com_canal(forca_do_canal=1.0, forca_do_conteudo=0.0)
    resultado = avaliar_loso(_knn(1), X, y, sessoes)
    assert resultado["acuracia"] < 1.0, (
        "acurácia perfeita numa representação só-de-canal indica vazamento da "
        "sessão de teste para o treino"
    )


def test_e_deterministico():
    X, y, sessoes = _dados_com_canal()
    a = avaliar_loso(_knn(1), X, y, sessoes)
    b = avaliar_loso(_knn(1), X, y, sessoes)
    assert a["acuracia"] == b["acuracia"]
    assert a["matriz_confusao"] == b["matriz_confusao"]


def test_esquema_rotulado_corretamente():
    """O rótulo do esquema é o do esquema que rodou."""
    X, y, sessoes = _dados_com_canal()
    assert avaliar_loso(_knn(1), X, y, sessoes)["esquema"] == "loso"


# --------------------------------------------------------------------------
# Bordas: cada uma vira mensagem que orienta, não erro cru
# --------------------------------------------------------------------------

def test_uma_sessao_so_e_erro_que_explica_a_aritmetica():
    X, y, _ = _dados_com_canal(n_sessoes=1)
    with pytest.raises(ValueError, match="pelo menos 2 sessões diferentes"):
        avaliar_loso(_knn(1), X, y, [1] * len(y))


def test_vetor_de_sessoes_de_tamanho_errado_e_erro():
    X, y, sessoes = _dados_com_canal()
    with pytest.raises(ValueError, match="mesma ordem das gravações"):
        avaliar_loso(_knn(1), X, y, sessoes[:-1])


def test_sessao_com_frases_diferentes_e_erro_que_nomeia_o_desenho():
    """Se cada sessão gravou frases diferentes, o LOSO não se aplica.

    O desenho da coleta é que não serve ao esquema, e a mensagem diz isso.
    """
    X = np.random.default_rng(SEMENTE).normal(size=(6, 4))
    y = ["a", "a", "a", "b", "b", "b"]
    sessoes = [1, 1, 1, 2, 2, 2]  # sessão 1 só tem "a", sessão 2 só tem "b"
    with pytest.raises(ValueError, match="cada sessão gravou frases diferentes"):
        avaliar_loso(_knn(1), X, y, sessoes)


def test_uma_frase_so_e_erro():
    X = np.random.default_rng(SEMENTE).normal(size=(4, 4))
    with pytest.raises(ValueError, match="pelo menos 2 frases"):
        avaliar_loso(_knn(1), X, ["a"] * 4, [1, 1, 2, 2])


# --------------------------------------------------------------------------
# A porta: CondicaoPersonalizado com esquema="loso"
# --------------------------------------------------------------------------

def _banco(n_sessoes=2, com_sessoes=True):
    X, y, sessoes = _dados_com_canal(n_sessoes=n_sessoes)
    dados = {
        "embeddings": X,
        "rotulos": y,
        "divisao": {"treino": list(range(len(y))), "teste": [], "consistencia": []},
    }
    if com_sessoes:
        dados["sessoes"] = sessoes
    return {"P021": dados}


def test_condicao_com_loso_monta_preparo_com_sessoes():
    preparo = CondicaoPersonalizado(esquema="loso").montar(_banco(), "P021")
    assert preparo["esquema"] == "loso"
    assert len(preparo["sessoes"]) == len(preparo["y"])


def test_condicao_padrao_e_loso_e_loo_e_recusado():
    """O construtor sem argumento usa o LOSO, o único esquema da seleção registrada."""
    assert CondicaoPersonalizado().montar(_banco(), "P021")["esquema"] == "loso"
    with pytest.raises(ValueError, match="desconhecido"):
        CondicaoPersonalizado(esquema="loo")


def test_banco_sem_campo_sessao_vira_indisponivel_com_motivo():
    """Banco sem o campo `sessao` fica indisponível: inventar sessão inventaria o número."""
    with pytest.raises(CondicaoIndisponivel, match="não traz o número da sessão"):
        CondicaoPersonalizado(esquema="loso").montar(_banco(com_sessoes=False), "P021")


def test_uma_sessao_so_vira_indisponivel_com_motivo():
    with pytest.raises(CondicaoIndisponivel, match="1 sessão"):
        CondicaoPersonalizado(esquema="loso").montar(_banco(n_sessoes=1), "P021")


def test_esquema_invalido_e_recusado_na_construcao():
    with pytest.raises(ValueError, match="Esquema do personalizado desconhecido"):
        CondicaoPersonalizado(esquema="bootstrap")
