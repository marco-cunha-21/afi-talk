"""Testes das três condições do estudo (src/conditions.py).

Os pontos metodológicos sob teste: cada condição consome somente o conjunto
de treino do split (anti-circularidade); o entre_pessoas exige 2+
participantes; e o genérico é caminho de transcrição (via própria, não
wav2vec+classificador), com transcritor injetável.
"""
import copy

import numpy as np
import pytest

from src.classifier import criar_knn
from src.conditions import (
    CONDICOES,
    CondicaoEntrePessoas,
    CondicaoGenerico,
    CondicaoIndisponivel,
    CondicaoPersonalizado,
    criar_condicoes,
)
from src.config import carregar_config
from src.evaluate import avaliar_preparo
from apoio_da_divisao import criar_divisao

SEED = 42
CLASSES = ("vamos_conversar", "estou_com_dor", "quero_pausa")


@pytest.fixture()
def config():
    return copy.deepcopy(carregar_config())


def participante(config, deslocamento=0.0, n_por_classe=8, grupo="afi"):
    """Participante sintético: aglomerados por frase + split 3 vias real.

    `deslocamento` desloca levemente os aglomerados para simular vozes
    diferentes que ainda compartilham a estrutura das frases.
    """
    rng = np.random.default_rng(SEED + int(deslocamento * 100))
    centros = {"vamos_conversar": 0.0, "estou_com_dor": 5.0, "quero_pausa": -5.0}
    X = np.vstack(
        [
            rng.normal(loc=c + deslocamento, scale=0.4, size=(n_por_classe, 8))
            for c in centros.values()
        ]
    ).astype(np.float32)
    rotulos = sum([[nome] * n_por_classe for nome in centros], [])
    return {
        "embeddings": X,
        "rotulos": rotulos,
        "grupo": grupo,
        "divisao": criar_divisao(config, rotulos),
        # duas sessões alternadas: o Personalizado avalia deixando uma sessão de fora
        "sessoes": [1 + (i % 2) for i in range(len(rotulos))],
    }


@pytest.fixture()
def banco_uma_pessoa(config):
    return {"ENG001": participante(config)}


@pytest.fixture()
def banco_duas_pessoas(config):
    return {"ENG001": participante(config), "outra_pessoa": participante(config, deslocamento=0.3)}


class TranscritorPorMarcador:
    """Mock injetável: lê o 'marcador' do sinal (valor constante) → texto.

    Permite controlar o que cada gravação 'diz', sem modelo real.
    """

    nome = "mock_marcador"

    def __init__(self, textos_por_marcador):
        self.textos = dict(textos_por_marcador)
        self.chamadas = []

    def transcrever(self, sinal, taxa):
        marcador = int(round(float(np.asarray(sinal)[0])))
        self.chamadas.append(marcador)
        return self.textos[marcador]


def banco_de_sinais_marcados(config, rotulos):
    """Banco na via de transcrição: o sinal i é np.full(marcador=i)."""
    sinais = [np.full(200, i, dtype=np.float32) for i in range(len(rotulos))]
    return {
        "ENG001": {
            "sinais": sinais,
            "rotulos": list(rotulos),
            "grupo": "afi",
            "divisao": criar_divisao(config, rotulos),
        }
    }


# ----------------------------------------------------------------------------
# Personalizado (a condição de interesse)
# ----------------------------------------------------------------------------
def test_personalizado_usa_somente_o_conjunto_de_treino(banco_uma_pessoa):
    dados = banco_uma_pessoa["ENG001"]
    preparo = CondicaoPersonalizado().montar(banco_uma_pessoa, "ENG001")

    indices_treino = dados["divisao"]["treino"]
    assert preparo["esquema"] == "loso"
    assert len(preparo["y"]) == len(indices_treino)
    # as linhas de X são as gravações do conjunto de treino
    assert np.array_equal(preparo["X"], np.asarray(dados["embeddings"])[indices_treino])
    # anti-circularidade: nada de teste/consistencia aqui
    rotulos_treino = [dados["rotulos"][i] for i in indices_treino]
    assert list(preparo["y"]) == rotulos_treino


def test_personalizado_roda_completo_com_uma_voz(banco_uma_pessoa):
    preparo = CondicaoPersonalizado().montar(banco_uma_pessoa, "ENG001")
    resultado = avaliar_preparo(preparo, criar_knn(1))
    assert resultado["condicao"] == "personalizado"
    assert resultado["alvo"] == "ENG001"
    assert resultado["acuracia"] == 1.0, "aglomerados separáveis → LOSO perfeito"


def test_personalizado_alvo_inexistente_e_erro(banco_uma_pessoa):
    with pytest.raises(ValueError, match="não está no banco"):
        CondicaoPersonalizado().montar(banco_uma_pessoa, "ninguem")


# ----------------------------------------------------------------------------
# Entre-pessoas (o controle), pronto, porém protegido
# ----------------------------------------------------------------------------
def test_entre_pessoas_com_uma_voz_avisa_e_nao_roda(banco_uma_pessoa):
    with pytest.raises(CondicaoIndisponivel, match="2\\+ pessoas"):
        CondicaoEntrePessoas().montar(banco_uma_pessoa, "ENG001")


def test_entre_pessoas_com_duas_pessoas_fica_indisponivel(banco_duas_pessoas):
    """A seleção do Entre-pessoas usa só os outros participantes e deixa uma
    outra pessoa de fora por vez. Com uma só outra pessoa não há como escolher
    sem o alvo: indisponível, com o motivo, em vez de olhar o alvo."""
    with pytest.raises(CondicaoIndisponivel, match="2\\+ outras pessoas"):
        CondicaoEntrePessoas().montar(banco_duas_pessoas, "ENG001")


def test_entre_pessoas_com_tres_pessoas_roda_completo_sem_o_alvo(config):
    banco = {
        "ENG001": participante(config),
        "outra_pessoa": participante(config, deslocamento=0.3),
        "terceira": participante(config, deslocamento=0.2),
    }
    preparo = CondicaoEntrePessoas().montar(banco, "ENG001")

    assert preparo["esquema"] == "entre_os_outros"
    # a seleção vê só as gravações de treino das outras duas pessoas...
    n_outros = sum(len(banco[p]["divisao"]["treino"]) for p in ("outra_pessoa", "terceira"))
    assert len(preparo["y"]) == n_outros
    assert sorted(set(preparo["pessoas"])) == ["outra_pessoa", "terceira"]
    # ...e o alvo não aparece em lugar nenhum do preparo, exceto como nome
    assert "ENG001" not in preparo["pessoas"]

    resultado = avaliar_preparo(preparo, criar_knn(1))
    assert resultado["condicao"] == "entre_pessoas"
    assert resultado["esquema"] == "entre_os_outros"
    assert resultado["acuracia"] > 0.8, (
        "aglomerados quase iguais entre pessoas → o controle deve generalizar aqui"
    )


def test_entre_pessoas_nunca_treina_com_dados_do_alvo(config):
    """A definição do controle: zero calibração nos exemplos da própria pessoa.
    Também zero exemplo do alvo na seleção."""
    banco = {
        "ENG001": participante(config),
        "outra_pessoa": participante(config, deslocamento=0.3),
        "terceira": participante(config, deslocamento=0.2),
    }
    preparo = CondicaoEntrePessoas().montar(banco, "ENG001")
    X_eng001 = np.asarray(banco["ENG001"]["embeddings"])

    for linha in preparo["X"]:
        assert not any(np.array_equal(linha, gravacao) for gravacao in X_eng001), (
            "nenhuma gravação do alvo pode estar na seleção do entre_pessoas"
        )


# ----------------------------------------------------------------------------
# Genérico (o piso), via de transcrição, não wav2vec+classificador
# ----------------------------------------------------------------------------
def test_generico_e_via_de_transcricao_e_roda_com_uma_pessoa(config):
    """O genérico transcreve e casa com as frases-alvo: não usa embeddings,
    não usa classificador, não usa exemplo de ninguém, e roda com 1 pessoa.
    """
    frases = config["frases_alvo"]
    primeira, segunda = sorted(frases)[:2]
    rotulos = [primeira] * 3 + [segunda] * 3
    banco = banco_de_sinais_marcados(config, rotulos)
    transcritor = TranscritorPorMarcador(
        {i: frases[rotulos[i]] for i in range(len(rotulos))}
    )

    condicao = CondicaoGenerico(
        transcritor=transcritor, frases_definidas=config.get("frases_alvo"), taxa=16000
    )
    assert condicao.via == "transcricao"
    preparo = condicao.montar(banco, "ENG001")

    assert preparo["esquema"] == "transcricao"
    assert "X" not in preparo and "X_treino" not in preparo, (
        "via de transcrição: nenhum embedding entra no preparo"
    )
    assert preparo["frases_por_fallback"] == [], (
        "todas as frases vieram do config: nenhum fallback a reportar"
    )
    resultado = avaliar_preparo(preparo)  # sem classificador, via própria
    assert resultado["condicao"] == "generico"
    assert resultado["acuracia"] == 1.0, "transcrição perfeita → casamento perfeito"


def test_generico_avalia_somente_o_conjunto_de_treino(config):
    """Comparabilidade + anti-circularidade: o genérico é avaliado nas mesmas
    gravações das outras condições (o treino do alvo), teste/consistência
    ficam intocados, mesmo numa condição que não treina em nada."""
    rotulos = ["vamos_conversar"] * 4 + ["estou_com_dor"] * 4
    banco = banco_de_sinais_marcados(config, rotulos)
    transcritor = TranscritorPorMarcador({i: "x" for i in range(len(rotulos))})

    # O banco é do grupo "afi": as frases têm de estar definidas; o fallback
    # rótulo → frase só vale para engenharia.
    condicao = CondicaoGenerico(transcritor=transcritor, taxa=16000,
                                frases_definidas={"vamos_conversar": "vamos conversar",
                                                  "estou_com_dor": "estou com dor"})
    preparo = condicao.montar(banco, "ENG001")

    indices_treino = banco["ENG001"]["divisao"]["treino"]
    assert len(preparo["sinais"]) == len(indices_treino)
    marcadores = [int(sinal[0]) for sinal in preparo["sinais"]]
    assert marcadores == indices_treino, (
        "os sinais do preparo são os do conjunto de treino"
    )
    assert preparo["rotulos"] == [rotulos[i] for i in indices_treino]


def test_generico_sem_transcritor_falha_orientando(config, banco_uma_pessoa):
    """Sem transcritor o genérico não roda 'de mentira': montar falha
    orientando (a varredura resolve a ponte real; testes injetam mock)."""
    rotulos = ["a"] * 2 + ["b"] * 2
    banco = banco_de_sinais_marcados(config, rotulos)
    with pytest.raises(ValueError, match="precisa de um transcritor"):
        CondicaoGenerico(transcritor=None, taxa=16000).montar(banco, "ENG001")


def test_generico_usa_fallback_de_frases_quando_nao_definidas(config):
    rotulos = ["frase_nova"] * 2 + ["outra_frase"] * 2
    banco = banco_de_sinais_marcados(config, rotulos)
    banco["ENG001"]["grupo"] = "engenharia"  # o fallback só vale para engenharia
    transcritor = TranscritorPorMarcador({i: "frase nova" for i in range(len(rotulos))})

    preparo = CondicaoGenerico(transcritor=transcritor, taxa=16000).montar(banco, "ENG001")
    assert preparo["frases_alvo"]["frase_nova"] == "frase nova", "fallback _ → espaço"
    assert preparo["frases_alvo"]["outra_frase"] == "outra frase"
    assert preparo["frases_por_fallback"] == ["frase_nova", "outra_frase"], (
        "o preparo registra quais rótulos caíram no fallback (auditoria)"
    )


def test_generico_alvo_inexistente_e_erro(config):
    banco = banco_de_sinais_marcados(config, ["a", "b"])
    transcritor = TranscritorPorMarcador({0: "a", 1: "b"})
    with pytest.raises(ValueError, match="não está no banco"):
        CondicaoGenerico(transcritor=transcritor, taxa=16000).montar(banco, "ninguem")


# ----------------------------------------------------------------------------
# Montagem pelo config
# ----------------------------------------------------------------------------
def test_criar_condicoes_com_o_config_real(config):
    condicoes = criar_condicoes(config)
    nomes = [c.nome for c in condicoes]
    assert nomes == config["condicoes"]["ativas"]
    assert "personalizado" in nomes


def test_criar_condicoes_com_as_tres_do_desenho(config):
    config["condicoes"]["ativas"] = ["personalizado", "entre_pessoas", "generico"]
    transcritor = TranscritorPorMarcador({})
    condicoes = criar_condicoes(config, transcritor=transcritor)
    assert [c.nome for c in condicoes] == ["personalizado", "entre_pessoas", "generico"]
    assert [c.via for c in condicoes] == ["embeddings", "embeddings", "transcricao"]

    generico = condicoes[-1]
    assert generico.transcritor is transcritor, "o transcritor injetado chega à condição"
    assert generico.frases_definidas == config.get("frases_alvo"), (
        "as frases-alvo do config chegam à condição"
    )


def test_condicao_desconhecida_e_erro(config):
    config["condicoes"]["ativas"] = ["personalizado", "hibrida"]
    with pytest.raises(ValueError, match="hibrida"):
        criar_condicoes(config)


def test_nenhuma_condicao_ativa_e_erro(config):
    config["condicoes"]["ativas"] = []
    with pytest.raises(ValueError, match="vazio"):
        criar_condicoes(config)


def test_registro_tem_as_condicoes_do_desenho():
    """As três condições do estudo, e nada de 'hibrido' (fora do desenho)."""
    assert set(CONDICOES) == {"personalizado", "entre_pessoas", "generico"}


# ----------------------------------------------------------------------------
# Grupo: o entre-pessoas treina só dentro do mesmo grupo, não em engenharia
# ----------------------------------------------------------------------------
def test_entre_pessoas_nao_treina_em_grupo_diferente(config):
    """Com AFI e típico no mesmo banco, o controle de um participante com AFI
    não pode treinar em vozes típicas.

    Sem o filtro, `outros` seria todo mundo do banco e a contaminação seria
    silenciosa: a acurácia sairia e iria para o quadro e para o ganho.
    """
    banco = {
        "afi01": participante(config, grupo="afi"),
        "tip01": participante(config, deslocamento=0.3, grupo="tipico"),
    }
    with pytest.raises(CondicaoIndisponivel, match="mesmo grupo"):
        CondicaoEntrePessoas().montar(banco, "afi01")


def test_entre_pessoas_avisa_que_ha_gente_de_outro_grupo(config):
    """A mensagem distingue 'banco vazio' de 'só tem gente de outro grupo'."""
    banco = {
        "afi01": participante(config, grupo="afi"),
        "tip01": participante(config, deslocamento=0.3, grupo="tipico"),
    }
    try:
        CondicaoEntrePessoas().montar(banco, "afi01")
    except CondicaoIndisponivel as erro:
        assert "grupo diferente" in str(erro)
        assert "'afi'" in str(erro)
    else:
        # Sem este else o teste passaria vazio: as asserções vivem dentro do
        # `except`, então se `montar` não levantar (o defeito
        # relevante, contaminação entre grupos passando batido) o corpo do except
        # não roda e o teste "passa" sem ter verificado nada.
        pytest.fail(
            "montar() NÃO levantou CondicaoIndisponivel, com uma só pessoa do grupo "
            "do alvo a condição tem de ficar indisponível, e o aviso sobre gente de "
            "outro grupo tem de aparecer no motivo"
        )


def test_entre_pessoas_treina_nos_do_mesmo_grupo_ignorando_os_outros(config):
    """Com 3 do mesmo grupo + 1 de outro, a seleção usa só os 2 outros do grupo."""
    banco = {
        "afi01": participante(config, grupo="afi"),
        "afi02": participante(config, deslocamento=0.2, grupo="afi"),
        "afi03": participante(config, deslocamento=0.1, grupo="afi"),
        "tip01": participante(config, deslocamento=0.9, grupo="tipico"),
    }
    preparo = CondicaoEntrePessoas().montar(banco, "afi01")
    n_treino_outros = sum(len(banco[p]["divisao"]["treino"]) for p in ("afi02", "afi03"))
    assert len(preparo["y"]) == n_treino_outros, (
        "a seleção deveria ter só as gravações de afi02 e afi03, tip01 é de outro grupo"
    )


def test_entre_pessoas_nunca_treina_em_voz_de_engenharia(config):
    """Voz de engenharia não entra no controle nem quando é do 'mesmo grupo'.

    O alvo de engenharia é recusado por inteiro: seria um número sem
    significado científico.
    """
    banco = {
        "ENG008": participante(config, grupo="engenharia"),
        "ENG002": participante(config, deslocamento=0.2, grupo="engenharia"),
    }
    # match= com a frase exclusiva desta recusa. "grupo 'engenharia'" também
    # aparece na mensagem de "exige 2+ pessoas do grupo 'engenharia'", e com ele o
    # teste passaria mesmo se a recusa por engenharia fosse removida: substring que
    # casa com mensagem vizinha deixa a troca passar.
    with pytest.raises(CondicaoIndisponivel, match="não roda sobre vozes de engenharia"):
        CondicaoEntrePessoas().montar(banco, "ENG008")

    # e a recusa tem de ser por ser engenharia, não por falta de gente: com 5 vozes
    # de engenharia no banco, ainda assim recusa
    banco_cheio = {
        "ENG{:03d}".format(i): participante(config, deslocamento=0.1 * i, grupo="engenharia")
        for i in range(1, 6)
    }
    with pytest.raises(CondicaoIndisponivel, match="não roda sobre vozes de engenharia"):
        CondicaoEntrePessoas().montar(banco_cheio, "ENG001")


def test_engenharia_no_banco_nao_contamina_o_treino_de_participante_real(config):
    banco = {
        "afi01": participante(config, grupo="afi"),
        "afi02": participante(config, deslocamento=0.2, grupo="afi"),
        "afi03": participante(config, deslocamento=0.1, grupo="afi"),
        "ENG002": participante(config, deslocamento=0.5, grupo="engenharia"),
    }
    preparo = CondicaoEntrePessoas().montar(banco, "afi01")
    assert len(preparo["y"]) == sum(
        len(banco[p]["divisao"]["treino"]) for p in ("afi02", "afi03")
    ), (
        "a voz de engenharia entrou no treino do controle"
    )


def test_alvo_sem_grupo_no_banco_e_erro_barulhento(config):
    """Banco montado à mão sem grupo não roda sem aviso."""
    dados = participante(config)
    del dados["grupo"]
    with pytest.raises(ValueError, match="está sem grupo"):
        CondicaoEntrePessoas().montar({"x": dados, "y": participante(config)}, "x")


def test_filtro_por_grupo_convive_com_os_campos_novos_do_sidecar(config):
    """Regressão de integração: o filtro por grupo tem de continuar funcionando
    quando o banco traz `sessoes` e `condicoes`. Assimétrico: o alvo tem 2 sessões, o do mesmo
    grupo tem 1, e o de outro grupo tem 3, se algum código confundir os vetores
    entre participantes, os tamanhos denunciam."""
    banco = {
        "afi_alvo": {
            "embeddings": np.eye(6)[:, :3],
            "rotulos": ["a", "a", "b", "b", "c", "c"],
            "divisao": {"treino": [0, 2, 4], "teste": [1, 3], "consistencia": [5]},
            "grupo": "afi",
            "sessoes": [1, 1, 1, 2, 2, 2],
            "condicoes": [{"dispositivo": "iPhone"}] * 6,
        },
        "afi_outro": {
            "embeddings": np.eye(6)[:, :3],
            "rotulos": ["a", "a", "b", "b", "c", "c"],
            "divisao": {"treino": [0, 1, 2, 3], "teste": [4], "consistencia": [5]},
            "grupo": "afi",
            "sessoes": [1] * 6,
            "condicoes": [{}] * 6,
        },
        "afi_terceiro": {
            "embeddings": np.eye(6)[:, :3],
            "rotulos": ["a", "a", "b", "b", "c", "c"],
            "divisao": {"treino": [0, 2, 4, 5], "teste": [1], "consistencia": [3]},
            "grupo": "afi",
            "sessoes": [1, 1, 2, 2, 2, 2],
            "condicoes": [{}] * 6,
        },
        "tipico_excluido": {
            "embeddings": np.eye(6)[:, :3],
            "rotulos": ["a", "a", "b", "b", "c", "c"],
            "divisao": {"treino": [0, 1, 2], "teste": [3, 4], "consistencia": [5]},
            "grupo": "tipico",
            "sessoes": [1, 1, 2, 2, 3, 3],
            "condicoes": [{}] * 6,
        },
    }
    preparo = CondicaoEntrePessoas().montar(banco, "afi_alvo")
    # seleciona só nos do mesmo grupo: 4 de afi_outro + 4 de afi_terceiro
    assert len(preparo["X"]) == 8, (
        "a seleção tem de vir só de afi_outro e afi_terceiro (4 + 4 de treino), o "
        "típico é excluído e o alvo não entra"
    )
    assert preparo["pessoas"] == ["afi_outro"] * 4 + ["afi_terceiro"] * 4


# ----------------------------------------------------------------------------
# A voz de engenharia não entra no pool
#
# Estes testes são de chamada direta no motor. O motor já protege com o filtro
# por grupo; os testes pinam essa trava como contrato público, em vez de deixá-la
# depender da leitura do corpo de `montar`.
# ----------------------------------------------------------------------------
def test_voz_de_engenharia_nao_entra_no_pool_de_um_alvo_real(config):
    """Chamada direta no motor: `ENG001` não pode treinar o controle de `P001`.

    O teste conta os exemplos de treino: com dois participantes `afi` o pool tem
    o dobro do que tem com um só. Se a voz de engenharia entrasse, o número subiria de
    novo; é o modo de detectar contaminação sem depender do nome do atributo.
    """
    so_o_par = {
        "P001": participante(config, grupo="afi"),
        "P002": participante(config, deslocamento=0.3, grupo="afi"),
        "P003": participante(config, deslocamento=0.2, grupo="afi"),
    }
    com_engenharia = dict(so_o_par, ENG001=participante(config, deslocamento=0.6, grupo="engenharia"))

    limpo = CondicaoEntrePessoas().montar(so_o_par, "P001")
    contaminado = CondicaoEntrePessoas().montar(com_engenharia, "P001")
    assert len(contaminado["y"]) == len(limpo["y"]), (
        "a voz de engenharia entrou no pool do entre-pessoas: {} exemplos contra {}".format(
            len(contaminado["y"]), len(limpo["y"])
        )
    )


def test_alvo_de_engenharia_e_recusado_e_nao_apenas_esvaziado(config):
    """O lado oposto: alvo de engenharia tem de dar erro nomeando o motivo.

    Se ele apenas devolvesse pool vazio, a condição sairia como 'indisponível' e
    pareceria falta de dados, mascarando violação de desenho como carência."""
    banco = {
        "ENG001": participante(config, grupo="engenharia"),
        "ENG002": participante(config, deslocamento=0.3, grupo="engenharia"),
    }
    with pytest.raises(CondicaoIndisponivel, match="engenharia"):
        CondicaoEntrePessoas().montar(banco, "ENG001")
