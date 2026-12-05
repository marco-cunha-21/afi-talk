"""Testes da grade fixa de seleção de configuração (`src/selecao.py`).

A grade desligada ou ausente é recusada: a configuração é sempre escolhida na
lista registrada, que o config do repositório traz ligada.

Os demais testes fixam a regra da seleção: a nota é a UAR das previsões das
rodadas de validação; o empate de UAR é desfeito pela acurácia e pelo top-3, e
só então pela ordem declarada da grade; a cobertura mínima é simétrica entre as
duas sessões de treino.
"""
import copy

import numpy as np
import pytest
import yaml

from conftest import RAIZ, banco_sintetico_com_grade_rasa
from conftest import banco_sintetico_so_personalizado
from src import selecao
from src.config import carregar_config
from src.pipeline import avaliar_a_grade
from src.selecao import escolher_melhores
from apoio_da_divisao import criar_divisao

SEED = 42
CAMADA_PLANTADA = 1


# ----------------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------------
@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    banco_sintetico_com_grade_rasa(cfg)  # ver conftest: extrator com poucas camadas
    banco_sintetico_so_personalizado(cfg)  # ver conftest: uma voz, sem transcritor
    cfg["caminhos"]["dados"] = str(tmp_path / "data")
    cfg["caminhos"]["exemplos"] = str(tmp_path / "data" / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "data" / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def com_grade(config, pontos, ativa=True, criterio="uar", minimo=2):
    """Liga a grade num config de teste, com pontos que cabem no banco sintético."""
    cfg = copy.deepcopy(config)
    cfg["condicoes"]["grade_fixa"] = {
        "ativa": ativa,
        "criterio": criterio,
        "minimo_por_frase_na_sessao": minimo,
        "pontos": pontos,
    }
    return cfg


PONTOS_PEQUENOS = [
    {"nome": "knn3_c1", "camada": 1, "classificador": "knn_k3"},
    {"nome": "knn3_c0", "camada": 0, "classificador": "knn_k3"},
    {"nome": "knn1_c1", "camada": 1, "classificador": "knn_k1"},
    {"nome": "knn5_c1", "camada": 1, "classificador": "knn_k5"},
    {"nome": "log_c1", "camada": 1, "classificador": "regressao_logistica"},
]


def estados_com_camada_plantada(n_por_classe=6, n_camadas=3, dim=4):
    rng = np.random.default_rng(SEED)
    classes = ["vamos_conversar", "estou_com_dor", "quero_pausa"]
    centros = {"vamos_conversar": 0.0, "estou_com_dor": 6.0, "quero_pausa": -6.0}
    rotulos, blocos = [], []
    for classe in classes:
        for _ in range(n_por_classe):
            camadas = rng.normal(0.0, 1.0, size=(n_camadas, dim))
            camadas[CAMADA_PLANTADA] = rng.normal(centros[classe], 0.3, size=dim)
            blocos.append(camadas)
            rotulos.append(classe)
    return np.stack(blocos).astype(np.float32), rotulos


@pytest.fixture()
def banco_plantado(config):
    estados, rotulos = estados_com_camada_plantada()
    return {
        "ENG001": {
            "estados": estados,
            "rotulos": rotulos,
            "divisao": criar_divisao(config, rotulos),
            "grupo": "afi",
            # duas sessões alternadas: a seleção deixa uma sessão de fora por vez
            "sessoes": [1 + (i % 2) for i in range(len(rotulos))],
        }
    }


def banco_de_duas_sessoes(n_por_sessao=4, dim=6, separacao=8.0, ruido=0.4):
    """Embeddings de 3 frases em 2 sessões, separáveis por construção."""
    rng = np.random.default_rng(SEED)
    classes = ["vamos_conversar", "estou_com_dor", "quero_pausa"]
    centros = {"vamos_conversar": 0.0, "estou_com_dor": separacao, "quero_pausa": -separacao}
    X, rotulos, sessoes = [], [], []
    for sessao in ("1", "2"):
        for classe in classes:
            for _ in range(n_por_sessao):
                X.append(rng.normal(centros[classe], ruido, size=dim))
                rotulos.append(classe)
                sessoes.append(sessao)
    return np.asarray(X), rotulos, sessoes


# ----------------------------------------------------------------------------
# Desligada, recusada
# ----------------------------------------------------------------------------
def test_o_config_do_repositorio_traz_a_grade_ligada():
    """A lista registrada só restringe a busca porque está ligada no config."""
    bruto = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
    assert bruto["condicoes"]["grade_fixa"]["ativa"] is True


def test_grade_desligada_e_recusada(config):
    cfg = copy.deepcopy(config)
    cfg["condicoes"]["grade_fixa"]["ativa"] = False
    with pytest.raises(ValueError, match="grade_fixa.ativa precisa ser true"):
        selecao.grade_do_config(cfg)


def test_config_sem_a_secao_e_recusado(config):
    """Config sem o bloco `grade_fixa` não tem lista: a seleção não roda."""
    cfg = copy.deepcopy(config)
    cfg["condicoes"].pop("grade_fixa", None)
    with pytest.raises(ValueError, match="grade_fixa.ativa precisa ser true"):
        selecao.grade_do_config(cfg)


# ----------------------------------------------------------------------------
# A grade ligada restringe a busca, e não some com nada
# ----------------------------------------------------------------------------
def test_ligada_so_avalia_as_combinacoes_da_grade(config, banco_plantado):
    cfg = com_grade(config, PONTOS_PEQUENOS)
    linhas = avaliar_a_grade(cfg, banco_plantado, "ENG001", checkpoint="fake")
    avaliadas = {
        (linha["camada"], linha["classificador"])
        for linha in linhas
        if linha["status"] in ("ok", "nao_aplicavel") and "classificador" in linha
    }
    assert avaliadas == {(p["camada"], p["classificador"]) for p in PONTOS_PEQUENOS}


def test_ligada_nao_avalia_combinacao_que_a_grade_nao_pediu(config, banco_plantado):
    """A camada 2 existe no banco e não está na grade: não pode aparecer."""
    cfg = com_grade(config, PONTOS_PEQUENOS)
    linhas = avaliar_a_grade(cfg, banco_plantado, "ENG001", checkpoint="fake")
    assert all(linha.get("camada") != 2 for linha in linhas)


def test_camada_da_grade_que_nao_existe_vira_linha_explicada(config, banco_plantado):
    """Ponto da grade sem camada correspondente vira linha com motivo, não some."""
    pontos = copy.deepcopy(PONTOS_PEQUENOS)
    pontos.append({"nome": "knn3_c99", "camada": 99, "classificador": "knn_k3"})
    cfg = com_grade(config, pontos)
    linhas = avaliar_a_grade(cfg, banco_plantado, "ENG001", checkpoint="fake")
    explicadas = [
        linha for linha in linhas
        if linha["status"] == "nao_aplicavel" and linha.get("camada") == 99
    ]
    assert len(explicadas) == 1
    assert "grade fixa" in explicadas[0]["motivo"]


# ----------------------------------------------------------------------------
# Validação da grade, cada erro nomeia o que fazer
# ----------------------------------------------------------------------------
def test_grade_pequena_demais_e_erro(config):
    cfg = com_grade(config, PONTOS_PEQUENOS[:4])
    with pytest.raises(ValueError, match="de 5 a 10 configurações"):
        selecao.grade_do_config(cfg)


def test_grade_grande_demais_e_erro(config):
    pontos = [
        {"nome": "p{}".format(i), "camada": i, "classificador": "knn_k3"}
        for i in range(11)
    ]
    cfg = com_grade(config, pontos)
    with pytest.raises(ValueError, match="de 5 a 10 configurações"):
        selecao.grade_do_config(cfg)


def test_ponto_repetido_e_erro(config):
    pontos = copy.deepcopy(PONTOS_PEQUENOS)
    pontos.append({"nome": "outro_nome", "camada": 1, "classificador": "knn_k3"})
    cfg = com_grade(config, pontos)
    with pytest.raises(ValueError, match="repete a configuração"):
        selecao.grade_do_config(cfg)


def test_nome_repetido_e_erro(config):
    pontos = copy.deepcopy(PONTOS_PEQUENOS)
    pontos.append({"nome": "knn3_c1", "camada": 2, "classificador": "knn_k3"})
    cfg = com_grade(config, pontos)
    with pytest.raises(ValueError, match="mesmo nome em mais de um ponto"):
        selecao.grade_do_config(cfg)


def test_classificador_desligado_na_grade_e_erro(config):
    """Grade que aponta para classificador desativado é seleção que não roda."""
    cfg = com_grade(config, PONTOS_PEQUENOS)
    cfg["classificadores"]["regressao_logistica"]["ativo"] = False
    with pytest.raises(ValueError, match="não está ativo no config.yaml"):
        selecao.grade_do_config(cfg)


def test_criterio_desconhecido_e_erro(config):
    cfg = com_grade(config, PONTOS_PEQUENOS, criterio="acuracia")
    with pytest.raises(ValueError, match="grade_fixa.criterio"):
        selecao.grade_do_config(cfg)


def test_minimo_invalido_e_erro(config):
    cfg = com_grade(config, PONTOS_PEQUENOS, minimo=0)
    with pytest.raises(ValueError, match="minimo_por_frase_na_sessao"):
        selecao.grade_do_config(cfg)


def test_ponto_sem_campo_obrigatorio_e_erro(config):
    pontos = copy.deepcopy(PONTOS_PEQUENOS)
    pontos[0] = {"nome": "sem_camada", "classificador": "knn_k3"}
    cfg = com_grade(config, pontos)
    with pytest.raises(ValueError, match="não declara"):
        selecao.grade_do_config(cfg)


def test_dois_checkpoints_sem_checkpoint_no_ponto_e_erro(config):
    """Sem checkpoint no ponto, a grade de 5 viraria uma busca de 10 não declarada."""
    cfg = com_grade(config, PONTOS_PEQUENOS)
    cfg["embeddings"]["checkpoints"] = ["a", "b"]
    with pytest.raises(ValueError, match="checkpoints ativos e pontos da grade sem"):
        selecao.grade_do_config(cfg)


def test_checkpoint_desconhecido_no_ponto_e_erro(config):
    pontos = copy.deepcopy(PONTOS_PEQUENOS)
    pontos[0] = {**pontos[0], "checkpoint": "nao_existe"}
    cfg = com_grade(config, pontos)
    with pytest.raises(ValueError, match="não está em embeddings.checkpoints"):
        selecao.grade_do_config(cfg)


def test_a_grade_do_config_do_repositorio_e_valida():
    """A grade do repositório é válida e respeita o piso que o config declara."""
    cfg = copy.deepcopy(carregar_config())
    grade = selecao.grade_do_config(cfg)
    piso = cfg["condicoes"]["grade_fixa"]["minimo_de_pontos"]
    assert piso <= len(grade) <= selecao.MAXIMO_DE_PONTOS


# ----------------------------------------------------------------------------
# Empate resolve pela ordem declarada da grade
# ----------------------------------------------------------------------------
def linha(camada, clf, uar, acuracia=0.5, top3=1.0):
    return {
        "status": "ok",
        "condicao": "personalizado",
        "checkpoint": "fake",
        "camada": camada,
        "classificador": clf,
        "uar": uar,
        "acuracia": acuracia,
        "top3": top3,
    }


def test_empate_de_uar_cai_para_a_ordem_da_grade(config):
    grade = selecao.grade_do_config(com_grade(config, PONTOS_PEQUENOS))
    # knn3_c0 é a posição 1 da grade; knn1_c1 é a 2, empatadas em UAR
    linhas = [linha(1, "knn_k1", 0.8), linha(0, "knn_k3", 0.8)]
    melhor = escolher_melhores(linhas, grade=grade)["personalizado"]
    assert melhor["classificador"] == "knn_k3", (
        "empate tem de cair para a configuração mais simples declarada na grade"
    )


def test_a_nota_do_ranking_e_a_uar(config):
    """O ranking ordena pela UAR, não pela acurácia nem pela ordem da lista."""
    grade = selecao.grade_do_config(com_grade(config, PONTOS_PEQUENOS))
    linhas = [
        linha(1, "knn_k3", uar=0.60, acuracia=0.90),   # 1ª da grade, UAR menor
        linha(0, "knn_k3", uar=0.75, acuracia=0.10),   # 2ª da grade, UAR maior
    ]
    com = escolher_melhores(linhas, grade=grade)["personalizado"]
    assert com["camada"] == 0, "a nota é a UAR"
    assert com["uar"] == 0.75


def test_com_a_grade_ligada_o_empate_de_uar_vai_para_a_acuracia_antes_da_ordem(config):
    """Pré-registro, campo 15: UAR, depois acurácia, depois top-3, depois a
    ordem da lista. Ligar a grade restringe as configurações e não troca esse
    desempate."""
    grade = selecao.grade_do_config(com_grade(config, PONTOS_PEQUENOS))
    primeira = linha(1, "knn_k3", uar=0.70, acuracia=0.60)   # 1ª da grade
    segunda = linha(0, "knn_k3", uar=0.70, acuracia=0.80)    # 2ª, acurácia maior
    com = escolher_melhores([primeira, segunda], grade=grade)["personalizado"]
    assert com["camada"] == 0


def test_com_a_grade_ligada_o_top3_desempata_antes_da_ordem(config):
    grade = selecao.grade_do_config(com_grade(config, PONTOS_PEQUENOS))
    primeira = linha(1, "knn_k3", uar=0.70, acuracia=0.60, top3=0.80)
    segunda = linha(0, "knn_k3", uar=0.70, acuracia=0.60, top3=0.90)
    com = escolher_melhores([primeira, segunda], grade=grade)["personalizado"]
    assert com["camada"] == 0


def test_com_a_grade_ligada_e_tudo_igual_vence_a_primeira_da_lista(config):
    grade = selecao.grade_do_config(com_grade(config, PONTOS_PEQUENOS))
    primeira = linha(1, "knn_k3", uar=0.70, acuracia=0.60, top3=0.80)
    segunda = linha(0, "knn_k3", uar=0.70, acuracia=0.60, top3=0.80)
    com = escolher_melhores([segunda, primeira], grade=grade)["personalizado"]
    assert com["camada"] == 1


def test_linha_fora_da_grade_vai_para_o_fim(config):
    """O genérico não é ajustado: ele passa pelo ranking, não é selecionado."""
    grade = selecao.grade_do_config(com_grade(config, PONTOS_PEQUENOS))
    de_fora = linha(2, "knn_k3", uar=0.99)
    de_dentro = linha(1, "knn_k3", uar=0.10)
    melhor = escolher_melhores([de_fora, de_dentro], grade=grade)["personalizado"]
    assert melhor["camada"] == 1


def test_linha_sem_uar_vai_para_o_fim(config):
    grade = selecao.grade_do_config(com_grade(config, PONTOS_PEQUENOS))
    sem_nota = {**linha(0, "knn_k3", uar=0.0), "uar": None}
    com_nota = linha(1, "knn_k3", uar=0.10)
    melhor = escolher_melhores([sem_nota, com_nota], grade=grade)["personalizado"]
    assert melhor["camada"] == 1


# ----------------------------------------------------------------------------
# A cobertura que autoriza selecionar (requisito simétrico)
# ----------------------------------------------------------------------------
def test_cobertura_suficiente_quando_as_duas_sessoes_cumprem():
    _, rotulos, sessoes = banco_de_duas_sessoes(n_por_sessao=4)
    assert selecao.cobertura_das_sessoes(rotulos, sessoes, 2)["suficiente"] is True


def test_cobertura_insuficiente_nomeia_frase_e_sessao():
    _, rotulos, sessoes = banco_de_duas_sessoes(n_por_sessao=4)
    # deixa 'vamos_conversar' com 1 gravação na sessão 2
    manter = [
        i for i, (r, s) in enumerate(zip(rotulos, sessoes))
        if not (r == "vamos_conversar" and s == "2")
    ][:]
    indices_da_frase = [
        i for i, (r, s) in enumerate(zip(rotulos, sessoes))
        if r == "vamos_conversar" and s == "2"
    ][:1]
    manter = sorted(manter + indices_da_frase)
    rotulos = [rotulos[i] for i in manter]
    sessoes = [sessoes[i] for i in manter]

    cobertura = selecao.cobertura_das_sessoes(rotulos, sessoes, 2)
    assert cobertura["suficiente"] is False
    assert "vamos_conversar" in cobertura["motivo"]
    assert cobertura["faltantes"] == [
        {"frase": "vamos_conversar", "sessao": "2", "gravacoes": 1}
    ]


def test_cobertura_e_simetrica_um_lado_bom_nao_basta():
    """Uma sessão com cobertura suficiente não basta: as duas precisam cumprir."""
    rotulos = ["a"] * 5 + ["b"] * 5 + ["a"] + ["b"] * 3
    sessoes = ["1"] * 10 + ["2"] * 4
    cobertura = selecao.cobertura_das_sessoes(rotulos, sessoes, 2)
    assert cobertura["suficiente"] is False
    assert "cada sessão" in cobertura["motivo"]


def test_cobertura_com_numero_de_sessoes_diferente_de_dois():
    rotulos = ["a", "b"] * 6
    sessoes = ["1"] * 4 + ["2"] * 4 + ["3"] * 4
    cobertura = selecao.cobertura_das_sessoes(rotulos, sessoes, 2)
    assert cobertura["suficiente"] is False
    assert "dois sentidos" in cobertura["motivo"]


def test_cobertura_recusa_vetores_de_tamanhos_diferentes():
    with pytest.raises(ValueError, match="mesmas"):
        selecao.cobertura_das_sessoes(["a", "b"], ["1"], 2)


def test_minimo_do_config_vem_do_painel(config):
    cfg = com_grade(config, PONTOS_PEQUENOS, minimo=3)
    assert selecao.minimo_do_config(cfg) == 3


# ----------------------------------------------------------------------------
# Ponta a ponta: a grade atravessa `selecionar_configuracoes`
# ----------------------------------------------------------------------------
def test_selecionar_configuracoes_avalia_so_a_grade(config, tmp_path):
    """A grade vale no caminho completo, não só no núcleo da seleção."""
    from apoio_do_banco import fabrica_extrator_minusculo, seno
    from src.pipeline import selecionar_configuracoes

    frequencias = {"vamos_conversar": 200.0, "estou_com_dor": 800.0, "quero_pausa": 2500.0}
    sinais, rotulos = [], []
    for nome, freq in frequencias.items():
        for _ in range(4):
            sinais.append(seno(freq))
            rotulos.append(nome)
    conjuntos = ["treino", "treino", "treino", "teste"] * 3
    sessoes = [1, 2, 1, 3] * 3

    pontos = [
        {"nome": "knn3_c0", "camada": 0, "classificador": "knn_k3"},
        {"nome": "knn3_c1", "camada": 1, "classificador": "knn_k3"},
        {"nome": "knn1_c1", "camada": 1, "classificador": "knn_k1"},
        {"nome": "knn5_c1", "camada": 1, "classificador": "knn_k5"},
        {"nome": "log_c1", "camada": 1, "classificador": "regressao_logistica"},
    ]
    cfg = com_grade(config, pontos)
    saida = selecionar_configuracoes(
        cfg,
        {"ENG001": {"sinais": sinais, "rotulos": rotulos, "conjuntos": conjuntos,
                    "sessoes": sessoes}},
        "ENG001",
        metadados={"tipo": "validacao_de_engenharia", "dados": "sinteticos"},
        fabrica_extrator=fabrica_extrator_minusculo,
    )
    avaliadas = {
        (linha["camada"], linha["classificador"])
        for linha in saida["linhas"]
        if linha["status"] == "ok"
    }
    assert avaliadas <= {(p["camada"], p["classificador"]) for p in pontos}
    assert saida["melhores"]["personalizado"]["camada"] in (0, 1)


def test_frase_registrada_sem_nenhuma_gravacao_de_treino_leva_a_configuracao_padrao():
    """Campos 15 e 21: com onze frases registradas cobertas e a décima segunda sem nenhuma
    gravação de treino válida, a seleção não roda e vale a configuração padrão."""
    from src.config import carregar_config
    from src.selecao import regra_da_configuracao_padrao
    config = carregar_config()
    frases = sorted(config["frases_alvo"])
    rotulos, sessoes = [], []
    for f in frases[:-1]:
        for s in (1, 2):
            rotulos += [f] * 4
            sessoes += [s] * 4
    indices = list(range(len(rotulos)))
    r = regra_da_configuracao_padrao(config, rotulos, sessoes, indices)
    assert r["usa_padrao"] is True
    # campo 15: "the default configuration, the first on the list"; campo 23, item 4: "layer
    # 12 and one nearest neighbor"
    assert (r["padrao"]["camada"], r["padrao"]["classificador"]) == (12, "knn_k1")
    assert {(x["frase"], x["gravacoes"]) for x in r["cobertura"]["faltantes"]} == {
        (frases[-1], 0)}
    completos = rotulos + [frases[-1]] * 8
    r = regra_da_configuracao_padrao(config, completos, sessoes + [1] * 4 + [2] * 4,
                                     list(range(len(completos))))
    assert r["usa_padrao"] is False


def test_a_configuracao_padrao_e_a_primeira_da_lista_em_qualquer_ordem():
    """Campo 15: a padrão é a primeira da lista, não uma configuração fixa no código. Com a
    lista em outra ordem, a padrão acompanha o primeiro ponto."""
    import copy

    from src.config import carregar_config
    from src.selecao import regra_da_configuracao_padrao
    config = carregar_config()
    pontos = config["condicoes"]["grade_fixa"]["pontos"]
    for primeiro in range(len(pontos)):
        cfg = copy.deepcopy(config)
        ordem = pontos[primeiro:] + pontos[:primeiro]
        cfg["condicoes"]["grade_fixa"]["pontos"] = copy.deepcopy(ordem)
        r = regra_da_configuracao_padrao(cfg, ["a"], [1], [0])
        assert (r["padrao"]["camada"], r["padrao"]["classificador"]) == (
            ordem[0]["camada"], ordem[0]["classificador"])


def test_com_um_doador_so_vale_a_configuracao_padrao_com_o_motivo():
    """Campo 15: "With a single donor, the default configuration is used"."""
    from src.entre_pessoas_igualado import escolher_configuracao
    camada, nome, motivo = escolher_configuracao(
        {}, {}, [], ["P002"], None, (12, "knn_k1"))
    assert (camada, nome) == (12, "knn_k1")
    assert "configuração padrão" in motivo and "1 pessoa" in motivo
