"""A seleção da configuração por participante (campo 15), executada em `src/pipeline.py`.

`avaliar_a_grade` avalia as configurações da lista registrada nas rodadas entre as sessões de
treino (LOSO); `selecionar_configuracoes` extrai os estados, junta a linha do Genérico, escolhe
pela regra de `src/selecao.py` (UAR, acurácia, top-3, ordem da lista), aplica a configuração
padrão do Personalizado (cobertura) e a do Entre-pessoas (um doador, ou nenhuma configuração
avaliável), registra a não convergência da regressão logística e grava o `config_usado.yaml` e
o `varredura.json`, que o treino e a avaliação leem.

Dados sintéticos (vetores aleatórios e senoides) e um wav2vec2 minúsculo injetado; nada aqui
diz algo sobre AFI.
"""
import copy
import json

import numpy as np
import pytest
import yaml

from apoio_do_banco import fabrica_extrator_minusculo, seno
from conftest import GRADE_RASA, banco_sintetico_com_grade_rasa
from src import selecao
from src.config import carregar_config
from src.pipeline import avaliar_a_grade, selecionar_configuracoes

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SEED = 42
CAMADA_PLANTADA = 1
CLASSES = ("grave", "media", "aguda")
FREQ = {"grave": 220.0, "media": 880.0, "aguda": 3000.0}


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    banco_sintetico_com_grade_rasa(cfg)
    cfg["condicoes"]["ativas"] = ["personalizado"]
    cfg["embeddings"]["checkpoints"] = ["ckpt_teste"]
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


# ----------------------------------------------------------------------------
# Bancos sintéticos
# ----------------------------------------------------------------------------
def _estados_plantados(semente=SEED, n_por_sessao=3, n_camadas=3, dim=4, marca=0.0):
    """Estados em que só a CAMADA_PLANTADA separa as frases; duas sessões de treino."""
    rng = np.random.default_rng(semente)
    centros = {"grave": 0.0, "media": 6.0, "aguda": -6.0}
    blocos, rotulos, sessoes = [], [], []
    for sessao in (1, 2):
        for classe in CLASSES:
            for _ in range(n_por_sessao):
                camadas = rng.normal(0.0, 1.0, size=(n_camadas, dim))
                camadas[CAMADA_PLANTADA] = rng.normal(centros[classe], 0.3, size=dim)
                camadas[:, -1] += marca
                blocos.append(camadas)
                rotulos.append(classe)
                sessoes.append(sessao)
    return np.stack(blocos).astype(np.float32), rotulos, sessoes


def _pessoa_em_estados(semente=SEED, grupo="afi"):
    estados, rotulos, sessoes = _estados_plantados(semente)
    return {"estados": estados, "rotulos": rotulos, "sessoes": sessoes, "grupo": grupo,
            "divisao": {"treino": list(range(len(rotulos))), "teste": [],
                        "consistencia": []}}


def _pessoa_em_audio(sessoes_de_treino=(1, 2), por_sessao=2, grupo="afi", amplitude=0.5):
    """Senoides: `por_sessao` gravações de treino de cada frase em cada sessão, e uma de
    teste por frase numa sessão posterior."""
    sinais, rotulos, conjuntos, sessoes = [], [], [], []
    for sessao in sessoes_de_treino:
        for classe in CLASSES:
            for i in range(por_sessao):
                sinais.append(seno(FREQ[classe], amplitude=amplitude - 0.03 * i))
                rotulos.append(classe)
                conjuntos.append("treino")
                sessoes.append(sessao)
    for classe in CLASSES:
        sinais.append(seno(FREQ[classe], amplitude=amplitude))
        rotulos.append(classe)
        conjuntos.append("teste")
        sessoes.append(max(sessoes_de_treino) + 1)
    return {"sinais": sinais, "rotulos": rotulos, "conjuntos": conjuntos,
            "sessoes": sessoes, "grupo": grupo}


def _ler_varredura(saida):
    with open(saida["pasta"] / "varredura.json", encoding="utf-8") as arquivo:
        return json.load(arquivo)


# ----------------------------------------------------------------------------
# avaliar_a_grade: as configurações da lista, nas rodadas entre as sessões
# ----------------------------------------------------------------------------
def test_a_grade_aponta_a_camada_plantada_com_as_rodadas_entre_sessoes(config):
    banco = {"P001": _pessoa_em_estados()}
    linhas = avaliar_a_grade(config, banco, "P001", checkpoint="ckpt_teste")
    oks = [linha for linha in linhas if linha["status"] == "ok"]
    assert sorted((l["camada"], l["classificador"]) for l in oks) == sorted(
        (p["camada"], p["classificador"]) for p in GRADE_RASA), "só as quatro da lista"
    assert all(l["esquema"] == "loso" for l in oks)
    assert all(l["n"] == 18 for l in oks), "as duas rodadas juntas cobrem todo o treino"
    melhor = selecao.escolher_melhores(linhas, selecao.grade_do_config(config))
    assert melhor["personalizado"]["camada"] == CAMADA_PLANTADA
    assert melhor["personalizado"]["acuracia"] == 1.0
    ruidosas = [l["acuracia"] for l in oks if l["camada"] != CAMADA_PLANTADA]
    assert float(np.mean(ruidosas)) < 0.7, "camada de ruído não pode acertar tanto"


def test_camada_da_lista_que_o_checkpoint_nao_expoe_vira_linha_explicada(config):
    """Camada igual ao número de estados: não existe; vira linha com motivo, não some."""
    config["condicoes"]["grade_fixa"]["pontos"][3] = {
        "nome": "log_c3", "camada": 3, "classificador": "regressao_logistica"}
    linhas = avaliar_a_grade(config, {"P001": _pessoa_em_estados()}, "P001", "ckpt_teste")
    explicadas = [l for l in linhas if l["status"] == "nao_aplicavel" and l["camada"] == 3]
    assert len(explicadas) == 1 and "grade fixa" in explicadas[0]["motivo"]
    assert len([l for l in linhas if l["status"] == "ok"]) == 3


def test_entre_pessoas_sem_doador_vira_linha_indisponivel(config):
    config["condicoes"]["ativas"] = ["personalizado", "entre_pessoas"]
    linhas = avaliar_a_grade(config, {"P001": _pessoa_em_estados()}, "P001", "ckpt_teste")
    indisponiveis = [l for l in linhas if l["status"] == "indisponivel"]
    assert len(indisponiveis) == 1 and indisponiveis[0]["condicao"] == "entre_pessoas"
    assert "personalizado" in selecao.escolher_melhores(
        linhas, selecao.grade_do_config(config))


def test_entre_pessoas_com_dois_doadores_e_avaliado_deixando_um_de_fora(config):
    config["condicoes"]["ativas"] = ["personalizado", "entre_pessoas"]
    banco = {p: _pessoa_em_estados(SEED + i) for i, p in enumerate(("P001", "P002", "P003"))}
    linhas = avaliar_a_grade(config, banco, "P001", "ckpt_teste")
    do_entre = [l for l in linhas if l.get("condicao") == "entre_pessoas"]
    assert len(do_entre) == 4 and all(l["status"] == "ok" for l in do_entre)
    assert all(l["esquema"] == "entre_os_outros" for l in do_entre)


def test_metadado_do_participante_chega_ao_filtro_por_grupo(config):
    """O `grupo` atravessa as remontagens do banco: doador de outro grupo não doa."""
    config["condicoes"]["ativas"] = ["entre_pessoas"]
    banco = {"P001": _pessoa_em_estados(1), "P002": _pessoa_em_estados(2),
             "P101": _pessoa_em_estados(3, grupo="tipico"),
             "P102": _pessoa_em_estados(4, grupo="tipico")}
    linhas = avaliar_a_grade(config, banco, "P001", "ckpt_teste")
    assert [l["status"] for l in linhas] == ["indisponivel"]


def test_estados_corrompidos_e_banco_vazio_sao_erro(config):
    banco = {"P001": _pessoa_em_estados()}
    banco["P001"]["estados"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN/Inf"):
        avaliar_a_grade(config, banco, "P001", "ckpt_teste")
    with pytest.raises(ValueError, match="vazio"):
        avaliar_a_grade(config, {}, "P001", "ckpt_teste")


@pytest.mark.parametrize("camadas", ["24", 24, ["x"]])
def test_camadas_invalidas_no_config_sao_erro_de_config(config, camadas):
    config["embeddings"]["camadas"] = camadas
    with pytest.raises(ValueError, match="embeddings.camadas"):
        avaliar_a_grade(config, {"P001": _pessoa_em_estados()}, "P001", "ckpt_teste")


# ----------------------------------------------------------------------------
# selecionar_configuracoes: do áudio ao varredura.json
# ----------------------------------------------------------------------------
def test_a_selecao_grava_o_config_usado_e_o_varredura_json(config):
    saida = selecionar_configuracoes(
        config, {"P001": _pessoa_em_audio()}, "P001",
        metadados={"participantes_da_varredura": ["P001"]},
        fabrica_extrator=fabrica_extrator_minusculo)
    pasta = saida["pasta"]
    assert sorted(p.name for p in pasta.iterdir()) == ["config_usado.yaml", "varredura.json"]
    with open(pasta / "config_usado.yaml", encoding="utf-8") as arquivo:
        assert yaml.safe_load(arquivo) == config
    gravado = _ler_varredura(saida)
    assert sorted(gravado) == ["linhas", "melhores", "metadados", "perfil_do_alvo"]
    meta = gravado["metadados"]
    assert meta["participantes_da_varredura"] == ["P001"]
    assert meta["selecao_do_personalizado"]["usa_configuracao_padrao"] is False
    assert meta["convergencia_da_regressao_logistica"]["ajustes"] > 0
    assert gravado["perfil_do_alvo"]["sessoes"] == [1, 2, 3]
    assert all("resultado" not in l for l in gravado["linhas"]), "json enxuto"
    oks = [l for l in gravado["linhas"] if l["status"] == "ok"]
    assert len(oks) == 4 and all(l["n"] == 12 for l in oks), "só as gravações de treino"
    escolhida = gravado["melhores"]["personalizado"]
    assert (escolhida["camada"], escolhida["classificador"]) == (
        saida["melhores"]["personalizado"]["camada"],
        saida["melhores"]["personalizado"]["classificador"])
    assert "selecao" not in escolhida, "com cobertura, a vencedora sai pela nota"


def test_empate_de_nota_fica_com_a_primeira_da_lista(config):
    """As senoides separam as frases em toda camada: as quatro empatam em UAR, acurácia e
    top-3, e vence a primeira da lista."""
    saida = selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                     fabrica_extrator=fabrica_extrator_minusculo)
    oks = [l for l in saida["linhas"] if l["status"] == "ok"]
    assert len({(l["uar"], l["acuracia"], l["top3"]) for l in oks}) == 1
    escolhida = saida["melhores"]["personalizado"]
    assert (escolhida["camada"], escolhida["classificador"]) == (1, "knn_k1")


def test_sem_cobertura_o_personalizado_usa_a_configuracao_padrao(config):
    """Campo 15: sem duas gravações válidas de cada frase em cada sessão de treino, vale a
    primeira da lista, com o motivo; uma sessão de treino só, as rodadas nem rodam."""
    saida = selecionar_configuracoes(
        config, {"P001": _pessoa_em_audio(sessoes_de_treino=(1,))}, "P001",
        fabrica_extrator=fabrica_extrator_minusculo)
    escolhida = saida["melhores"]["personalizado"]
    assert escolhida["selecao"] == "configuracao_padrao"
    assert (escolhida["camada"], escolhida["classificador"]) == (1, "knn_k1")
    assert escolhida["uar"] is None and "sem_nota" in escolhida
    bloco = _ler_varredura(saida)["metadados"]["selecao_do_personalizado"]
    assert bloco["usa_configuracao_padrao"] is True and bloco["aplicavel"] is True
    assert bloco["configuracao_padrao"]["camada"] == 1
    assert "sessão" in bloco["motivo"]


def test_uma_gravacao_a_menos_numa_sessao_leva_a_padrao_mesmo_com_nota(config):
    pessoa = _pessoa_em_audio()
    for chave in ("sinais", "rotulos", "conjuntos", "sessoes"):
        del pessoa[chave][0]  # a primeira gravação de "grave" na sessão 1
    saida = selecionar_configuracoes(config, {"P001": pessoa}, "P001",
                                     fabrica_extrator=fabrica_extrator_minusculo)
    escolhida = saida["melhores"]["personalizado"]
    assert escolhida["selecao"] == "configuracao_padrao"
    assert escolhida["uar"] is not None, "a linha da padrão tem nota, e a nota não escolhe"
    assert escolhida["faltantes_da_cobertura"] == [
        {"frase": "grave", "sessao": "1", "gravacoes": 1}]


def test_entre_pessoas_com_um_doador_usa_a_configuracao_padrao(config):
    config["condicoes"]["ativas"] = ["personalizado", "entre_pessoas"]
    banco = {"P001": _pessoa_em_audio(), "P002": _pessoa_em_audio(amplitude=0.4)}
    saida = selecionar_configuracoes(config, banco, "P001",
                                     fabrica_extrator=fabrica_extrator_minusculo)
    escolhida = saida["melhores"]["entre_pessoas"]
    assert escolhida["selecao"] == "configuracao_padrao"
    assert (escolhida["camada"], escolhida["classificador"]) == (1, "knn_k1")
    assert escolhida["checkpoint"] == "ckpt_teste"
    assert escolhida["motivo_da_selecao"].startswith("um único doador (P002)")
    bloco = _ler_varredura(saida)["metadados"]["selecao_do_entre_pessoas"]
    assert bloco["doadores"] == ["P002"] and bloco["usa_configuracao_padrao"] is True


def test_entre_pessoas_sem_configuracao_avaliavel_usa_a_padrao():
    """Dois doadores e nenhuma linha avaliada do Entre-pessoas: a padrão, com o motivo."""
    config = carregar_config()
    melhores = {}
    bloco = selecao.aplicar_a_configuracao_padrao_do_entre_pessoas(
        config, {"P001": {"grupo": "afi"}, "P002": {"grupo": "afi"},
                 "P003": {"grupo": "afi"}}, "P001", melhores)
    assert bloco["doadores"] == ["P002", "P003"]
    assert "nenhuma configuração do Entre-pessoas pôde ser avaliada" in bloco["motivo"]
    assert (melhores["entre_pessoas"]["camada"],
            melhores["entre_pessoas"]["classificador"]) == (12, "knn_k1")


def test_entre_pessoas_com_vencedora_pela_nota_nao_e_trocado():
    config = carregar_config()
    melhores = {"entre_pessoas": {"camada": 18, "classificador": "regressao_logistica"}}
    assert selecao.aplicar_a_configuracao_padrao_do_entre_pessoas(
        config, {"P001": {"grupo": "afi"}, "P002": {"grupo": "afi"}}, "P001",
        melhores) is None
    assert melhores["entre_pessoas"]["camada"] == 18


def test_a_nao_convergencia_da_selecao_vai_ao_varredura_json(config):
    """Campo 15: a regressão logística que não converge vale como está, com o aviso
    registrado por seleção no varredura.json."""
    config["classificadores"]["regressao_logistica"]["max_iter"] = 1
    saida = selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                     fabrica_extrator=fabrica_extrator_minusculo)
    resumo = _ler_varredura(saida)["metadados"]["convergencia_da_regressao_logistica"]
    assert resumo["ajustes_sem_convergir"] > 0
    assert resumo["avisos"] and "max_iter=1" in resumo["avisos"][0]


def test_dois_checkpoints_sao_recusados_antes_de_extrair(config):
    config["embeddings"]["checkpoints"] = ["ckpt_a", "ckpt_b"]

    def fabrica_que_nao_pode_ser_chamada(*_):
        raise AssertionError("extraiu antes de recusar o config")

    with pytest.raises(ValueError, match="um checkpoint só"):
        selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                 fabrica_extrator=fabrica_que_nao_pode_ser_chamada)


def test_grade_desligada_e_recusada_antes_de_extrair(config):
    config["condicoes"]["grade_fixa"]["ativa"] = False
    with pytest.raises(ValueError, match="grade_fixa.ativa precisa ser true"):
        selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                 fabrica_extrator=fabrica_extrator_minusculo)


def test_esquema_loo_e_recusado(config):
    config["condicoes"]["esquema_de_selecao"] = "loo"
    with pytest.raises(ValueError, match="esquema_de_selecao precisa ser"):
        selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                 fabrica_extrator=fabrica_extrator_minusculo)


def test_checkpoint_que_nao_carrega_e_erro_com_o_motivo(config):
    def fabrica_quebrada(_config, checkpoint):
        raise OSError("{} is not a valid model identifier".format(checkpoint))

    with pytest.raises(RuntimeError, match="Nenhuma combinação.*Falha ao carregar"):
        selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                 fabrica_extrator=fabrica_quebrada)


def test_o_extrator_roda_uma_passada_por_gravacao(config):
    chamadas = []

    def fabrica_contadora(config_, checkpoint):
        extrator, pooling = fabrica_extrator_minusculo(config_, checkpoint)
        original = extrator.extrair

        def contado(*args, **kwargs):
            chamadas.append(1)
            return original(*args, **kwargs)

        extrator.extrair = contado
        return extrator, pooling

    pessoa = _pessoa_em_audio()
    selecionar_configuracoes(config, {"P001": pessoa}, "P001", fabrica_extrator=fabrica_contadora)
    assert len(chamadas) == len(pessoa["sinais"])


@pytest.mark.parametrize("dados,mensagem", [
    ({"sinais": [], "rotulos": [], "conjuntos": []}, "nenhuma gravação"),
    ({"sinais": [seno(440)] * 3, "rotulos": ["a", "b"], "conjuntos": ["treino"] * 3},
     "3 sinais para 2 rótulos"),
    ({"sinais": [seno(440)] * 3, "rotulos": ["a", "b", "c"]}, "precisa do seu conjunto"),
    ({"sinais": [seno(440)] * 3, "rotulos": ["a", "b", "c"],
      "conjuntos": ["treino", "treino"]}, "3 sinais para 2 conjuntos"),
    ({"sinais": [seno(440)] * 3, "rotulos": ["a", "b", "c"],
      "conjuntos": ["teste", "teste", "consistencia"]}, "Nenhuma gravação de 'P001'"),
])
def test_banco_invalido_e_erro_nomeando_a_pessoa_antes_de_extrair(config, dados, mensagem):
    def fabrica_que_nao_pode_ser_chamada(*_):
        raise AssertionError("extraiu antes de conferir o banco")

    with pytest.raises(ValueError, match=mensagem):
        selecionar_configuracoes(config, {"P001": dados}, "P001",
                                 fabrica_extrator=fabrica_que_nao_pode_ser_chamada)


def test_banco_sem_participantes_e_erro(config):
    with pytest.raises(ValueError, match="participantes"):
        selecionar_configuracoes(config, {}, "P001",
                                 fabrica_extrator=fabrica_extrator_minusculo)


# ----------------------------------------------------------------------------
# O Genérico na seleção
# ----------------------------------------------------------------------------
class TranscritorFixo:
    """Sempre a mesma transcrição (mecânica, não acurácia)."""

    nome = "transcritor_fixo"

    def __init__(self, texto):
        self.texto = texto
        self.chamadas = 0

    def transcrever(self, sinal, taxa):
        self.chamadas += 1
        return self.texto


def test_o_generico_e_avaliado_uma_vez_e_audita_as_transcricoes(config, tmp_path):
    config["condicoes"]["ativas"] = ["personalizado", "generico"]
    config["frases_alvo"] = {"grave": "frase grave", "media": "frase media",
                             "aguda": "frase aguda"}
    transcritor = TranscritorFixo("frase grave")
    saida = selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                     fabrica_extrator=fabrica_extrator_minusculo,
                                     transcritor=transcritor)
    do_generico = [l for l in saida["linhas"] if l.get("condicao") == "generico"]
    assert len(do_generico) == 1
    linha = do_generico[0]
    assert linha["status"] == "ok" and linha["esquema"] == "transcricao"
    assert transcritor.chamadas == linha["n"] == 12, "as gravações de treino do alvo"
    assert linha["acuracia"] == pytest.approx(4 / 12)
    assert set(saida["melhores"]) == {"personalizado", "generico"}

    gravado = _ler_varredura(saida)
    assert gravado["melhores"]["generico"]["camada"] is None, "sem camada: null, não -1"
    assert gravado["melhores"]["generico"]["transcritor"] == "transcritor_fixo"

    auditoria = tmp_path / "store" / "transcricoes" / "{}_generico.json".format(
        saida["pasta"].name)
    registro = json.loads(auditoria.read_text(encoding="utf-8"))
    assert len(registro["gravacoes"]) == 12
    assert {g["transcricao"] for g in registro["gravacoes"]} == {"frase grave"}


def test_transcricao_vazia_fica_na_auditoria_como_sentinela(config, tmp_path):
    from src.transcritor import SEM_CORRESPONDENCIA

    config["condicoes"]["ativas"] = ["personalizado", "generico"]
    config["frases_alvo"] = {"grave": "frase grave", "media": "frase media",
                             "aguda": "frase aguda"}
    saida = selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                     fabrica_extrator=fabrica_extrator_minusculo,
                                     transcritor=TranscritorFixo(""))
    linha = [l for l in saida["linhas"] if l.get("condicao") == "generico"][0]
    assert linha["sem_correspondencia"] == 12 and linha["acuracia"] == 0.0
    auditoria = tmp_path / "store" / "transcricoes" / "{}_generico.json".format(
        saida["pasta"].name)
    registro = json.loads(auditoria.read_text(encoding="utf-8"))
    assert {g["frase_casada"] for g in registro["gravacoes"]} == {SEM_CORRESPONDENCIA}


def test_generico_inaplicavel_nao_derruba_a_selecao(config):
    config["condicoes"]["ativas"] = ["personalizado", "generico"]
    config["frases_alvo"] = {"grave": "frase grave", "media": "frase media",
                             "aguda": "frase aguda"}

    class TranscritorQueRejeita:
        nome = "rejeita"

        def transcrever(self, sinal, taxa):
            raise ValueError("áudio curto demais para transcrever")

    saida = selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                     fabrica_extrator=fabrica_extrator_minusculo,
                                     transcritor=TranscritorQueRejeita())
    linha = [l for l in saida["linhas"] if l.get("condicao") == "generico"][0]
    assert linha["status"] == "nao_aplicavel"
    assert "generico" not in saida["melhores"], "o teste não ativa o Genérico sem linha válida"
    assert "personalizado" in saida["melhores"]


def test_generico_sem_transcritor_orienta_a_instalacao_antes_de_extrair(config, tmp_path):
    config["condicoes"]["ativas"] = ["personalizado", "generico"]
    config["condicoes"]["generico"]["venv"] = str(tmp_path / "venv-inexistente")

    def fabrica_que_nao_pode_ser_chamada(*_):
        raise AssertionError("extraiu antes de resolver o transcritor")

    with pytest.raises(RuntimeError, match="venv dedicado do WhisperX"):
        selecionar_configuracoes(config, {"P001": _pessoa_em_audio()}, "P001",
                                 fabrica_extrator=fabrica_que_nao_pode_ser_chamada)
