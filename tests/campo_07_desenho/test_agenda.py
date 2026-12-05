"""Testes da agenda da coleta e das cinco regras que ela implementa.

A falha que estes testes procuram é a agenda dizer que algo está feito quando não
está (regras 2, 3 e 5). Metade dos testes confere o lado oposto: a agenda não
conclui, não avança e não esconde bloco pela metade.
"""
from __future__ import annotations

import copy

import numpy as np
import pytest

from src import agenda, io_store
from src.config import carregar_config

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

TAXA = 16000


def seno(freq, duracao_s=0.5, taxa=TAXA, amplitude=0.5):
    t = np.arange(int(taxa * duracao_s), dtype=np.float32) / taxa
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"] = {
        "dados": str(tmp_path), "exemplos": str(tmp_path / "exemplos"),
        "store": str(tmp_path / "store"), "resultados": str(tmp_path / "results"),
    }
    cfg["frases_alvo"] = {"a": "frase a", "b": "frase b"}
    # O banco de frases de teste precisa das sequências de pictogramas: a agenda
    # recusa frase sem sequência, para que a família não veja moldura vazia.
    cfg["pictogramas"] = {"a": ["A1", "A2"], "b": ["B1"]}
    cfg["coleta"] = {
        # A agenda recusa sorteio sem semente registrada; "afi" é o valor que o
        # padrão antigo dava, para as divisões destes testes não mudarem.
        "semente_do_sorteio": "afi",
        "sessoes": [
            {"numero": 1, "conjunto": "treino", "repeticoes": 2},
            {"numero": 2, "conjunto": "consistencia", "repeticoes": 3},
        ],
    }
    return cfg


def grava(config, pessoa, rotulo, sessao, conjunto, n=1, grupo="engenharia"):
    for i in range(n):
        io_store.salvar_exemplo(
            config, pessoa, seno(220 + 17 * i), TAXA, rotulo, conjunto,
            grupo=grupo, sessao=sessao,
            condicoes={"dispositivo": "x", "ambiente": "y",
                       "houve_ruido": "não", "houve_intercorrencia": "não"},
        )


# ----------------------------------------------------------------------------
# A agenda nasce do protocolo
# ----------------------------------------------------------------------------
def test_a_agenda_sai_do_config_e_nao_do_codigo(config):
    posicoes = agenda.posicoes_do_protocolo(config)
    assert len(posicoes) == 2 * 2 + 2 * 3, "2 frases × (2 repetições + 3 repetições)"
    assert posicoes[0] == {"sessao": 1, "rotulo": "a", "repeticao": 1, "conjunto": "treino"}
    # as repetições de uma frase ficam juntas, como o bloco de consistência exige
    da_frase_a_na_sessao_2 = [p["repeticao"] for p in posicoes
                              if p["sessao"] == 2 and p["rotulo"] == "a"]
    assert da_frase_a_na_sessao_2 == [1, 2, 3]


def test_protocolo_ausente_e_erro_que_orienta(config):
    config["coleta"] = {}
    with pytest.raises(agenda.ProtocoloInvalido, match="sem protocolo não há"):
        agenda.posicoes_do_protocolo(config)


def test_sessao_com_buraco_e_recusada(config):
    """Mesma regra do io_store: numeração com buraco quebra o LOSO."""
    config["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "treino", "repeticoes": 1},
        {"numero": 3, "conjunto": "teste", "repeticoes": 1},
    ]
    with pytest.raises(agenda.ProtocoloInvalido, match="1..N consecutivas"):
        agenda.posicoes_do_protocolo(config)


# ----------------------------------------------------------------------------
# Regras 2 e 4: só o banco conclui; o progresso é derivado
# ----------------------------------------------------------------------------
def test_pessoa_sem_nada_gravado_tem_a_agenda_inteira_pendente(config):
    assert len(agenda.pendentes(config, "ENG001")) == 10
    assert agenda.pendentes(config, "ENG001")[0]["sessao"] == 1


def test_o_que_esta_no_banco_sai_da_fila_e_o_resto_fica(config):
    grava(config, "ENG001", "a", 1, "treino", n=2)
    faltando = agenda.pendentes(config, "ENG001")
    assert not [p for p in faltando if p["sessao"] == 1 and p["rotulo"] == "a"]
    assert agenda.pendentes(config, "ENG001")[0]["rotulo"] == "b", "a próxima é a outra frase"


def test_o_progresso_nao_e_guardado_em_lugar_nenhum(config):
    """O estado é derivado do banco.

    O teste é sobre ausência: nenhum arquivo de progresso é criado. Um cache de
    estado acrescentado à agenda faz este teste falhar."""
    grava(config, "ENG001", "a", 1, "treino", n=1)
    agenda.resumo(config, "ENG001")
    raiz = io_store.pasta_exemplos(config).parent
    suspeitos = [p.name for p in raiz.rglob("*")
                 if p.is_file() and "agenda" in p.name.lower()]
    assert suspeitos == [], "a agenda não pode persistir estado: {}".format(suspeitos)


# ----------------------------------------------------------------------------
# Regras 3 e 5, o lado oposto: a agenda não pode concluir cedo
# ----------------------------------------------------------------------------
def test_agenda_so_conclui_quando_nada_falta(config):
    for rotulo in ("a", "b"):
        grava(config, "ENG001", rotulo, 1, "treino", n=2)
    assert agenda.resumo(config, "ENG001")["concluida"] is False, (
        "falta a sessão 2 inteira, concluir aqui seria a regra 5 violada"
    )
    for rotulo in ("a", "b"):
        grava(config, "ENG001", rotulo, 2, "consistencia", n=3)
    resumo = agenda.resumo(config, "ENG001")
    assert resumo["concluida"] is True and resumo["faltam"] == 0


def test_gravacao_a_mais_nao_conclui_posicao_de_outra_frase(config):
    """Gravações a mais da frase `a` não pagam a dívida da frase `b`.

    Sem isto, a agenda contaria arquivos em vez de posições, e a família poderia
    fechar a sessão repetindo a mesma frase."""
    grava(config, "ENG001", "a", 1, "treino", n=2)
    io_store.salvar_exemplo(
        config, "ENG001", seno(300), TAXA, "a", "treino", sessao=1,
        condicoes={"dispositivo": "x", "ambiente": "y",
                   "houve_ruido": "não", "houve_intercorrencia": "não"},
    )
    faltando = agenda.pendentes(config, "ENG001")
    assert [p["rotulo"] for p in faltando if p["sessao"] == 1] == ["b", "b"]


# ----------------------------------------------------------------------------
# O bloco de consistência é indivisível, e a agenda só detecta
# ----------------------------------------------------------------------------
def test_bloco_de_consistencia_pela_metade_e_detectado(config):
    # A sessão 1 precisa existir antes da 2: o io_store recusa buraco na
    # numeração, e a agenda pede as posições nessa ordem.
    for rotulo in ("a", "b"):
        grava(config, "ENG001", rotulo, 1, "treino", n=2)
    grava(config, "ENG001", "a", 2, "consistencia", n=2)   # esperadas 3
    incompletos = agenda.blocos_de_consistencia_incompletos(config, "ENG001")
    assert incompletos == [(2, "a", 2, 3)]


def test_bloco_completo_nao_aparece_como_incompleto(config):
    """O lado oposto: acusar bloco inteiro seria alarme falso."""
    for rotulo in ("a", "b"):
        grava(config, "ENG001", rotulo, 1, "treino", n=2)
    grava(config, "ENG001", "a", 2, "consistencia", n=3)
    assert agenda.blocos_de_consistencia_incompletos(config, "ENG001") == []


def test_bloco_nao_comecado_nao_e_incompleto(config):
    """Zero gravações é 'ainda não começou', não 'começou e parou'."""
    assert agenda.blocos_de_consistencia_incompletos(config, "ENG001") == []


def test_treino_pela_metade_nao_e_bloco_de_consistencia(config):
    """A regra do bloco indivisível é só da consistência: treino pela metade é normal."""
    grava(config, "ENG001", "a", 1, "treino", n=1)
    assert agenda.blocos_de_consistencia_incompletos(config, "ENG001") == []


# Uma sessão por dia: mecanismo sem política


def test_sem_politica_de_sessao_por_dia_a_funcao_para_e_diz_que_nao_esta_decidida(config):
    """Sem política configurada, nada é escolhido por omissão.

    Um default silencioso escolheria a política sem que ela tivesse sido
    decidida. O desenho é o mesmo do `AFI_DADOS`: não há fallback.
    """
    from src import agenda

    config = copy.deepcopy(config)
    config.setdefault("coleta", {}).pop("sessao_por_dia", None)

    with pytest.raises(agenda.PoliticaDeSessaoNaoDecidida, match="A regra de uma sessão por dia não está decidida"):
        agenda.pode_abrir_sessao(config, "P001", sessao=2, hoje="2026-10-01")


def test_politica_invalida_tambem_para(config):
    """Valor errado na chave é pior que chave ausente: parece decidido."""
    from src import agenda

    config = copy.deepcopy(config)
    config.setdefault("coleta", {})["sessao_por_dia"] = "talvez"

    with pytest.raises(agenda.PoliticaDeSessaoNaoDecidida):
        agenda.pode_abrir_sessao(config, "P001", sessao=2, hoje="2026-10-01")


def test_as_tres_politicas_de_sessao_por_dia_produzem_as_tres_respostas(config):
    """O mecanismo serve às três opções sem preferir nenhuma, e escolher uma
    delas é mudar uma linha do config, não construir código.
    """
    from src import agenda

    esperado = {"recusa": False, "avisa": True, "recusa_com_escape": False}
    for politica, pode_esperado in esperado.items():
        config = copy.deepcopy(config)
        config.setdefault("coleta", {})["sessao_por_dia"] = politica
        # sem gravação nenhuma hoje, todas deixam abrir
        pode, _motivo = agenda.pode_abrir_sessao(
            config, "P001", sessao=1, hoje="2026-10-01")
        assert pode is True, (
            "{}: sem gravação hoje, abrir a primeira sessão do dia não "
            "pode ser recusado".format(politica))
        # com a sessão 1 gravada hoje, abrir a 2 separa as três políticas
        import src.io_store as io_store
        original = io_store.listar_exemplos
        io_store.listar_exemplos = lambda c, p: [
            {"sessao": 1, "sessao_inicio": "2026-10-01T09:00:00"}]
        try:
            pode, _motivo = agenda.pode_abrir_sessao(
                config, "P001", sessao=2, hoje="2026-10-01")
        finally:
            io_store.listar_exemplos = original
        assert pode is pode_esperado, (
            "{}: segunda sessão no mesmo dia deveria dar {}".format(
                politica, pode_esperado))


def test_gravacao_sem_carimbo_nao_conta_como_de_hoje(config):
    """Contar seria supor, e supor aqui deixaria passar a segunda sessão do
    dia, que é o que a regra existe para impedir.
    """
    from src import agenda

    config = copy.deepcopy(config)
    exemplos = [{"sessao": 1, "sessao_inicio": None},
                {"sessao": 2, "sessao_inicio": "2026-10-01T09:00:00"}]
    import src.io_store as io_store
    original = io_store.listar_exemplos
    io_store.listar_exemplos = lambda c, p: exemplos
    try:
        assert agenda.sessoes_ja_gravadas_hoje(
            config, "P001", "2026-10-01") == [2]
    finally:
        io_store.listar_exemplos = original


def _bloco(*canais):
    return [{"condicoes": {"dispositivo": d, "ambiente": a}} for d, a in canais]


def test_a_regra_de_uma_sessao_por_dia_le_um_campo_que_existe(config):
    """O campo que a regra lê tem de ser um que o `io_store` de fato grava.

    Este teste não testa a regra: testa o vínculo entre o campo lido e o sidecar.
    Um campo inexistente faria a regra não disparar, sem aviso, e passaria em
    toda suíte que usa fixture sintético, porque o fixture também não teria o
    campo.
    """
    import re
    from pathlib import Path

    raiz = Path(__file__).resolve().parents[2]
    fonte_agenda = (raiz / "src" / "agenda.py").read_text(encoding="utf-8")
    fonte_store = (raiz / "src" / "io_store.py").read_text(encoding="utf-8")

    m = re.search(r'exemplo\.get\("([a-z_]+)"\)', fonte_agenda)
    assert m, "não achei o campo que a regra lê"
    campo = m.group(1)
    assert '"{}":'.format(campo) in fonte_store, (
        "`agenda.py` lê o campo {!r}, e `io_store.py` não o grava em sidecar "
        "nenhum, a regra de uma sessão por dia não dispararia".format(campo))


# A divisão do bloco de consistência entre as sessões


def test_as_frases_de_consistencia_se_dividem_entre_as_sessoes(config):
    """As frases de consistência se dividem em blocos, um por sessão.

    O protocolo divide as frases de consistência em blocos, um por sessão, com
    sorteio por participante. Dar todas em cada sessão dobraria a carga.
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    cfg["coleta"]["subconjunto_consistencia"] = list(cfg["frases_alvo"])[:2]
    cfg["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "consistencia", "repeticoes": 2},
        {"numero": 2, "conjunto": "consistencia", "repeticoes": 2},
    ]
    divisao = agenda.blocos_de_consistencia(cfg, "P001")

    assert set(divisao) == {1, 2}
    assert len(divisao[1]) == 1 and len(divisao[2]) == 1, (
        "as 2 frases tinham de virar 1 por sessão, não 2 em cada: " + str(divisao))
    assert set(divisao[1]) | set(divisao[2]) == set(
        cfg["coleta"]["subconjunto_consistencia"]), "nenhuma frase pode sumir"
    assert not (set(divisao[1]) & set(divisao[2])), "nenhuma frase em dois blocos"


def test_o_sorteio_e_deterministico_por_participante(config):
    """É o que torna 'sorteado' e 'pré-registrado' compatíveis.

    Se o sorteio dependesse do relógio ou do acaso do processo, a divisão não
    seria reproduzível, e um pré-registro que não se reproduz não é
    pré-registro. Participantes diferentes têm de poder receber divisões
    diferentes; o mesmo participante, sempre a mesma.
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    cfg["coleta"]["subconjunto_consistencia"] = list(cfg["frases_alvo"])[:2]
    cfg["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "consistencia", "repeticoes": 1},
        {"numero": 2, "conjunto": "consistencia", "repeticoes": 1},
    ]
    assert (agenda.blocos_de_consistencia(cfg, "P001")
            == agenda.blocos_de_consistencia(cfg, "P001"))

    # e a semente do config muda a divisão; sem isso ela seria enfeite
    outro = copy.deepcopy(cfg)
    outro["coleta"]["semente_do_sorteio"] = "outra-semente-qualquer"
    divisoes = {tuple(sorted(agenda.blocos_de_consistencia(c, p)[1]))
                for c in (cfg, outro) for p in ("P001", "P002", "P003", "P004")}
    assert len(divisoes) > 1, (
        "todas as combinações de pessoa e semente deram a mesma divisão, "
        "o sorteio não está sorteando")


def test_subconjunto_que_nao_divide_exato_e_erro_que_orienta(config):
    """5 frases em 2 sessões não dá blocos iguais, e o protocolo pede iguais.

    Dividir 3 e 2 sem aviso faria as duas sessões terem cargas diferentes,
    e a comparação entre elas deixaria de ser entre iguais.
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    cfg["frases_alvo"] = {"a": [], "b": [], "c": [], "d": [], "e": []}
    # O banco de frases de teste precisa das sequências de pictogramas: a agenda
    # recusa frase sem sequência.
    cfg["pictogramas"] = {k: [k.upper()] for k in "abcde"}
    cfg["coleta"]["subconjunto_consistencia"] = ["a", "b", "c", "d", "e"]
    cfg["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "consistencia", "repeticoes": 1},
        {"numero": 2, "conjunto": "consistencia", "repeticoes": 1},
    ]
    with pytest.raises(agenda.ProtocoloInvalido, match="blocos iguais"):
        agenda.blocos_de_consistencia(cfg, "P001")


def test_a_agenda_da_pessoa_pede_metade_do_bloco_por_sessao(config):
    """O efeito da divisão, medido na agenda e não na função."""
    from src import agenda

    cfg = copy.deepcopy(config)
    cfg["coleta"]["subconjunto_consistencia"] = list(cfg["frases_alvo"])[:2]
    cfg["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "consistencia", "repeticoes": 3},
        {"numero": 2, "conjunto": "consistencia", "repeticoes": 3},
    ]
    com_pessoa = agenda.posicoes_do_protocolo(cfg, "P001")
    sem_pessoa = agenda.posicoes_do_protocolo(cfg)
    assert len(com_pessoa) * 2 == len(sem_pessoa), (
        "a agenda da pessoa tinha de pedir metade: {} contra {}".format(
            len(com_pessoa), len(sem_pessoa)))


def test_o_resumo_nao_derruba_a_pagina_quando_a_politica_nao_esta_decidida(config):
    """O resumo é o que a família vê.

    `pode_abrir_sessao` para quando a política não foi decidida, o que está
    certo para quem consulta para decidir. Mas o resumo só descreve, e um erro
    aqui seria uma tela em branco na casa de alguém. `None` é a resposta certa:
    "não sei" é diferente de "pode".
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    cfg.setdefault("coleta", {}).pop("sessao_por_dia", None)
    r = agenda.resumo(cfg, "P001", hoje="2026-10-01")
    assert r["outra_sessao_hoje"] is None


def test_sem_hoje_o_resumo_nao_inventa_data(config):
    """Sem relógio informado, a regra do dia não tem como valer, e inventar
    `datetime.now()` aqui faria o resumo depender do fuso de quem roda.
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    cfg.setdefault("coleta", {})["sessao_por_dia"] = "recusa"
    assert agenda.resumo(cfg, "P001")["outra_sessao_hoje"] is None


# O roteiro de sessão


def test_o_roteiro_sai_da_configuracao_e_nao_de_constante(config):
    """Nenhum número de sessão, frase ou repetição mora no código.

    Se o protocolo mudar, o roteiro muda junto, sem edição de função.
    Este teste prova isso mudando o config e vendo o roteiro acompanhar.
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    cfg["coleta"]["sessoes"] = [{"numero": 1, "conjunto": "treino", "repeticoes": 7}]
    r = agenda.roteiro_da_sessao(cfg, "P001", 1)
    assert r["repeticoes"] == 7
    assert r["gravacoes"] == 7 * len(cfg["frases_alvo"])
    assert r["conjunto"] == "treino"


def test_sessao_que_nao_existe_e_erro_que_orienta(config):
    from src import agenda

    with pytest.raises(agenda.ProtocoloInvalido, match="não existe no protocolo"):
        agenda.roteiro_da_sessao(config, "P001", 99)


def test_a_escolha_clinica_tem_precedencia_sobre_o_sorteio(config):
    """Quais frases entram em cada sessão de consistência é escolha clínica,
    feita às cegas aos votos.

    Sem escolha registrada vale o sorteio (campos 07 e 08), e o roteiro diz qual dos dois
    valeu.
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    frases = list(cfg["frases_alvo"])[:2]
    cfg["coleta"]["subconjunto_consistencia"] = frases
    # o protocolo exige sessões 1..N consecutivas; o fixture usa 1 e 2
    cfg["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "consistencia", "repeticoes": 12},
        {"numero": 2, "conjunto": "consistencia", "repeticoes": 12},
    ]
    # sem escolha registrada vale o sorteio, e o roteiro diz
    r = agenda.roteiro_da_sessao(cfg, "P001", 1)
    assert "sorteio (sem escolha clínica registrada)" in r["origem_das_frases"]

    # com escolha → ela vale, e o roteiro diz
    cfg["coleta"]["blocos_de_consistencia"] = {
        "P001": {1: [frases[1]], 2: [frases[0]]}}
    r2 = agenda.roteiro_da_sessao(cfg, "P001", 1)
    assert r2["frases"] == [frases[1]]
    assert "escolha clínica registrada" in r2["origem_das_frases"]


def test_escolha_clinica_incompleta_e_erro_e_nao_meia_escolha(config):
    """Meia escolha faria metade do protocolo sair de sorteio sem ninguém ver."""
    from src import agenda

    cfg = copy.deepcopy(config)
    frases = list(cfg["frases_alvo"])[:2]
    cfg["coleta"]["subconjunto_consistencia"] = frases
    cfg["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "consistencia", "repeticoes": 12},
        {"numero": 2, "conjunto": "consistencia", "repeticoes": 12},
    ]
    cfg["coleta"]["blocos_de_consistencia"] = {"P001": {1: [frases[0]]}}
    with pytest.raises(agenda.ProtocoloInvalido, match="não cobre"):
        agenda.roteiro_da_sessao(cfg, "P001", 1)


def test_escolha_clinica_com_frase_de_fora_e_erro(config):
    """Uma frase que não está no subconjunto entrando pela escolha clínica
    mudaria o conjunto de consistência sem passar pelo registro.
    """
    from src import agenda

    cfg = copy.deepcopy(config)
    frases = list(cfg["frases_alvo"])[:2]
    cfg["coleta"]["subconjunto_consistencia"] = frases
    cfg["coleta"]["sessoes"] = [
        {"numero": 1, "conjunto": "consistencia", "repeticoes": 1},
        {"numero": 2, "conjunto": "consistencia", "repeticoes": 1},
    ]
    cfg["coleta"]["blocos_de_consistencia"] = {
        "P001": {1: ["frase_inventada"], 2: [frases[0]]}}
    with pytest.raises(agenda.ProtocoloInvalido, match="não bate"):
        agenda.roteiro_da_sessao(cfg, "P001", 1)


def test_o_protocolo_do_config_produz_o_total_do_desenho(config):
    """A conta sai do protocolo, não de número escrito.

    No config de engenharia as frases são placeholders, então o total é outro;
    o que este teste trava é a estrutura: seis sessões, duas de cada tipo, na
    ordem treino-treino-consistência-consistência-teste-teste.
    """
    from pathlib import Path

    import yaml

    raiz = Path(__file__).resolve().parents[2]
    real = yaml.safe_load((raiz / "config.yaml").read_text(encoding="utf-8"))
    sessoes = real["coleta"]["sessoes"]

    assert [s["numero"] for s in sessoes] == [1, 2, 3, 4, 5, 6]
    assert [s["conjunto"] for s in sessoes] == [
        "treino", "treino", "consistencia", "consistencia", "teste", "teste"], (
        "a estrutura do protocolo mudou no config sem a decisão mudar")
    assert [s["repeticoes"] for s in sessoes] == [4, 4, 12, 12, 3, 3], (
        "as repetições do protocolo mudaram no config")


# Os sorteios de frases refeitos pela fórmula do Protocolo, seção 3, com o config registrado.
# Os vetores abaixo foram calculados fora do programa, com
# `random.Random(texto).shuffle(sorted(frases))`; o teste os refaz da mesma forma.

DIVISAO_REGISTRADA = {
    "P001": {3: ["espera_um_pouco", "vem_aqui", "posso_ir_junto", "nao_estou_bem"],
             4: ["eu_consigo", "preciso_descansar", "nao_quero", "me_ajuda"]},
    "P014": {3: ["eu_consigo", "posso_ir_junto", "nao_estou_bem", "espera_um_pouco"],
             4: ["nao_quero", "vem_aqui", "preciso_descansar", "me_ajuda"]},
}
ORDEM_REGISTRADA = {
    ("P001", 3): ["posso_ir_junto", "espera_um_pouco", "nao_estou_bem", "vem_aqui"],
    ("P001", 5): ["preciso_descansar", "posso_ir_junto", "espera_um_pouco", "estou_com_dor",
                  "vem_aqui", "deixa_eu_fazer", "nao_quero", "eu_nao_gosto",
                  "vamos_conversar", "nao_estou_bem", "me_ajuda", "eu_consigo"],
    ("P014", 4): ["me_ajuda", "vem_aqui", "preciso_descansar", "nao_quero"],
    ("P014", 1): ["deixa_eu_fazer", "preciso_descansar", "eu_consigo", "eu_nao_gosto",
                  "estou_com_dor", "vamos_conversar", "espera_um_pouco", "me_ajuda",
                  "posso_ir_junto", "nao_quero", "nao_estou_bem", "vem_aqui"],
}


def _ordem_por_sessao(posicoes):
    ordem = {}
    for p in posicoes:
        lista = ordem.setdefault(p["sessao"], [])
        if not lista or lista[-1] != p["rotulo"]:
            lista.append(p["rotulo"])
    return ordem


@pytest.mark.parametrize("pessoa", sorted(DIVISAO_REGISTRADA))
def test_divisao_das_frases_de_consistencia_pela_formula_registrada(pessoa):
    """Protocolo, seção 3: semente "afi-2026|<código>", `shuffle` sobre as oito frases em
    ordem alfabética, e as quatro primeiras vão para a sessão 3."""
    import random
    cfg = carregar_config()
    oito = sorted(cfg["coleta"]["subconjunto_consistencia"])
    refeito = list(oito)
    random.Random("afi-2026|" + pessoa).shuffle(refeito)
    assert {3: refeito[:4], 4: refeito[4:]} == DIVISAO_REGISTRADA[pessoa]
    assert agenda.blocos_de_consistencia(cfg, pessoa) == DIVISAO_REGISTRADA[pessoa]


@pytest.mark.parametrize("pessoa,sessao", sorted(ORDEM_REGISTRADA))
def test_ordem_das_frases_por_sessao_pela_formula_registrada(pessoa, sessao):
    """Protocolo, seção 3: semente "afi-2026|<código>|sessao<N>", sem espaço, `shuffle` sobre
    as frases da sessão em ordem alfabética, com as repetições de cada frase juntas."""
    import random
    cfg = carregar_config()
    frases = (DIVISAO_REGISTRADA[pessoa][sessao] if sessao in (3, 4)
              else list(cfg["frases_alvo"]))
    refeito = sorted(frases)
    random.Random("afi-2026|{}|sessao{}".format(pessoa, sessao)).shuffle(refeito)
    assert refeito == ORDEM_REGISTRADA[(pessoa, sessao)]
    assert agenda.semente_da_ordem(cfg, pessoa, sessao) == "afi-2026|{}|sessao{}".format(
        pessoa, sessao)
    posicoes = agenda.posicoes_do_protocolo(cfg, pessoa)
    assert _ordem_por_sessao(posicoes)[sessao] == ORDEM_REGISTRADA[(pessoa, sessao)]
    repeticoes = {int(s["numero"]): int(s["repeticoes"]) for s in cfg["coleta"]["sessoes"]}
    da_sessao = [p["rotulo"] for p in posicoes if p["sessao"] == sessao]
    assert da_sessao == [f for f in ORDEM_REGISTRADA[(pessoa, sessao)]
                         for _ in range(repeticoes[sessao])]
