"""O bloco de consistência que dá o índice de cada frase (campos 17 e 22; Protocolo, seção 7).

Sinais sintéticos num banco temporário.
"""
import copy

import numpy as np
import pytest

from inconsistencia import agregar
from inconsistencia import blocos as B
from src import entradas_da_h2, exportar_acertos
from src.config import carregar_config
from src.io_store import salvar_exemplo

TAXA = 16000
DIA_1, DIA_2, DIA_3 = "2026-03-02", "2026-03-04", "2026-03-06"


def _g(n, sessao, dia, validas=None, prefixo="a"):
    """`n` gravações de um dia; `validas` = quantas das primeiras passaram nas exclusões."""
    validas = n if validas is None else validas
    return [{"arquivo": "{}{}_{:02d}.wav".format(prefixo, dia[-2:], i), "sessao": sessao,
             "dia": dia, "valida": i < validas} for i in range(n)]


# A regra (sem banco)

def test_bloco_completo_vale_com_as_doze():
    d = B.bloco_da_frase(_g(12, 3, DIA_1))
    assert d["tem_indice"] and d["n_gravadas"] == d["n_validas"] == 12
    assert d["sessao"] == 3 and d["dia"] == DIA_1 and d["refeito"] is False
    assert len(d["arquivos"]) == 12 and d["fora_do_bloco"] == []


@pytest.mark.parametrize("validas, tem", [(6, True), (5, False)])
def test_o_bloco_vale_com_seis_ou_mais_repeticoes_validas(validas, tem):
    d = B.bloco_da_frase(_g(12, 4, DIA_1, validas=validas))
    assert d["tem_indice"] is tem
    assert d["n_gravadas"] == 12 and d["n_validas"] == validas
    if tem:
        assert len(d["arquivos"]) == 6 and len(d["fora_do_bloco"]) == 6
    else:
        # seis ou mais gravadas e menos de seis válidas: sem índice, e não é refeito
        assert d["motivo"] == B.MOTIVO_POUCAS_VALIDAS and d["arquivos"] == []


def test_o_bloco_nunca_junta_repeticoes_de_dias_diferentes():
    """Sete num dia e cinco no outro: o bloco é o do primeiro dia, com N = 7."""
    d = B.bloco_da_frase(_g(7, 3, DIA_1) + _g(5, 3, DIA_2))
    assert d["tem_indice"] and d["n_validas"] == 7 and d["dia"] == DIA_1
    assert all(a.startswith("a02_") for a in d["arquivos"])
    assert len(d["fora_do_bloco"]) == 5


def test_quatro_num_dia_e_quatro_no_outro_nao_somam_oito():
    d = B.bloco_da_frase(_g(4, 4, DIA_1) + _g(4, 4, DIA_2))
    assert d["tem_indice"] is False and d["motivo"] == B.MOTIVO_INTERROMPIDO_NA_SESSAO_4


@pytest.mark.parametrize("sessao_do_refeito", [3, 4])
def test_bloco_da_sessao_3_interrompido_antes_da_sexta_e_refeito_inteiro(sessao_do_refeito):
    """Refeito no dia de gravação seguinte: retomada da sessão 3 ou começo da sessão 4."""
    d = B.bloco_da_frase(_g(5, 3, DIA_1) + _g(12, sessao_do_refeito, DIA_2))
    assert d["tem_indice"] and d["refeito"] is True
    assert d["sessao"] == sessao_do_refeito and d["dia"] == DIA_2 and d["n_validas"] == 12
    assert len(d["fora_do_bloco"]) == 5


def test_o_bloco_e_refeito_uma_vez_so():
    """O refeito também interrompido não ganha terceira tentativa."""
    d = B.bloco_da_frase(_g(3, 3, DIA_1) + _g(4, 3, DIA_2) + _g(12, 4, DIA_3))
    assert d["tem_indice"] is False and d["motivo"] == B.MOTIVO_POUCAS_VALIDAS
    assert d["refeito"] is True and d["n_gravadas"] == 4


def test_bloco_com_seis_gravadas_nao_e_refeito():
    """Só o bloco interrompido antes da sexta repetição gravada é refeito."""
    d = B.bloco_da_frase(_g(6, 3, DIA_1, validas=5) + _g(12, 3, DIA_2))
    assert d["tem_indice"] is False and d["motivo"] == B.MOTIVO_POUCAS_VALIDAS
    assert d["dia"] == DIA_1 and d["refeito"] is False


def test_bloco_da_sessao_4_nao_e_refeito():
    d = B.bloco_da_frase(_g(5, 4, DIA_1) + _g(12, 4, DIA_2))
    assert d["tem_indice"] is False and d["motivo"] == B.MOTIVO_INTERROMPIDO_NA_SESSAO_4


def test_bloco_da_sessao_3_interrompido_e_nao_refeito_fica_sem_indice():
    d = B.bloco_da_frase(_g(5, 3, DIA_1))
    assert d["tem_indice"] is False and d["motivo"] == B.MOTIVO_INTERROMPIDO_NAO_REFEITO


@pytest.mark.parametrize("campo, valor, motivo", [
    ("dia", None, B.MOTIVO_SEM_IDENTIFICACAO), ("sessao", None, B.MOTIVO_SEM_IDENTIFICACAO),
    ("sessao", 5, B.MOTIVO_SESSAO_FORA)])
def test_bloco_sem_identificacao_fica_fora_do_indice(campo, valor, motivo):
    gravacoes = _g(12, 3, DIA_1)
    gravacoes[4][campo] = valor
    d = B.bloco_da_frase(gravacoes)
    assert d["tem_indice"] is False and d["motivo"] == motivo and d["arquivos"] == []


# Do banco ao índice e aos arquivos da hipótese 2

@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    cfg["escuta"] = {"exigir": False}
    return cfg


def _fala(k):
    t = np.arange(int(1.2 * TAXA)) / TAXA
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t + 0.3 * k)
    fala = (0.3 * env * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    silencio = np.zeros(int(0.3 * TAXA), dtype=np.float32)
    return np.concatenate([silencio, fala, silencio])


def _sessoes_anteriores(config, ate):
    """Uma gravação em cada sessão anterior: o banco só aceita sessões em ordem."""
    for sessao in range(1, ate):
        salvar_exemplo(config, "P001", _fala(sessao), TAXA, "eu_consigo",
                       conjunto="treino" if sessao < 3 else "consistencia", grupo="afi",
                       sessao=sessao, gravado_em="2026-02-{:02d}T10:00:00-03:00".format(sessao))


def _gravar(config, frase, n, sessao, dia, inicio=0):
    return [salvar_exemplo(config, "P001", _fala(inicio + k), TAXA, frase,
                           conjunto="consistencia", grupo="afi", sessao=sessao,
                           gravado_em="{}T10:{:02d}:{:02d}-03:00".format(dia, (inicio + k) % 60,
                                                                        (inicio + k) // 60))
            for k in range(n)]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_do_banco_o_indice_usa_so_as_repeticoes_validas_do_bloco(config):
    from inconsistencia.sti import calcular_sti

    _sessoes_anteriores(config, 3)
    do_bloco = _gravar(config, "me_ajuda", 8, 3, DIA_1)
    _gravar(config, "vem_aqui", 5, 3, DIA_1, inicio=30)          # interrompido
    _gravar(config, "me_ajuda", 4, 3, DIA_2, inicio=20)          # outro dia: não entra
    refeito = _gravar(config, "vem_aqui", 12, 4, DIA_2, inicio=40)
    _gravar(config, "nao_quero", 5, 4, DIA_2, inicio=60)         # sessão 4: sem índice
    do_bloco[2].write_bytes(b"isto nao e um wav")                # classe 1 dentro do bloco

    blocos = agregar.blocos_de_consistencia_do_banco(config, "P001")
    assert blocos["me_ajuda"]["n_gravadas"] == 8 and blocos["me_ajuda"]["n_validas"] == 7
    assert blocos["vem_aqui"]["refeito"] is True and blocos["vem_aqui"]["sessao"] == 4
    assert blocos["nao_quero"]["tem_indice"] is False

    sti, ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    assert ausente == {} and set(sti["P001"]) == {"me_ajuda", "vem_aqui"}
    validas = [c for i, c in enumerate(do_bloco) if i != 2]
    assert sti["P001"]["me_ajuda"] == pytest.approx(calcular_sti(validas, config))
    assert sti["P001"]["vem_aqui"] == pytest.approx(calcular_sti(refeito, config))

    variacao, _ = exportar_acertos.variacao_do_banco(config, ["P001"])
    assert variacao["P001"]["por_frase"]["me_ajuda"]["n_repeticoes"] == 7

    lote = {"registros": [{"participante": "P001", "arquivos_teste": []}]}
    linhas, declaracao = entradas_da_h2.entradas_do_banco(config, lote)
    por = {m: {x["frase"]: x["valor"] for x in linhas[m]} for m in linhas}
    assert por["repeticoes_do_bloco"] == {"me_ajuda": 7, "vem_aqui": 12}
    # Protocolo, seção 7: o bloco da sessão 3 refeito no começo da sessão 4 conta como 4
    assert por["sessao_do_bloco"] == {"me_ajuda": 3, "vem_aqui": 4}
    assert declaracao["blocos_sem_indice"] == [
        {"pessoa": "P001", "frase": "nao_quero", "sessao": 4, "n_gravadas": 5, "n_validas": 5,
         "motivo": B.MOTIVO_INTERROMPIDO_NA_SESSAO_4}]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_pessoa_sem_nenhum_bloco_valido_fica_sem_indice_com_o_motivo(config):
    _sessoes_anteriores(config, 4)
    _gravar(config, "me_ajuda", 5, 4, DIA_1)
    sti, ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    # a gravação solta da sessão 3 (um bloco de uma repetição) também não dá índice
    assert sti == {}
    assert ausente == {"P001": exportar_acertos.MOTIVO_SEM_BLOCO_VALIDO.format("P001")}
