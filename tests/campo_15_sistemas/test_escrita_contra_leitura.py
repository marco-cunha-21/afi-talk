"""Cada arquivo novo tem aqui (i) uma ida e volta: o exportador grava, e a função de
leitura de `analise/analise_do_estudo.py` aceita o arquivo e chega ao número
esperado; e (ii) uma troca: a mesma leitura com uma coluna retirada ou renomeada
muda o resultado ou é recusada, para que um teste deixe de passar se o contrato
mudar de um lado só.

Lote sintético (`tests/lote_sintetico.py`) e pontuador falso: validam
engenharia, não dizem nada sobre AFI.
"""
import copy
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src import avaliacao_estudo, exportar_acertos
from src.config import carregar_config

from tests import lote_sintetico as L

RAIZ = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "analise_escrita_leitura", RAIZ / "analise" / "analise_do_estudo.py")
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    cfg["frases_alvo"] = dict(L.TEXTOS)
    cfg["condicoes"]["whisper_forcado"]["ligado"] = True
    return cfg


def _ler_csv(caminho):
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        return list(leitor.fieldnames), list(leitor)


def _regravar(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)


def _sem_coluna(caminho, coluna, nova=None):
    """Regrava o CSV sem `coluna` (ou com ela renomeada para `nova`)."""
    colunas, linhas = _ler_csv(caminho)
    assert coluna in colunas, "a troca precisa de uma coluna que existe"
    if nova is None:
        colunas = [c for c in colunas if c != coluna]
    else:
        colunas = [nova if c == coluna else c for c in colunas]
        for l in linhas:
            l[nova] = l.pop(coluna)
    _regravar(caminho, colunas, linhas)


# escolha_forcada.csv: a coluna `falha` e a falha total

def _escolha_forcada_de(config, registro, pontuador, ditas):
    """O bloco da escolha forçada de um registro, com o pontuador falso; `ditas` é a
    frase que o sinal de cada gravação "diz"."""
    sinais = [L.sinal_que_diz(f) for f in ditas]
    verdadeiros = [a["rotulo"] for a in registro["arquivos_teste"]]
    return avaliacao_estudo._escolha_forcada_no_teste(
        config, config, sinais, verdadeiros, list(L.FRASES), "afi", L.TAXA, pontuador)


def _lote_da_1c(config):
    """Quatro participantes. P4 falha em todas as gravações com o áudio (sai da 1c);
    P1 tem o silêncio recusado (só a calibrada falha em todas: sai só dela)."""
    registros = []
    for k, p in enumerate(("P1", "P2", "P3", "P4")):
        r = L.registro(p, erros_do_personalizado={k})
        verdadeiros = [a["rotulo"] for a in r["arquivos_teste"]]
        # a escolha forçada erra as k + 1 primeiras gravações
        ditas = L.errar(verdadeiros, set(range(k + 1)))
        pontuador = L.PontuadorFalso(recusar_audio=(p == "P4"),
                                     recusar_silencio=(p == "P1"))
        r["escolha_forcada"] = _escolha_forcada_de(config, r, pontuador, ditas)
        registros.append(r)
    return L.lote(registros)


def _gravar_1c(config, pasta):
    lote = _lote_da_1c(config)
    exportar_acertos.gravar_acertos_csv(lote, {}, pasta)
    linhas, indisponivel = exportar_acertos.linhas_da_escolha_forcada(lote)
    exportar_acertos.gravar_escolha_forcada_csv(linhas, pasta)
    return lote, indisponivel


def _h1c(pasta):
    linhas = A.ler(str(pasta))
    return A.h1c_na_analise(["P1", "P2", "P3", "P4"], linhas, dict(A.CHAVES), str(pasta))


def test_falha_total_vira_linhas_com_falha_e_nao_ausencia(config, tmp_path):
    lote, indisponivel = _gravar_1c(config, tmp_path)
    assert indisponivel == {}
    colunas, linhas = _ler_csv(tmp_path / "escolha_forcada.csv")
    assert set(A.COLUNAS_DA_ESCOLHA_FORCADA) | {"falha"} <= set(colunas)
    p4 = [l for l in linhas if l["pessoa"] == "P4"]
    assert len(p4) == 3 * 12 and all(l["falha"] == "1" and l["acerto"] == "0" for l in p4)
    p1 = {v: [l["falha"] for l in linhas if l["pessoa"] == "P1" and l["versao"] == v]
          for v in ("soma", "media_por_token", "calibrada_silencio")}
    assert set(p1["calibrada_silencio"]) == {"1"}
    assert set(p1["soma"]) == set(p1["media_por_token"]) == {"0"}


def test_ida_e_volta_a_analise_tira_quem_falhou_em_tudo_so_da_parte_certa(config,
                                                                          tmp_path):
    _gravar_1c(config, tmp_path)
    r = _h1c(tmp_path)
    # as três versões decidem a 1c: quem falhou em tudo numa delas sai da 1c inteira
    assert r["participantes_usados"] == ["P2", "P3"]
    assert "falha do programa em todas" in r["fora_e_por_que"]["P4"]
    assert "calibrada_silencio" in r["fora_e_por_que"]["P1"]
    principal = r["por_versao"]["media_por_token"]
    assert principal["falhas_por_participante"] == {"P4": 12}
    # ganho = média, entre as frases, de (Personalizado − escolha forçada); o
    # Personalizado de Pk erra 1 gravação (a de índice k) e a escolha forçada as
    # k + 1 primeiras
    assert sorted(principal["ganho_por_participante"]) == ["P2", "P3"]
    for p, g in principal["ganho_por_participante"].items():
        pers = np.array([1.0] * 12)
        pers[int(p[1]) - 1] = 0.0
        ef = np.array([1.0] * 12)
        ef[: int(p[1])] = 0.0
        por_frase = [(pers[i:i + 3] - ef[i:i + 3]).mean() for i in range(0, 12, 3)]
        assert g == pytest.approx(np.mean(por_frase))
    for v in ("soma", "calibrada_silencio"):
        assert sorted(r["por_versao"][v]["ganho_por_participante"]) == ["P2", "P3"]


def test_mutacao_sem_a_coluna_falha_a_analise_nao_tira_ninguem(config, tmp_path):
    """Sem `falha`, a leitura toma toda linha como resposta: P4 entraria na 1c
    com acerto zero em tudo, o ganho artificial que o campo 22 proíbe."""
    _gravar_1c(config, tmp_path)
    _sem_coluna(tmp_path / "escolha_forcada.csv", "falha", nova="falhou")
    r = _h1c(tmp_path)
    assert "P4" in r["participantes_usados"]


@pytest.mark.parametrize("coluna", ["pessoa", "frase", "sessao", "gravacao", "acerto",
                                    "versao"])
def test_mutacao_coluna_do_contrato_retirada_e_recusada(config, tmp_path, coluna):
    _gravar_1c(config, tmp_path)
    _sem_coluna(tmp_path / "escolha_forcada.csv", coluna)
    r = _h1c(tmp_path)
    assert r["teste_da_parte"]["veredito"] is None
    assert "escolha forçada sem resultado" in r["teste_da_parte"]["motivo"]


def test_executor_pytorch_recusa_checkpoint_a_preencher():
    from src.escolha_forcada import criar_pontuador_pytorch

    cfg = carregar_config()
    assert cfg["condicoes"]["whisper_forcado"]["checkpoint"] == "A PREENCHER"
    with pytest.raises(RuntimeError, match="a preencher"):
        criar_pontuador_pytorch(cfg)


# selecao_por_participante.csv (campo 15)

UAR_DA_ESCOLHA = {"P1": 0.75, "P2": 0.5, "P3": 0.625}


def _lote_com_selecao(sem_uar=()):
    registros = []
    for p in ("P1", "P2", "P3"):
        r = L.registro(p)
        r["selecao_da_configuracao_do_personalizado"] = (
            {"configuracao": "12:knn", "esquema": "loso", "usa_configuracao_padrao": False,
             "uar_da_escolha": None, "motivo": "a varredura não guardou a UAR"}
            if p in sem_uar else
            {"configuracao": "12:knn", "esquema": "loso", "usa_configuracao_padrao": False,
             "uar_da_escolha": UAR_DA_ESCOLHA[p]})
        registros.append(r)
    return L.lote(registros)


def test_ida_e_volta_selecao_por_participante(tmp_path):
    lote = _lote_com_selecao()
    exportar_acertos.gravar_acertos_csv(lote, {}, tmp_path)
    declarado = avaliacao_estudo._gravar_selecao_por_participante(lote, tmp_path)
    assert declarado["arquivo"] == A.ARQUIVO_DA_SELECAO_POR_PARTICIPANTE
    _colunas, linhas = _ler_csv(tmp_path / A.ARQUIVO_DA_SELECAO_POR_PARTICIPANTE)
    assert {l["pessoa"]: float(l["uar_da_escolha"]) for l in linhas} == UAR_DA_ESCOLHA
    grupos = {"P1": "afi", "P2": "afi", "P3": "afi"}
    r = A.configuracao_padrao_por_grupo(str(tmp_path), grupos)
    assert r["executada"] is True
    assert r["por_grupo"]["afi"]["com_registro"] == 3
    assert r["por_grupo"]["afi"]["com_a_configuracao_padrao"] == []


def test_sem_a_uar_da_varredura_a_pessoa_fica_fora_com_o_motivo(tmp_path):
    declarado = avaliacao_estudo._gravar_selecao_por_participante(
        _lote_com_selecao(sem_uar={"P2"}), tmp_path)
    _colunas, linhas = _ler_csv(tmp_path / A.ARQUIVO_DA_SELECAO_POR_PARTICIPANTE)
    assert [l["pessoa"] for l in linhas] == ["P1", "P3"]
    assert "não guardou" in declarado["indisponivel_para"]["P2"]
    vazio = tmp_path / "vazio"
    vazio.mkdir()
    declarado = avaliacao_estudo._gravar_selecao_por_participante(
        _lote_com_selecao(sem_uar=set(UAR_DA_ESCOLHA)), vazio)
    assert declarado["arquivo"] is None and not list(vazio.iterdir())


def test_selecao_le_a_uar_da_vencedora_da_varredura():
    varredura = {"melhores": {"personalizado": {"uar": 0.8125, "esquema": "loso"}},
                 "metadados": {"selecao_do_personalizado": {"usa_configuracao_padrao": True}}}
    s = avaliacao_estudo._selecao_da_configuracao(varredura,
                                                  {"camada": 12, "classificador": "knn"})
    assert s == {"configuracao": "12:knn", "esquema": "loso",
                 "usa_configuracao_padrao": True, "uar_da_escolha": 0.8125}
    s = avaliacao_estudo._selecao_da_configuracao({"melhores": {"personalizado": {}}},
                                                  {"camada": 12, "classificador": "knn"})
    assert s["uar_da_escolha"] is None and "UAR" in s["motivo"]


# marcas_por_gravacao.csv (campo 23, item 6)

def _marcas(lote, sem=None):
    """Barulho na 1ª gravação de teste de cada pessoa, fala cortada na 2ª, incerta
    na 3ª. `sem` tira a marca incerta de uma gravação."""
    saida = {}
    for r in lote["registros"]:
        p = r["participante"]
        saida[p] = {}
        for i, a in enumerate(r["arquivos_teste"]):
            m = {"barulho": i == 0, "fala_cortada": i == 1, "incerta": i == 2}
            if sem == (p, a["arquivo"]):
                del m["incerta"]
            saida[p][a["arquivo"]] = m
    return saida


def _sensibilidades_7(pasta, pessoas):
    linhas = A.ler(str(pasta))
    partes = {"1a": {"estado": "sustentada", "teste": {}}, "1b": {"estado": "nao_testada"},
              "1c": {"estado": "nao_testada", "principal": {}}}
    return A.sensibilidades_da_h1(linhas, str(pasta), pessoas, partes, dict(A.CHAVES),
                                  "em_verificacao")["partes"]["1a"]["linhas"]


def _lote_das_marcas():
    """Seis gravações de teste por frase; o Genérico erra as três primeiras da
    frase "a", as que levam marca (uma de cada)."""
    return L.lote([L.registro(p, erros_do_generico={0, 1, 2}, repeticoes=6)
                   for p in ("P1", "P2", "P3")])


def test_ida_e_volta_marcas_por_gravacao(config, tmp_path):
    lote = _lote_das_marcas()
    exportar_acertos.gravar_acertos_csv(lote, {}, tmp_path)
    declarado = avaliacao_estudo._gravar_marcas_por_gravacao(config, lote, tmp_path,
                                                             _marcas(lote))
    assert declarado["arquivo"] == A.ARQUIVO_DAS_MARCAS_POR_GRAVACAO
    lidas = A.ler_marcas_por_gravacao(str(tmp_path))
    assert lidas[("P1", "P1_s5_a_r00.wav")] == {"barulho": True, "fala_cortada": False,
                                                "incerta": False}
    linhas = _sensibilidades_7(tmp_path, ["P1", "P2", "P3"])
    # na principal, a frase "a" tem 3 erros do Genérico em 6: ganho (1/2)/4. O item 6 tira
    # as três gravações marcadas de uma vez (barulho, fala cortada e incerta): a frase "a"
    # fica com três gravações, todas certas nos dois sistemas, e o ganho é zero. Uma marca
    # só tiraria uma gravação e deixaria (2/5)/4.
    assert linhas["6"]["executada"] is True
    assert linhas["6"]["n"] == 3
    assert linhas["6"]["ganho_medio"] == pytest.approx(0.0)


def test_mutacao_marcas_sem_a_coluna_incerta_e_recusada(config, tmp_path):
    lote = _lote_das_marcas()
    exportar_acertos.gravar_acertos_csv(lote, {}, tmp_path)
    avaliacao_estudo._gravar_marcas_por_gravacao(config, lote, tmp_path, _marcas(lote))
    _sem_coluna(tmp_path / A.ARQUIVO_DAS_MARCAS_POR_GRAVACAO, "incerta")
    linhas = _sensibilidades_7(tmp_path, ["P1", "P2", "P3"])
    assert linhas["6"]["executada"] is False and "incerta" in linhas["6"]["motivo"]


def test_marca_faltando_numa_gravacao_nao_vira_zero(config, tmp_path):
    lote = _lote_das_marcas()
    with pytest.raises(ValueError, match="incerta"):
        avaliacao_estudo._gravar_marcas_por_gravacao(
            config, lote, tmp_path, _marcas(lote, sem=("P2", "P2_s6_b_r01.wav")))
    assert not (tmp_path / A.ARQUIVO_DAS_MARCAS_POR_GRAVACAO).exists()


def test_com_a_escuta_dispensada_as_marcas_nao_saem_e_o_motivo_vai_para_a_declaracao(
        config, tmp_path):
    from src import conferencia_humana as CH

    config["escuta"] = {"exigir": False}
    declarado = avaliacao_estudo._gravar_marcas_por_gravacao(config, _lote_das_marcas(),
                                                             tmp_path)
    assert declarado == {"arquivo": None, "motivo": CH.MOTIVO_DISPENSADA}
    assert not (tmp_path / A.ARQUIVO_DAS_MARCAS_POR_GRAVACAO).exists()


def test_escuta_exigida_e_nao_lida_tambem_nao_grava_as_marcas(config, tmp_path):
    config["escuta"] = {"exigir": True}
    marcas, motivo = exportar_acertos.marcas_da_escuta(config, ["P1"])
    assert marcas is None and motivo.startswith("escuta de P1 não lida")


# itens 3 e 5 da tabela das sensibilidades (campo 23)

def _lote_das_sensibilidades(sem_resposta=False):
    """Quatro gravações por frase. Genérico erra três de "a" (ou, com
    `sem_resposta`, não responde nelas); Personalizado erra uma de "b".
    Ganho por frase: a = 3/4, b = -1/4, c = d = 0."""
    from src.transcritor import SEM_CORRESPONDENCIA
    regs = []
    for p in ("P1", "P2", "P3"):
        r = L.registro(p, erros_do_personalizado={4}, erros_do_generico={0, 1, 2},
                       repeticoes=4)
        if sem_resposta:
            verdadeiros = [a["rotulo"] for a in r["arquivos_teste"]]
            pred = [SEM_CORRESPONDENCIA if i in (0, 1, 2) else v
                    for i, v in enumerate(verdadeiros)]
            g = L.resultado(verdadeiros, pred, esquema="transcricao")
            g["transcricoes"] = ["" for _ in verdadeiros]
            g["similaridades"] = [0.0 for _ in verdadeiros]
            g["rankings"] = [[] for _ in verdadeiros]
            r["resultados"]["generico"] = g
            r["contrastes_uar"] = avaliacao_estudo._contrastes_uar(r["resultados"])
        regs.append(r)
    return L.lote(regs)


def test_tabela_das_sensibilidades_itens_2_a_7_e_o_item_5_com_o_valor_esperado(tmp_path):
    exportar_acertos.gravar_acertos_csv(_lote_das_sensibilidades(), {}, tmp_path)
    t = _sensibilidades_7(tmp_path, ["P1", "P2", "P3"])
    assert list(t) == ["2", "3", "4", "5", "6", "7"]
    # item 5: as oito frases ausentes valem o menor ganho observado (-1/4), média sobre doze
    assert t["5"]["ganho_medio"] == pytest.approx((0.75 - 0.25 - 8 * 0.25) / 12)
    assert t["5"]["nome"].startswith("frase ausente com o menor ganho")
    assert t["7"]["executada"] is False


def test_tabela_das_sensibilidades_item_3_da_1_12_a_quem_nao_respondeu(tmp_path):
    exportar_acertos.gravar_acertos_csv(_lote_das_sensibilidades(sem_resposta=True), {},
                                        tmp_path)
    t = _sensibilidades_7(tmp_path, ["P1", "P2", "P3"])
    # o Genérico em "a" passa de 1/4 para (1 + 3/12)/4
    assert t["3"]["executada"] is True
    assert t["3"]["ganho_medio"] == pytest.approx((1 - (1 + 3 / 12) / 4 - 0.25) / 4)
