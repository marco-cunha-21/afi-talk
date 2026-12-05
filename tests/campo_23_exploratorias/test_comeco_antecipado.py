"""Campo 23, item 7: as comparações refeitas sem as gravações, de treino e de teste, cujo começo
real ficou a menos de 300 ms do fim da frase-modelo.

A avaliação oficial lê o intervalo de cada gravação no sidecar (a página o envia), grava o
`comeco_das_gravacoes.csv`, retreina o Personalizado sem as de treino antecipadas
(`personalizado_sem_comeco_antecipado.csv`) e refaz o igualado e o Personalizado reduzido sem
elas (`entre_pessoas_igualado_sem_comeco_antecipado.csv`); a análise tira as de teste
antecipadas e reaplica os mínimos. Gravação sem a medida fica e é contada à parte (leitura
declarada).

Lote sintético e banco de senoides com extrator minúsculo: validam o encanamento, não dizem
nada sobre AFI.
"""
import csv
import json

import pytest

from apoio_dos_dados_faltantes import lote as lote_do_banco
from apoio_dos_dados_faltantes import montar

from analise.estudo import leitura
from analise.estudo import sensibilidades_h1 as S
from src import avaliacao_estudo, exportar_acertos, io_store
from src import entre_pessoas_igualado as EI

from tests import lote_sintetico as L

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _chaves():
    from analise.estudo.chaves import CHAVES as C
    return dict(C)


@pytest.mark.parametrize("intervalo, antecipada", [(0.0, True), (299.0, True), (299.9, True),
                                                   (300.0, False), (850.0, False),
                                                   (None, False)])
def test_limiar_de_300_ms_e_sem_medida_fica(intervalo, antecipada):
    assert avaliacao_estudo.comeco_antecipado(intervalo) is antecipada
    assert avaliacao_estudo.LIMIAR_DO_COMECO_ANTECIPADO_MS == 300.0
    assert S.LIMIAR_DO_COMECO_ANTECIPADO_MS == 300.0


# Análise, com um caso feito à mão

def _intervalo_do_teste(i):
    """Frase "a" (índices 0 a 5): 0 e 1 antecipadas (100 e 299 ms), 2 em 300 ms (fica), 3 sem
    medida (fica); as demais em 600 ms."""
    return {0: 100.0, 1: 299.0, 2: 300.0, 3: None}.get(i, 600.0)


def _lote_do_item_7(com_personalizado=True, sem_personalizado=()):
    """Três participantes, seis gravações de teste por frase. O Genérico erra as três primeiras
    da frase "a"; o Personalizado principal acerta tudo; o Personalizado refeito sem as de
    treino antecipadas erra a última de "b" (índice 11)."""
    regs = []
    for p in ("P1", "P2", "P3"):
        r = L.registro(p, erros_do_generico={0, 1, 2}, repeticoes=6)
        verdadeiros = [a["rotulo"] for a in r["arquivos_teste"]]
        refeito = L.resultado(verdadeiros, L.errar(verdadeiros, {11}))
        gravacoes = [{"arquivo": "{}_s1_a_t0.wav".format(p), "conjunto": "treino",
                      "sessao": 1, "intervalo_ms": 120.0, "antecipada": True}]
        for i, a in enumerate(r["arquivos_teste"]):
            v = _intervalo_do_teste(i)
            gravacoes.append({"arquivo": a["arquivo"], "conjunto": "teste",
                              "sessao": a["sessao"], "intervalo_ms": v,
                              "antecipada": avaliacao_estudo.comeco_antecipado(v)})
        bloco = {"limiar_ms": 300.0, "gravacoes": gravacoes}
        if com_personalizado and p not in sem_personalizado:
            bloco["personalizado"] = {"configuracao": "12:knn", "gravacoes_de_treino": 15,
                                      "gravacoes_de_treino_tiradas": 1,
                                      "acertos": refeito["acertos"],
                                      "empatadas_no_topo": refeito["empatadas_no_topo"],
                                      "verdadeiros": refeito["verdadeiros"]}
        else:
            bloco["personalizado"] = {"indisponivel": "menos de duas frases"}
        r["sem_comeco_antecipado"] = bloco
        regs.append(r)
    return L.lote(regs)


def _gravar(lote, pasta):
    exportar_acertos.gravar_acertos_csv(lote, {}, pasta)
    linhas, _ = exportar_acertos.linhas_do_comeco_das_gravacoes(lote)
    exportar_acertos.gravar_comeco_das_gravacoes_csv(linhas, pasta)
    linhas, _ = exportar_acertos.linhas_do_personalizado_sem_comeco_antecipado(lote)
    if linhas:
        exportar_acertos.gravar_personalizado_sem_comeco_antecipado_csv(linhas, pasta)


def _linhas_da_1a(pasta, pessoas=("P1", "P2", "P3")):
    linhas = leitura.ler(str(pasta))
    partes = {"1a": {"estado": "sustentada", "teste": {}}, "1b": {"estado": "nao_testada"},
              "1c": {"estado": "nao_testada"}}
    return S.sensibilidades_da_h1(linhas, str(pasta), list(pessoas), partes, _chaves(),
                                  "em_verificacao")["partes"]["1a"]["linhas"]


def test_linha_7_tira_as_de_teste_antecipadas_e_usa_o_personalizado_refeito(tmp_path):
    _gravar(_lote_do_item_7(), tmp_path)
    t = _linhas_da_1a(tmp_path)
    sete = t["7"]
    assert sete["executada"] is True
    assert sete["nome"].startswith("sem as gravações com começo a menos de 300 ms")
    # frase a: saem as gravações 0 e 1; o Genérico erra 1 das 4 que ficam (ganho 1/4); frase
    # b: o Personalizado refeito erra 1 de 6 (ganho -1/6); c e d: 0
    assert sete["ganho_medio"] == pytest.approx((0.25 - 1 / 6) / 4)
    assert sete["n"] == 3
    assert sete["gravacoes_de_teste_tiradas"] == 6
    assert sete["gravacoes_de_teste_sem_medida"] == 3
    # os três participantes têm o mesmo ganho: sem dispersão, sem intervalo, com o motivo
    assert sete["intervalo"] is None and sete["motivo"]
    # a principal não muda: o item 6 (sem marcas) e os outros seguem como antes
    assert t["5"]["executada"] is True


def test_os_minimos_sao_reaplicados_depois_de_tirar_as_antecipadas(tmp_path):
    """Com quatro das seis gravações de "a" antecipadas, "a" fica com duas (menos que três) e
    deixa de ser avaliável; com isso o participante fica com três frases e sai da linha."""
    lote = _lote_do_item_7()
    for r in lote["registros"][:1]:
        for g in r["sem_comeco_antecipado"]["gravacoes"]:
            if g["conjunto"] == "teste" and g["arquivo"].endswith(
                    tuple("_a_r{:02d}.wav".format(k) for k in (2, 3))):
                g.update(intervalo_ms=10.0, antecipada=True)
    _gravar(lote, tmp_path)
    sete = _linhas_da_1a(tmp_path)["7"]
    assert sete["executada"] is True and sete["n"] == 2


def test_sem_o_arquivo_do_comeco_a_linha_7_nao_executa_com_motivo(tmp_path):
    exportar_acertos.gravar_acertos_csv(_lote_do_item_7(), {}, tmp_path)
    sete = _linhas_da_1a(tmp_path)["7"]
    assert sete["executada"] is False
    assert S.ARQUIVO_DO_COMECO_DAS_GRAVACOES in sete["motivo"]


def test_sem_o_personalizado_refeito_a_linha_7_nao_executa(tmp_path):
    _gravar(_lote_do_item_7(com_personalizado=False), tmp_path)
    assert not (tmp_path / S.ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO).exists()
    sete = _linhas_da_1a(tmp_path)["7"]
    assert sete["executada"] is False
    assert S.ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO in sete["motivo"]


def test_sem_o_personalizado_refeito_de_um_participante_so_ele_sai_da_linha_7(tmp_path):
    """Campo 23, item 7: quem ficou sem o Personalizado refeito sai só desta linha, com o número
    ao lado; a linha é executada com os outros."""
    _gravar(_lote_do_item_7(sem_personalizado=("P2",)), tmp_path)
    sete = _linhas_da_1a(tmp_path)["7"]
    assert sete["executada"] is True and sete["n"] == 2
    assert sete["fora_sem_o_personalizado_refeito"] == ["P2"]
    assert sete["n_fora_sem_o_personalizado_refeito"] == 1


def test_gravacao_que_falta_no_personalizado_refeito_continua_recusada(tmp_path):
    """Só o participante sem nenhuma linha sai; uma gravação a menos de quem tem linhas é
    arquivo incompleto, e a linha não executa."""
    _gravar(_lote_do_item_7(), tmp_path)
    caminho = tmp_path / S.ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO
    linhas = caminho.read_text(encoding="utf-8").splitlines(keepends=True)
    caminho.write_text("".join(linhas[:-1]), encoding="utf-8")
    sete = _linhas_da_1a(tmp_path)["7"]
    assert sete["executada"] is False and "não está no" in sete["motivo"]


def _regravar_coluna(caminho, coluna, troca):
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = list(leitor.fieldnames), list(leitor)
    for l in linhas:
        l[coluna] = troca(l)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


def test_marca_que_discorda_do_intervalo_e_recusada(tmp_path):
    _gravar(_lote_do_item_7(), tmp_path)
    _regravar_coluna(tmp_path / S.ARQUIVO_DO_COMECO_DAS_GRAVACOES, "antecipada",
                     lambda l: "0")
    sete = _linhas_da_1a(tmp_path)["7"]
    assert sete["executada"] is False and "discordam" in sete["motivo"]


def test_gravacao_de_teste_fora_do_arquivo_do_comeco_e_recusada(tmp_path):
    _gravar(_lote_do_item_7(), tmp_path)
    caminho = tmp_path / S.ARQUIVO_DO_COMECO_DAS_GRAVACOES
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = list(leitor.fieldnames), list(leitor)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas[:-1])
    sete = _linhas_da_1a(tmp_path)["7"]
    assert sete["executada"] is False and "não está no" in sete["motivo"]


def test_o_arquivo_do_comeco_traz_treino_e_teste_com_a_medida_vazia_sem_medida(tmp_path):
    lote = _lote_do_item_7()
    linhas, indisponivel = exportar_acertos.linhas_do_comeco_das_gravacoes(lote)
    assert indisponivel == {}
    p1 = [l for l in linhas if l["pessoa"] == "P1"]
    assert [l["conjunto"] for l in p1].count("treino") == 1
    assert [l["conjunto"] for l in p1].count("teste") == 24
    sem = [l for l in p1 if l["intervalo_ms"] == ""]
    assert len(sem) == 1 and sem[0]["antecipada"] == "0"
    assert {l["antecipada"] for l in p1 if l["intervalo_ms"] == "300.0"} == {"0"}
    assert {l["antecipada"] for l in p1 if l["intervalo_ms"] == "299.0"} == {"1"}


# Avaliação oficial, de ponta a ponta, num banco sintético

def _marcar_intervalos(config, intervalo_de):
    """Escreve no sidecar de cada gravação o intervalo dado por `intervalo_de(pessoa,
    exemplo)` (None não escreve a medida)."""
    for p in ("P001", "P002", "P003"):
        for x in io_store.listar_exemplos(config, p):
            v = intervalo_de(p, x)
            if v is None:
                continue
            sidecar = x["caminho"].with_suffix(".json")
            dados = json.loads(sidecar.read_text(encoding="utf-8"))
            dados["medidas_da_pagina"] = {"intervalo_modelo_gravacao_ms": v}
            sidecar.write_text(json.dumps(dados), encoding="utf-8")


@pytest.fixture(scope="module")
def avaliado(tmp_path_factory):
    """A primeira gravação de treino de cada frase na sessão 1 e a primeira de teste de cada
    frase na sessão 5 ficam com começo antecipado (150 ms); a primeira de treino de cada frase
    na sessão 2 fica sem medida; o resto em 700 ms."""
    tmp_path = tmp_path_factory.mktemp("item7")
    config = montar(tmp_path)
    vistos = {}
    for p in ("P001", "P002", "P003"):
        vistos[p] = {"treino": set(), "teste": set(), "sem_medida": set()}
        primeiro = {}
        for x in io_store.listar_exemplos(config, p):
            chave = (x["conjunto"], x["sessao"], x["rotulo"])
            primeiro[chave] = primeiro.get(chave, 0) + 1
            if x["conjunto"] == "treino" and x["sessao"] == 1 and primeiro[chave] == 1:
                vistos[p]["treino"].add(x["caminho"].name)
            elif x["conjunto"] == "treino" and x["sessao"] == 2 and primeiro[chave] == 1:
                vistos[p]["sem_medida"].add(x["caminho"].name)
            elif x["conjunto"] == "teste" and x["sessao"] == 5 and primeiro[chave] == 1:
                vistos[p]["teste"].add(x["caminho"].name)

    def _intervalo(p, x):
        nome = x["caminho"].name
        if nome in vistos[p]["sem_medida"]:
            return None
        if nome in vistos[p]["treino"] or nome in vistos[p]["teste"]:
            return 150.0
        return 700.0

    _marcar_intervalos(config, _intervalo)
    chamadas = []
    original = EI.rodadas_do_alvo

    def _espiao(config_usado, alvo, contagem, pool, *a, **k):
        chamadas.append({"alvo": alvo, "contagem": dict(contagem), "pool": list(pool),
                         "com_completo": k.get("com_completo", True),
                         "personalizado": set((k.get("personalizado") or {}).get(
                             "arquivos", []))})
        return original(config_usado, alvo, contagem, pool, *a, **k)

    EI.rodadas_do_alvo = _espiao
    try:
        resultado = lote_do_banco(config)
    finally:
        EI.rodadas_do_alvo = original
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(config, resultado)
    return {"config": config, "lote": resultado, "vistos": vistos, "chamadas": chamadas,
            "pasta": saidas["resultados"]}


def test_o_personalizado_refeito_nao_ve_as_de_treino_antecipadas(avaliado):
    for r in avaliado["lote"]["registros"]:
        p = r["participante"]
        bloco = r["sem_comeco_antecipado"]["personalizado"]
        assert "indisponivel" not in bloco, bloco
        usados = set(bloco["treino_usado"])
        assert not usados & avaliado["vistos"][p]["treino"]
        # a sem medida fica no treino
        assert avaliado["vistos"][p]["sem_medida"] <= usados
        assert bloco["gravacoes_de_treino_tiradas"] == len(avaliado["vistos"][p]["treino"])
        assert len(bloco["acertos"]) == len(r["arquivos_teste"])


def test_o_igualado_refeito_usa_o_treino_sem_as_antecipadas(avaliado):
    variantes = [c for c in avaliado["chamadas"]
                 if c["com_completo"] is False and all(
                     g["arquivo"] not in set().union(*(v["treino"] for v in
                                                       avaliado["vistos"].values()))
                     for g in c["pool"])]
    assert {c["alvo"] for c in variantes} == {"P001", "P002", "P003"}
    principais = {c["alvo"]: c for c in avaliado["chamadas"] if c["com_completo"] is True}
    for c in variantes:
        p = c["alvo"]
        # cada frase perde uma gravação de treino na sessão 1 do alvo
        for (frase, sessao), n in principais[p]["contagem"].items():
            assert c["contagem"][(frase, sessao)] == n - (1 if sessao == 1 else 0)
        assert len(c["pool"]) < len(principais[p]["pool"])
        # o Personalizado que o igualado reduz também perde as de treino antecipadas
        assert not c["personalizado"] & avaliado["vistos"][p]["treino"]
        assert principais[p]["personalizado"] & avaliado["vistos"][p]["treino"]
    for r in avaliado["lote"]["registros"]:
        bloco = r["entre_pessoas_igualado"]["sem_comeco_antecipado"]
        assert "indisponivel" not in bloco, bloco
        assert bloco["gravacoes_tiradas"]["treino_do_alvo"] == 3
        assert bloco["gravacoes_tiradas"]["pool_dos_doadores"] == 6
        assert len(bloco["rodadas"]) == 3


def test_a_avaliacao_oficial_grava_os_tres_arquivos_e_declara(avaliado):
    pasta = avaliado["pasta"]
    for nome in (S.ARQUIVO_DO_COMECO_DAS_GRAVACOES,
                 S.ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO,
                 S.ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO):
        assert (pasta / nome).exists(), nome
    meta = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))["metadados"]
    declarado = meta["sem_comeco_antecipado"]
    assert declarado["arquivo"] == S.ARQUIVO_DO_COMECO_DAS_GRAVACOES
    assert declarado["limiar_ms"] == 300.0
    assert declarado["igualado"]["arquivo"] == S.ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO
    with open(pasta / S.ARQUIVO_DO_COMECO_DAS_GRAVACOES, encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    marcadas = {(l["pessoa"], l["gravacao"]) for l in linhas if l["antecipada"] == "1"}
    esperadas = {(p, n) for p, v in avaliado["vistos"].items()
                 for n in v["treino"] | v["teste"]}
    assert marcadas == esperadas


def test_a_analise_refaz_as_tres_partes_sem_as_antecipadas(avaliado):
    pasta = str(avaliado["pasta"])
    linhas = leitura.ler(pasta)
    pessoas = ["P001", "P002", "P003"]
    partes = {"1a": {"estado": "sustentada", "teste": {}},
              "1b": {"estado": "sustentada", "teste": {}},
              "1c": {"estado": "nao_testada"}}
    saida = S.sensibilidades_da_h1(linhas, pasta, pessoas, partes, _chaves(),
                                   "em_verificacao")["partes"]
    for parte in ("1a", "1b"):
        sete = saida[parte]["linhas"]["7"]
        assert sete["executada"] is True, (parte, sete)
        # uma gravação de teste por frase na sessão 5, três frases, três participantes
        assert sete["gravacoes_de_teste_tiradas"] == 9, parte
        assert sete["gravacoes_de_teste_sem_medida"] == 0, parte


def test_sem_o_personalizado_refeito_de_um_participante_ele_sai_so_da_linha_7_da_1b(
        avaliado, tmp_path):
    """Na 1b também: quem não tem linhas no Personalizado refeito (nem no igualado refeito) sai
    só da linha 7, com o número ao lado; a regra dos dois métodos roda com os outros."""
    import shutil
    pasta = tmp_path / "saida"
    shutil.copytree(avaliado["pasta"], pasta)
    for nome in (S.ARQUIVO_DO_PERSONALIZADO_SEM_COMECO_ANTECIPADO,
                 S.ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO):
        _regravar_sem(pasta / nome, "P003")
    linhas = leitura.ler(str(pasta))
    partes = {"1a": {"estado": "sustentada", "teste": {}},
              "1b": {"estado": "sustentada", "teste": {}},
              "1c": {"estado": "nao_testada"}}
    saida = S.sensibilidades_da_h1(linhas, str(pasta), ["P001", "P002", "P003"], partes,
                                   _chaves(), "em_verificacao")["partes"]
    for parte in ("1a", "1b"):
        sete = saida[parte]["linhas"]["7"]
        assert sete["executada"] is True, (parte, sete)
        assert sete["fora_sem_o_personalizado_refeito"] == ["P003"], parte
        assert sete["n_fora_sem_o_personalizado_refeito"] == 1, parte


def _regravar_sem(caminho, pessoa):
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas = list(leitor.fieldnames)
        linhas = [l for l in leitor if l["pessoa"] != pessoa and l.get("sem") != pessoa]
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)
