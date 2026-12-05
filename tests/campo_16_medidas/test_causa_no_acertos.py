"""A coluna `causa` do `acertos.csv` (campos 16, 21 e 22).

A causa separa o erro de identificação da gravação sem resposta do sistema (transcrição
vazia ou falha do programa, que contam como erro e são relatadas à parte) e da gravação
excluída, que sai das três condições. Arquivo sem a coluna continua sendo lido; a causa
fica desconhecida (`None`) e as contagens por causa saem `None`.
"""
import csv
import importlib.util
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))


def _carregar(nome):
    spec = importlib.util.spec_from_file_location(
        nome, RAIZ / ("analise" if nome == "analise_do_estudo" else "scripts") / (nome + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


@pytest.fixture(scope="module")
def ger():
    return _carregar("gerar_dados_sinteticos")


# -----------------------------------------------------------------------
# Ajudantes: linhas montadas à mão, para que cada teste diga uma coisa
# -----------------------------------------------------------------------

CONDICOES = ("personalizado", "entre_pessoas", "generico")
FRASES = ("f00", "f01", "f02")
SESSOES = (5, 6)
REPS = 2


def _linhas(acerto_de=None, causa_de=None):
    """3 frases × 2 sessões × 2 repetições × 3 condições.

    `acerto_de` e `causa_de` são funções `(cond, frase, sessao, rep) -> valor`;
    o padrão acerta tudo no personalizado e erra tudo nas outras duas.
    """
    def acerto_padrao(cond, frase, sessao, rep):
        return 1 if cond == "personalizado" else 0

    acerto_de = acerto_de or acerto_padrao
    fora = []
    for sessao in SESSOES:
        for frase in FRASES:
            for rep in range(REPS):
                gravacao = "P1_s{}_{}_{}".format(sessao, frase, rep)
                for cond in CONDICOES:
                    acerto = acerto_de(cond, frase, sessao, rep)
                    causa = (causa_de(cond, frase, sessao, rep) if causa_de
                             else ("acertou" if acerto else "predicao_errada"))
                    fora.append({
                        "pessoa": "P1", "grupo": "afi", "sessao": sessao,
                        "frase": frase, "condicao": cond, "acerto": acerto,
                        "predito": frase if acerto else "f99",
                        "sti": 30.0, "gravacao": gravacao, "causa": causa})
    return fora


def _chaves(an, **extra):
    base = dict(an.CHAVES, n_min_por_frase=1)
    base.update(extra)
    return base


def _do_gerador(ger, cenario, semente):
    """(linhas de reconhecimento, linhas de consistência).

    As linhas de consistência podem vir separadas (`consistencia.csv`) ou
    misturadas às de reconhecimento. O que este arquivo testa é a coluna
    `causa`, não a aridade de `gerar`; por isso aceita as duas formas conhecidas
    e falha explicitamente se aparecer uma terceira.
    """
    saida = ger.gerar(cenario, semente)
    if len(saida) == 2:
        linhas, _meta = saida
        return ([l for l in linhas if l[4] != "consistencia"],
                [l for l in linhas if l[4] == "consistencia"])
    if len(saida) == 3:
        return saida[0], saida[1]
    raise AssertionError(
        "`gerar` devolveu {} valores; este arquivo conhece 2 e 3".format(
            len(saida)))


def _escrever(tmp_path, linhas, com_causa=True):
    """Grava um `acertos.csv` a partir das linhas, com ou sem a coluna."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    colunas = ["pessoa", "grupo", "sessao", "frase", "condicao", "acerto",
               "predito", "sti", "gravacao"]
    if com_causa:
        colunas.append("causa")
    destino = tmp_path / "acertos.csv"
    with open(destino, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=colunas, extrasaction="ignore")
        w.writeheader()
        w.writerows(linhas)
    return tmp_path


# -----------------------------------------------------------------------
# 1. O gerador escreve a coluna
# -----------------------------------------------------------------------

def test_o_gerador_escreve_a_coluna_causa_no_cabecalho(ger, tmp_path):
    """O contrato é o arquivo, e é ele que o teste abre."""
    import subprocess
    destino = tmp_path / "saida"
    r = subprocess.run(
        [sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
         str(destino), "--cenario", "causas_misturadas", "--semente", "11"],
        capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    with open(destino / "acertos.csv", encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        assert "causa" in (leitor.fieldnames or []), leitor.fieldnames
        linhas = list(leitor)
    assert linhas, "o gerador não produziu linha nenhuma"
    assert all(l["causa"] for l in linhas), "linha sem causa no arquivo"


def test_toda_causa_do_gerador_esta_no_vocabulario(ger):
    """Vocabulário aberto faria a coluna existir sem querer dizer nada."""
    for cenario in ("causas_misturadas", "pane_tecnica",
                    "reconhecedor_mudo", "homogeneo"):
        rec, cons = _do_gerador(ger, cenario, 3)
        for l in rec:
            assert l[9] in ger.CAUSAS, (cenario, l[9])
        for l in cons:
            # linha de consistência não é tentativa de reconhecimento:
            # `causa` vazia nela é o estado certo.
            assert l[9] == "", (cenario, "consistência com causa", l[9])


def test_o_vocabulario_do_gerador_e_o_mesmo_da_analise(ger, an):
    """Os dois lados do contrato usam o mesmo vocabulário.

    Eles são declarados separadamente (um lado não valida o outro
    usando o código do outro); por isso a igualdade precisa de teste, senão as
    duas listas divergem.
    """
    assert set(ger.CAUSAS) == set(an.CAUSAS)


def test_acerto_e_causa_nunca_se_contradizem_no_arquivo_gerado(ger):
    for cenario in ("causas_misturadas", "homogeneo", "pane_tecnica"):
        rec, _cons = _do_gerador(ger, cenario, 5)
        for l in rec:
            acerto, causa = l[5], l[9]
            if acerto == 1:
                assert causa == "acertou", (cenario, l)
            else:
                assert causa != "acertou", (cenario, l)


def test_taxa_zero_nao_consome_sorteio(ger, monkeypatch):
    """Taxa zero não consome sorteio, e a coluna nova não muda cenários antigos.

    `rng` é uma sequência: sortear com taxa zero consome um número e desloca
    todos os seguintes. Os cenários antigos mudariam de resultado com a mesma
    semente, e a verificação de regressão acusaria mudança onde só houve coluna.
    """
    base = dict(ger.CENARIOS["homogeneo"])
    com_zeros = dict(base, taxa_falha_tecnica=0.0, taxa_sem_saida=0.0,
                     taxa_gravacao_ausente=0.0)
    monkeypatch.setitem(ger.CENARIOS, "_com_zeros", com_zeros)
    a = _do_gerador(ger, "homogeneo", 4242)
    b = _do_gerador(ger, "_com_zeros", 4242)
    assert a == b, ("acrescentar taxas zero mudou o sorteio: a sequência do "
                    "`rng` foi consumida mesmo com taxa 0")


# -----------------------------------------------------------------------
# 2. Retrocompatibilidade
# -----------------------------------------------------------------------

def test_csv_sem_a_coluna_continua_sendo_lido(an, tmp_path):
    pasta = _escrever(tmp_path, _linhas(), com_causa=False)
    linhas = an.ler(str(pasta))
    assert len(linhas) == len(FRASES) * len(SESSOES) * REPS * len(CONDICOES)


def test_a_ausencia_da_coluna_vira_nao_se_sabe_e_nao_um_padrao(an, tmp_path):
    """Ausente não é 'predicao_errada'.

    Um padrão implícito faria o relatório afirmar que 100% dos erros foram
    predição errada, inclusive as panes, sem que ninguém tivesse medido.
    """
    pasta = _escrever(tmp_path, _linhas(), com_causa=False)
    linhas = an.ler(str(pasta))
    assert all(l["causa"] is None for l in linhas), (
        "a coluna ausente virou algum valor")
    assert an.CAUSA_AUSENTE is None
    assert not an.causa_disponivel(linhas)


def test_sem_a_coluna_as_contagens_por_causa_saem_desconhecidas(an, tmp_path):
    pasta = _escrever(tmp_path, _linhas(), com_causa=False)
    linhas = an.ler(str(pasta))
    pp = an.por_participante(linhas, ["P1"], _chaves(an))
    r = pp["P1"]
    assert r["causa_no_csv"] is False
    assert r["causas"] is None, "sem coluna, a contagem tem de ser None, não {}"
    bloco = r["personalizado_x_generico"]
    assert bloco["causa_no_csv"] is False
    assert bloco["contadas_como_erro_por_causa"] is None


def test_com_a_coluna_as_contagens_por_causa_saem(an, tmp_path):
    pasta = _escrever(tmp_path, _linhas(), com_causa=True)
    linhas = an.ler(str(pasta))
    pp = an.por_participante(linhas, ["P1"], _chaves(an))
    bloco = pp["P1"]["personalizado_x_generico"]
    assert bloco["causa_no_csv"] is True
    assert bloco["contadas_como_erro_por_causa"] == {}
    assert "regra_de_faltantes" not in bloco and "clausulas_aplicaveis" not in bloco


def test_coluna_presente_e_inteiramente_vazia_e_o_mesmo_que_ausente(an, tmp_path):
    """Mesmo estado de informação, e não se inventa padrão por isso."""
    linhas = _linhas(causa_de=lambda *a: "")
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    lidas = an.ler(str(pasta))
    assert all(l["causa"] is None for l in lidas)
    assert not an.causa_disponivel(lidas)


# -----------------------------------------------------------------------
# 3. O que o arquivo recusa, e por quê
# -----------------------------------------------------------------------

def test_coluna_causa_so_em_parte_das_linhas_e_recusada(an, tmp_path):
    linhas = _linhas()
    linhas[3]["causa"] = ""
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    with pytest.raises(SystemExit) as e:
        an.ler(str(pasta))
    assert "só em parte das linhas" in str(e.value)
    assert "`causa`" in str(e.value)


def test_causa_fora_do_vocabulario_para_a_analise(an, tmp_path):
    linhas = _linhas()
    linhas[0]["acerto"] = 0
    linhas[0]["causa"] = "microfone_ruim"
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    with pytest.raises(SystemExit) as e:
        an.ler(str(pasta))
    msg = str(e.value)
    assert "microfone_ruim" in msg
    assert "não é lida como 'predicao_errada'" in msg


@pytest.mark.parametrize("acerto,causa", [(1, "falha_tecnica"),
                                          (1, "predicao_errada"),
                                          (0, "acertou")])
def test_acerto_e_causa_incoerentes_param_a_analise(an, tmp_path, acerto, causa):
    """A mesma linha dizendo duas coisas opostas.

    Qual das duas está certa é impossível saber daqui, e escolher uma seria
    inventar dado.
    """
    linhas = _linhas()
    linhas[0]["acerto"] = acerto
    linhas[0]["causa"] = causa
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    with pytest.raises(SystemExit) as e:
        an.ler(str(pasta))
    assert "ao mesmo tempo" in str(e.value)


# -----------------------------------------------------------------------
# 4. Gravação excluída e gravação sem resposta
# -----------------------------------------------------------------------


def test_a_gravacao_marcada_ausente_sai_das_tres_condicoes(an, tmp_path):
    """Campo 21: a gravação excluída sai das três condições de uma vez, pela identidade da
    gravação, mesmo marcada numa condição só."""
    alvo = "P1_s5_f00_0"

    def causa_de(cond, frase, sessao, rep):
        g = "P1_s{}_{}_{}".format(sessao, frase, rep)
        if g == alvo and cond == "generico":
            return "gravacao_ausente"
        return "predicao_errada"

    linhas = _linhas(acerto_de=lambda *a: 0, causa_de=causa_de)
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    lidas = an.ler(str(pasta))
    assert an.gravacoes_ausentes(lidas) == {("P1", alvo)}

    pp = an.por_participante(lidas, ["P1"], _chaves(an))
    assert pp["P1"]["gravacoes_marcadas_ausentes"] == 1
    # 12 gravações menos a ausente = 11 pares, nos dois contrastes
    assert pp["P1"]["personalizado_x_generico"]["n"] == 11
    assert pp["P1"]["personalizado_x_entre_pessoas"]["n"] == 11, (
        "a gravação saiu só do contraste em que foi marcada")


def test_gravacao_sem_resposta_conta_como_erro_e_e_contada_a_parte(an, tmp_path):
    """Campo 22: transcrição vazia e falha do programa contam como erro do sistema e ficam
    no par; o número de cada uma é relatado."""
    def causa_de(cond, frase, sessao, rep):
        if cond == "generico" and frase == "f00" and rep == 0:
            return "falha_tecnica" if sessao == 5 else "sem_saida"
        return "predicao_errada"

    linhas = _linhas(acerto_de=lambda *a: 0, causa_de=causa_de)
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    lidas = an.ler(str(pasta))
    pp = an.por_participante(lidas, ["P1"], _chaves(an))
    bloco = pp["P1"]["personalizado_x_generico"]

    # continuam no pareamento (houve tentativa, e ela falhou)
    assert bloco["n"] == 12
    assert bloco["contadas_como_erro_por_causa"] == {"falha_tecnica": 1,
                                                     "sem_saida": 1}
    # e não foram contadas como predição errada
    assert pp["P1"]["causas"]["falha_tecnica"] == 1
    assert pp["P1"]["causas"]["sem_saida"] == 1


def test_a_linha_sem_saida_nao_vira_uma_classe_na_matriz_de_confusao(an, tmp_path):
    """`predito` vazio viraria uma classe anônima no meio da matriz.

    "O sistema não respondeu" seria lido como "o sistema confundiu com alguma
    coisa".
    """
    def causa_de(cond, frase, sessao, rep):
        return "sem_saida" if cond == "generico" else "predicao_errada"

    linhas = _linhas(acerto_de=lambda *a: 0, causa_de=causa_de)
    for l in linhas:
        if l["causa"] == "sem_saida":
            l["predito"] = ""
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    lidas = an.ler(str(pasta))
    m = an.matriz_de_confusao(lidas)
    for frase, contagem in m["generico"].items():
        assert "" not in contagem, "classe anônima na matriz de confusão"
        assert contagem == {"(sem saída)": 4}, (frase, contagem)


def test_a_falha_do_transcritor_vai_para_a_coluna_sem_correspondencia(an, tmp_path):
    """Transcrição vazia e falha do transcritor ficam na mesma coluna.

    A falha também sai com `predito` vazio; se só a transcrição vazia fosse
    reconhecida, a falha viraria a classe anônima "" na matriz. As duas causas
    continuam separáveis na contagem por participante.
    """
    def causa_de(cond, frase, sessao, rep):
        if cond != "generico":
            return "predicao_errada"
        return "falha_tecnica" if sessao == 5 else "sem_saida"

    linhas = _linhas(acerto_de=lambda *a: 0, causa_de=causa_de)
    for l in linhas:
        if l["causa"] in ("sem_saida", "falha_tecnica"):
            l["predito"] = ""
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    lidas = an.ler(str(pasta))
    m = an.matriz_de_confusao(lidas)
    esperado = sum(1 for l in lidas
                   if l["condicao"] == "generico" and l["frase"] == "f00")
    assert esperado > 0
    for frase, contagem in m["generico"].items():
        assert "" not in contagem, "classe anônima na matriz de confusão"
        assert contagem == {"(sem saída)": esperado}, (frase, contagem)
    causas = an.por_participante(lidas, ["P1"], _chaves(an))["P1"]["causas"]
    assert causas["falha_tecnica"] > 0 and causas["sem_saida"] > 0


# -----------------------------------------------------------------------
# 5. A diferença entre arquivo com e sem a coluna é visível
# -----------------------------------------------------------------------


def test_a_linha_de_consistencia_pode_ter_a_causa_vazia(an, tmp_path):
    """A linha de consistência não é tentativa de reconhecimento: `causa` vazia nela não faz
    o arquivo ser recusado."""
    linhas = _linhas()
    linhas.append({"pessoa": "P1", "grupo": "afi", "sessao": 5,
                   "frase": "f00", "condicao": "consistencia", "acerto": 0,
                   "predito": "", "sti": 30.0, "gravacao": "P1_c_0",
                   "causa": ""})
    pasta = _escrever(tmp_path, linhas, com_causa=True)
    lidas = an.ler(str(pasta))          # não levanta
    assert an.causa_disponivel(lidas)
