"""Sistema do aparelho (ios, android ou indeterminado) por gravação, do banco até a análise.

O exportador deriva o sistema da resposta da família à pergunta sobre o
aparelho e, quando ela não nomeia o sistema, da identificação do navegador que
a página grava em cada envio; escreve só as classes, a fonte e o motivo (não
a resposta nem a identificação bruta) e, o fabricante, o modelo, a versão do
sistema, o navegador e a versão dele, só como classes curtas. A análise põe o
sistema ao lado dos ganhos de cada participante, numa tabela sem estratos e sem
teste (campo 23, item 14). Todos entram nas hipóteses 1 e 2, que não mudam.

Dados sintéticos (senoides e o gerador do pacote): validam engenharia, não
dizem nada sobre AFI nem sobre aparelho algum.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from src import exportar_acertos as E
from src.io_store import salvar_exemplo

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import TAXA, _fala, config  # noqa: F401
from apoio_do_programa import carregar as _carregar, tem_valor_p

RAIZ = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

UA_IPHONE_SAFARI = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) "
                    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile")
UA_IPHONE_CHROME = ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) "
                    "AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/140.0 Mobile")
UA_IPAD_ANTIGO = "Mozilla/5.0 (iPad; CPU OS 12_5 like Mac OS X) AppleWebKit/605.1.15"
UA_ANDROID = ("Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like "
              "Gecko) Chrome/153.0.0.0 Mobile Safari/537.36")
UA_MAC = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
          "(KHTML, like Gecko) Version/18.0 Safari/605.1.15")
UA_CHROMEOS = "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36"


# ---------------------------------------------------------------- exportador
@pytest.mark.parametrize("texto,sistema,motivo", [
    (UA_IPHONE_SAFARI, "ios", ""),
    (UA_IPHONE_CHROME, "ios", ""),
    (UA_IPAD_ANTIGO, "ios", ""),
    ("AppAlgum/2.0 iOS 17", "ios", ""),
    (UA_ANDROID, "android", ""),
    (UA_MAC, "indeterminado", E.MOTIVO_MAC_OU_IPAD),
    (UA_CHROMEOS, "indeterminado", E.MOTIVO_NAO_RECONHECIDA),
    ("pytest", "indeterminado", E.MOTIVO_NAO_RECONHECIDA),
    ("", "indeterminado", E.MOTIVO_SEM_IDENTIFICACAO),
    (None, "indeterminado", E.MOTIVO_SEM_IDENTIFICACAO),
])
def test_classificacao_pela_identificacao_do_navegador(texto, sistema, motivo):
    assert E.sistema_pela_identificacao_do_navegador(texto) == (sistema, motivo)


def _condicoes(navegador):
    c = {"dispositivo": "celular", "ambiente": "quarto", "posicao": "mesa"}
    if navegador is not None:
        c["navegador"] = navegador
    return c


def test_exportador_le_o_banco_e_nao_grava_a_identificacao_bruta(config, tmp_path):  # noqa: F811
    salvar_exemplo(config, "P001", _fala(3.0), TAXA, "agua", conjunto="treino",
                   grupo="afi", sessao=1, condicoes=_condicoes(UA_IPHONE_SAFARI))
    salvar_exemplo(config, "P001", _fala(3.0, 0.3), TAXA, "agua", conjunto="treino",
                   grupo="afi", sessao=2, condicoes=_condicoes(UA_ANDROID))
    salvar_exemplo(config, "P001", _fala(3.0, 0.6), TAXA, "agua", conjunto="treino",
                   grupo="afi", sessao=2, condicoes=_condicoes(None))
    linhas = E.sistema_do_aparelho_por_gravacao(config, ["P001"])
    # a resposta da família ("celular") não nomeia o sistema: a classe vem do
    # navegador, e sem ele fica indeterminada com os dois motivos
    assert sorted((l["sessao"], l["sistema"], l["fonte"]) for l in linhas) == [
        (1, "ios", E.FONTE_NAVEGADOR), (2, "android", E.FONTE_NAVEGADOR),
        (2, "indeterminado", E.FONTE_NENHUMA)]
    indeterminada = [l for l in linhas if l["sistema"] == "indeterminado"][0]
    assert E.MOTIVO_SEM_IDENTIFICACAO in indeterminada["motivo"]
    assert E.MOTIVO_FAMILIA_SEM_SISTEMA in indeterminada["motivo"]
    assert [l["gravacao"] for l in linhas] == [str(i) for i in range(1, len(linhas) + 1)]
    destino = E.gravar_sistema_do_aparelho_csv(linhas, tmp_path)
    assert destino.name == E.ARQUIVO_DO_SISTEMA
    texto = destino.read_text(encoding="utf-8")
    assert "Mozilla" not in texto and "iPhone OS" not in texto
    assert texto.splitlines()[0] == ",".join(E.COLUNAS_DO_SISTEMA)


def test_banco_ilegivel_sai_numa_linha_com_motivo(config, monkeypatch):  # noqa: F811
    from src import io_store

    def ilegivel(config, pessoa):
        raise ValueError("Banco inconsistente: /caminho/que/nao/pode/sair")

    monkeypatch.setattr(io_store, "listar_exemplos", ilegivel)
    linhas = E.sistema_do_aparelho_por_gravacao(config, ["P009"])
    assert linhas == [{"pessoa": "P009", "gravacao": "", "sessao": "",
                       "sistema": "indeterminado",
                       "motivo": E.MOTIVO_BANCO_ILEGIVEL.format("ValueError")}]


@pytest.mark.parametrize("erro", [
    PermissionError("sem permissão em /caminho/que/nao/pode/sair"),
    KeyError("rotulo"), TypeError("sidecar com forma inesperada")])
def test_falha_de_leitura_de_uma_pessoa_nao_derruba_as_outras(config, monkeypatch,  # noqa: F811
                                                              erro):
    """Erro de disco ou sidecar com forma inesperada numa pessoa sai numa linha
    com o tipo do erro; as outras pessoas do lote continuam com a marca."""
    from src import io_store

    real = io_store.listar_exemplos
    salvar_exemplo(config, "P001", _fala(3.0), TAXA, "agua", conjunto="treino",
                   grupo="afi", sessao=1, condicoes=_condicoes(UA_ANDROID))

    def falha_so_na_p009(config, pessoa):
        if pessoa == "P009":
            raise erro
        return real(config, pessoa)

    monkeypatch.setattr(io_store, "listar_exemplos", falha_so_na_p009)
    linhas = E.sistema_do_aparelho_por_gravacao(config, ["P009", "P001"])
    assert linhas[0] == {"pessoa": "P009", "gravacao": "", "sessao": "",
                         "sistema": "indeterminado",
                         "motivo": E.MOTIVO_BANCO_ILEGIVEL.format(type(erro).__name__)}
    assert [(l["pessoa"], l["sistema"]) for l in linhas[1:]] == [("P001", "android")]
    assert "/caminho" not in json.dumps(linhas)


# ------------------------------------------------------------------- análise
@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


@pytest.fixture(scope="module")
def ger():
    return _carregar("gerar_dados_sinteticos")


def _l(pessoa, gravacao, sessao, sistema, motivo=""):
    return {"pessoa": pessoa, "gravacao": gravacao, "sessao": str(sessao),
            "sistema": sistema, "motivo": motivo}


def test_marca_por_participante_com_misto_e_contagem(an):
    linhas = [_l("A", "g1", 1, "ios"), _l("A", "g2", 2, "ios"),
              _l("B", "g1", 1, "android"),
              _l("C", "g1", 1, "ios"), _l("C", "g2", 2, "android"),
              _l("C", "g3", 5, "android"),
              _l("D", "g1", 1, "indeterminado", "motivo x"),
              _l("E", "g1", 1, "ios"), _l("E", "g2", 2, "indeterminado", "motivo y"),
              _l("G", "", "", "indeterminado", "banco ilegivel")]
    m = an.sistema_por_participante(linhas, ["A", "B", "C", "D", "E", "F", "G"])
    assert m["A"]["sistema"] == "ios" and m["A"]["contagem"]["ios"] == 2
    assert m["B"]["sistema"] == "android"
    assert m["C"]["sistema"] == "misto"
    assert m["C"]["contagem"] == {"ios": 1, "android": 2, "indeterminado": 0}
    assert m["C"]["sessoes"] == {"android": ["2", "5"], "ios": ["1"]}
    assert m["D"]["sistema"] == "indeterminado" and m["D"]["motivo"] == "motivo x"
    # indeterminada ao lado de iOS não muda a marca, mas fica contada
    assert m["E"]["sistema"] == "ios"
    assert m["E"]["motivos_das_indeterminadas"] == {"motivo y": 1}
    assert m["F"]["sistema"] == "indeterminado" and "nenhuma gravação" in m["F"]["motivo"]
    # linha sem gravação: motivo da pessoa, não uma gravação
    assert m["G"]["contagem"]["indeterminado"] == 0
    assert m["G"]["motivo"] == "banco ilegivel"


def _escrever_sistema(pasta, linhas):
    with open(Path(pasta) / "sistema_do_aparelho_por_gravacao.csv", "w",
              encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(E.COLUNAS_DO_SISTEMA))
        w.writeheader()
        w.writerows(linhas)


def test_arquivo_ausente_ou_invalido_nao_derruba_e_diz_o_motivo(an, tmp_path):
    linhas, motivo = an.ler_sistema_do_aparelho(str(tmp_path))
    assert linhas is None and "ausente" in motivo
    b = an.servico_plataforma_e_local(str(tmp_path), [], {})
    assert b["sistema_do_aparelho"]["disponivel"] is False
    assert "ausente" in b["sistema_do_aparelho"]["motivo"]
    _escrever_sistema(tmp_path, [_l("A", "g1", 1, "ios"), _l("A", "g2", 1, "windows")])
    linhas, motivo = an.ler_sistema_do_aparelho(str(tmp_path))
    assert linhas is None and "linha 3" in motivo and "'windows'" in motivo


@pytest.fixture(scope="module")
def cenario(an, ger):
    """10 participantes AFI do gerador (cenário h2_dentro_fraco), com por_participante."""
    linhas, _c, _v = ger.gerar("h2_dentro_fraco", 5)
    dados = [dict(d, sti=(float(d["sti"]) if d["sti"] not in ("", None) else None),
                  acerto=int(d["acerto"]), sessao=int(d["sessao"]))
             for d in ger.como_dicionarios(linhas)]
    pessoas = sorted({d["pessoa"] for d in dados})
    chaves = dict(an.CHAVES, replicas_permutacao_h2=99, replicas_bootstrap_duplo=50)
    pp = an.por_participante(dados, pessoas, chaves)
    return dados, pessoas, pp, chaves


# -------------------------------------------------------------------- figuras
class _EixoFalso:
    def __init__(self):
        self.chamadas = []

    def scatter(self, xs, ys, **k):
        self.chamadas.append((list(xs), list(ys), k))


def test_pontos_levam_a_cor_do_proprio_sistema(an):
    eixo = _EixoFalso()
    pares = [{"pessoa": "A", "medida": 0.1, "ganho": 0.2},
             {"pessoa": "B", "medida": 0.3, "ganho": 0.4},
             {"pessoa": "C", "medida": 0.5, "ganho": 0.6}]
    an._pontos_por_sistema(eixo, pares, "ganho", "o", "afi",
                           {"A": "ios", "B": "android"})
    por_cor = {k["color"]: (xs, ys) for xs, ys, k in eixo.chamadas}
    assert por_cor[an.CORES_DO_SISTEMA["ios"]] == ([0.1], [0.2])
    assert por_cor[an.CORES_DO_SISTEMA["android"]] == ([0.3], [0.4])
    # sem marca, indeterminado
    assert por_cor[an.CORES_DO_SISTEMA["indeterminado"]] == ([0.5], [0.6])
    assert len(set(an.CORES_DO_SISTEMA.values())) == len(an.CORES_DO_SISTEMA)


# ------------------------------------------------- de ponta a ponta, pelo main
def _rodar(dados_dir, saida):
    subprocess.run([sys.executable, str(RAIZ / "analise" / "analise_do_estudo.py"),
                    str(dados_dir), str(saida), "--modo", "em_verificacao"],
                   check=True, capture_output=True)
    return json.loads(Path(saida).read_text(encoding="utf-8"))


def test_item_14_so_em_agregado_por_sistema_sem_valor_por_participante(an, tmp_path,
                                                                        cenario):
    """Campo 23, item 14, e campo 16: por sistema do aparelho, só o número de participantes de
    cada categoria, sem média, sem estratos, sem teste e sem código de participante; categoria
    com menos de três participantes sai só com a marca, e cada uma puxa a menor das outras com
    participantes ainda publicada; misto e indeterminado são categorias."""
    _dados, pessoas, pp, _c = cenario
    marcas = {p: ("ios" if i < 4 else "android") for i, p in enumerate(pessoas)}
    marcas[pessoas[4]] = "indeterminado"
    linhas = [_l(p, "g_" + p, 1, s) for p, s in marcas.items()]
    linhas.append(_l(pessoas[0], "g2_" + pessoas[0], 2, "android"))   # vira misto
    _escrever_sistema(tmp_path, linhas)
    b = an.servico_plataforma_e_local(str(tmp_path), pessoas, {p: "afi" for p in pessoas})
    cat = b["sistema_do_aparelho"]["por_categoria"]["afi"]
    assert set(cat) == {"ios", "android", "misto", "indeterminado"}
    assert cat["misto"] == {"suprimida": True} and cat["indeterminado"] == {"suprimida": True}
    # misto (1) puxa ios (3); indeterminado (1) puxa android
    assert cat["ios"] == {"suprimida": True} and cat["android"] == {"suprimida": True}
    texto = json.dumps(b)
    for p in pessoas:
        assert p not in texto
    assert "\"por_participante\"" not in texto
    assert b["local_das_sessoes"]["registrado"] is False
    assert not tem_valor_p(b)
    for estrato in ("sensibilidade_por_plataforma", "resumo_por_grupo_e_sistema", "h2"):
        assert estrato not in texto
    figura = an.sistema_do_aparelho_por_participante(str(tmp_path), pessoas)
    assert figura[pessoas[0]] == "misto"
    assert an.sistema_do_aparelho_por_participante(str(tmp_path / "x"), pessoas) is None


def test_main_publica_o_bloco_e_nao_muda_a_analise_principal(tmp_path):
    dados_dir = tmp_path / "d"
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(dados_dir), "--cenario", "homogeneo"],
                   check=True, capture_output=True)
    sem = _rodar(dados_dir, tmp_path / "sem.json")
    assert sem["servico_plataforma_e_local"]["sistema_do_aparelho"]["disponivel"] is False
    with open(dados_dir / "acertos.csv", encoding="utf-8") as f:
        pessoas = sorted({l["pessoa"] for l in csv.DictReader(f)})
    conf = sem["grupo_confirmatorio"]["participantes"]
    ios = conf[:3]
    _escrever_sistema(dados_dir, [_l(p, "g_" + p, 1, "ios" if p in ios else "android")
                                  for p in pessoas])
    com = _rodar(dados_dir, tmp_path / "com.json")
    b = com["servico_plataforma_e_local"]
    assert b["sistema_do_aparelho"]["disponivel"] is True
    # a população do item 14 inclui quem não tem gravação no arquivo do sistema (indeterminado,
    # com 1 ou 2), que puxa a complementar: o bloco sai como a regra manda, e a versão pública o
    # aceita
    from src import versao_publica as VP
    cat = b["sistema_do_aparelho"]["por_categoria"]["afi"]
    assert set(cat) == {"ios", "android", "misto", "indeterminado"}
    assert all(v == {"suprimida": True} or (set(v) == {"n"} and v["n"] >= 3)
               for v in cat.values())
    assert cat["ios"] in ({"n": len(ios)}, {"suprimida": True})
    # o total do grupo fica no resultado interno, confere a supressão e sai do público
    totais = b["sistema_do_aparelho"]["total_por_grupo"]
    assert set(totais) == set(b["sistema_do_aparelho"]["por_categoria"])
    assert sum(totais.values()) == len(pessoas)
    assert VP.supressao_contra_o_total(com) == []
    assert VP.item_14_alem_do_n(VP._sem_total_do_item_14(json.loads(json.dumps(com)))) == []
    assert com["chaves"]["servico_plataforma_e_local"] == (
        "agregado_por_categoria_sem_valor_por_participante")
    for p in pessoas:
        assert p not in json.dumps(b)
    assert "sistema_do_aparelho" not in com
    for chave in ("h1a", "h1_registrada", "h2", "por_participante", "elegibilidade",
                  "grupo_tipico", "chaves"):
        assert com[chave] == sem[chave], chave
