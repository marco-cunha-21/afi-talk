"""Do motor oficial ao `acertos.csv`: o contrato entre o exportador e a análise.

O script pré-registrado (`analise/analise_do_estudo.py`) lê o `acertos.csv`;
o exportador (`src/exportar_acertos.py`) o escreve a partir da saída do motor
oficial. Estes testes fixam os dois lados do contrato: o que a análise lê e o que
o motor entrega.

Dados sintéticos. Participantes `ENG###`, acertos sorteados com semente fixa,
nenhum áudio, nenhuma transcrição. Validam o encanamento, não dizem nada sobre
AFI. O `grupo` sintético é `afi`/`tipico` só porque a análise recusa qualquer
outro; o prefixo `ENG` marca que não há pessoa por trás.

O que o motor entrega, e o motivo de cada campo:

  resultado[condicao]["acertos"] e resultado[condicao]["empatadas_no_topo"]
      o crédito por gravação (1, 0 ou 1/t) e as classes empatadas na maior
      nota, alinhados a `verdadeiros`. O acerto não é derivado de
      `predicao == verdadeiro` (`src/evaluate.py`, `creditos_no_top1`): num
      empate que a condição não desfaz (o casamento de texto do Genérico, ou o
      kNN quando os vizinhos mais próximos das empatadas estão à mesma
      distância), a predição é a classe alfabeticamente primeira, e o acerto é
      1/t.
  arquivos_teste[i]["arquivo"]
      vira a coluna `gravacao`, a mesma nas três condições.
  arquivos_teste[i]["sessao"]
      a análise pareia por (frase, sessão, gravação) e recusa sessão que não
      seja 5 ou 6.

O `sti` não vem do lote: ele sai das sessões 3 e 4 (`inconsistencia/`), e o
exportador o recebe à parte, `{pessoa: {frase: valor}}`. Frase sem índice sai
com `sti` vazio, que é o estado legítimo das 4 frases fora do bloco de
consistência.
"""
import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

# O contrato, copiado do gerador sintético (`gerar_dados_sinteticos.COLUNAS`).
# Copiado e não importado: se um lado mudar sozinho, este teste acusa.
COLUNAS = ["pessoa", "grupo", "sessao", "frase", "condicao",
           "acerto", "predito", "sti", "gravacao", "causa"]

CONDICOES = ("generico", "entre_pessoas", "personalizado")
FRASES = ["frase_{:02d}".format(i) for i in range(12)]
SESSOES_DE_TESTE = (5, 6)
REPS = 3                                  # 2 sessões × 3 = 6 por frase
COM_INDICE = FRASES[:8]                   # as 8 do bloco de consistência
PESSOAS = [("ENG{:03d}".format(i + 1), "afi" if i % 2 == 0 else "tipico")
           for i in range(4)]
PROB = {"personalizado": 0.8, "entre_pessoas": 0.5, "generico": 0.3}
SEMENTE = 20260925


def _carregar(nome):
    spec = importlib.util.spec_from_file_location(
        nome, RAIZ / ("analise" if nome == "analise_do_estudo" else "scripts") / (nome + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


# O lote sintético: a forma de `avaliar_estudo_em_lote`, com os campos `acertos`,
# `empatadas_no_topo` e `sessao`. Montado à mão, sem motor, para que o teste diga uma
# coisa só: o que entra no exportador e o que sai dele.

def _lote(empate_em=None, empate_fora_em=None):
    """`empate_em = (pessoa, condicao, i)` planta um empate da frase certa com a
    seguinte: a predição é a frase certa (desempate alfabético) e o acerto é
    1/2. `empate_fora_em` planta um empate entre as duas frases seguintes, sem
    a certa: acerto 0."""
    rng = np.random.default_rng(SEMENTE)
    registros, plantado = [], {}
    for pessoa, grupo in PESSOAS:
        arquivos = []
        for sessao in SESSOES_DE_TESTE:
            for frase in FRASES:
                for rep in range(REPS):
                    arquivos.append({
                        "indice": len(arquivos),
                        "arquivo": "{}_s{}_{}_{}.wav".format(
                            pessoa, sessao, frase, rep),
                        "sha256": "{:064x}".format(len(arquivos)),
                        "rotulo": frase,
                        "sessao": sessao,
                    })
        verdadeiros = [a["rotulo"] for a in arquivos]
        resultados = {}
        for cond in CONDICOES:
            acertos = [int(rng.random() < PROB[cond]) for _ in verdadeiros]
            predicoes = [v if ok else FRASES[(FRASES.index(v) + 1) % 12]
                         for v, ok in zip(verdadeiros, acertos)]
            empatadas = [[] for _ in verdadeiros]
            if empate_em and empate_em[:2] == (pessoa, cond):
                i = empate_em[2]
                outra = FRASES[(FRASES.index(verdadeiros[i]) + 1) % 12]
                acertos[i], predicoes[i] = 0.5, verdadeiros[i]
                empatadas[i] = sorted([verdadeiros[i], outra])
            if empate_fora_em and empate_fora_em[:2] == (pessoa, cond):
                i = empate_fora_em[2]
                j = FRASES.index(verdadeiros[i])
                par = sorted([FRASES[(j + 1) % 12], FRASES[(j + 2) % 12]])
                acertos[i], predicoes[i] = 0, par[0]
                empatadas[i] = par
            plantado[(pessoa, cond)] = acertos
            resultados[cond] = {
                "n": len(verdadeiros), "classes": list(FRASES),
                "verdadeiros": list(verdadeiros), "predicoes": predicoes,
                "acertos": acertos, "empatadas_no_topo": empatadas,
                "uar": float(np.mean(acertos)),
                "acuracia": float(np.mean(acertos)),
            }
        registros.append({"participante": pessoa, "grupo": grupo,
                          "resultados": resultados,
                          "arquivos_teste": arquivos,
                          "indices_teste": [a["indice"] for a in arquivos]})
    lote = {"esquema": "avaliacao_oficial",
            "participantes": [p for p, _ in PESSOAS],
            "condicoes": list(CONDICOES), "registros": registros,
            # o exportador conta o treino por frase e por sessão nas
            # `entradas`; aqui, as 8 de treino de cada frase, 4 em cada sessão.
            "entradas": entradas_com_treino_completo(registros)}
    return lote, plantado


def entradas_com_treino_completo(registros, n_treino=8):
    """`lote["entradas"]` com `n_treino` gravações de treino por frase de
    teste, divididas igualmente entre as sessões de treino 1 e 2, e as
    próprias gravações de teste. Sintético."""
    entradas = {}
    for r in registros:
        pessoa, grupo = r["participante"], r["grupo"]
        frases = sorted({a["rotulo"] for a in r["arquivos_teste"]})
        itens = [{"arquivo": "{}_treino_{}_{}.wav".format(pessoa, f, k),
                  "sha256_audio": "{}-{}-{}".format(pessoa, f, k),
                  "rotulo": f, "conjunto": "treino", "grupo": grupo,
                  "sessao": 1 + (k % 2)}
                 for f in frases for k in range(n_treino)]
        itens += [{"arquivo": a["arquivo"],
                   "sha256_audio": "{}-{}".format(pessoa, a["arquivo"]),
                   "rotulo": a["rotulo"], "conjunto": "teste", "grupo": grupo}
                  for a in r["arquivos_teste"]]
        entradas[pessoa] = itens
    return entradas


def _sti():
    rng = np.random.default_rng(SEMENTE + 1)
    return {p: {f: round(float(rng.normal(0.5, 0.1)), 3) for f in COM_INDICE}
            for p, _ in PESSOAS}


def _exportar(tmp_path, lote, sti):
    from src import exportar_acertos
    caminho = exportar_acertos.gravar_acertos_csv(lote, sti, tmp_path)
    assert Path(caminho) == tmp_path / "acertos.csv"
    with open(caminho, encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        return list(leitor.fieldnames), list(leitor)


# Ponta a ponta

def test_do_lote_ao_resultado_da_analise(tmp_path, an):
    """O arquivo do exportador passa pela leitura da análise, e o que a análise
    conta por participante é o que foi plantado no lote."""
    lote, plantado = _lote()
    sti = _sti()
    colunas, linhas_csv = _exportar(tmp_path, lote, sti)

    assert colunas == COLUNAS
    # uma linha por (pessoa, gravação, condição), nada some, nada duplica
    assert len(linhas_csv) == len(PESSOAS) * len(FRASES) * 2 * REPS * 3

    linhas = an.ler(str(tmp_path))       # SystemExit aqui = contrato quebrado
    assert {l["sessao"] for l in linhas} == set(SESSOES_DE_TESTE)
    assert an.causa_disponivel(linhas)

    primario, _sens, _motivos = an.elegiveis(linhas, an.CHAVES)
    assert sorted(primario) == sorted(p for p, _ in PESSOAS)
    pp = an.por_participante(linhas, primario, an.CHAVES)
    for pessoa, _g in PESSOAS:
        for cond in CONDICOES:
            esperado = np.mean(plantado[(pessoa, cond)])
            # acurácia plantada = acurácia lida; com classes balanceadas
            # (6 por frase) a UAR da análise tem de bater com a média por frase
            por_frase = [np.mean([a for a, v in zip(
                plantado[(pessoa, cond)],
                [x["rotulo"] for x in lote["registros"][0]["arquivos_teste"]])
                if v == f]) for f in FRASES]
            assert pp[pessoa]["uar"][cond] == pytest.approx(np.mean(por_frase))
            assert np.mean(por_frase) == pytest.approx(esperado)
        # os dois contrastes da H1 formaram par em todas as 72 gravações
        assert pp[pessoa]["personalizado_x_generico"]["n"] == 72
        assert pp[pessoa]["personalizado_x_entre_pessoas"]["n"] == 72


def test_a_mesma_gravacao_tem_o_mesmo_identificador_nas_tres_condicoes(tmp_path):
    """As três condições ouvem o mesmo áudio; o par é por identidade. Identificador que dependa da condição quebraria o pareamento."""
    lote, _ = _lote()
    _c, linhas = _exportar(tmp_path, lote, _sti())
    por_grav = {}
    for l in linhas:
        por_grav.setdefault((l["pessoa"], l["gravacao"]), set()).add(l["condicao"])
    assert all(c == set(CONDICOES) for c in por_grav.values())
    assert len(por_grav) == len(PESSOAS) * len(FRASES) * 2 * REPS
    # o identificador é o nome do arquivo de teste, cuja identidade o
    # `avaliacao.json` já prova por sha256 (`arquivos_teste`)
    nomes = {(r["participante"], a["arquivo"]) for r in lote["registros"]
             for a in r["arquivos_teste"]}
    assert set(por_grav) == nomes


def test_empate_com_a_certa_dentro_sai_como_1_sobre_t_e_a_analise_le(tmp_path, an):
    """Empate de duas frases com a certa entre elas: o CSV traz "1/2", as duas
    empatadas em `predito` e a causa `empate_no_topo`, não o 1 da predição
    alfabética; a análise lê 0,5 e a UAR da pessoa usa o 0,5."""
    lote, plantado = _lote(empate_em=("ENG001", "generico", 0))
    _c, linhas = _exportar(tmp_path, lote, _sti())
    alvo = lote["registros"][0]["arquivos_teste"][0]
    [l] = [l for l in linhas if l["pessoa"] == "ENG001"
           and l["condicao"] == "generico" and l["gravacao"] == alvo["arquivo"]]
    assert l["acerto"] == "1/2"
    assert l["predito"] == "frase_00|frase_01"
    assert l["causa"] == "empate_no_topo"
    lidas = an.ler(str(tmp_path))
    [lida] = [x for x in lidas if x["pessoa"] == "ENG001"
              and x["condicao"] == "generico" and x["gravacao"] == alvo["arquivo"]]
    assert lida["acerto"] == 0.5
    pp = an.por_participante(lidas, ["ENG001"], an.CHAVES)
    rotulos = [a["rotulo"] for a in lote["registros"][0]["arquivos_teste"]]
    por_frase = [np.mean([a for a, v in zip(plantado[("ENG001", "generico")], rotulos)
                          if v == f]) for f in FRASES]
    assert pp["ENG001"]["uar"]["generico"] == pytest.approx(np.mean(por_frase))
    # o 0,5 entra: com 0 (empate = erro) ou 1 (otimista) a UAR seria outra
    assert plantado[("ENG001", "generico")][0] == 0.5


def test_empate_sem_a_certa_sai_como_0_com_as_empatadas(tmp_path, an):
    lote, _ = _lote(empate_fora_em=("ENG002", "personalizado", 3))
    _c, linhas = _exportar(tmp_path, lote, _sti())
    alvo = lote["registros"][1]["arquivos_teste"][3]
    [l] = [l for l in linhas if l["pessoa"] == "ENG002"
           and l["condicao"] == "personalizado" and l["gravacao"] == alvo["arquivo"]]
    assert (l["acerto"], l["predito"], l["causa"]) == (
        "0", "frase_02|frase_03", "empate_no_topo")
    assert an.ler(str(tmp_path))  # a leitura aceita a linha


def test_exportador_recusa_acerto_incoerente_com_o_empate(tmp_path):
    """Crédito que não é 1/t no empate, ou fracionário sem empate, é recusado
    antes de abrir o arquivo."""
    from src import exportar_acertos
    lote, _ = _lote(empate_em=("ENG001", "generico", 0))
    lote["registros"][0]["resultados"]["generico"]["acertos"][0] = 1.0
    with pytest.raises(ValueError, match="1/2"):
        _exportar(tmp_path, lote, _sti())
    lote, _ = _lote()
    lote["registros"][0]["resultados"]["generico"]["acertos"][0] = 0.5
    with pytest.raises(ValueError, match="sem empate"):
        _exportar(tmp_path, lote, _sti())
    assert not (tmp_path / "acertos.csv").exists()
    assert exportar_acertos.texto_do_acerto(1 / 3, 3, True) == "1/3"
    assert exportar_acertos.texto_do_acerto(0.0, 3, False) == "0"
    assert exportar_acertos.texto_do_acerto(1.0) == "1"
    with pytest.raises(ValueError):
        exportar_acertos.texto_do_acerto(0.5, 3, True)


def test_sti_vazio_so_nas_frases_fora_do_bloco_de_consistencia(tmp_path):
    lote, _ = _lote()
    sti = _sti()
    _c, linhas = _exportar(tmp_path, lote, sti)
    for l in linhas:
        if l["frase"] in COM_INDICE:
            assert float(l["sti"]) == pytest.approx(sti[l["pessoa"]][l["frase"]])
        else:
            assert l["sti"] == ""


def test_lote_sem_o_vetor_de_acertos_e_recusado_com_motivo(tmp_path):
    """Nada falha sem aviso: lote sem o vetor de acertos (lote avaliado com a
    regra de empate anterior) não pode cair em `predicao == verdadeiro`."""
    lote, _ = _lote()
    del lote["registros"][1]["resultados"]["entre_pessoas"]["acertos"]
    with pytest.raises(ValueError, match="regra de empate anterior"):
        _exportar(tmp_path, lote, _sti())
    assert not (tmp_path / "acertos.csv").exists()


def test_lote_sem_sessao_e_recusado_com_motivo(tmp_path):
    lote, _ = _lote()
    del lote["registros"][0]["arquivos_teste"][5]["sessao"]
    with pytest.raises(ValueError, match="sess"):
        _exportar(tmp_path, lote, _sti())
    assert not (tmp_path / "acertos.csv").exists()


# O lado do motor: os campos `acertos`, `empatadas_no_topo` e `sessao`

def test_resultado_do_motor_entrega_o_vetor_de_creditos():
    """O vetor bate com a acurácia e dá 1/2 ao empate de duas com a certa dentro."""
    from src.evaluate import _resultado
    classes = ["a", "b", "c"]
    verdadeiros = ["a", "b", "c", "a"]
    probs = np.array([[.8, .1, .1],      # acerta
                      [.1, .8, .1],      # acerta
                      [.8, .1, .1],      # erra
                      [.5, .5, .0]])     # empate com o verdadeiro: 1/2
    r = _resultado("treino_teste", verdadeiros, ["a", "b", "a", "a"],
                   probs, classes)
    assert r["acertos"] == [1, 1, 0, 0.5]
    assert r["empatadas_no_topo"] == [[], [], [], ["a", "b"]]
    assert np.mean(r["acertos"]) == pytest.approx(r["acuracia"])
    assert r["predicoes"][3] == verdadeiros[3]      # a alfabética "acertou"


def test_identidades_do_teste_levam_a_sessao(monkeypatch):
    from src import avaliacao_estudo, io_store
    exemplos = [{"caminho": Path("/tmp/exemplo_{:04d}.wav".format(i)),
                 "rotulo": "frase_00", "sessao": s}
                for i, s in enumerate([1, 5, 6])]
    monkeypatch.setattr(io_store, "listar_exemplos", lambda c, p: exemplos)
    monkeypatch.setattr(io_store, "sha256_do_arquivo", lambda c: "0" * 64)
    ids = avaliacao_estudo._identidades_do_teste({}, "ENG001", [1, 2])
    assert [i["sessao"] for i in ids] == [5, 6]


# O script de análise inteiro, pela linha de comando

def test_analise_inteira_roda_sobre_o_csv_exportado(tmp_path):
    """Os testes acima passam o CSV só por `ler` e `por_participante`. Este
    roda `analise_do_estudo.py` como a linha de comando real (modo
    pré-registrado, chaves do arquivo congelado) e confere o JSON contra o
    que foi plantado no lote. Sintético (ENG###): vale para o encanamento.

    Não fixa veredito nenhum. Enquanto o método que decide H1 ou H2 estiver
    em `null`, o teste exige que o veredito saia vazio com motivo, não um
    número inventado.
    """
    import json
    import subprocess
    from collections import Counter

    lote, plantado = _lote()
    _c, linhas_csv = _exportar(tmp_path, lote, _sti())
    saida = tmp_path / "analise.json"
    # O modo pré-registrado exige árvore limpa: roda a cópia commitada da análise.
    from insumos_da_avaliacao import gravar_insumos
    from repositorio_limpo import analise_num_repositorio_limpo, com_o_commit_da_avaliacao
    script = analise_num_repositorio_limpo(tmp_path / "repositorio")
    com_o_commit_da_avaliacao(gravar_insumos(tmp_path), tmp_path / "repositorio")
    r = subprocess.run(
        [sys.executable, str(script), str(tmp_path), str(saida)],
        capture_output=True, text=True, cwd=str(RAIZ), timeout=600,
        env=dict(os.environ, PYTHONPATH=str(RAIZ)))
    assert r.returncode == 0, r.stderr[-2000:]
    j = json.loads(saida.read_text(encoding="utf-8"))

    assert j["modo"]["modo"] == "pre_registrado"
    assert sorted(set(j["elegibilidade"]["elegiveis"]) | set(j["elegibilidade"]["fora"])) == sorted(
        p for p, g in PESSOAS if g == "afi")
    # a causa que o JSON conta é a que o exportador escreveu, linha por linha
    assert j["causa"]["coluna_presente"] is True
    assert j["causa"]["contagem"] == dict(Counter(l["causa"] for l in linhas_csv))
    # a acurácia de cada (pessoa, condição) no JSON final = a plantada
    for pessoa, _g in PESSOAS:
        for cond in CONDICOES:
            assert j["por_participante"][pessoa]["uar"][cond] == pytest.approx(
                np.mean(plantado[(pessoa, cond)]))
    # a matriz conta cada gravação uma vez por condição
    for cond in CONDICOES:
        total = sum(sum(v.values()) for v in j["matriz_de_confusao"][cond].values())
        assert total == len(PESSOAS) * len(FRASES) * 2 * REPS
    # a 1a sai pelo teste t; com menos de três participantes com AFI, sem veredito
    assert j["h1a"]["procedimento"] == "frases_fixas_peso_igual"
    if j["h1a"]["n_participantes"] < 3:
        assert j["h1a"]["veredito"] is None
        assert j["h1a"]["resultado"] == "sem veredito"
        assert j["h1_registrada"]["partes"]["1a"]["estado"] == "sem_veredito"
        assert j["h1_registrada"]["leitura"]["leitura"] == "sem veredito"
    else:
        assert j["h1_registrada"]["partes"]["1a"]["estado"] in (
            "sustentada", "nao_sustentada", "sem_veredito")
    assert j["h2"]["principal"].get("p") is None or j["h2"]["principal"]["participantes"] >= 8


# O índice vem do conjunto de consistência do banco. Áudio sintético de engenharia.

def test_sti_do_banco_le_a_consistencia_e_declara_quem_ficou_sem(tmp_path):
    import copy
    from apoio_do_banco import bloco_de_consistencia
    from conftest import criterios_da_classe_1_que_nao_reprovam
    from inconsistencia.sti import calcular_sti
    from src import exportar_acertos
    from src.config import carregar_config
    from src.io_store import salvar_exemplo

    config = criterios_da_classe_1_que_nao_reprovam(copy.deepcopy(carregar_config()))
    config["escuta"] = {"exigir": False}
    for chave in ("exemplos", "store", "resultados"):
        config["caminhos"][chave] = str(tmp_path / chave)
    taxa = 16000
    t = np.arange(int(1.2 * taxa)) / taxa

    def fala(freq, fase):
        envoltoria = np.clip(np.sin(2 * np.pi * freq * t / 4 + fase), 0, None)
        return (0.5 * envoltoria * np.sin(2 * np.pi * 180 * t)).astype(np.float32)

    salvar_exemplo(config, "ENG002", fala(3.0, 0.0), taxa, "me_ajuda",
                   conjunto="treino", grupo="engenharia", sessao=1)
    blocos = {frase: bloco_de_consistencia(
                  config, "ENG001", frase, [fala(freq, 0.1 * k) for k in range(6)],
                  grupo="engenharia")
              for frase, freq in (("me_ajuda", 3.0), ("vem_aqui", 5.0))}

    sti, ausente = exportar_acertos.sti_do_banco(config, ["ENG001", "ENG002"])

    # a gravação de treino das sessões 1 e 2 não entra no índice
    assert sti == {"ENG001": {frase: pytest.approx(calcular_sti(caminhos, config))
                              for frase, caminhos in blocos.items()}}
    # ENG002 não tem consistência: não some, fica declarado com o motivo
    assert list(ausente) == ["ENG002"]
    assert "consistencia" in ausente["ENG002"]


# A causa `sem_saida`. O Genérico com transcrição vazia devolve a sentinela
# `SEM_CORRESPONDENCIA` (`src/transcritor.py`); o vocabulário da análise já a
# nomeia: "o reconhecedor não devolveu nada" (conta como erro). Sintético
# (ENG###).

def _lote_com_sem_saida(indices):
    from src.transcritor import SEM_CORRESPONDENCIA
    lote, plantado = _lote()
    res = lote["registros"][0]["resultados"]["generico"]
    for i in indices:
        res["predicoes"][i] = SEM_CORRESPONDENCIA
        res["acertos"][i] = 0
    res["sem_correspondencia"] = len(indices)
    plantado[("ENG001", "generico")] = res["acertos"]
    return lote, plantado


def test_generico_sem_transcricao_sai_como_sem_saida(tmp_path, an):
    lote, _ = _lote_com_sem_saida([0, 5])
    _c, linhas_csv = _exportar(tmp_path, lote, _sti())
    arquivos = lote["registros"][0]["arquivos_teste"]
    alvos = {arquivos[0]["arquivo"], arquivos[5]["arquivo"]}
    mudas = [l for l in linhas_csv if l["causa"] == "sem_saida"]
    assert {(l["pessoa"], l["condicao"], l["gravacao"]) for l in mudas} == {
        ("ENG001", "generico", g) for g in alvos}
    for l in mudas:
        assert l["acerto"] == "0"
        # a sentinela não vaza como se fosse uma frase: `predito` vazio,
        # como no gerador, e a matriz a põe na coluna "(sem saida)"
        assert l["predito"] == ""
    linhas = an.ler(str(tmp_path))
    matriz = an.matriz_de_confusao(linhas)["generico"]
    assert sum(v.get("(sem saída)", 0) for v in matriz.values()) == 2
    assert all("" not in v for v in matriz.values())


def test_sem_correspondencia_que_nao_bate_com_as_predicoes_e_recusada(tmp_path):
    """O motor conta as vazias em `sem_correspondencia`; se a contagem e as
    predições divergem, o lote está corrompido e nada é gravado."""
    lote, _ = _lote_com_sem_saida([0, 5])
    lote["registros"][0]["resultados"]["generico"]["sem_correspondencia"] = 3
    with pytest.raises(ValueError, match="sem_correspondencia"):
        _exportar(tmp_path, lote, _sti())
    assert not (tmp_path / "acertos.csv").exists()


def test_sentinela_com_acerto_1_e_recusada(tmp_path):
    lote, _ = _lote_com_sem_saida([0])
    lote["registros"][0]["resultados"]["generico"]["acertos"][0] = 1
    with pytest.raises(ValueError, match="sem saída"):
        _exportar(tmp_path, lote, _sti())
    assert not (tmp_path / "acertos.csv").exists()


# O motor real, não o lote montado à mão. O resultado oficial nasce do
# pipeline: a UAR que o script pré-registrado calcula sobre o `acertos.csv`
# gravado tem de ser a mesma que o motor grava no `metricas.csv`, gravação
# por gravação, nas três condições. Áudio sintético (senoides) e wav2vec
# minúsculo aleatório, tudo em tmp_path: vale para o encanamento, não diz
# nada sobre AFI. Os ids são P001/P002 com grupo "afi" porque o lote oficial
# recusa voz de engenharia (`avaliar_estudo_em_lote`); o áudio continua
# sintético.

def test_uar_do_script_bate_com_a_do_metricas_csv_do_motor(tmp_path, an):
    import copy
    import json

    import yaml
    from conftest import banco_sintetico_com_grade_rasa
    from apoio_do_banco import (ESCOLHA, FREQUENCIAS,
                               fabrica_extrator_minusculo, seno)

    from src import avaliacao_estudo, io_store
    from src.config import carregar_config
    from src.pipeline import treinar_para_pessoa

    config = copy.deepcopy(carregar_config())
    banco_sintetico_com_grade_rasa(config)  # ver conftest: extrator com poucas camadas
    from conftest import criterios_da_classe_1_que_nao_reprovam
    criterios_da_classe_1_que_nao_reprovam(config)  # ver conftest: a trava da regra 3
    config["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    config["caminhos"]["store"] = str(tmp_path / "store")
    config["caminhos"]["resultados"] = str(tmp_path / "results")
    config["frases_alvo"] = {r: r for r in FREQUENCIAS}
    config["pictogramas"] = {r: [r] for r in FREQUENCIAS}
    pessoas = ["P001", "P002"]
    # Sessões do protocolo: treino 1 a 2, consistência 3 a 4, teste 5 a 6 (a
    # análise recusa acerto fora de [5, 6]). Teste desbalanceado
    # (grave 1, média 2, aguda 1) para que UAR ≠ acurácia.
    plano = [(1, "treino", {"grave": 2, "media": 2, "aguda": 2}),
             # 2 por frase na sessão 2: 4 de treino por frase, o treino
             # mínimo congelado, que o exportador aplica
             (2, "treino", {"grave": 2, "media": 2, "aguda": 2}),
             (3, "consistencia", {"grave": 1, "media": 1, "aguda": 1}),
             (4, "consistencia", {"grave": 1, "media": 1, "aguda": 1}),
             (5, "teste", {"grave": 1, "media": 1, "aguda": 1}),
             (6, "teste", {"media": 1})]
    for p in pessoas:
        i = 0
        for sessao, conjunto, reps in plano:
            for rotulo, n in reps.items():
                for _ in range(n):
                    io_store.salvar_exemplo(
                        config, p, seno(FREQUENCIAS[rotulo],
                                        amplitude=(0.30 + 0.02 * i
                                                   + 0.005 * pessoas.index(p))),
                        16000, rotulo, conjunto, grupo="afi", sessao=sessao)
                    # (a amplitude inclui a pessoa: sem isso P001 e P002
                    # teriam o mesmo arquivo, e o lote oficial o recusa)
                    i += 1

    # a varredura já feita no treino, como em test_ui_teste
    pasta_sel = tmp_path / "results" / "selecao_treino"
    pasta_sel.mkdir(parents=True)
    (pasta_sel / "config_usado.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False),
        encoding="utf-8")
    (pasta_sel / "varredura.json").write_text(json.dumps({
        "melhores": {
            "personalizado": {**ESCOLHA, "condicao": "personalizado"},
            "entre_pessoas": {**ESCOLHA, "condicao": "entre_pessoas"},
            "generico": {"condicao": "generico", "checkpoint": None,
                         "camada": None, "classificador": "casamento_de_texto"},
        },
        "metadados": {"participantes_da_varredura": pessoas},
    }), encoding="utf-8")
    for p in pessoas:
        saida = treinar_para_pessoa(
            config, p, escolha=ESCOLHA,
            fabrica_extrator=fabrica_extrator_minusculo, participantes=pessoas)
        caminho_meta = saida["pasta_modelo"] / "modelo.json"
        meta = json.loads(caminho_meta.read_text(encoding="utf-8"))
        meta["varredura"] = str(pasta_sel)
        caminho_meta.write_text(json.dumps(meta), encoding="utf-8")

    class TranscritorQueErraAAguda:
        """Genérico falso: acerta grave/média pela frequência e troca a aguda
        por média, para que a UAR do Genérico não seja trivialmente 1."""
        def transcrever(self, sinal, taxa):
            espectro = np.abs(np.fft.rfft(sinal))
            freq = np.fft.rfftfreq(len(sinal), d=1 / taxa)[
                int(np.argmax(espectro))]
            r = min(FREQUENCIAS, key=lambda k: abs(FREQUENCIAS[k] - freq))
            return "media" if r == "aguda" else r

    lote = avaliacao_estudo.avaliar_estudo_em_lote(
        config, pessoas, fabrica_extrator=fabrica_extrator_minusculo,
        transcritor=TranscritorQueErraAAguda())
    gravado = avaliacao_estudo.gravar_avaliacao_oficial(
        config, lote, metadados={"git_commit": "teste"}, sti={},
        sti_ausente={p: "banco sintético sem consistência" for p in pessoas})
    pasta = gravado["resultados"]

    with open(pasta / "metricas.csv", encoding="utf-8") as f:
        metricas = {(l["participante"], l["condicao"]): l
                    for l in csv.DictReader(f) if l["papel"] == "principal"}
    # Banco minúsculo (1 a 2 gravações de teste por frase): o mínimo de
    # gravações por frase do pré-registro (5) derrubaria as frases todas.
    # Baixá-lo aqui é da fixture, não do método: a comparação é da conta.
    chaves = dict(an.CHAVES, n_min_por_frase=1)
    linhas = an.ler(str(pasta))
    pp = an.por_participante(linhas, pessoas, chaves)

    uars_do_motor = set()
    for p in pessoas:
        for cond in CONDICOES:
            uar_motor = float(metricas[(p, cond)]["uar"])
            uars_do_motor.add(round(uar_motor, 6))
            assert pp[p]["uar"][cond] == pytest.approx(uar_motor, abs=1e-6), (
                "{} / {}: script {} ≠ motor {}".format(
                    p, cond, pp[p]["uar"][cond], uar_motor))
            # e a acurácia bruta também (mesmas gravações, mesmo vetor)
            dele = [l for l in linhas if l["pessoa"] == p and l["condicao"] == cond]
            assert len(dele) == int(metricas[(p, cond)]["n"])
            assert np.mean([l["acerto"] for l in dele]) == pytest.approx(
                float(metricas[(p, cond)]["acuracia"]), abs=1e-6)
    assert {l["sessao"] for l in linhas} == {5, 6}
    # Sem isto o teste passaria com tudo em 1,0 e não distinguiria UAR de
    # acurácia: o teste é desbalanceado e o Genérico erra a aguda.
    assert len(uars_do_motor) > 1, "fixture degenerada: toda UAR igual"
    for p in pessoas:
        assert float(metricas[(p, "generico")]["uar"]) != pytest.approx(
            float(metricas[(p, "generico")]["acuracia"]))
