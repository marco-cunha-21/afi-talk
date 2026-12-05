"""Testes do caminho de transcrição (src/transcritor.py), condição genérica.

A regra de casamento é determinística e testada aqui em todos os ramos:
normalização, similaridade, desempate e fallback de frases. Também a ponte do
WhisperX, que roda por subprocesso no `.venv-whisperx`: o protocolo, com uma
ponte falsa; a ponte real (`src/ponte_whisperx.py`), em teste opt-in; a
mensagem que orienta a instalação quando o ambiente dedicado falta; e o
isolamento entre o ambiente do projeto e o do WhisperX.
"""
import pytest

from src import transcritor
from src.transcritor import (
    SEM_CORRESPONDENCIA,
    casar_com_frase_alvo,
    criar_transcritor,
    frases_alvo_para,
    normalizar_texto,
)

FRASES = {
    "quero_agua": "quero água",
    "estou_com_dor": "estou com dor",
    "quero_pausa": "quero uma pausa",
}


# ----------------------------------------------------------------------------
# Normalização
# ----------------------------------------------------------------------------
def test_normalizacao_apaga_acentos_caixa_e_pontuacao():
    assert normalizar_texto("Quero ÁGUA!!") == "quero agua"
    assert normalizar_texto("  Estou,   com; dor?! ") == "estou com dor"
    assert normalizar_texto("ação-CORAÇÃO") == "acao coracao"
    assert normalizar_texto("") == ""


def test_normalizacao_torna_transcricao_e_frase_comparaveis():
    """'Quero água!!' e 'quero agua' têm que virar a mesma string: a
    comparação mede a fala, não a ortografia da transcrição."""
    assert normalizar_texto("Quero ÁGUA!!") == normalizar_texto("quero agua")


@pytest.mark.parametrize("texto", ["_", "__", "♪", "...", "ø", "ß", "привет", "_ ♪ ..."])
def test_fora_de_a_z_e_0_9_e_pontuacao_e_a_transcricao_fica_vazia(texto):
    """Todo caractere fora de a-z e 0-9 (depois das minúsculas e da retirada dos acentos) é
    pontuação e vira espaço; a transcrição sem nenhum outro caractere fica vazia, e vazia vale
    erro, não empate (campo 20). Com `[^\\w]`, "_" sobraria e casaria com todas as frases em
    empate, com crédito 1/k."""
    assert normalizar_texto(texto) == ""
    rotulo, similaridade, ranking = casar_com_frase_alvo(texto, FRASES)
    assert (rotulo, similaridade) == (SEM_CORRESPONDENCIA, 0.0)
    assert ranking[0] == (SEM_CORRESPONDENCIA, 1.0)
    assert all(s == 0.0 for _r, s in ranking[1:])


def test_pontuacao_no_meio_vira_espaco_e_acento_sai():
    assert normalizar_texto("Não!") == "nao"
    assert normalizar_texto("vem_aqui") == "vem aqui"
    assert normalizar_texto("eu♪consigo") == "eu consigo"


# ----------------------------------------------------------------------------
# Casamento com as frases-alvo
# ----------------------------------------------------------------------------
def test_casamento_exato_vence_com_similaridade_1():
    rotulo, similaridade, ranking = casar_com_frase_alvo("quero água", FRASES)
    assert rotulo == "quero_agua"
    assert similaridade == 1.0
    assert ranking[0] == ("quero_agua", 1.0)


def test_casamento_aproximado_escolhe_a_frase_mais_proxima():
    # transcrição imperfeita (como um transcritor real produziria)
    rotulo, similaridade, _ = casar_com_frase_alvo("quero agu", FRASES)
    assert rotulo == "quero_agua"
    assert 0.0 < similaridade < 1.0

    rotulo, _, _ = casar_com_frase_alvo("to com dor", FRASES)
    assert rotulo == "estou_com_dor"


def test_ranking_ordenado_e_desempate_alfabetico():
    _, _, ranking = casar_com_frase_alvo("quero uma pausa", FRASES)
    similaridades = [s for _, s in ranking]
    assert similaridades == sorted(similaridades, reverse=True)
    assert ranking[0][0] == "quero_pausa"

    # empate exato (duas frases idênticas): vence o rótulo alfabeticamente menor
    rotulo, _, _ = casar_com_frase_alvo("oi", {"b_frase": "xyz", "a_frase": "xyz"})
    assert rotulo == "a_frase"


def test_transcricao_vazia_nao_e_atribuida_a_frase_nenhuma():
    """Zero evidência não é evidência fraca.

    Sem esta regra, toda transcrição vazia (silêncio, falha da ponte, áudio
    corrompido) seria creditada à primeira frase em ordem alfabética, por
    desempate.

    Não é limiar de similaridade: o genérico continua sem limiar
    (regra mais estrita rebaixa o piso e infla o contraste do estudo). O que esta
    regra recusa é atribuir frase quando não há texto nenhum para casar.
    """
    rotulo, similaridade, ranking = casar_com_frase_alvo("", FRASES)
    assert rotulo == SEM_CORRESPONDENCIA
    assert similaridade == 0.0
    assert rotulo not in FRASES, "a sentinela não pode ser uma frase-alvo real"
    assert all(s == 0.0 for r, s in ranking if r != SEM_CORRESPONDENCIA)


def test_texto_so_com_pontuacao_tambem_nao_e_atribuido():
    """O que decide é o texto normalizado, não o bruto."""
    for texto in ("   ", "...", "!!!", "\n\t"):
        rotulo, _, _ = casar_com_frase_alvo(texto, FRASES)
        assert rotulo == SEM_CORRESPONDENCIA, (
            "{!r} normaliza para vazio e não tem o que casar".format(texto)
        )


def test_transcricao_ruim_mas_nao_vazia_continua_casando_sem_limiar():
    """A trava na direção contrária: o genérico não tem limiar.

    Toda regra mais estrita rebaixa o piso e infla o contraste
    `personalizado − genérico`. Se algum dia um limiar entrar, este teste cai, e
    é para cair mesmo, com decisão registrada.
    """
    rotulo, similaridade, _ = casar_com_frase_alvo("ero aua", FRASES)
    assert rotulo == "quero_agua", "'ero aua' é ruim e ainda assim é a mais próxima"
    assert 0.0 < similaridade < 1.0

    ruim, s_ruim, _ = casar_com_frase_alvo("xkcd zzz qqq", FRASES)
    assert ruim in FRASES and s_ruim < 0.5, (
        "mesmo ruído puro casa com a mais próxima, é o piso, e é deliberado"
    )


def test_frases_alvo_vazias_e_erro_que_orienta():
    with pytest.raises(ValueError, match="frases_alvo"):
        casar_com_frase_alvo("quero água", {})


# ----------------------------------------------------------------------------
# Frases-alvo: config define, fallback de engenharia completa
# ----------------------------------------------------------------------------
def test_frases_do_config_tem_prioridade_e_fallback_completa():
    config = {"frases_alvo": {"quero_agua": "quero água"}}
    frases = frases_alvo_para(config, ["quero_agua", "estou_com_dor"])
    assert frases["quero_agua"] == "quero água", "definida no config → vale o config"
    assert frases["estou_com_dor"] == "estou com dor", "ausente → fallback _ vira espaço"


def test_casamento_considera_o_conjunto_fechado_inteiro():
    """O config define frases além das presentes na avaliação: o casamento
    considera todas (como na vida real, o sistema não sabe qual frase virá)."""
    config = {"frases_alvo": {"quero_agua": "quero água", "extra": "frase extra"}}
    frases = frases_alvo_para(config, ["quero_agua"])
    assert set(frases) == {"quero_agua", "extra"}


def test_frases_alvo_para_sem_secao_no_config_usa_so_o_fallback():
    frases = frases_alvo_para({}, ["quero_pausa"])
    assert frases == {"quero_pausa": "quero pausa"}


# ----------------------------------------------------------------------------
# Fábrica do WhisperX (ponte real, ver bloco "A ponte por subprocesso")
# ----------------------------------------------------------------------------
def test_fabrica_sem_o_venv_dedicado_falha_orientando(tmp_path):
    config = {"condicoes": {"generico": {"venv": str(tmp_path / "nao-existe")}}}
    with pytest.raises(RuntimeError, match="venv dedicado do WhisperX"):
        criar_transcritor(config)


def test_fabrica_le_o_config_e_e_preguicosa(tmp_path):
    """A fábrica valida o venv e devolve a ponte sem subir processo nenhum.

    O stub do interpretador segue o layout do sistema corrente (bin/python no
    POSIX, Scripts\\python.exe no Windows). Criar sempre o layout POSIX deixaria
    passar no Windows um código também fixo em bin/python: os dois erros se
    cancelariam.
    """
    from src.transcritor import caminho_do_python as _caminho

    venv_falso = tmp_path / "venv-falso"
    interpretador = _caminho(venv_falso)
    interpretador.parent.mkdir(parents=True)
    interpretador.write_text("")
    config = {"condicoes": {"generico": {"modelo": "tiny", "idioma": "pt",
                                         "venv": str(venv_falso)}}}
    transcritor = criar_transcritor(config)
    assert transcritor.nome == "whisperx_tiny"
    assert transcritor.idioma == "pt"
    assert transcritor._processo is None, "nada sobe até a primeira transcrição"


# ----------------------------------------------------------------------------
# Frases inválidas são recusadas
# ----------------------------------------------------------------------------
def test_frase_vazia_ou_nula_no_config_e_erro():
    """'quero_agua:' deixado em branco no YAML vira None; sem esta barreira,
    a frase literal 'None' corromperia o casamento sem aviso."""
    with pytest.raises(ValueError, match="frases_alvo.quero_agua"):
        frases_alvo_para({"frases_alvo": {"quero_agua": None}}, [])
    with pytest.raises(ValueError, match="vazia"):
        frases_alvo_para({"frases_alvo": {"quero_agua": "   "}}, [])


def test_rotulo_nao_textual_no_config_e_erro():
    with pytest.raises(ValueError, match="aspas"):
        frases_alvo_para({"frases_alvo": {1: "um"}}, [])


def test_frase_que_normaliza_para_vazio_e_erro_no_casamento():
    """'???' normaliza para vazio e casaria com transcrição vazia com 1.0
    (SequenceMatcher('','')=1.0); o correto é erro claro."""
    with pytest.raises(ValueError, match="'sem_frase'"):
        casar_com_frase_alvo("...", {"sem_frase": "???", "quero_agua": "quero água"})


# ----------------------------------------------------------------------------
# A ponte por subprocesso (protocolo testado com uma ponte falsa, sem whisperx)
# ----------------------------------------------------------------------------
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from src.config import RAIZ_PROJETO  # noqa: E402
from src.transcritor import TranscritorWhisperX, caminho_do_python  # noqa: E402

PONTE_FALSA = '''\
import base64, json, os, sys
marcador = os.environ.get("PONTE_MARCADOR")
if marcador:
    with open(marcador, "a") as f:
        f.write("start\\n")
protocolo = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
print("log de biblioteca no stdout NAO pode corromper o protocolo")
protocolo.write(json.dumps({"pronto": True, "modelo": "falso"}) + "\\n")
for linha in sys.stdin:
    pedido = json.loads(linha)
    taxa = pedido.get("taxa")
    if taxa == 999:
        protocolo.write(json.dumps({"id": pedido["id"], "erro": "audio recusado de proposito"}) + "\\n")
    elif taxa == 777:
        protocolo.write(json.dumps({"id": -42, "texto": "fora de ordem"}) + "\\n")
    elif taxa == 555:
        sys.exit(3)
    else:
        n = len(base64.b64decode(pedido["sinal_b64"])) // 4
        protocolo.write(json.dumps({"id": pedido["id"], "texto": "eco de {} amostras".format(n)}) + "\\n")
'''


@pytest.fixture
def config():
    """Cópia do config real; os testes desta seção só mexem em condicoes."""
    import copy

    from src.config import carregar_config

    return copy.deepcopy(carregar_config())


def ponte_falsa(tmp_path, conteudo=PONTE_FALSA):
    caminho = tmp_path / "ponte_falsa.py"
    caminho.write_text(conteudo, encoding="utf-8")
    return TranscritorWhisperX(
        modelo="falso", caminho_python=sys.executable, caminho_ponte=caminho,
        tempo_maximo_carga=30, tempo_maximo_resposta=30,
    )


def sinal_de(n):
    return np.ones(n, dtype=np.float32)


def test_ponte_roundtrip_em_lote_num_unico_processo(tmp_path, monkeypatch):
    marcador = tmp_path / "partidas.txt"
    monkeypatch.setenv("PONTE_MARCADOR", str(marcador))
    transcritor = ponte_falsa(tmp_path)
    try:
        assert not marcador.exists(), "a partida é preguiçosa"
        assert transcritor.transcrever(sinal_de(100), 16000) == "eco de 100 amostras"
        assert transcritor.transcrever(sinal_de(250), 16000) == "eco de 250 amostras"
        assert marcador.read_text().count("start") == 1, (
            "lote: o processo (e o modelo) sobe uma vez para N transcrições"
        )
    finally:
        transcritor.fechar()


def test_ponte_erro_de_uma_transcricao_vira_valueerror(tmp_path):
    transcritor = ponte_falsa(tmp_path)
    try:
        with pytest.raises(ValueError, match="recusado de proposito"):
            transcritor.transcrever(sinal_de(10), 999)
        # a ponte segue viva para a próxima transcrição
        assert transcritor.transcrever(sinal_de(80), 16000) == "eco de 80 amostras"
    finally:
        transcritor.fechar()


def test_ponte_resposta_fora_de_ordem_e_erro_de_protocolo(tmp_path):
    transcritor = ponte_falsa(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="fora de ordem"):
            transcritor.transcrever(sinal_de(10), 777)
    finally:
        transcritor.fechar()


def test_ponte_que_morre_e_erro_com_log(tmp_path):
    transcritor = ponte_falsa(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="encerrou inesperadamente"):
            transcritor.transcrever(sinal_de(10), 555)
    finally:
        transcritor.fechar()


def test_ponte_com_handshake_invalido_e_erro(tmp_path):
    transcritor = ponte_falsa(tmp_path, conteudo='print("isto nao e um handshake")\n')
    try:
        with pytest.raises(RuntimeError, match="não confirmou a carga"):
            transcritor.transcrever(sinal_de(10), 16000)
    finally:
        transcritor.fechar()


def test_ponte_reinicia_depois_de_fechar(tmp_path, monkeypatch):
    marcador = tmp_path / "partidas.txt"
    monkeypatch.setenv("PONTE_MARCADOR", str(marcador))
    transcritor = ponte_falsa(tmp_path)
    try:
        assert transcritor.transcrever(sinal_de(50), 16000) == "eco de 50 amostras"
        transcritor.fechar()
        assert transcritor.transcrever(sinal_de(60), 16000) == "eco de 60 amostras"
        assert marcador.read_text().count("start") == 2, "fechar + usar = processo novo"
    finally:
        transcritor.fechar()


PONTE_QUE_TRAVA = '''\
import json, os, sys, time
protocolo = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
protocolo.write(json.dumps({"pronto": True, "modelo": "falso"}) + "\\n")
for linha in sys.stdin:
    time.sleep(300)   # não responde: exercita o TIMEOUT da leitura
'''


def test_ponte_que_nao_responde_estoura_o_tempo_maximo(tmp_path):
    """O caminho de timeout da espera pela resposta da ponte.

    Sem este teste, trocar a espera por uma que não expira passaria batido:
    os outros testes da ponte só exercitam respostas que chegam.
    """
    caminho = tmp_path / "ponte_travada.py"
    caminho.write_text(PONTE_QUE_TRAVA, encoding="utf-8")
    transcritor = TranscritorWhisperX(
        modelo="falso", caminho_python=sys.executable, caminho_ponte=caminho,
        tempo_maximo_carga=30, tempo_maximo_resposta=2,
    )
    try:
        with pytest.raises(RuntimeError, match="não respondeu em 2s"):
            transcritor.transcrever(sinal_de(10), 16000)
        # e o processo foi encerrado pelo próprio caminho de erro
        assert transcritor._processo is None
    finally:
        transcritor.fechar()


def test_timeout_nao_bloqueia_alem_do_tempo_maximo(tmp_path):
    """O timeout tem de ser real: 2s de espera não podem virar 300s.

    Falha com o código que troca o timeout por uma espera sem limite.
    """
    import time as _time

    caminho = tmp_path / "ponte_travada.py"
    caminho.write_text(PONTE_QUE_TRAVA, encoding="utf-8")
    transcritor = TranscritorWhisperX(
        modelo="falso", caminho_python=sys.executable, caminho_ponte=caminho,
        tempo_maximo_carga=30, tempo_maximo_resposta=2,
    )
    try:
        inicio = _time.monotonic()
        with pytest.raises(RuntimeError, match="não respondeu"):
            transcritor.transcrever(sinal_de(10), 16000)
        decorrido = _time.monotonic() - inicio
        assert decorrido < 30, (
            "esperou {:.1f}s para um tempo_maximo_resposta de 2s".format(decorrido)
        )
    finally:
        transcritor.fechar()


# ----------------------------------------------------------------------------
# Portabilidade do caminho do interpretador (bin/python × Scripts\python.exe)
# ----------------------------------------------------------------------------
def test_caminho_do_python_segue_o_sistema(tmp_path):
    from src.transcritor import caminho_do_python

    caminho = caminho_do_python(tmp_path / "venvx")
    if os.name == "nt":
        assert caminho == tmp_path / "venvx" / "Scripts" / "python.exe"
    else:
        assert caminho == tmp_path / "venvx" / "bin" / "python"


def test_criar_transcritor_acha_o_venv_no_layout_do_sistema(tmp_path, config):
    """`criar_transcritor` encontra o interpretador no layout do só corrente.

    Com o caminho fixo em bin/python, no Windows a ponte seria inalcançável
    mesmo com o venv instalado corretamente.
    """
    from src.transcritor import caminho_do_python, criar_transcritor

    venv = tmp_path / ".venv-falso"
    interpretador = caminho_do_python(venv)
    interpretador.parent.mkdir(parents=True)
    interpretador.write_text("", encoding="utf-8")

    config["condicoes"] = {"generico": {"modelo": "tiny", "idioma": "pt", "venv": str(venv)}}
    transcritor = criar_transcritor(config)
    assert transcritor.caminho_python == interpretador
    assert transcritor.modelo == "tiny"


def test_venv_ausente_orienta_a_instalacao_no_dialeto_do_sistema(tmp_path, config):
    from src.transcritor import criar_transcritor

    config["condicoes"] = {"generico": {"venv": str(tmp_path / "nao-existe")}}
    with pytest.raises(RuntimeError, match="O venv dedicado do WhisperX não existe") as erro:
        criar_transcritor(config)
    mensagem = str(erro.value)
    if os.name == "nt":
        assert "Scripts\\pip install whisperx==3.8.6" in mensagem, "versão tem de vir fixada"
        assert "bin/pip" not in mensagem, "instrução POSIX no Windows não orienta"
    else:
        assert "bin/pip install -r requirements-whisperx.lock.txt" in mensagem, (
            "a instalação tem de sair do lock, não do PyPI sem versão"
        )
        assert "Scripts\\pip" not in mensagem


# ----------------------------------------------------------------------------
# Isolamento: o venv do projeto não importa o whisperx
# ----------------------------------------------------------------------------
def test_venv_do_projeto_nunca_importa_whisperx():
    import importlib.util

    assert importlib.util.find_spec("whisperx") is None, (
        "whisperx apareceu no venv do projeto, os pins (torch 2.13 / "
        "transformers 5.x / hub 1.x) estão em risco. O WhisperX vive SÓ no "
        ".venv-whisperx, atrás da ponte por subprocesso."
    )


def test_import_de_whisperx_so_existe_no_arquivo_da_ponte():
    """A varredura é por AST, não por texto.

    Procurar a substring ``"import whisperx"`` deixaria passar ``from whisperx
    import load_model``, que não a contém.
    """
    import ast

    src = Path(__file__).resolve().parents[2] / "src"
    for arquivo in sorted(src.rglob("*.py")):
        if arquivo.name == "ponte_whisperx.py":
            continue
        arvore = ast.parse(arquivo.read_text(encoding="utf-8"), filename=str(arquivo))
        for no in ast.walk(arvore):
            alvos = []
            if isinstance(no, ast.Import):
                alvos = [a.name for a in no.names]
            elif isinstance(no, ast.ImportFrom) and no.level == 0 and no.module:
                alvos = [no.module]
            for alvo in alvos:
                assert alvo.split(".")[0] != "whisperx", (
                    "{} importa whisperx fora da ponte (linha {})".format(
                        arquivo.name, no.lineno
                    )
                )


# ----------------------------------------------------------------------------
# Ponte real (opt-in: AFI_TESTES_REAIS=1 + .venv-whisperx instalado)
# ----------------------------------------------------------------------------
@pytest.mark.skipif(
    not os.environ.get("AFI_TESTES_REAIS")
    or not caminho_do_python(RAIZ_PROJETO / ".venv-whisperx").exists(),
    reason="ponte real: exige AFI_TESTES_REAIS=1 e o .venv-whisperx instalado",
)
def test_ponte_real_transcreve_com_o_whisperx():
    """Encanamento real (modelo tiny, por velocidade): o processo sobe, serve
    duas transcrições em série e devolve texto; mesmo caminho do medium."""
    config = {"condicoes": {"generico": {"modelo": "tiny", "idioma": "pt"}}}
    transcritor = criar_transcritor(config)
    assert transcritor.nome == "whisperx_tiny"
    try:
        t = np.linspace(0, 1.0, 16000, endpoint=False)
        sinal = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        primeira = transcritor.transcrever(sinal, 16000)
        segunda = transcritor.transcrever(sinal, 16000)
        assert isinstance(primeira, str) and isinstance(segunda, str)
    finally:
        transcritor.fechar()


@pytest.mark.skipif(
    not os.environ.get("AFI_TESTES_REAIS")
    or not caminho_do_python(RAIZ_PROJETO / ".venv-whisperx").exists(),
    reason="ponte real: exige AFI_TESTES_REAIS=1 e o .venv-whisperx instalado",
)
def test_ponte_real_sem_o_detector_entrega_a_gravacao_inteira():
    """O Genérico sem o detector de voz (campo 15; Protocolo, seção 6) no pacote real: o
    decodificador recebe a gravação inteira como um trecho, ou trechos de até 30 s."""
    config = {"condicoes": {"generico": {"modelo": "tiny", "idioma": "pt"}}}
    transcritor = criar_transcritor(config)
    try:
        t = np.linspace(0, 2.0, 32000, endpoint=False)
        curto = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        r = transcritor.transcrever_detalhado(curto, 16000, sem_detector=True)
        assert r["sem_detector"] is True and r["trechos"] == 1
        longo = np.tile(curto, 18)[: 35 * 16000]
        assert transcritor.transcrever_detalhado(longo, 16000, sem_detector=True)[
            "trechos"] == 2
    finally:
        transcritor.fechar()


def test_a_sentinela_encabeca_o_ranking_do_vazio():
    """Falha com o código que tira a sentinela de transcrição vazia do fim do ranking.

    A acurácia não mudaria (a sentinela continua fora das classes), e por isso
    nenhum teste de métrica pegaria: o defeito é de leitura, não de número.
    """
    _, _, ranking = casar_com_frase_alvo("", FRASES)
    assert ranking[0][0] == SEM_CORRESPONDENCIA
    assert ranking[0][1] == 1.0, (
        "a sentinela precisa encabeçar o ranking, senão o top-3 sugere frases "
        "para uma gravação sem transcrição"
    )
    assert [r for r, _ in ranking[1:]] == sorted(FRASES), (
        "as frases reais vêm depois, em ordem estável"
    )


# ----------------------------------------------------------------------------
# O casamento registrado e a WER
# ----------------------------------------------------------------------------
def test_o_casamento_e_so_a_razao_do_sequencematcher():
    """Campo 15: a similaridade é a razão do `difflib.SequenceMatcher` sobre os textos
    normalizados, com a transcrição como primeiro argumento. Não há outra medida a escolher."""
    import difflib
    import inspect

    frases = {"agua": "quero agua", "dor": "estou com dor"}
    _, _, ranking = transcritor.casar_com_frase_alvo("Quero ádua!", frases)
    for rotulo, nota in ranking:
        esperado = difflib.SequenceMatcher(None, "quero adua", frases[rotulo]).ratio()
        assert nota == pytest.approx(esperado)
    assert list(inspect.signature(transcritor.casar_com_frase_alvo).parameters) == [
        "texto", "frases_alvo"]


@pytest.mark.parametrize("referencia,hipotese,esperado", [
    ("quero agua", "quero agua", 0.0),
    ("quero agua", "quero adua", 0.5),
    ("quero agua", "", 1.0),
    ("quero agua agora", "quero agua", pytest.approx(1 / 3)),
    ("quero agua", "eu quero agua", 0.5),
])
def test_wer_conta_substituicao_remocao_e_insercao(referencia, hipotese, esperado):
    assert transcritor.taxa_de_erro_de_palavra(referencia, hipotese) == esperado


def test_wer_com_referencia_vazia_e_none_e_nao_zero():
    """Sem palavras na referência a taxa não está definida.

    Devolver 0,0 diria "transcreveu perfeitamente"; devolver 1,0 diria "errou
    tudo". As duas seriam invenção.
    """
    assert transcritor.taxa_de_erro_de_palavra("", "qualquer coisa") is None


def test_wer_ignora_acento_e_pontuacao_como_o_casamento():
    """A WER tem de usar a mesma normalização do casamento, senão mede outra coisa."""
    assert transcritor.taxa_de_erro_de_palavra("Quero água!!", "quero agua") == 0.0


# ---------------------------------------------------------------------------
# A procedência do Genérico: versão e decodificação declaradas
# ---------------------------------------------------------------------------

PONTE_QUE_DECLARA = PONTE_FALSA.replace(
    'json.dumps({"pronto": True, "modelo": "falso"})',
    'json.dumps({"pronto": True, "modelo": "falso", '
    '"versoes": {"whisperx": "9.9.9"}, '
    '"decodificacao": {"tamanho_do_lote": 8, "opcoes_do_modelo": {"beam_size": 5}}})',
)


def test_procedencia_antes_da_partida_diz_por_que_nao_foi_lida(tmp_path):
    transcritor = ponte_falsa(tmp_path)
    assert transcritor.procedencia["estado"].startswith("NAO_LIDA"), (
        "antes da ponte subir não há versão lida, a lacuna tem de estar escrita"
    )


def test_procedencia_traz_versao_e_decodificacao_que_a_ponte_declarou(tmp_path):
    assert PONTE_QUE_DECLARA != PONTE_FALSA, "a troca na ponte falsa não pegou"
    transcritor = ponte_falsa(tmp_path, conteudo=PONTE_QUE_DECLARA)
    try:
        transcritor.transcrever(sinal_de(10), 16000)
        procedencia = transcritor.procedencia
        assert procedencia["versoes"] == {"whisperx": "9.9.9"}
        assert procedencia["decodificacao"]["tamanho_do_lote"] == 8
        assert procedencia["decodificacao"]["opcoes_do_modelo"] == {"beam_size": 5}
        assert procedencia["estado"].startswith("lida")
    finally:
        transcritor.fechar()


def test_ponte_que_nao_declara_versao_deixa_a_lacuna_escrita(tmp_path):
    transcritor = ponte_falsa(tmp_path)  # a ponte falsa, sem os campos de procedência
    try:
        transcritor.transcrever(sinal_de(10), 16000)
        for campo in ("versoes", "decodificacao"):
            assert str(transcritor.procedencia[campo]).startswith("NAO_INFORMADO"), campo
    finally:
        transcritor.fechar()


def test_a_ponte_real_declara_os_parametros_que_usa():
    """A saudação da ponte real carrega os mesmos valores que a chamada usa.

    Lido por AST: a ponte não é importável com whisperx aqui, mas as funções
    auxiliares só usam a biblioteca padrão e são exercidas logo abaixo.
    """
    import ast

    caminho = RAIZ_PROJETO / "src" / "ponte_whisperx.py"
    fonte = caminho.read_text(encoding="utf-8")
    arvore = ast.parse(fonte)
    chamadas = {
        no.func.attr: no for no in ast.walk(arvore)
        if isinstance(no, ast.Call) and isinstance(no.func, ast.Attribute)
        and no.func.attr in ("load_model", "transcribe")
    }
    carga = {k.arg: ast.unparse(k.value) for k in chamadas["load_model"].keywords}
    assert carga["device"] == "DISPOSITIVO" and carga["compute_type"] == "TIPO_DE_COMPUTO", (
        "load_model voltou a receber literal solto, a saudação deixaria de dizer a verdade"
    )
    transcricao = {k.arg: ast.unparse(k.value) for k in chamadas["transcribe"].keywords}
    assert transcricao["batch_size"] == "TAMANHO_DO_LOTE"
    # Protocolo, seção 6: "batches of 8", janela de 30 s sem o detector
    constantes = {no.targets[0].id: ast.literal_eval(no.value) for no in arvore.body
                  if isinstance(no, ast.Assign) and isinstance(no.targets[0], ast.Name)
                  and no.targets[0].id in ("TAMANHO_DO_LOTE", "JANELA_SEM_DETECTOR_S")}
    assert constantes == {"TAMANHO_DO_LOTE": 8, "JANELA_SEM_DETECTOR_S": 30}
    for campo in ('"versoes"', '"decodificacao"', '"opcoes_do_modelo"', '"vad"'):
        assert campo in fonte, campo


def test_auxiliares_da_ponte_nao_escondem_o_que_nao_leram():
    import collections
    import dataclasses
    import importlib.util

    especificacao = importlib.util.spec_from_file_location(
        "ponte_whisperx_isolada", RAIZ_PROJETO / "src" / "ponte_whisperx.py"
    )
    ponte = importlib.util.module_from_spec(especificacao)
    especificacao.loader.exec_module(ponte)  # topo só importa a biblioteca padrão

    versoes = ponte.versoes_dos_pacotes(("pytest", "pacote-que-nao-existe-afi"))
    assert versoes["pytest"] == pytest.__version__
    assert versoes["pacote-que-nao-existe-afi"].startswith("ausente")

    @dataclasses.dataclass
    class Opcoes:
        beam_size: int = 5

    Tupla = collections.namedtuple("Tupla", "beam_size")

    class ComOpcoes:
        def __init__(self, opcoes):
            self.options = opcoes

    assert ponte.opcoes_efetivas(ComOpcoes(Opcoes())) == {"beam_size": 5}
    assert ponte.opcoes_efetivas(ComOpcoes(Tupla(3))) == {"beam_size": 3}
    assert ponte.opcoes_efetivas(object()).startswith("NAO_LIDO")
    assert ponte.opcoes_efetivas(ComOpcoes(object())).startswith("NAO_LIDO")

    class ComVad:
        vad_model = ComOpcoes(None)
        _vad_params = {"vad_onset": 0.5, "vad_offset": 0.363}

    assert ponte.parametros_do_vad(ComVad()) == {
        "detector": "ComOpcoes", "limiares": {"vad_onset": 0.5, "vad_offset": 0.363},
    }
    vazio = ponte.parametros_do_vad(object())
    assert vazio["detector"].startswith("NAO_LIDO") and vazio["limiares"].startswith("NAO_LIDO")
