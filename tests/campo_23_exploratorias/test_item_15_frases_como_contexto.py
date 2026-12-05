"""Campo 23, item 15: o Genérico refeito com as doze frases, em ordem alfabética e separadas por
uma vírgula seguida de um espaço, como texto inicial do decodificador (initial_prompt).

O texto inicial vem das frases de `frases_alvo` do config.yaml; o campo 23 traz o texto inteiro.
Na fase do campo 22, o Genérico roda sem o detector de voz, com esse texto, em todas as gravações
de teste; a saída oficial grava `generico_com_frases_como_contexto.csv`, que a análise lê.
"""
import yaml

from src import avaliacao_estudo, exportar_acertos
from src import ponte_whisperx as PW
from src import saidas_do_whisper as SW

from tests.campo_22_faltantes import test_ordem_das_saidas_sem_acerto as O

# O texto do campo 23, item 15 (pré-registro), letra por letra.
TEXTO_DO_REGISTRO = ("deixa eu fazer, espera um pouco, estou com dor, eu consigo, eu não gosto, "
                     "me ajuda, não estou bem, não quero, posso ir junto, preciso descansar, "
                     "vamos conversar, vem aqui")


def test_texto_inicial_das_doze_frases_e_o_do_registro():
    config = yaml.safe_load((O.RAIZ / "config.yaml").read_text(encoding="utf-8"))
    frases = list(config["frases_alvo"].values())
    assert len(frases) == 12
    assert PW.texto_inicial_das_frases(frases) == TEXTO_DO_REGISTRO
    # a ordem não depende da ordem do config
    assert PW.texto_inicial_das_frases(reversed(frases)) == TEXTO_DO_REGISTRO


def test_fase_roda_o_genérico_sem_detector_com_o_texto_inicial_em_cada_gravacao_de_teste():
    generico = O.GenericoFalso(O.FREQ)
    large = O.GenericoFalso(O.FREQ)
    fase = O._fase(generico=generico, large=large)
    # 3 pessoas x 3 gravações de teste; sem detector; o texto das frases de cada pessoa
    assert len(generico.com_texto_inicial) == 9
    assert {s for s, _t in generico.com_texto_inicial} == {True}
    assert {t for _s, t in generico.com_texto_inicial} == {"a, b, c"}
    # o large-v3 e as outras versões não recebem texto inicial
    assert large.com_texto_inicial == []
    for p, saida in fase["por_pessoa"].items():
        assert saida["texto_inicial_do_item_15"] == "a, b, c"
        respostas = saida[SW.FRASES_COMO_CONTEXTO]
        assert len(respostas) == len(saida["indices_teste"])
        assert all(not r["falha"] for r in respostas)
    declaracao = SW.declaracao_da_fase(fase, sorted(fase["por_pessoa"]))
    assert declaracao["item_15"]["executado"] is True
    assert declaracao["item_15"]["texto_inicial"] == ["a, b, c"]


def test_falha_no_item_15_conta_como_falha_da_gravacao_e_nao_para_a_fase():
    class FalhaSoComTextoInicial(O.GenericoFalso):
        def transcrever_detalhado(self, sinal, taxa, sem_detector=False, initial_prompt=None):
            if initial_prompt is not None:
                raise RuntimeError("falha só no item 15 (falso)")
            return super().transcrever_detalhado(sinal, taxa, sem_detector=sem_detector)

    fase = O._fase(generico=FalhaSoComTextoInicial(O.FREQ))
    for saida in fase["por_pessoa"].values():
        assert all(r["falha"] for r in saida[SW.FRASES_COMO_CONTEXTO])
        assert not any(r["falha"] for r in saida["sem_detector"])


def test_arquivo_do_item_15_e_o_que_a_analise_le():
    nome = exportar_acertos.ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO[
        "generico_com_frases_como_contexto"]
    assert nome == O.A.ARQUIVOS_DOS_ITENS_15_A_18["15"][0]
    assert "generico_com_frases_como_contexto" in avaliacao_estudo.BLOCOS_DOS_SISTEMAS_POR_GRAVACAO
