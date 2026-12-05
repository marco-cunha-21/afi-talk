"""As três versões da escolha forçada: soma, média por token e calibrada com silêncio.

Sem modelo: um pontuador falso devolve notas diferentes para áudio e para
silêncio (sinal todo zero), construídas à mão para que as versões divirjam.
Conferem a subtração na ordem certa, o silêncio de zeros com o mesmo número de
amostras, o silêncio pontuado uma vez por duração, o áudio pontuado uma vez só
para as três versões e a recusa de tokens diferentes entre áudio e silêncio.
As notas são inventadas, não medidas.
"""
import numpy as np
import pytest

from src.escolha_forcada import avaliar_escolha_forcada
from src.escolha_forcada_calibrada import (
    VERSOES, PontuadorCalibradoPorSilencio, PontuadorComMemoria,
    avaliar_tres_versoes, silencio_da_mesma_duracao,
)

FRASES = {"a_curta": "oi", "b_longa": "bom dia a todos", "c_meio": "tudo bem"}
TAXA = 16000
UMA_GRAFIA = ["como_escrita"]


def _p(soma, tokens):
    return {"log_verossimilhanca": soma, "tokens_pontuados": tokens}


class PontuadorDeAudioESilencio:
    """Uma tabela para áudio e outra para silêncio (sinal todo zero).

    `silencio_por_duracao` faz a nota do silêncio depender do número de
    amostras, para pegar silêncio de duração errada. Guarda cada sinal de
    silêncio recebido, para conferir que é zero e do tamanho certo.
    """

    def __init__(self, com_audio, com_silencio, silencio_por_duracao=None,
                 tokens_do_silencio=None, recusar_silencio=False):
        self.com_audio = com_audio
        self.com_silencio = com_silencio
        self.silencio_por_duracao = silencio_por_duracao
        self.tokens_do_silencio = tokens_do_silencio
        self.recusar_silencio = recusar_silencio
        self.silencios = []
        self.pedidos_com_audio = 0

    def pontuar(self, sinal, taxa, textos):
        sinal = np.asarray(sinal)
        if not np.any(sinal):
            self.silencios.append(sinal.copy())
            if self.recusar_silencio:
                raise ValueError("silêncio recusado")
            tabela = self.com_silencio
            if self.silencio_por_duracao is not None:
                tabela = self.silencio_por_duracao[sinal.shape[0]]
            saida = [dict(tabela[t]) for t in textos]
            if self.tokens_do_silencio is not None:
                for p in saida:
                    p["tokens_pontuados"] = self.tokens_do_silencio
            return saida
        self.pedidos_com_audio += 1
        return [dict(self.com_audio[t]) for t in textos]


def _tom(amostras):
    return (0.1 * np.sin(np.arange(1, amostras + 1) / 7.0)).astype(np.float32)


# Com áudio, a frase curta vence pela soma (-2 contra -3 e -4). Com silêncio, a
# curta já tinha -1,5 e a longa -9: na calibrada, a curta fica com -0,5 e a
# longa com +6, e vence a longa.
COM_AUDIO = {"oi": _p(-2.0, 2), "bom dia a todos": _p(-3.0, 6), "tudo bem": _p(-4.0, 3)}
COM_SILENCIO = {"oi": _p(-1.5, 2), "bom dia a todos": _p(-9.0, 6), "tudo bem": _p(-5.0, 3)}

# Três escolhas diferentes, uma por versão (as contas estão no teste que usa).
COM_AUDIO_3 = {"oi": _p(-2.0, 2), "bom dia a todos": _p(-6.0, 6), "tudo bem": _p(-2.4, 6)}
COM_SILENCIO_3 = {"oi": _p(-1.0, 2), "bom dia a todos": _p(-12.0, 6),
                  "tudo bem": _p(-3.0, 6)}


def test_silencio_e_zero_com_o_mesmo_numero_de_amostras():
    s = silencio_da_mesma_duracao(_tom(1234))
    assert s.shape == (1234,) and s.dtype == np.float32 and not s.any()


def test_nota_calibrada_e_a_com_audio_menos_a_com_silencio():
    falso = PontuadorDeAudioESilencio(COM_AUDIO, COM_SILENCIO)
    r = PontuadorCalibradoPorSilencio(falso).pontuar(_tom(1600), TAXA,
                                                     ["oi", "bom dia a todos"])
    # áudio menos silêncio: -2 - (-1,5) = -0,5 e -3 - (-9) = +6 (a ordem
    # invertida daria +0,5 e -6)
    assert r[0]["log_verossimilhanca"] == pytest.approx(-0.5)
    assert r[1]["log_verossimilhanca"] == pytest.approx(6.0)
    assert r[1]["log_verossimilhanca_com_audio"] == -3.0
    assert r[1]["log_verossimilhanca_com_silencio"] == -9.0
    assert r[1]["tokens_pontuados"] == 6


def test_tokens_diferentes_entre_audio_e_silencio_sao_recusados():
    falso = PontuadorDeAudioESilencio(COM_AUDIO, COM_SILENCIO, tokens_do_silencio=9)
    with pytest.raises(RuntimeError, match="tokens pontuados com o áudio"):
        PontuadorCalibradoPorSilencio(falso).pontuar(_tom(1600), TAXA, ["oi"])


def test_tokens_diferentes_tornam_a_pessoa_inteira_nao_calculada():
    """O defeito é do instrumento, não da fala: não vira erro contado."""
    falso = PontuadorDeAudioESilencio(COM_AUDIO, COM_SILENCIO, tokens_do_silencio=9)
    with pytest.raises(RuntimeError):
        avaliar_tres_versoes([_tom(1600), _tom(1700)], ["a_curta", "b_longa"], FRASES,
                             falso, TAXA, grafias=UMA_GRAFIA)


def test_silencio_recusado_conta_falha_so_na_calibrada_com_o_motivo():
    falso = PontuadorDeAudioESilencio(COM_AUDIO, COM_SILENCIO, recusar_silencio=True)
    # A referência é 30 s de silêncio (campo 15), e a falha só de uma nota de
    # sensibilidade tira o participante só dela (campo 22): a calibrada fica
    # inteira em falha, com o motivo, e a soma e a média por token ficam
    saida = avaliar_tres_versoes([_tom(1600), _tom(1600)], ["a_curta", "b_longa"],
                                 FRASES, falso, TAXA, grafias=UMA_GRAFIA)
    calibrada = saida["versoes"]["calibrada_silencio"]
    assert "silêncio de 30 s" in calibrada["falha_em_todas"]
    assert [f["indice"] for f in calibrada["falhas"]] == [0, 1]
    assert calibrada["acertos"] == [0.0, 0.0]
    for versao in ("soma", "media_por_token"):
        assert saida["versoes"][versao]["falhas"] == []


def test_memoria_pontua_cada_audio_uma_vez():
    falso = PontuadorDeAudioESilencio(COM_AUDIO, COM_SILENCIO)
    memoria = PontuadorComMemoria(falso)
    a = memoria.pontuar(_tom(1600), TAXA, ["oi"])
    b = memoria.pontuar(_tom(1600), TAXA, ["oi"])
    assert a == b and falso.pedidos_com_audio == 1
    memoria.pontuar(_tom(1601), TAXA, ["oi"])
    assert falso.pedidos_com_audio == 2


def test_a_soma_das_tres_versoes_e_a_da_avaliacao_avulsa():
    """A série sem calibração não muda por passar pela memória."""
    sinais, rotulos = [_tom(1600), _tom(2000)], ["b_longa", "a_curta"]
    avulsa = avaliar_escolha_forcada(
        sinais, rotulos, FRASES, PontuadorDeAudioESilencio(COM_AUDIO_3, COM_SILENCIO_3),
        TAXA, normalizacao="soma", grafias=UMA_GRAFIA)
    r = avaliar_tres_versoes(sinais, rotulos, FRASES,
                             PontuadorDeAudioESilencio(COM_AUDIO_3, COM_SILENCIO_3), TAXA,
                             grafias=UMA_GRAFIA)
    assert r["versoes"]["soma"]["acertos"] == avulsa["acertos"]
    assert r["versoes"]["soma"]["uar"] == avulsa["uar"]


def test_empate_vale_1_sobre_t_e_fica_marcado_em_cada_versao():
    """Nas três versões: a_curta empatada com b_longa vale 1/2; c_meio, fora do
    empate, vale 0; o número de empatadas viaja para o exportador conferir."""
    empatado = {"oi": _p(-2.0, 2), "bom dia a todos": _p(-2.0, 2), "tudo bem": _p(-9.0, 3)}
    silencio = {"oi": _p(-1.0, 2), "bom dia a todos": _p(-1.0, 2), "tudo bem": _p(-1.0, 3)}
    r = avaliar_tres_versoes([_tom(1600), _tom(1700)], ["a_curta", "c_meio"], FRASES,
                             PontuadorDeAudioESilencio(empatado, silencio), TAXA,
                             grafias=UMA_GRAFIA)
    for versao in VERSOES:
        assert r["versoes"][versao]["empates"] == [1, 1]
        assert r["versoes"][versao]["empatadas"] == [2, 2]
        assert r["versoes"][versao]["acertos"] == pytest.approx([0.5, 0.0])
        assert r["versoes"][versao]["uar"] == pytest.approx(0.25)
    assert "1/t" in r["empate"]
