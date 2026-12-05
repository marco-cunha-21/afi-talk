"""O passo oficial grava o `escolha_forcada.csv` da hipótese 1c.

Com `condicoes.whisper_forcado.ligado`, a avaliação oficial roda as três versões
da escolha forçada (soma, média por token, calibrada com silêncio) nas mesmas
gravações de teste do Personalizado e grava uma linha por gravação e versão,
que a análise pré-registrada pareia com o `acertos.csv`. Desligado, nada é
gravado e a declaração diz por quê.

Pontuador falso (o Whisper real não roda) e sinais sintéticos: validam
engenharia, não dizem nada sobre AFI.
"""
import copy
import csv
import json

import numpy as np
import pytest

from analise import analise_do_estudo as an
from src import avaliacao_estudo, exportar_acertos
from src.config import carregar_config
from src.escolha_forcada_calibrada import VERSOES, avaliar_tres_versoes

from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

TAXA = 16000
FRASES_DO_LOTE = {"a": "agua", "b": "bola de futebol"}


class PontuadorFalso:
    """A amplitude do sinal diz qual frase foi dita (0,1 → a primeira em ordem
    alfabética, 0,2 → a segunda...). Com áudio, a frase dita tem nota -1 e as
    outras -5; com silêncio, todas têm -2. Conta pedidos e fecha."""

    def __init__(self, frases, falhar=False):
        self.ordem = [frases[k] for k in sorted(frases)]
        self.falhar = falhar
        self.pedidos = []
        self.fechado = False

    def pontuar(self, sinal, taxa, textos):
        sinal = np.asarray(sinal)
        self.pedidos.append(sinal.shape[0] if not sinal.any() else "audio")
        if self.falhar:
            raise RuntimeError("ponte fora do ar")
        dita = None
        if sinal.any():
            dita = self.ordem[int(round(float(np.max(np.abs(sinal))) * 10)) - 1]
        saida = []
        for t in textos:
            base = t.rstrip(".").lower()
            nota = -2.0 if dita is None else (-1.0 if base == dita else -5.0)
            saida.append({"log_verossimilhanca": nota,
                          "tokens_pontuados": len(base.split()) + 1})
        return saida

    def fechar(self):
        self.fechado = True


def _sinal(indice, amostras=1600):
    return np.full(amostras, 0.1 * (indice + 1), dtype=np.float32)


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def _ligar(cfg, ligado=True):
    cfg["condicoes"]["whisper_forcado"]["ligado"] = ligado
    return cfg


def _lote_com_escolha_forcada(bloco=None):
    lote = _lote()
    registro = lote["registros"][0]
    if bloco is None:
        # gravação de "a" dita como "a"; gravação de "b" dita como "a" (erro)
        bloco = avaliar_tres_versoes([_sinal(0), _sinal(0, 1700)], ["a", "b"],
                                     FRASES_DO_LOTE, PontuadorFalso(FRASES_DO_LOTE),
                                     TAXA, grafias=["como_escrita"])
    registro["escolha_forcada"] = bloco
    return lote


def _ler(pasta, nome):
    with open(pasta / nome, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_o_arquivo_gravado_e_o_que_a_analise_pareia_com_o_acertos_csv(config):
    pasta = avaliacao_estudo.gravar_avaliacao_oficial(
        _ligar(config), _lote_com_escolha_forcada())["resultados"]
    forcado = an.ler_sistema_por_gravacao(str(pasta), an.ARQUIVO_DA_ESCOLHA_FORCADA,
                                          versoes=tuple(VERSOES))
    personalizado = [l for l in _ler(pasta, "acertos.csv")
                     if l["condicao"] == "personalizado"]
    for versao in VERSOES:
        pessoas, frases, D, fora = an.tabela_contra_o_personalizado(
            personalizado, forcado, {"P001"}, "escolha forçada", versao)
        assert pessoas == ["P001"] and frases == ["a", "b"] and not fora
        # Personalizado [1, 0] contra a escolha forçada [1, 0]: diferença zero
        assert np.allclose(D, 0.0)


def test_desligado_nao_grava_e_declara_o_motivo(config):
    pasta = avaliacao_estudo.gravar_avaliacao_oficial(
        _ligar(config, False), _lote())["resultados"]
    assert not (pasta / exportar_acertos.ARQUIVO_DA_ESCOLHA_FORCADA).exists()
    declarado = json.loads((pasta / "avaliacao.json").read_text(
        encoding="utf-8"))["metadados"]["escolha_forcada"]
    assert declarado["arquivo"] is None
    assert "desligado" in declarado["motivo"]


def test_ligado_sem_o_bloco_no_lote_nao_deixa_saida(config):
    with pytest.raises(ValueError, match="bloco da escolha forçada"):
        avaliacao_estudo.gravar_avaliacao_oficial(_ligar(config), _lote())
    resultados = config["caminhos"]["resultados"]
    assert not [p for p in __import__("pathlib").Path(resultados).iterdir()
                if not p.name.startswith(".")]


def test_pessoa_sem_o_comparador_fica_sem_linhas_e_com_o_motivo(config):
    lote = _lote_com_escolha_forcada({"indisponivel": "escolha forçada não calculada "
                                                      "para esta pessoa: ponte fora"})
    pasta = avaliacao_estudo.gravar_avaliacao_oficial(_ligar(config), lote)["resultados"]
    assert _ler(pasta, exportar_acertos.ARQUIVO_DA_ESCOLHA_FORCADA) == []
    declarado = json.loads((pasta / "avaliacao.json").read_text(
        encoding="utf-8"))["metadados"]["escolha_forcada"]
    assert "ponte fora" in declarado["indisponivel_para"]["P001"]


def test_bloco_sem_uma_versao_e_recusado(config):
    lote = _lote_com_escolha_forcada()
    del lote["registros"][0]["escolha_forcada"]["versoes"]["calibrada_silencio"]
    with pytest.raises(ValueError, match="calibrada_silencio"):
        avaliacao_estudo.gravar_avaliacao_oficial(_ligar(config), lote)


def test_bloco_em_outras_gravacoes_e_recusado(config):
    lote = _lote_com_escolha_forcada()
    lote["registros"][0]["escolha_forcada"]["verdadeiros"] = ["b", "a"]
    with pytest.raises(ValueError, match="mesmas gravações de teste"):
        avaliacao_estudo.gravar_avaliacao_oficial(_ligar(config), lote)


# o comparador nas gravações de teste

CLASSES = ["me_ajuda", "nao_quero"]


def test_desligado_o_comparador_nao_roda(config):
    pontuador = PontuadorFalso({"me_ajuda": "me ajuda", "nao_quero": "não quero"})
    saida = avaliacao_estudo._escolha_forcada_no_teste(
        _ligar(config, False), config, [_sinal(0)], ["me_ajuda"], CLASSES, "afi",
        TAXA, pontuador)
    assert saida is None and pontuador.pedidos == []


def test_falha_do_comparador_vira_indisponivel_com_motivo(config):
    pontuador = PontuadorFalso({c: config["frases_alvo"][c] for c in CLASSES},
                               falhar=True)
    saida = avaliacao_estudo._escolha_forcada_no_teste(
        _ligar(config), config, [_sinal(0), _sinal(1)], CLASSES, CLASSES, "afi", TAXA,
        pontuador)
    assert set(saida) == {"indisponivel"}
    assert "ponte fora do ar" in saida["indisponivel"]


