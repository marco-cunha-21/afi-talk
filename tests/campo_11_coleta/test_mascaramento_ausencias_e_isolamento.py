"""Testes de mascaramento, registro de ausências e isolamento de falhas.

Cobrem a máscara da coluna `frase` nas saídas oficiais, a deduplicação e as
permissões dos registros de ausências e de exclusões, a classificação dos
motivos de falha do STI, colisões de nome da auditoria e, no STI das 6
primeiras, a falha de `calcular_sti` isolada por pessoa: as outras pessoas
continuam com índice.

Áudio sintético (senoides), caminhos e AFI_DADOS temporários.
"""
import json
import os
import stat
import threading

import pytest

from src import avaliacao_estudo as A
from src import exportar_acertos as E
from src import io_store
from src.preprocess import AudioInvalido

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import _consistencia, config  # noqa: F401
from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive
from tests.campo_11_coleta.test_ingestao_do_drive import config as config_da_ingestao  # noqa: F401

FP = "[fora do padrão]"
LIVRE = "Fulana de Tal"


def _lote():
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote as lote

    return lote()


def _linhas(caminho):
    if not caminho.exists():
        return []
    out = []
    for t in caminho.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(t))
        except ValueError:
            pass
    return out


def _ausencias(cfg):
    return [l for l in _linhas(E.caminho_do_registro_de_ausencias(cfg)) if isinstance(l, dict)]


def _quebra_com(monkeypatch, mensagens):
    """`gravacoes_de_consistencia` levanta ValueError com a mensagem da pessoa."""
    import inconsistencia.agregar as agregar

    def quebra(config, pessoa):
        raise ValueError(mensagens[pessoa])

    monkeypatch.setattr(agregar, "gravacoes_de_consistencia", quebra)


# ------------------------------------------------ variação sem STI também mascara
@pytest.mark.parametrize("sti", [None, {}])
def test_variacao_sem_sti_nao_leva_rotulo_livre(config, sti):  # noqa: F811
    """Todas as pessoas sem STI (sti vazio/None) e a variação saindo: a coluna
    `frase` continua mascarada."""
    medida = {"n_repeticoes": 2, "cv_duracao": 0.1, "dp_duracao_s": 0.01,
              "dp_intensidade_db": 0.5}
    variacao = {"P001": {"participante": {"n_frases": 1},
                         "por_frase": {LIVRE: dict(medida)}}}
    saidas = A.gravar_avaliacao_oficial(config, _lote(), sti=sti, variacao=variacao,
                                        variacao_ausente={})
    texto = (saidas["resultados"] / "variacao_ao_lado_do_sti.csv").read_text(encoding="utf-8")
    assert LIVRE not in texto
    assert FP in texto


# ------------------------------------------------ frases são por pessoa
def test_classe_de_outra_pessoa_nao_vale_para_esta(config):  # noqa: F811
    publico = {"registros": [{"participante": "P001", "classes": ["a"]},
                             {"participante": "P002", "classes": ["fulana_de_tal"]}]}
    frases_validas = A._frases_validas_por_pessoa(config, publico)
    assert "fulana_de_tal" in frases_validas("P002")
    assert "fulana_de_tal" not in frases_validas("P001")
    linhas = [{"pessoa": "P001", "frase": "fulana_de_tal"}]
    assert A._frases_mascaradas(linhas, frases_validas)[0]["frase"] == FP


# ------------------------------------------------ dedup com a pessoa
def test_ausencia_com_o_mesmo_detalhe_em_duas_pessoas_da_duas_linhas(config, monkeypatch):  # noqa: F811
    _quebra_com(monkeypatch, {"P001": "config invalido", "P002": "config invalido"})
    E.sti_do_banco(config, ["P001", "P002"])
    assert sorted(l["pessoa"] for l in _ausencias(config)) == ["P001", "P002"]


# ------------------------------------------------ dedup com o detalhe
def test_ausencia_com_detalhe_novo_ganha_linha(config, monkeypatch):  # noqa: F811
    _quebra_com(monkeypatch, {"P001": "primeiro motivo"})
    E.sti_do_banco(config, ["P001"])
    _quebra_com(monkeypatch, {"P001": "segundo motivo"})
    E.sti_do_banco(config, ["P001"])
    detalhes = sorted(l["detalhe"] for l in _ausencias(config))
    assert detalhes == ["ValueError: primeiro motivo", "ValueError: segundo motivo"]


# ------------------------------------------------ 0600 em arquivo que já existia
def test_registro_de_ausencias_preexistente_0644_vira_0600(config, monkeypatch):  # noqa: F811
    _quebra_com(monkeypatch, {"P001": "x"})
    caminho = E.caminho_do_registro_de_ausencias(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text("", encoding="utf-8")
    os.chmod(caminho, 0o644)
    E.sti_do_banco(config, ["P001"])
    assert stat.S_IMODE(caminho.stat().st_mode) == 0o600


# ------------------------------------------------ linha truncada não derruba
def test_registro_de_ausencias_com_linha_ilegivel_nao_derruba(config):  # noqa: F811
    caminho = E.caminho_do_registro_de_ausencias(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text('{"pessoa": "P00\n', encoding="utf-8")  # queda no meio da escrita
    _, ausente = E.sti_do_banco(config, ["P001"])
    assert ausente == {"P001": E.MOTIVO_SEM_GRAVACAO.format("P001")}
    assert [l["pessoa"] for l in _ausencias(config)] == ["P001"]


# ------------------------------------------------ linha não-objeto não interrompe o dedup
def test_ausencias_linha_nao_objeto_antes_da_repetida_nao_duplica(config):  # noqa: F811
    caminho = E.caminho_do_registro_de_ausencias(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    existente = {"pessoa": "P001", "medida": "sti", "motivo": "m",
                 "detalhe": "ValueError: x"}
    caminho.write_text("[]\n" + json.dumps(existente) + "\n", encoding="utf-8")
    E._registrar_ausencia(config, "P001", "sti", "m", ValueError("x"))
    assert len(caminho.read_text(encoding="utf-8").splitlines()) == 2


# ------------------------------------------------ linha não-objeto no registro de exclusões
def test_exclusoes_linha_nao_objeto_antes_da_repetida_nao_duplica(config):  # noqa: F811
    caminho = io_store.caminho_do_registro_de_exclusoes(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    existente = {"pessoa": "P001", "arquivo": "exemplo_0001.wav", "classe": 1,
                 "tipo": "não abre", "detalhe": "x"}
    caminho.write_text("null\n" + json.dumps(existente) + "\n", encoding="utf-8")
    io_store._registrar_exclusao_na_leitura(config, "P001", "exemplo_0001.wav",
                                            "não abre", ValueError("x"))
    assert len(caminho.read_text(encoding="utf-8").splitlines()) == 2


# ------------------------------------------------ AudioInvalido sem tipo
def test_audio_invalido_sem_tipo_no_sti_nao_leva_a_mensagem(config, monkeypatch):  # noqa: F811
    import inconsistencia.agregar as agregar

    _consistencia(config, "P001", "me_ajuda", 6)

    def quebra(gravacoes, config):
        raise AudioInvalido("/Users/fulana/pasta_de_dados/P001/exemplo_0001.wav quebrou")

    monkeypatch.setattr(agregar, "stis_por_frase", quebra)
    _, ausente = E.sti_do_banco(config, ["P001"])
    assert ausente == {"P001": "falha técnica: [tipo não classificado]"}
    assert "fulana" in _ausencias(config)[0]["detalhe"]


# ------------------------------------------------ duas colisões no mesmo segundo
def test_duas_auditorias_do_mesmo_segundo_nao_penduram(monkeypatch, config):  # noqa: F811
    from datetime import datetime, timezone

    fixo = datetime(2026, 9, 28, 3, 30, 0, tzinfo=timezone.utc)

    class _Relogio(datetime):
        @classmethod
        def now(cls, tz=None):
            return fixo

    monkeypatch.setattr(A, "datetime", _Relogio)
    nome = fixo.strftime("%Y-%m-%d_%H-%M-%S_UTC") + "_avaliacao_oficial"
    protegida = io_store.pasta_store(config) / "transcricoes"
    protegida.mkdir(parents=True, exist_ok=True)
    for n in (nome, nome + "_1"):
        (protegida / (n + ".json")).write_text("{}", encoding="utf-8")
    saida = {}
    fio = threading.Thread(
        target=lambda: saida.update(r=A.gravar_avaliacao_oficial(config, _lote())),
        daemon=True)
    fio.start()
    fio.join(timeout=60)
    assert not fio.is_alive(), "gravar_avaliacao_oficial pendurou na 2ª colisão"
    assert saida["r"]["resultados"].name == nome + "_2"


# ------------------------------------------------ uma linha só por trava
@pytest.mark.parametrize("conteudo", ["[]", "null"])
def test_sidecar_que_nao_e_objeto_tem_uma_so_linha_de_trava(config_da_ingestao,  # noqa: F811
                                                                tmp_path, conteudo):
    import scripts.ingerir_do_drive as ingestao

    pasta = tmp_path / "drive"
    nome = _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z")
    meta = pasta / "ENG001" / "sessao_1" / "ENG001_s1_b_r01.json"
    meta.write_text(conteudo)
    linhas, dados = ingestao.conferir(pasta / nome, meta, config_da_ingestao)
    sidecar = [l for l in linhas if l[0] == "sidecar legível"]
    assert sidecar == [("sidecar legível", False,
                        "não é objeto JSON ({})".format(type(json.loads(conteudo)).__name__))]
    assert dados == {}


