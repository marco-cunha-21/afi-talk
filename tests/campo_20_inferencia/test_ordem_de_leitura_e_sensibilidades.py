"""Ordem de leitura na avaliação em lote e rótulo de quem não tem gravação de consistência.

- `avaliar_estudo_em_lote` lê os participantes do banco antes de registrar a avaliação
  (`avaliacoes_do_teste.anotar`): se a leitura falha, nenhuma avaliação fica registrada;
- participante com treino e teste e sem gravação de consistência fica sem índice, com o
  rótulo de quem não tem consistência.

Banco sintético.
"""
import csv
import os
from pathlib import Path

import pytest

from src import avaliacao_estudo, avaliacoes_do_teste as T, io_store
from src import exportar_acertos as E
from src.io_store import salvar_exemplo

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import TAXA, _fala, config  # noqa: F401
from apoio_do_programa import carregar as _carregar

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


# ---------------- população do banco lida antes de anotar o teste
@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0,
                    reason="como root, chmod 000 não impede a leitura")
def test_pasta_de_engenharia_ilegivel_recusa_sem_anotar(tmp_path):
    from tests.campo_15_sistemas.test_fluxo_do_lote_de_ponta_a_ponta import (
        PESSOAS, _montar, _TranscritorPelaFrequencia)
    from apoio_do_banco import fabrica_extrator_minusculo

    cfg = _montar(tmp_path)
    principal = Path(cfg["caminhos"]["exemplos"])
    eng = principal.parent / (principal.name + io_store._sufixo_engenharia(cfg))
    eng.mkdir()
    eng.chmod(0)
    try:
        with pytest.raises(PermissionError):
            avaliacao_estudo.avaliar_estudo_em_lote(
                cfg, PESSOAS, fabrica_extrator=fabrica_extrator_minusculo,
                transcritor=_TranscritorPelaFrequencia())
        assert [l for l in T.ler(cfg) if l["evento"] == "avaliacao"] == []
        assert all(T.vezes_avaliado(cfg, p) == 0 for p in PESSOAS)
    finally:
        eng.chmod(0o700)
    # Consertada a pasta, a próxima execução é a primeira consulta, não a segunda.
    lote = avaliacao_estudo.avaliar_estudo_em_lote(
        cfg, PESSOAS, fabrica_extrator=fabrica_extrator_minusculo,
        transcritor=_TranscritorPelaFrequencia())
    assert lote["trilha_do_teste"]["vez_por_participante"] == {p: 1 for p in PESSOAS}
    assert lote["populacao_do_banco"]["no_banco"] == PESSOAS


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


@pytest.fixture(scope="module")
def ger():
    return _carregar("gerar_dados_sinteticos")


def _escrever(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


# ---------------- pessoa com treino e teste, sem consistência (o caso real)
def test_treino_e_teste_sem_consistencia_rotulo_sem_consistencia(config):  # noqa: F811
    """A reconferência de `_ausencia` só pode contar o conjunto 'consistencia'.
    Os testes atuais usam pessoa só com treino; com treino+teste, contar 'teste'
    como consistência trocaria o rótulo por "medida não calculada"."""
    for sessao, conjunto in ((1, "treino"), (2, "teste")):
        salvar_exemplo(config, "P001", _fala(3.0), TAXA, "me_ajuda",
                       conjunto=conjunto, grupo="afi", sessao=sessao)
    sti, ausente = E.sti_do_banco(config, ["P001"])
    assert "P001" not in sti
    assert ausente["P001"] == E.MOTIVO_SEM_CONSISTENCIA.format("P001")


