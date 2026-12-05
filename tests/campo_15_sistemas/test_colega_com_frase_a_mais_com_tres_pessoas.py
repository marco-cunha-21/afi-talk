"""A trava dos colegas com frase a mais, testada com três pessoas.

A trava (`avaliacao_estudo._conferir_condicoes_do_lote`) precisa conferir todos os
colegas. Com só duas pessoas, uma trava que conferisse só o primeiro colega ou só
o último passaria na suíte, e o lote anotaria as três pessoas na trilha antes de
quebrar dentro da avaliação.

O Entre-pessoas treina no treino dos colegas; a frase a mais só no teste de um
colega não muda o universo e não pode recusar o lote.

Áudio sintético, store temporário, nada do teste é lido.
"""
import pytest

from src import avaliacao_estudo as A
from src import io_store

from tests.campo_15_sistemas.test_travas_do_lote_e_dos_sidecars import _lote, _nada_anotado, _pessoa
from tests.campo_15_sistemas.test_trilha_do_teste import _seno, config  # noqa: F401  (fixture)

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


@pytest.mark.parametrize("ruim", ["P001", "P003"])
def test_colega_do_meio_com_frase_a_mais_recusa_sem_anotar(config, tmp_path, ruim):
    """Três do mesmo grupo: a frase a mais de um colega é vista por todo alvo.

    Com "c" em P003, nenhum alvo tem P003 como primeiro colega (pega a trava que
    só olha o primeiro); com "c" em P001, nenhum alvo tem P001 como último colega
    (pega a trava que só olha o último).
    """
    pessoas = ["P001", "P002", "P003"]
    for p in pessoas:
        _pessoa(config, tmp_path, p, "afi", pessoas)
    io_store.salvar_exemplo(config, ruim, _seno(611), 16000, "c", "treino",
                            grupo="afi", sessao=3)
    with pytest.raises(ValueError,
                       match=r"treino de {!r} tem as frases \['c'\]".format(ruim)):
        _lote(config, pessoas)
    _nada_anotado(config, *pessoas)


def test_teste_do_colega_com_frase_a_mais_nao_recusa(config, tmp_path):
    """O Entre-pessoas treina no treino dos colegas; o teste deles não muda o universo."""
    pessoas = ["P001", "P002"]
    for p in pessoas:
        _pessoa(config, tmp_path, p, "afi", pessoas)
    io_store.salvar_exemplo(config, "P002", _seno(611), 16000, "c", "teste",
                            grupo="afi", sessao=3)
    assert A._conferir_condicoes_do_lote(
        config, "P001", pessoas, A._identidades_da_populacao(config, pessoas),
        transcritor=object()) is None
    _nada_anotado(config, *pessoas)
