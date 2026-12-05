"""O lote oficial confere o modelo de cada participante antes de anotar a
trilha do teste.

Se a lista trouxer alguém ainda sem modelo, o lote recusa sem anotar ninguém:
anotar a lista inteira de uma vez marcaria o teste dessa pessoa como já
consultado, e o primeiro treino dela passaria a ser recusado. Usa áudio
sintético e armazenamento temporário.
"""
import pytest

from src import avaliacao_estudo, avaliacoes_do_teste as T
from src.io_store import salvar_classificador, salvar_exemplo

from tests.campo_15_sistemas.test_trilha_do_teste import (  # noqa: F401  (fixture)
    _com_modelo, _fabrica, _meta, _modelo, _seno, config,
)

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


def test_lote_com_pessoa_sem_modelo_recusa_sem_anotar(config):
    _com_modelo(config, "P001")
    salvar_exemplo(config, "P002", _seno(420), 16000, "a", "treino", grupo="afi", sessao=1)

    with pytest.raises(ValueError, match="nem anotado.*P002"):
        avaliacao_estudo.avaliar_estudo_em_lote(
            config, ["P001", "P002"], fabrica_extrator=_fabrica)

    assert T.ler(config) == []
    assert T.vezes_avaliado(config, "P002") == 0
    # o primeiro treino de quem estava a mais na lista continua aceito
    salvar_classificador(config, "P002", _modelo(1), _meta(config))
    assert T.vezes_avaliado(config, "P001") == 0
