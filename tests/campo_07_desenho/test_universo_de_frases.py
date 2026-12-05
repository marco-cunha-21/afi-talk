"""O universo de frases é conferido antes de anotar a trilha do teste.

O Genérico sai com as classes de todas as frases do config da varredura, e o
Entre-pessoas com as do treino dos colegas ∪ teste. Frase a mais no config, ou
frase de colega que o alvo não tem, é recusada por `_validar_resultado_comum`;
se a recusa viesse depois de anotar, o lote abortaria como parcial e o retreino
que corrigiria passaria a ser recusado.

Áudio sintético, store temporário.
"""
import pytest
import yaml

from src import avaliacao_estudo, io_store
from src.io_store import salvar_classificador, salvar_exemplo

from tests.campo_15_sistemas.test_travas_do_lote_e_dos_sidecars import (
    _Transcritor, _lote, _nada_anotado, _pessoa,
)
from tests.campo_15_sistemas.test_trilha_do_teste import (  # noqa: F401  (fixture)
    _meta, _modelo, _seno, config,
)

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

PESSOAS = ["P001", "P002"]


def _frase_a_mais(config, pessoa):
    _, meta = io_store.carregar_classificador(config, pessoa)
    caminho = io_store.Path(meta["varredura"]) / "config_usado.yaml"
    usado = yaml.safe_load(caminho.read_text(encoding="utf-8"))
    usado["frases_alvo"]["c"] = "frase c"
    caminho.write_text(yaml.safe_dump(usado, allow_unicode=True), encoding="utf-8")


def test_frase_a_mais_no_config_da_varredura_recusa_sem_anotar(config, tmp_path):
    for p in PESSOAS:
        _pessoa(config, tmp_path, p, "afi", PESSOAS)
    _frase_a_mais(config, "P002")
    with pytest.raises(ValueError, match=r"'P002'.*frases \['a', 'b', 'c'\]"):
        _lote(config, PESSOAS)
    _nada_anotado(config, *PESSOAS)
    # o retreino que corrige continua aceito
    salvar_classificador(config, "P002", _modelo(1), _meta(config))


def test_frase_a_mais_so_no_primeiro_tambem_recusa(config, tmp_path):
    """A trava roda para cada participante, não só para o último."""
    for p in PESSOAS:
        _pessoa(config, tmp_path, p, "afi", PESSOAS)
    _frase_a_mais(config, "P001")
    with pytest.raises(ValueError, match=r"'P001'.*frases \['a', 'b', 'c'\]"):
        _lote(config, PESSOAS)
    _nada_anotado(config, *PESSOAS)


def test_frase_de_colega_que_o_alvo_nao_tem_recusa_sem_anotar(config, tmp_path):
    for p in PESSOAS:
        _pessoa(config, tmp_path, p, "afi", PESSOAS)
    # depois do treino, P002 ganha uma gravação de treino de "c"
    salvar_exemplo(config, "P002", _seno(611), 16000, "c", "treino",
                   grupo="afi", sessao=3)
    with pytest.raises(ValueError, match=r"treino de 'P002' tem as frases \['c'\]"):
        _lote(config, PESSOAS)
    _nada_anotado(config, *PESSOAS)


def test_frase_so_em_gravacao_excluida_do_colega_nao_recusa(config, tmp_path):
    """Controle: a gravação que o treino do colega excluiu não conta."""
    for p in PESSOAS:
        _pessoa(config, tmp_path, p, "afi", PESSOAS)
    salvar_exemplo(config, "P002", _seno(611), 16000, "c", "treino",
                   grupo="afi", sessao=3)
    nome = io_store.listar_exemplos(config, "P002")[-1]["caminho"].name
    _, meta = io_store.carregar_classificador(config, "P002")
    meta["gravacoes_excluidas"] = [nome]
    io_store.salvar_classificador(config, "P002", _modelo(2), meta)
    avaliacao_estudo._conferir_modelos_do_lote(config, PESSOAS, _Transcritor())
    _nada_anotado(config, *PESSOAS)
