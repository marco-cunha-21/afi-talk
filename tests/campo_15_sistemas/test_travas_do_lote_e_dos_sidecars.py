"""Travas que não leem o teste passam para antes de anotar a trilha.

Lote: o lote exige as três condições. Varredura sem vencedora do Genérico
(execução sem `.venv-whisperx`) ou do Entre-pessoas, classificador da seleção
ausente do config da varredura, falta de colega do mesmo grupo e rótulo sem
frase-alvo têm de ser recusados antes de anotar a lista; se só aparecessem como
"indisponível" depois, o lote abortaria como parcial e o retreino que corrigiria
seria recusado.

Sidecars: banco que encolheu ou deslizou é visível nos sidecars e é recusado
antes de anotar, em todas as portas. Teste sem alguma frase também é visível
nos sidecars, mas não é recusado: o registro (campos 17, 20 e 22) tira a frase
não avaliável das três condições na análise, e o lote avalia as gravações que
existem. Os dois testes que exigiam a recusa agora exigem que ela não aconteça
(o caso de ponta a ponta está em
`campo_22_faltantes/test_frase_sem_teste_valido.py`).

Áudio sintético, store temporário, nada do teste é lido.
"""
import copy
import json

import pytest
import yaml

from src import avaliacao_estudo, avaliacoes_do_teste as T, io_store
from src.io_store import salvar_classificador, salvar_exemplo

from tests.campo_15_sistemas.test_trilha_do_teste import (  # noqa: F401  (fixture)
    _fabrica, _meta, _modelo, _seno, config,
)

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


class _Transcritor:
    """Dublê: nada é transcrito aqui (o teste não é lido)."""

    def transcrever(self, sinal, taxa):  # pragma: no cover
        raise AssertionError("o teste não pode ser lido")


def _pessoa(config, tmp_path, pessoa, grupo, populacao, melhores=None,
            frases=True, com_b_no_teste=True):
    """Banco coerente com a divisão do _meta (treino 0; teste 1, 2) e varredura."""
    d = 7 * int(pessoa[-3:])  # áudio diferente por pessoa (áudio repetido é recusado)
    salvar_exemplo(config, pessoa, _seno(300 + d), 16000, "a", "treino", grupo=grupo, sessao=1)
    salvar_exemplo(config, pessoa, _seno(350 + d), 16000, "a", "teste", grupo=grupo, sessao=2)
    salvar_exemplo(config, pessoa, _seno(400 + d), 16000,
                   "b" if com_b_no_teste else "a", "teste", grupo=grupo, sessao=2)
    pasta = tmp_path / "varredura_{}".format(pessoa)
    pasta.mkdir()
    vencedora = {"checkpoint": "ckpt", "camada": 0, "classificador": "knn_k1"}
    if melhores is None:
        melhores = {"generico": {"acuracia": 0.5},
                    "entre_pessoas": dict(vencedora)}
    (pasta / "varredura.json").write_text(json.dumps({
        "melhores": dict(melhores, personalizado=vencedora),
        "metadados": {"participantes_da_varredura": list(populacao)},
    }), encoding="utf-8")
    usado = copy.deepcopy(config)
    usado["frases_alvo"] = {"a": "frase a", "b": "frase b"} if frases else {}
    (pasta / "config_usado.yaml").write_text(
        yaml.safe_dump(usado, allow_unicode=True), encoding="utf-8")
    meta = dict(_meta(config), varredura=str(pasta),
                participantes_da_varredura=list(populacao))
    salvar_classificador(config, pessoa, _modelo(), meta)


def _nada_anotado(config, *pessoas):
    assert T.ler(config) == []
    for p in pessoas:
        assert T.vezes_avaliado(config, p) == 0


def _lote(config, pessoas):
    return avaliacao_estudo.avaliar_estudo_em_lote(
        config, pessoas, fabrica_extrator=_fabrica, transcritor=_Transcritor())


# ------------------------------------------------------------------ lote
def test_lote_completo_passa_na_conferencia(config, tmp_path):
    """Controle: a trava não recusa um lote coerente."""
    for p in ("P001", "P002"):
        _pessoa(config, tmp_path, p, "afi", ["P001", "P002"])
    avaliacao_estudo._conferir_modelos_do_lote(
        config, ["P001", "P002"], _Transcritor())
    _nada_anotado(config, "P001", "P002")


def test_varredura_sem_generico_recusa_sem_anotar(config, tmp_path):
    vencedora = {"checkpoint": "ckpt", "camada": 0, "classificador": "knn_k1"}
    for p in ("P001", "P002"):
        _pessoa(config, tmp_path, p, "afi", ["P001", "P002"],
                melhores={"entre_pessoas": vencedora})
    with pytest.raises(ValueError, match="Genérico"):
        _lote(config, ["P001", "P002"])
    _nada_anotado(config, "P001", "P002")
    # o retreino que corrige continua aceito
    salvar_classificador(config, "P001", _modelo(1), _meta(config))


def test_varredura_sem_entre_pessoas_recusa_sem_anotar(config, tmp_path):
    for p in ("P001", "P002"):
        _pessoa(config, tmp_path, p, "afi", ["P001", "P002"],
                melhores={"generico": {"acuracia": 0.5}})
    with pytest.raises(ValueError, match="Entre-pessoas"):
        _lote(config, ["P001", "P002"])
    _nada_anotado(config, "P001", "P002")


def test_classificador_ausente_do_config_da_varredura_recusa_sem_anotar(config, tmp_path):
    for p in ("P001", "P002"):
        _pessoa(config, tmp_path, p, "afi", ["P001", "P002"], melhores={
            "generico": {"acuracia": 0.5},
            "entre_pessoas": {"checkpoint": "ckpt", "camada": 0,
                              "classificador": "knn_k999"}})
    with pytest.raises(ValueError, match="não existe no config da varredura"):
        _lote(config, ["P001", "P002"])
    _nada_anotado(config, "P001", "P002")


def test_sem_colega_do_mesmo_grupo_recusa_sem_anotar(config, tmp_path):
    _pessoa(config, tmp_path, "P001", "afi", ["P001", "P002"])
    _pessoa(config, tmp_path, "P002", "tipico", ["P001", "P002"])
    with pytest.raises(ValueError, match="não há outra pessoa do grupo"):
        _lote(config, ["P001", "P002"])
    _nada_anotado(config, "P001", "P002")


def test_rotulo_sem_frase_alvo_recusa_sem_anotar(config, tmp_path):
    for p in ("P001", "P002"):
        _pessoa(config, tmp_path, p, "afi", ["P001", "P002"], frases=False)
    with pytest.raises(ValueError, match="Genérico: .*frase"):
        _lote(config, ["P001", "P002"])
    _nada_anotado(config, "P001", "P002")


def test_venv_do_whisperx_ausente_recusa_sem_anotar(config, tmp_path, monkeypatch):
    for p in ("P001", "P002"):
        _pessoa(config, tmp_path, p, "afi", ["P001", "P002"])

    def _sem_venv(_config):
        raise RuntimeError("O venv dedicado do WhisperX não existe (dublê).")

    monkeypatch.setattr(avaliacao_estudo, "criar_transcritor", _sem_venv)
    with pytest.raises(ValueError, match="WhisperX não existe"):
        avaliacao_estudo.avaliar_estudo_em_lote(
            config, ["P001", "P002"], fabrica_extrator=_fabrica)
    _nada_anotado(config, "P001", "P002")


# ------------------------------------------------------------ sidecars
def test_regua_comum_com_teste_sem_uma_frase_nao_recusa(config, tmp_path):
    _pessoa(config, tmp_path, "P001", "afi", ["P001"], com_b_no_teste=False)
    avaliacao_estudo._conferir_antes_de_anotar(config, "P001", transcritor=_Transcritor())
    _nada_anotado(config, "P001")


def test_lote_com_teste_sem_uma_frase_nao_recusa_antes_de_anotar(config, tmp_path):
    _pessoa(config, tmp_path, "P001", "afi", ["P001", "P002"], com_b_no_teste=False)
    _pessoa(config, tmp_path, "P002", "afi", ["P001", "P002"])
    avaliacao_estudo._conferir_modelos_do_lote(config, ["P001", "P002"], _Transcritor())
    _nada_anotado(config, "P001", "P002")


def _apagar(config, pessoa, posicao):
    exemplo = io_store.listar_exemplos(config, pessoa)[posicao]
    exemplo["caminho"].with_suffix(".json").unlink()
    exemplo["caminho"].unlink()


def test_motor_com_banco_que_deslizou_recusa_sem_anotar(config, tmp_path):
    _pessoa(config, tmp_path, "P001", "afi", ["P001"])
    salvar_exemplo(config, "P001", _seno(450), 16000, "b", "treino", grupo="afi", sessao=3)
    _apagar(config, "P001", 0)
    with pytest.raises(ValueError, match="mudou desde o treino"):
        avaliacao_estudo.avaliar_modelo_no_teste(config, "P001", fabrica_extrator=_fabrica)
    _nada_anotado(config, "P001")


def test_excluida_no_treino_nao_conta_como_deslize(config, tmp_path):
    """A gravação que o treino excluiu não ocupa posição; a trava dos
    sidecars a desconta e não recusa um banco coerente."""
    _pessoa(config, tmp_path, "P001", "afi", ["P001"])
    salvar_exemplo(config, "P001", _seno(450), 16000, "b", "treino", grupo="afi", sessao=3)
    exemplos = io_store.listar_exemplos(config, "P001")
    # a primeira gravação "foi excluída no treino": as posições começam na seguinte
    meta = dict(_meta(config), gravacoes_excluidas=[exemplos[0]["caminho"].name],
                divisao={"treino": [2], "teste": [0, 1], "consistencia": []})
    avaliacao_estudo._conferir_banco_pelos_sidecars(config, "P001", meta)
    # sem descontar, a posição 0 seria a de treino, e o deslize seria acusado
    meta["gravacoes_excluidas"] = []
    with pytest.raises(ValueError, match="mudou desde o treino"):
        avaliacao_estudo._conferir_banco_pelos_sidecars(config, "P001", meta)
