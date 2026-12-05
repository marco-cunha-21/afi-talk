"""População do banco no `avaliacao.json` e comportamentos do lote.

- o nome da pasta de quem está no banco não sai cru em `populacao_do_banco` do
  `avaliacao.json` público;
- subpasta ilegível no banco não some da população sem aviso;
- testes que pinam comportamento já escrito em código/docstring (primeiro: lote
  com AFI e típico juntos). Nenhum decide nada novo.

Dados sintéticos (dicionários à mão, JSON vazio no lugar de áudio e o gerador do
pacote); validam engenharia, não dizem nada sobre AFI.
"""
from __future__ import annotations

import copy
import json
import os

import pytest

from src import avaliacao_estudo as AE
from src import avaliacoes_do_teste as T
from src import io_store

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import config  # noqa: F401
from apoio_do_programa import carregar as _carregar

LIVRE = "Fulana de Tal"
FP = "[fora do padrão]"


def _lote():
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote as lote

    return lote()


# ---------------------------------------------------------------- nome da pasta mascarado


def test_pasta_fora_do_padrao_sai_mascarada_no_avaliacao_json(config):  # noqa: F811
    lote = _lote()
    lote["populacao_do_banco"] = {
        "no_banco": ["P001", LIVRE, "P002", "Beltrano"],
        "fora_do_lote": {LIVRE: "motivo A", "P002": "motivo B", "Beltrano": "motivo C"},
    }
    original = copy.deepcopy(lote["populacao_do_banco"])
    saidas = AE.gravar_avaliacao_oficial(config, lote)
    texto = (saidas["resultados"] / "avaliacao.json").read_text(encoding="utf-8")
    assert LIVRE not in texto and "Beltrano" not in texto
    pop = json.loads(texto)["populacao_do_banco"]
    # a lista conserva a contagem; as chaves numeradas não se fundem
    assert pop["no_banco"] == ["P001", FP, "P002", FP]
    assert pop["fora_do_lote"] == {FP + " (1)": "motivo A", "P002": "motivo B",
                                   FP + " (2)": "motivo C"}
    # só a cópia pública muda
    assert lote["populacao_do_banco"] == original


# ---------------------------------------------------------------- subpasta ilegível


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0,
                    reason="chmod 000 não barra a leitura fora de POSIX ou como root")
def test_subpasta_ilegivel_nao_some_da_populacao(config):  # noqa: F811
    base = io_store._resolver(config["caminhos"]["exemplos"])
    for pessoa in ("P001", "P002"):
        (base / pessoa).mkdir(parents=True)
        (base / pessoa / "exemplo_0001.json").write_text("{}", encoding="utf-8")
    assert io_store.listar_participantes(config) == ["P001", "P002"]
    ilegivel = base / "P002"
    ilegivel.chmod(0)
    try:
        with pytest.raises(PermissionError, match="ilegível"):
            io_store.listar_participantes(config)
        # e o lote aborta antes de anotar: a população passa por aqui
        with pytest.raises(PermissionError):
            AE._populacao_do_banco(config, ["P001"])
    finally:
        ilegivel.chmod(0o755)
    assert io_store.listar_participantes(config) == ["P001", "P002"]


def test_pasta_sem_exemplo_continua_fora(config):  # noqa: F811
    """Guarda do conserto: trocar o glob por scandir não alarga quem conta."""
    base = io_store._resolver(config["caminhos"]["exemplos"])
    (base / "P001").mkdir(parents=True)
    (base / "P001" / "exemplo_0001.wav").write_bytes(b"")
    (base / "P003").mkdir()
    (base / "P003" / "outro.json").write_text("{}", encoding="utf-8")
    (base / "P003" / "exemplo_0001.txt").write_text("", encoding="utf-8")
    assert io_store.listar_participantes(config) == ["P001"]


# ---------------------------------------------------------------- comportamentos do lote
# avaliar_estudo_em_lote com as dependências trocadas por dublês

_ENTRADAS = {
    "P001": [{"arquivo": "exemplo_0001.wav", "sha256_audio": "a1", "sha256_sidecar": "s1",
              "rotulo": "me_ajuda", "conjunto": "teste", "grupo": "afi"}],
    "P002": [{"arquivo": "exemplo_0001.wav", "sha256_audio": "b1", "sha256_sidecar": "s2",
              "rotulo": "me_ajuda", "conjunto": "teste", "grupo": "tipico"}],
}


def _lote_com_dubles(monkeypatch, participantes, anotacao=None):
    # o lote lê do banco os doadores do grupo com AFI (campos 15 e 18); aqui não há banco
    monkeypatch.setattr(io_store, "doadores_do_grupo_com_afi", lambda cfg: [])
    monkeypatch.setattr(AE, "_identidades_da_populacao",
                        lambda cfg, ps: {p: _ENTRADAS[p] for p in ps})
    monkeypatch.setattr(AE, "_conferir_modelos_do_lote", lambda *a, **k: None)
    monkeypatch.setattr(AE, "_populacao_do_banco",
                        lambda cfg, ps, *a: {"no_banco": list(ps), "fora_do_lote": {}})
    monkeypatch.setattr(AE, "_fluxo_de_gravacoes", lambda *a, **k: None)
    monkeypatch.setattr(AE, "_sem_teste_valido_na_lista", lambda *a: None)
    monkeypatch.setattr(AE, "_nao_avaliados", lambda *a: {})
    monkeypatch.setattr(
        AE, "avaliar_condicoes_no_teste",
        lambda cfg, pessoa, **k: {"resultados": {c: {} for c in AE.CONDICOES_OFICIAIS},
                                  "indisponiveis": {}})
    anotacao = anotacao or {"vez_por_participante": {p: 1 for p in participantes},
                            "elo": "e" * 64}
    monkeypatch.setattr(T, "anotar", lambda *a, **k: dict(anotacao))
    # ver conftest: o lote oficial recusa sem os valores da classe 1 (regra 3)
    from conftest import criterios_da_classe_1_que_nao_reprovam
    return AE.avaliar_estudo_em_lote(
        criterios_da_classe_1_que_nao_reprovam({"reprodutibilidade": {"seed": 42}}),
        participantes)


def test_lote_misto_cada_registro_com_o_grupo_da_propria_pessoa(monkeypatch):
    """O grupo do registro vira a coluna `grupo` do acertos.csv, que decide quem é
    do confirmatório. Num lote com AFI e típico, cada um leva o seu grupo."""
    for ordem in (["P001", "P002"], ["P002", "P001"]):
        lote = _lote_com_dubles(monkeypatch, ordem)
        grupos = {r["participante"]: r["grupo"] for r in lote["registros"]}
        assert grupos == {"P001": "afi", "P002": "tipico"}


def test_saida_do_lote_leva_o_elo_da_trilha(monkeypatch):
    anot = {"vez_por_participante": {"P001": 3}, "elo": "f" * 64}
    lote = _lote_com_dubles(monkeypatch, ["P001"], anotacao=anot)
    assert lote["trilha_do_teste"] == {"vez_por_participante": {"P001": 3}, "elo": "f" * 64}


def test_participante_repetido_e_recusado(monkeypatch):
    with pytest.raises(ValueError, match="repetido"):
        _lote_com_dubles(monkeypatch, ["P001", "P001"])
    # guarda contra prova vazia: sem repetição, o mesmo dublê passa
    assert _lote_com_dubles(monkeypatch, ["P001"])["participantes"] == ["P001"]


# avaliacoes_do_teste


def test_linha_antiga_sem_evento_conta_como_avaliacao(config):  # noqa: F811
    caminho = T.caminho_da_trilha(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    antiga = {"participantes": ["P001"], "vez_por_participante": {"P001": 1}}
    antiga["elo"] = T._elo(T.PRIMEIRO_ELO, dict(antiga))
    caminho.write_text(json.dumps(antiga) + "\n", encoding="utf-8")
    assert T.vezes_avaliado(config, "P001") == 1
    nova = T.anotar(config, ["P001"], {"P001": []}, porta="lote")
    assert nova["vez_por_participante"] == {"P001": 2}


def test_sha256_das_entradas_identifica_as_entradas(config):  # noqa: F811
    a = {"P001": [dict(_ENTRADAS["P001"][0])]}
    b = {"P001": [dict(_ENTRADAS["P001"][0], sha256_audio="outro")]}
    la = T.anotar(config, ["P001"], a, porta="lote")
    lb = T.anotar(config, ["P001"], b, porta="lote")
    assert la["sha256_das_entradas"] == T._sha256_json(a)
    assert la["sha256_das_entradas"] != lb["sha256_das_entradas"]


# sensibilidades_do_pacote: o acerto da régua alternativa vem do CSV


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


@pytest.fixture(scope="module")
def ger():
    return _carregar("gerar_dados_sinteticos")


