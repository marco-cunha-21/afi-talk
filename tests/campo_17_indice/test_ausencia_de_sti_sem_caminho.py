"""O caminho de AFI_DADOS não chega a `results/` pelo `sti_ausente` nem pelo
`variacao_ausente`.

A mensagem do soundfile traz o caminho absoluto do áudio. Por isso
`sti_do_banco` e `variacao_do_banco` gravam um rótulo fixo, e a mensagem
completa fica em `store/integridade/ausencias_de_medida.jsonl` (0600). Áudio
sintético (senoides), caminhos temporários; o caminho é o mesmo que
`scripts/avaliar_estudo.py` percorre (sti_do_banco → variacao_do_banco →
gravar_avaliacao_oficial), sem a trava de árvore Git limpa do CLI.
"""
from __future__ import annotations

import copy
import json
import stat

import numpy as np
import pytest

from src import avaliacao_estudo, exportar_acertos
from src.config import carregar_config
from conftest import lote_sintetico_sem_escolha_forcada, criterios_da_classe_1_que_nao_reprovam
from src.io_store import salvar_exemplo

TAXA = 16000


@pytest.fixture
def config(tmp_path, monkeypatch):
    """`exemplos`/`store` relativos, como no config.yaml, resolvidos sob um
    AFI_DADOS temporário (com absolutos, o `config_usado.yaml` os copiaria)."""
    monkeypatch.setenv("AFI_DADOS", str(tmp_path / "dados"))
    (tmp_path / "dados").mkdir()
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = "exemplos"
    cfg["caminhos"]["store"] = "store"
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    # ver conftest: o lote oficial recusa sem os valores da classe 1 (regra 3)
    return criterios_da_classe_1_que_nao_reprovam(lote_sintetico_sem_escolha_forcada(cfg))


def _fala(freq_env, fase=0.0):
    t = np.arange(int(1.2 * TAXA)) / TAXA
    env = 0.6 + 0.4 * np.sin(2 * np.pi * freq_env * t + fase)
    return (0.3 * env * np.sin(2 * np.pi * 180 * t)).astype(np.float32)


def _consistencia(config, pessoa, frase, n, grupo="afi"):
    """`n` repetições da frase na sessão 3 (o banco só aceita as sessões em ordem)."""
    from src.io_store import sessoes_do_participante

    for sessao in range(len(sessoes_do_participante(config, pessoa)) + 1, 3):
        salvar_exemplo(config, pessoa, _fala(2.0, 0.1 * sessao), TAXA, frase,
                       conjunto="treino", grupo=grupo, sessao=sessao)
    return [salvar_exemplo(config, pessoa, _fala(3.0, 0.2 * k), TAXA, frase,
                           conjunto="consistencia", grupo=grupo, sessao=3)
            for k in range(n)]


def _registro(config):
    caminho = exportar_acertos.caminho_do_registro_de_ausencias(config)
    if not caminho.exists():
        return caminho, []
    return caminho, [json.loads(t) for t in caminho.read_text(encoding="utf-8").splitlines()]


def test_arquivo_corrompido_nao_leva_o_caminho_a_results(config, tmp_path):
    from tests.campo_15_sistemas.test_avaliacao_estudo import _lote

    caminhos = _consistencia(config, "P001", "a", 6)
    caminhos[1].write_bytes(b"isto nao e um wav")
    # todas as gravações da pessoa ilegíveis: a leitura do banco recusa a pessoa
    for caminho in sorted(caminhos[0].parent.glob("exemplo_*.wav")):
        caminho.write_bytes(b"isto nao e um wav")
    dados = str(tmp_path / "dados")

    sti, sti_ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    variacao, variacao_ausente = exportar_acertos.variacao_do_banco(config, ["P001"])
    assert sti == {} and variacao == {}
    assert sti_ausente == {"P001": "falha técnica: [tipo não classificado]"}
    assert variacao_ausente == {"P001": "falha técnica: [tipo não classificado]"}

    saidas = avaliacao_estudo.gravar_avaliacao_oficial(
        config, _lote(), sti=sti, sti_ausente=sti_ausente,
        variacao=variacao, variacao_ausente=variacao_ausente)
    pasta = saidas["resultados"]
    arquivos = [p for p in pasta.rglob("*") if p.is_file()]
    assert any(p.name == "avaliacao.json" for p in arquivos)
    for arquivo in arquivos:
        texto = arquivo.read_bytes().decode("utf-8", errors="replace")
        assert texto.count(dados) == 0, arquivo.name
        assert caminhos[-1].name not in texto, arquivo.name
        assert "Error opening" not in texto, arquivo.name
    doc = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    assert doc["metadados"]["acertos_csv"]["sti_ausente"]["P001"] == "falha técnica: [tipo não classificado]"
    assert (doc["metadados"]["variacao_de_duracao_e_intensidade"]["variacao_ausente"]["P001"]
            == "falha técnica: [tipo não classificado]")

    # a mensagem completa, com o caminho, fica só no registro 0600
    caminho, linhas = _registro(config)
    assert str(caminho).startswith(dados)
    assert stat.S_IMODE(caminho.stat().st_mode) == 0o600
    assert sorted(l["medida"] for l in linhas) == ["sti", "variacao"]
    assert all(l["pessoa"] == "P001" and l["motivo"] == "falha técnica: [tipo não classificado]"
               for l in linhas)

    # reler o banco não repete linha
    exportar_acertos.sti_do_banco(config, ["P001"])
    exportar_acertos.variacao_do_banco(config, ["P001"])
    assert len(_registro(config)[1]) == 2


def test_sem_consistencia_rotulo_fixo(config):
    salvar_exemplo(config, "P002", _fala(3.0), TAXA, "a", conjunto="treino",
                   grupo="afi", sessao=1)
    _, ausente = exportar_acertos.sti_do_banco(config, ["P002"])
    _, ausente_v = exportar_acertos.variacao_do_banco(config, ["P002"])
    esperado = exportar_acertos.MOTIVO_SEM_CONSISTENCIA.format("P002")
    assert ausente == {"P002": esperado} and ausente_v == {"P002": esperado}
    assert len(_registro(config)[1]) == 2


def test_leitura_do_banco_que_falha_por_outro_motivo_nao_vira_sem_consistencia(
        config, monkeypatch):
    """ValueError da leitura que não é "sem conjunto de consistência" (pode
    trazer caminho): rótulo genérico, e a mensagem só no registro."""
    import inconsistencia.agregar as agregar

    _consistencia(config, "P001", "a", 3)

    def quebra(config, pessoa):
        raise ValueError("sidecar ilegível em /segredo/P001/exemplo_0001.json")

    monkeypatch.setattr(agregar, "gravacoes_de_consistencia", quebra)
    _, ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    _, ausente_v = exportar_acertos.variacao_do_banco(config, ["P001"])
    assert ausente == {"P001": exportar_acertos.MOTIVO_NAO_CLASSIFICADO}
    assert ausente_v == {"P001": exportar_acertos.MOTIVO_NAO_CLASSIFICADO}
    assert all("/segredo/" in l["detalhe"] for l in _registro(config)[1])


def test_erro_de_validacao_sem_frase_curta_sai_generico(config):
    _consistencia(config, "P001", "me_ajuda", 6)
    config["inconsistencia"]["pontos_do_desvio"] = 1  # calcular_sti recusa
    _, ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    assert ausente == {"P001": exportar_acertos.MOTIVO_NAO_CLASSIFICADO}
    [linha] = _registro(config)[1]
    assert "pontos_do_desvio" in linha["detalhe"]


def test_bloco_com_cinco_repeticoes_deixa_a_pessoa_sem_indice_com_rotulo_fixo(config):
    _consistencia(config, "P001", "me_ajuda", 5)
    _, ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    _, ausente_v = exportar_acertos.variacao_do_banco(config, ["P001"])
    esperado = exportar_acertos.MOTIVO_SEM_BLOCO_VALIDO.format("P001")
    assert ausente == {"P001": esperado} and ausente_v == {"P001": esperado}


def test_banco_ilegivel_nao_vira_sem_consistencia(config, monkeypatch):
    """Se nem `listar_exemplos` lê o banco, o rótulo é o genérico (a mensagem
    pode trazer caminho), não "sem consistência"."""
    from src import io_store

    _consistencia(config, "P001", "a", 3)

    def quebra(config, pessoa):
        raise ValueError("sidecar ilegível em /segredo/P001/exemplo_0001.json")

    monkeypatch.setattr(io_store, "listar_exemplos", quebra)
    _, ausente = exportar_acertos.sti_do_banco(config, ["P001"])
    assert ausente == {"P001": exportar_acertos.MOTIVO_NAO_CLASSIFICADO}
    [linha] = _registro(config)[1]
    assert "/segredo/" in linha["detalhe"]


def test_pessoa_sem_gravacao_rotulo_fixo(config):
    _, ausente = exportar_acertos.sti_do_banco(config, ["P009"])
    _, ausente_v = exportar_acertos.variacao_do_banco(config, ["P009"])
    esperado = exportar_acertos.MOTIVO_SEM_GRAVACAO.format("P009")
    assert ausente == {"P009": esperado} and ausente_v == {"P009": esperado}
