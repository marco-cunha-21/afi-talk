"""Campos 15, 20 e 22: na avaliação oficial, só a falta de doador numa rodada deixa o igualado de
um participante indisponível, e o `avaliacao.json` grava esse motivo. Qualquer outro erro
(gravações de teste diferentes, classificador inativo, camada não extraída, leitura) para a
avaliação: virar "indisponível" tiraria o participante da 1b com o motivo registrado, e a 1a
passaria a ser testada a 4 %. Dados sintéticos.
"""
import pytest

from apoio_dos_dados_faltantes import lote, montar

from src import avaliacao_estudo as A
from src import entre_pessoas_igualado as EI

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def _no_alvo(alvo, mudar):
    original = EI.rodadas_do_alvo

    def _rodadas(config_usado, pessoa, *a, **k):
        rodadas = original(config_usado, pessoa, *a, **k)
        return mudar(rodadas) if pessoa == alvo else rodadas
    return _rodadas


def test_gravacoes_de_teste_diferentes_no_igualado_param_a_avaliacao(tmp_path, monkeypatch):
    config = montar(tmp_path)

    def uma_a_menos(rodadas):
        rodadas[0]["sorteios"][0]["n"] -= 1
        return rodadas
    monkeypatch.setattr(EI, "rodadas_do_alvo", _no_alvo("P002", uma_a_menos))
    with pytest.raises(ValueError, match="o igualado não avaliou as mesmas gravações de teste"):
        lote(config)


@pytest.mark.parametrize("erro", [ValueError("o classificador 'x' não está ativo"),
                                  RuntimeError("falha interna"), OSError("leitura"),
                                  KeyError("divisao")])
def test_outro_erro_do_igualado_para_a_avaliacao(tmp_path, monkeypatch, erro):
    config = montar(tmp_path)
    original = EI.rodadas_do_alvo

    def _rodadas(config_usado, pessoa, *a, **k):
        if pessoa == "P002" and not k.get("configuracao_fixa") and k.get("com_completo", True):
            raise erro
        return original(config_usado, pessoa, *a, **k)
    monkeypatch.setattr(EI, "rodadas_do_alvo", _rodadas)
    with pytest.raises(type(erro)):
        lote(config)


def test_sem_doador_deixa_o_igualado_indisponivel_com_o_motivo_registrado(tmp_path,
                                                                         monkeypatch):
    config = montar(tmp_path)
    original = EI.rodadas_do_alvo

    def _rodadas(config_usado, pessoa, *a, **k):
        if pessoa == "P002":
            raise EI.SemDoadorNaRodada("sem doador na rodada principal")
        return original(config_usado, pessoa, *a, **k)
    monkeypatch.setattr(EI, "rodadas_do_alvo", _rodadas)
    resultado = lote(config)
    blocos = {r["participante"]: r["entre_pessoas_igualado"] for r in resultado["registros"]}
    assert blocos["P002"]["motivo_registrado"] == EI.MOTIVO_REGISTRADO_SEM_DOADOR
    assert "sem doador" in blocos["P002"]["indisponivel"]
    assert "indisponivel" not in blocos["P001"] and "indisponivel" not in blocos["P003"]


def test_sem_outra_pessoa_no_grupo_e_o_motivo_registrado():
    """A falta de doador no Entre-pessoas completo (ninguém mais no grupo) é a mesma exceção."""
    import inspect
    fonte = inspect.getsource(A._entre_pessoas_no_teste)
    assert "raise EI.SemDoadorNaRodada(\"Não há outra pessoa do grupo" in fonte
    assert "except EI.SemDoadorNaRodada" in fonte
    assert "except (KeyError, ValueError, RuntimeError, OSError)" not in fonte
    assert issubclass(EI.SemDoadorNaRodada, ValueError)


def test_rodada_sem_doador_levanta_a_excecao_do_motivo_registrado():
    """Com o pool sem ninguém além do alvo, a rodada principal não tem doador."""
    from src.config import carregar_config
    with pytest.raises(EI.SemDoadorNaRodada, match="sem doador na rodada principal"):
        EI.rodadas_do_alvo(carregar_config(), "P001", {}, [], {}, {}, [], (12, "knn"),
                           "ckpt", (12, "knn"), 20, 1, [])
    pool = [{"pessoa": "P001", "arquivo": "a.wav", "frase": "a", "sessao": 1}]
    with pytest.raises(EI.SemDoadorNaRodada):
        EI.rodadas_do_alvo(carregar_config(), "P001", {}, pool, {}, {}, [], (12, "knn"),
                           "ckpt", (12, "knn"), 20, 1, [])
