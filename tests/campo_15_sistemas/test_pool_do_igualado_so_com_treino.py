"""O pool do Entre-pessoas igualado tem só as gravações de treino dos doadores (campo 15).

Registro, campo 15: o igualado é treinado "on training recordings from other adolescents in the
CAS group"; o completo das rodadas do jackknife, "with all training recordings of the remaining
donors". O pool alimenta o sorteio, a escolha da configuração deixando um doador de fora, o
completo de cada rodada, a sensibilidade na configuração padrão e a centragem por falante: as
gravações de teste e de consistência dos doadores não entram em nenhum deles.
"""
import pytest

from apoio_dos_dados_faltantes import lote, montar

from src import avaliacao_estudo as A
from src import entre_pessoas_igualado as EI
from src import io_store

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def test_pool_do_igualado_so_tem_treino_dos_doadores(tmp_path, monkeypatch):
    config = montar(tmp_path)
    vistos = {"rodadas": [], "centragem": [], "padrao": []}
    originais = (EI.rodadas_do_alvo, A._igualado_com_centragem_por_falante,
                 A._igualado_na_configuracao_padrao)

    def _rodadas(config_usado, alvo, contagem, pool, *a, **k):
        vistos["rodadas"].append((alvo, list(pool)))
        return originais[0](config_usado, alvo, contagem, pool, *a, **k)

    def _centragem(config_usado, pessoa, contagem, pool, *a, **k):
        vistos["centragem"].append((pessoa, list(pool)))
        return originais[1](config_usado, pessoa, contagem, pool, *a, **k)

    def _padrao(config_usado, pessoa, contagem, pool, *a, **k):
        vistos["padrao"].append((pessoa, list(pool)))
        return originais[2](config_usado, pessoa, contagem, pool, *a, **k)

    monkeypatch.setattr(EI, "rodadas_do_alvo", _rodadas)
    monkeypatch.setattr(A, "_igualado_com_centragem_por_falante", _centragem)
    monkeypatch.setattr(A, "_igualado_na_configuracao_padrao", _padrao)
    resultado = lote(config)

    treino = {p: {e["caminho"].name for e in io_store.listar_exemplos(config, p)
                  if e["conjunto"] == "treino"} for p in ("P001", "P002", "P003")}
    for nome in vistos:
        assert {alvo for alvo, _ in vistos[nome]} == {"P001", "P002", "P003"}, nome
        for alvo, pool in vistos[nome]:
            assert pool, (nome, alvo)
            assert {g["sessao"] for g in pool} <= {1, 2}, (nome, alvo)
            assert all(g["arquivo"] in treino[g["pessoa"]] for g in pool), (nome, alvo)
            assert alvo not in {g["pessoa"] for g in pool}, (nome, alvo)
    # o jackknife rodou com o pool: há rodadas sem cada outro avaliado, com o completo
    for registro in resultado["registros"]:
        rodadas = registro["entre_pessoas_igualado"]["rodadas"]
        assert len(rodadas) == 3 and all(r["completo"] for r in rodadas[1:])
