"""Funções de apoio dos testes que montam um lote sintético e leem o registro de ausências."""
import json

from src import exportar_acertos as E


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
