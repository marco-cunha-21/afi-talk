"""Carrega, pelo caminho do arquivo, o programa de análise ou um script de `scripts/`."""
import importlib.util
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


def carregar(nome):
    pasta = "analise" if nome == "analise_do_estudo" else "scripts"
    spec = importlib.util.spec_from_file_location(nome, RAIZ / pasta / (nome + ".py"))
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def tem_valor_p(no):
    """True se o bloco traz valor p ou resultado de teste em algum nível."""
    if isinstance(no, dict):
        return any(k == "p" or k == "resultado_do_teste"
                   or (k.startswith("p_") and isinstance(v, (int, float)))
                   or tem_valor_p(v) for k, v in no.items())
    if isinstance(no, list):
        return any(tem_valor_p(x) for x in no)
    return False
