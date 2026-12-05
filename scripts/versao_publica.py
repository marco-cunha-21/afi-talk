"""Grava a versão pública dos resultados, a lista fechada de docs/data_policy.md, e a confere.

    python scripts/versao_publica.py <pasta da avaliação oficial> <resultado da análise .json> <destino>

O destino é uma pasta nova. Nenhum arquivo fora da lista sai, e nenhum dado de caracterização
fica ao lado de um código de participante (campo 16; `src/versao_publica.py`).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import versao_publica  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("avaliacao", help="pasta da avaliação oficial em results/")
    ap.add_argument("resultado", help="JSON gravado por analise/analise_do_estudo.py")
    ap.add_argument("destino", help="pasta nova para a versão pública")
    a = ap.parse_args(argv)
    try:
        gravados = versao_publica.gravar_versao_publica(a.avaliacao, a.resultado, a.destino)
    except (versao_publica.NaoPublicavel, FileExistsError, FileNotFoundError) as erro:
        print("Erro: {}".format(erro), file=sys.stderr)
        return 3
    for nome in gravados:
        print(nome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
