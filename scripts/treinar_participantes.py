#!/usr/bin/env python3
"""Treina e grava o sistema Personalizado de cada participante (campo 15).

    python scripts/treinar_participantes.py P001 P002 ...

Para cada código, lê as gravações de treino do banco, seleciona a configuração pelas regras
do `config.yaml` e grava o classificador no `store`. A população da seleção são os códigos
dados e todo participante com AFI com gravação de treino válida no banco, inclusive quem parou
antes do teste (campos 15 e 18: doadores do Entre-pessoas). É o passo entre a ingestão das
gravações (`scripts/ingerir_do_drive.py`) e a avaliação (`scripts/avaliar_estudo.py`), que
recusa participante sem classificador gravado.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import carregar_config            # noqa: E402
from src.io_store import populacao_da_varredura   # noqa: E402
from src.pipeline import treinar_para_pessoa      # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("participantes", nargs="+", help="códigos dos participantes")
    parser.add_argument("--config", default=None, help="caminho de outro config.yaml")
    argumentos = parser.parse_args(argv)
    config = carregar_config(argumentos.config)
    populacao = populacao_da_varredura(config, argumentos.participantes)
    for pessoa in argumentos.participantes:
        treinar_para_pessoa(config, pessoa, participantes=populacao)
        print("classificador gravado para {}".format(pessoa))
    return 0


if __name__ == "__main__":
    sys.exit(main())
