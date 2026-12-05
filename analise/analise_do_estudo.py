#!/usr/bin/env python3
"""Análise pré-registrada do estudo AFI-Talk: linha de comando.

    python analise/analise_do_estudo.py <dir_dados> <saida.json> [--modo MODO]
    python analise/analise_do_estudo.py --hashes

O programa está nos módulos de `analise/estudo/`; este arquivo é o ponto de entrada que o
pré-registro cita. Ele também reexporta os nomes dos módulos, para as simulações de
`simulacoes/` e os testes, que importam o programa por este caminho.

  estudo/chaves.py             chaves congeladas, constantes e conferências do config.yaml
  estudo/pendencias.py         peças pendentes do congelamento
  estudo/leitura.py            leitura das entradas, procedência, frase avaliável, sessões
  estudo/intervalos.py         tabela por participante: UAR, ganho, intervalos individuais
  estudo/h1a.py                hipótese 1a
  estudo/h1b.py                hipótese 1b
  estudo/h1.py                 hipótese 1c, large-v3 e composição das três partes
  estudo/sequencia_h1.py       regra de decisão da 1a, 1b e 1c (Holm, depois 1c) e leitura
  estudo/sensibilidades_h1.py  tabela das sensibilidades da hipótese 1
  estudo/h2.py                 hipótese 2
  estudo/exploratorias.py      descrições e comparações exploratórias (campo 23)
  estudo/principal.py          entradas, saída e modos de execução

`--hashes` imprime o SHA-256 de cada um desses arquivos e o do conjunto, que identifica a
versão do programa e é gravado em todo resultado (`procedencia.programa`).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from estudo import (  # noqa: E402
    chaves, exploratorias, h1, h1a, h1b, h2, intervalos, leitura, pendencias, principal,
    sensibilidades_h1, sequencia_h1)

for _modulo in (chaves, pendencias, leitura, intervalos, h1a, h1b, sequencia_h1, h1,
                sensibilidades_h1, h2, exploratorias, principal):
    for _nome, _valor in vars(_modulo).items():
        if not _nome.startswith("__"):
            globals()[_nome] = _valor
main = principal.main

if __name__ == "__main__":
    sys.exit(main())
