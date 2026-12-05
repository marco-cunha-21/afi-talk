#!/usr/bin/env python3
"""Confere uma simulação refeita contra o resultado publicado.

    python simulacoes/conferir_simulacao.py <refeito.json> <publicado.json>

Compara todos os valores dos dois arquivos, menos os que descrevem a execução e não o
resultado: o tempo gasto, as versões de Python, numpy e scipy e o SHA-256 do programa de
análise (que muda a cada versão do programa; ver docs/reproduce.md). Sai com 0 se os
resultados são iguais e com 1 se algum valor difere. Só usa a biblioteca padrão.
"""
import json
import sys

DA_EXECUCAO = {"segundos", "python", "numpy", "scipy", "sha256_programa", "plataforma"}


def diferencas(a, b, caminho=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for chave in sorted(set(a) | set(b)):
            if chave in DA_EXECUCAO:
                continue
            if chave not in a or chave not in b:
                yield "{}/{}: só num dos arquivos".format(caminho, chave)
            else:
                yield from diferencas(a[chave], b[chave], "{}/{}".format(caminho, chave))
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            yield "{}: {} itens contra {}".format(caminho, len(a), len(b))
        for i, (x, y) in enumerate(zip(a, b)):
            yield from diferencas(x, y, "{}[{}]".format(caminho, i))
    elif a != b:
        yield "{}: {!r} contra {!r}".format(caminho, a, b)


def main():
    if len(sys.argv) == 2 and sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as f:
        refeito = json.load(f)
    with open(sys.argv[2], encoding="utf-8") as f:
        publicado = json.load(f)
    achadas = list(diferencas(refeito, publicado))
    for d in achadas[:20]:
        print(d)
    if achadas:
        print("{} diferença(s)".format(len(achadas)))
        return 1
    print("ok: os resultados são iguais (fora tempo, versões e SHA-256 do programa)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
