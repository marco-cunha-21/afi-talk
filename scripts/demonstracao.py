#!/usr/bin/env python3
"""Demonstração de ponta a ponta do programa de análise, com dados sintéticos.

    python scripts/demonstracao.py <pasta_de_saida> [--cenario NOME] [--semente N]

Gera um conjunto sintético (`scripts/gerar_dados_sinteticos.py`, com o `ics.csv` do item 19 do
campo 23), acrescenta o arquivo de sessões de treino que a regra de elegibilidade lê, roda
`analise/analise_do_estudo.py` no modo em verificação e imprime um resumo. Não há áudio nem dado de participante: são acertos e erros
sorteados de um modelo declarado, e o resultado não diz nada sobre o estudo.

O conjunto sintético não traz os arquivos do Entre-pessoas igualado nem os da escolha forçada.
Por isso a demonstração mostra a regra registrada da hipótese 1 (Holm sobre a 1a e a 1b, depois
a 1c) no caso em que a 1b fica sem veredito: a 1a é testada sozinha a 4 %, e a 1c não é testada
e sai sem estimativa, porque o conjunto não tem o arquivo da escolha forçada. Cada parte traz o
motivo que o programa grava. O resumo sai em português, como todas as mensagens do programa.
"""
import argparse
import csv
import json
import os
import subprocess
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GERADOR = os.path.join(RAIZ, "scripts", "gerar_dados_sinteticos.py")
ANALISE = os.path.join(RAIZ, "analise", "analise_do_estudo.py")


def gravar_treino_por_sessao(pasta):
    """Grava `treino_por_sessao.csv` dizendo que todo participante fez as sessões 1 e 2 com quatro
    gravações válidas por frase (o desenho completo do campo 07).
    """
    celulas = set()
    with open(os.path.join(pasta, "acertos.csv"), encoding="utf-8", newline="") as f:
        for linha in csv.DictReader(f):
            celulas.add((linha["pessoa"], linha["frase"]))
    with open(os.path.join(pasta, "treino_por_sessao.csv"), "w", encoding="utf-8", newline="") as f:
        saida = csv.writer(f)
        saida.writerow(["pessoa", "frase", "sessao", "validas"])
        for pessoa, frase in sorted(celulas):
            for sessao in (1, 2):
                saida.writerow([pessoa, frase, sessao, 4])


def resumo(resultado):
    linhas = ["modo: {} ({})".format(resultado["modo"]["modo"], resultado["modo"]["rotulo"])]
    h1 = resultado["h1_registrada"]
    linhas.append("regra da hipótese 1: {}".format(h1["regra"]))
    for parte, bloco in h1["partes"].items():
        motivo = bloco.get("motivo") or ""
        rotulo = bloco.get("rotulo_de_amostra")
        nivel = bloco.get("nivel_do_teste")
        linhas.append("hipótese {}: {}{}{}{}".format(
            parte, bloco.get("estado"),
            ", testada a {:g}%".format(100 * nivel) if nivel else "",
            ", " + rotulo if rotulo else "", " ({})".format(motivo) if motivo else ""))
    rotulo = h1["leitura"].get("rotulo_de_amostra")
    linhas.append("leitura da hipótese 1: {}{}".format(
        h1["leitura"]["leitura"], " ({})".format(rotulo) if rotulo else ""))
    teste = resultado["h1a"].get("teste") or {}
    if teste.get("p") is not None:
        linhas.append("1a: ganho médio {:+.3f}, t = {:.2f}, gl = {}, p unilateral = {:.4f}, N = {}".format(
            teste["ganho"], teste["t"], teste["gl"], teste["p"], teste["n_participantes"]))
    principal = resultado["h2"]["principal"]
    linhas.append("hipótese 2 (exploratória): {} participantes, {} células, correlação parcial {}".format(
        principal["participantes"], principal["celulas"],
        "{:+.3f}".format(principal["correlacao_parcial"])
        if principal.get("correlacao_parcial") is not None else "não calculada"))
    ics = resultado["ics_e_acerto"]
    if ics.get("executado"):
        for c in ics["correlacoes"].values():
            linhas.append("item 19 (exploratório), ICS e {}: r_s {}, IC 95 % {}, n = {}".format(
                c["medida"], "{:+.3f}".format(c["coeficiente"])
                if c["coeficiente"] is not None else "indefinido",
                "[{:+.3f}; {:+.3f}]".format(*c["intervalo_95"]) if c["intervalo_95"]
                else "sem intervalo", c["n"]))
    else:
        linhas.append("item 19 (exploratório): {}".format(ics["motivo"]))
    return "\n".join(linhas)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("saida", help="pasta nova onde ficam os dados sintéticos e o resultado")
    ap.add_argument("--cenario", default="homogeneo")
    ap.add_argument("--semente", default="20260921")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    subprocess.run([sys.executable, GERADOR, a.saida, "--cenario", a.cenario, "--semente", a.semente],
                   check=True, stdout=subprocess.DEVNULL)
    gravar_treino_por_sessao(a.saida)
    destino = os.path.join(a.saida, "resultado.json")
    r = subprocess.run([sys.executable, ANALISE, a.saida, destino, "--modo", "em_verificacao"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        return r.returncode
    with open(destino, encoding="utf-8") as f:
        resultado = json.load(f)
    print("Dados sintéticos e resultado em {}".format(a.saida))
    print(resumo(resultado))
    return 0


if __name__ == "__main__":
    sys.exit(main())
