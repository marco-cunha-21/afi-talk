#!/usr/bin/env python3
"""Conferência técnica por sessão, depois de cada ingestão (campo 11). Não lê áudio nem acerto.

    python scripts/conferencia_tecnica.py [--json saida.json]

Para cada participante e sessão: gravações esperadas pelo roteiro, gravações que entraram
no banco, reprovadas na classe 1 e recusadas por outro motivo. Quando as reprovadas na
classe 1 de uma sessão chegam a duas ("two or more", campo 11), a linha sai marcada
`orientar`: a família recebe, antes da sessão seguinte, orientação só técnica (celular a 20 a
30 cm, menos barulho no mesmo cômodo, mesmo navegador, outros aplicativos fechados). A
orientação dada é registrada à mão pela pesquisadora em
`<store>/registro_da_pesquisadora/orientacao_tecnica.csv` (pessoa, depois_da_sessao, data,
itens da lista fechada de `src/registro_das_sessoes.py`), e a avaliação oficial a relata por
participante e sessão em `sessoes_por_participante.csv`. A linha de comando usa o limite registrado e recusa outro valor; o
número usado sai no relatório. `conferir` aceita outro limite só para os testes.

Fonte: o registro da ingestão do Drive (vale a última linha de cada arquivo) e o roteiro
(`src.agenda.roteiro_completo`). A saída traz códigos de participante, números de sessão,
contagens e os rótulos fixos dos motivos; não traz nome de arquivo, caminho nem texto
livre.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

NOME_DO_REGISTRO = "ingestao_do_drive.jsonl"
# campo 11: "if two or more recordings in a session are class 1"
LIMITE_DO_CAMPO_11 = 2
ENTROU = {"ingerida", "ja_ingerida"}


def _ultimas_linhas(caminho):
    """Última linha de cada arquivo de gravação (registros de tomada ficam fora)."""
    ultima = {}
    with open(caminho, encoding="utf-8") as f:
        for numero, texto in enumerate(f, 1):
            if not texto.strip():
                continue
            try:
                linha = json.loads(texto)
            except json.JSONDecodeError:
                raise ValueError("A linha {} do registro da ingestão está ilegível; a "
                                 "conferência não pode contar.".format(numero))
            if not isinstance(linha, dict) or linha.get("tipo"):
                continue
            chave = linha.get("sha256_audio") or ("linha", numero)
            ultima[(linha.get("pessoa"), linha.get("arquivo"), chave)] = linha
    return list(ultima.values())


def conferir(linhas, esperado_por_sessao, limite):
    """`esperado_por_sessao`: {pessoa: {sessao: gravações esperadas}}."""
    if not isinstance(limite, int) or limite < 1:
        raise ValueError("--limite precisa ser um inteiro positivo.")
    contagem = defaultdict(lambda: {"entraram": 0, "classe_1": 0, "outras_travas": 0})
    for linha in linhas:
        pessoa, sessao = linha.get("pessoa"), linha.get("sessao")
        if pessoa is None or sessao is None:
            continue
        c = contagem[(str(pessoa), int(sessao))]
        destino = linha.get("destino")
        if destino in ENTROU:
            c["entraram"] += 1
        elif destino in ("reprovada", "recusada") and linha.get("classe") == 1:
            c["classe_1"] += 1
        elif destino in ("reprovada", "recusada"):
            c["outras_travas"] += 1
    saida = []
    for pessoa in sorted(set(esperado_por_sessao) | {p for p, _ in contagem}):
        sessoes = esperado_por_sessao.get(pessoa, {})
        for sessao in sorted(set(sessoes) | {s for p, s in contagem if p == pessoa}):
            c = contagem.get((pessoa, sessao), {"entraram": 0, "classe_1": 0,
                                                "outras_travas": 0})
            if not any(c.values()):
                continue
            saida.append({
                "pessoa": pessoa, "sessao": sessao,
                "esperadas": sessoes.get(sessao),
                **c,
                "orientar": c["classe_1"] >= limite,
            })
    return saida


def _esperado(config, pessoas):
    from src import agenda

    return {p: {int(r["sessao"]): int(r["gravacoes"])
                for r in agenda.roteiro_completo(config, p)} for p in pessoas}


def argumentos(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limite", type=int, default=LIMITE_DO_CAMPO_11,
                    help="reprovadas de classe 1 numa sessão que disparam a orientação; "
                         "o campo 11 fixa {}".format(LIMITE_DO_CAMPO_11))
    ap.add_argument("--json", help="grava o relatório em JSON (fora de results/)")
    args = ap.parse_args(argv)
    if args.limite != LIMITE_DO_CAMPO_11:
        ap.error("o campo 11 fixa o limite em {} gravações da classe 1 por sessão; "
                 "veio {}".format(LIMITE_DO_CAMPO_11, args.limite))
    return args


def main(argv=None):
    args = argumentos(argv)

    from src.config import carregar_config
    from src.registro_de_integridade import pasta_do_registro

    config = carregar_config()
    caminho = pasta_do_registro(config) / NOME_DO_REGISTRO
    if not caminho.exists():
        print("Ainda não há registro da ingestão do Drive ({}). Rode antes "
              "scripts/ingerir_do_drive.py <pasta> --aplicar.".format(NOME_DO_REGISTRO))
        return 1
    linhas = _ultimas_linhas(caminho)
    pessoas = sorted({str(l["pessoa"]) for l in linhas if l.get("pessoa")})
    relatorio = conferir(linhas, _esperado(config, pessoas), args.limite)

    print("conferência técnica (sem acerto, sem áudio) · limite de classe 1 por "
          "sessão: {}\n".format(args.limite))
    print("{:<8} {:>6} {:>10} {:>9} {:>9} {:>13}  {}".format(
        "código", "sessão", "esperadas", "entraram", "classe 1", "outras travas", ""))
    for r in relatorio:
        print("{:<8} {:>6} {:>10} {:>9} {:>9} {:>13}  {}".format(
            r["pessoa"], r["sessao"], r["esperadas"] if r["esperadas"] is not None else "-",
            r["entraram"], r["classe_1"], r["outras_travas"],
            "orientar antes da próxima sessão" if r["orientar"] else ""))
    if args.json:
        destino = os.path.abspath(args.json)
        if os.path.commonpath([destino, os.path.join(RAIZ, "results")]) == \
                os.path.join(RAIZ, "results"):
            print("\nO JSON nomeia códigos de participante e não vai para results/.")
            return 2
        with open(destino, "w", encoding="utf-8") as f:
            json.dump({"limite": args.limite, "sessoes": relatorio}, f,
                      ensure_ascii=False, indent=1)
        os.chmod(destino, 0o600)
    return 0


if __name__ == "__main__":
    sys.exit(main())
