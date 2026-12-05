"""Um comando para retirar um participante.

Existe porque "sequência de passos lembrada de memória" é o modo de falha real:
a retirada acontece sob pressão, e é onde se esquece uma pasta.

Por padrão ele não apaga nada: mostra o plano e para. Apagar exige `--executar`
e a digitação do identificador, porque retirar a pessoa errada é irreversível.

Ele cuida do banco local (`AFI_DADOS`) e de `results/`. O Drive (pasta do código e lixeira), a
cópia baixada do Drive e as propriedades `CANAL_<código>_*` do Apps Script são passos manuais,
descritos em docs/data_policy.md; a saída lembra deles. Não há campo de motivo: a retirada é
sem justificativa (pré-registro, campo 22).

Uso:
    python scripts/retirar_participante.py P001               # só o plano
    python scripts/retirar_participante.py P001 --executar --confirmo P001
    python scripts/retirar_participante.py P001 --verificar   # lista o que sobrou
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import retirada  # noqa: E402
from src.config import carregar_config  # noqa: E402


LEMBRETE_DO_QUE_FICA_FORA = (
    "  A retirada ainda não está completa. Este comando não alcança, e não conferiu:\n"
    "     - no Apps Script, primeiro a propriedade SEGREDO_{0} (revoga o link), depois\n"
    "       CANAL_{0}_*, INICIO_{0}_* e RELATO_{0}_*;\n"
    "     - a pasta de {0} no Drive e a lixeira do Drive;\n"
    "     - a cópia baixada do Drive;\n"
    "     - as respostas da escala no formulário e a caracterização, fora do programa.\n"
    "  Passos e registro de cada um: docs/data_policy.md, seção Withdrawal.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pessoa", help="identificador do participante (P### ou ENG###)")
    parser.add_argument("--executar", action="store_true", help="apaga de verdade")
    parser.add_argument(
        "--confirmo",
        help="repita o identificador; precisa bater com `pessoa` para executar",
    )
    parser.add_argument(
        "--verificar", action="store_true", help="checa se sobrou algum artefato"
    )
    args = parser.parse_args(argv)
    config = carregar_config()

    if args.verificar:
        sobras = retirada.verificar_retirada(config, args.pessoa)
        if sobras:
            print("\n  ainda há artefatos de {!r}:".format(args.pessoa))
            for sobra in sobras:
                print("     - {}".format(sobra))
            return 1
        print("\n  Banco local e results/ conferidos: nenhuma gravação original, modelo "
              "próprio, modelo de outra pessoa ou arquivo do store e de results/ nomeia "
              "{!r}.".format(args.pessoa))
        print(LEMBRETE_DO_QUE_FICA_FORA.format(args.pessoa))
        return 0

    plano = retirada.planejar_retirada(config, args.pessoa)
    print()
    print("  retirada de {!r}, o que será apagado".format(args.pessoa))
    print()
    print("    gravações originais ....... {}".format(plano["gravacoes"]))
    print("    modelo próprio ............ {}".format(
        "sim" if plano["modelo_proprio"] else "não há"))
    print("    entradas de cache ......... {} (o cache inteiro; é descartável)".format(
        plano["entradas_de_cache"]))
    print("    medidas derivadas ......... {}".format(len(plano["medidas_derivadas"])))
    for acao, caminho in plano["medidas_derivadas"]:
        print("       - {}: {}".format(acao, caminho))
    print()
    if plano["modelos_contaminados"]:
        print("    modelos de outras pessoas que serão invalidados:")
        for outra, porque in plano["modelos_contaminados"]:
            print("       - {}: {}".format(outra, porque))
        print("      Atenção: Eles contêm informação derivada de {!r} (Entre-pessoas).".format(
            args.pessoa))
        print("      Atenção: Precisarão ser treinados de novo, a retirada não retreina.")
    else:
        print("    nenhum modelo de outra pessoa usou este participante")
    print()

    if not args.executar:
        print("  Atenção: Nada foi apagado. Para executar:")
        print("      --executar --confirmo {}".format(args.pessoa))
        return 0
    if args.confirmo != args.pessoa:
        print("  recusado: --confirmo veio {!r} e precisa ser {!r}.".format(
            args.confirmo, args.pessoa))
        print("     Retirar a pessoa errada não tem desfazer.")
        return 1

    registro = retirada.executar_retirada(config, args.pessoa, confirmar=True)
    print("  Retirada executada. Registro: {}".format(registro["registro"]))
    sobras = retirada.verificar_retirada(config, args.pessoa)
    if sobras:
        print("  mas sobraram artefatos, a retirada não está completa:")
        for sobra in sobras:
            print("     - {}".format(sobra))
        return 1
    print("  Banco local e results/ conferidos: nenhuma gravação original, modelo próprio, "
          "modelo de outra pessoa ou arquivo do store e de results/ nomeia {!r}.".format(
              args.pessoa))
    if registro["modelos_invalidados"]:
        print("  Antes da execução única, retreine: {}. Depois dela, o resultado publicado "
              "não é refeito (pré-registro, campo 22).".format(
                  ", ".join(m["pessoa"] for m in registro["modelos_invalidados"])))
    print(LEMBRETE_DO_QUE_FICA_FORA.format(args.pessoa))
    return 0


if __name__ == "__main__":
    sys.exit(main())
