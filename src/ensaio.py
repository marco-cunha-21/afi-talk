"""Modo de ensaio: as seis sessões no mesmo dia, só com códigos de engenharia.

O ensaio da página antes da primeira sessão de participante precisa das seis sessões num
dia. O modo:

  1. é ligado só pela variável de ambiente `AFI_MODO_ENSAIO` (ou pelo `--ensaio` do
     servidor, que define a variável); nenhum campo do envio da página o liga;
  2. vale só para código de engenharia (`ENG###`); com a variável ligada e um código de
     participante, o programa para (`exigir_engenharia`);
  3. marca cada gravação no sidecar, na hora em que ela é guardada (`marcar`).
"""
import os

VARIAVEL = "AFI_MODO_ENSAIO"

# a marca que vai no sidecar de cada gravação de ensaio
CHAVE_DE_ORIGEM = "origem_do_dado"
MARCA_DE_ENSAIO = "ENSAIO_SINTETICO"

# só estes valores ligam. Qualquer outra coisa deixa desligado, inclusive string vazia, "0",
# "false" e o próprio nome da variável.
LIGADO = ("1", "sim", "true", "on")


class EnsaioNaoSeAplicaAParticipante(RuntimeError):
    """O modo de ensaio foi pedido para um código de participante (`P###`)."""


def e_engenharia(pessoa):
    """A mesma regra do io_store."""
    return bool(pessoa) and str(pessoa).upper().startswith("ENG")


def modo_ativo(ambiente=None):
    """True só se a variável de ambiente estiver num dos valores de ligado.

    Não lê config, argumento de função nem nada que venha de um envio da página. O único caminho
    é o ambiente do processo, e o processo da família é o navegador dela, que não tem variável
    de ambiente.
    """
    amb = os.environ if ambiente is None else ambiente
    return str(amb.get(VARIAVEL, "")).strip().lower() in LIGADO


def ativo_para(pessoa, ambiente=None):
    """Diz se o modo de ensaio vale para este código.

    É essa conjunção que impede o modo de alcançar participante.
    """
    return modo_ativo(ambiente) and e_engenharia(pessoa)


def exigir_engenharia(pessoa, ambiente=None):
    """Levanta se o modo estiver ligado e a pessoa for participante.

    Com a variável ligada por engano numa máquina que também recebe participante, o sistema para
    em vez de gravar dado de participante sob regra relaxada.
    """
    if modo_ativo(ambiente) and pessoa and not e_engenharia(pessoa):
        raise EnsaioNaoSeAplicaAParticipante(
            "{} esta ligada e a pessoa é {!r}, que não é pseudônimo de "
            "engenharia.\n\n"
            "O modo de ensaio vale só para `ENG###`. Um participante não "
            "grava sob regra relaxada, nem por engano de ambiente.\n"
            "Desligue a variável (`unset {}`) antes de qualquer sessão com "
            "participante.".format(VARIAVEL, pessoa, VARIAVEL)
        )


def marcar(condicoes, pessoa, ambiente=None):
    """Devolve as condições com a marca de origem, quando o modo vale.

    A marca vai na origem, junto do resto do metadado da gravação, no mesmo salvamento. Não
    existe passo posterior de marcação, porque um passo posterior pode não rodar.
    """
    limpas = dict(condicoes or {})
    if ativo_para(pessoa, ambiente):
        limpas[CHAVE_DE_ORIGEM] = MARCA_DE_ENSAIO
    return limpas


