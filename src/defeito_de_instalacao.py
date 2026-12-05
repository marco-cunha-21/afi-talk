"""Verificação de defeito de instalação (pré-registro, campo 22).

Ordem registrada: o programa executa, em todas as gravações de teste, a transcrição livre nas duas versões do detector, a escolha forçada
e o large-v3, guarda as saídas sem calcular acerto e grava o indicador de falha de
cada gravação; a verificação de defeito de instalação é feita nesse ponto, antes
de qualquer acerto. Falha em todas as gravações de todos os participantes, num
sistema, é defeito de instalação. Defeito de instalação interrompe a execução sem
gravar resultado.
"""
from __future__ import annotations

SISTEMAS_REGISTRADOS = ("generico_com_detector", "generico_sem_detector",
                        "escolha_forcada", "large_v3")


class DefeitoDeInstalacao(RuntimeError):
    """O ambiente está com defeito: a análise para sem gravar resultado."""


def verificar_defeito_de_instalacao(falhas_por_sistema, acertos_ja_calculados=False):
    """`falhas_por_sistema` = {sistema: [bool de falha por gravação, de todos os participantes]}.
    Levanta Defeitodeinstalação se algum sistema registrado falhou em todas as gravações, se
    faltar algum sistema registrado ou se algum acerto já tiver sido calculado (a verificação
    vem antes). Devolve o resumo por sistema.
    """
    if acertos_ja_calculados:
        raise DefeitoDeInstalacao("a verificação de defeito de instalação tem de vir antes "
                                  "de qualquer acerto ser calculado (campo 22)")
    faltam = [s for s in SISTEMAS_REGISTRADOS if s not in falhas_por_sistema]
    if faltam:
        raise DefeitoDeInstalacao("saídas ausentes dos sistemas {}: a ordem registrada "
                                  "executa todos antes de calcular acerto".format(faltam))
    resumo = {}
    for sistema in SISTEMAS_REGISTRADOS:
        falhas = [bool(f) for f in falhas_por_sistema[sistema]]
        if not falhas:
            raise DefeitoDeInstalacao("o sistema {} não processou gravação nenhuma".format(
                sistema))
        resumo[sistema] = {"gravacoes": len(falhas), "falhas": sum(falhas)}
        if all(falhas):
            raise DefeitoDeInstalacao(
                "o sistema {} falhou em todas as {} gravações de todos os participantes: "
                "defeito de instalação; corrija o ambiente sem mudar o código da análise e "
                "rode do começo, com a interrupção registrada".format(sistema, len(falhas)))
    return resumo
