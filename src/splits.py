"""Os três conjuntos de gravações de um participante.

  treino         sessões 1 e 2: treinam os sistemas;
  consistencia   sessões 3 e 4: servem só ao índice de variabilidade da hipótese 2
                 (`inconsistencia/`); nenhum sistema de reconhecimento as usa;
  teste          sessões 5 e 6: avaliam os sistemas.

O conjunto de uma gravação de participante é o da sessão (campo 07), vem com o envio e fica
no sidecar; `montar_divisao` só lê esses rótulos. `sugerir_conjunto` é a divisão posicional
dos bancos de engenharia sem sessões (`io_store.salvar_exemplo` recusa gravação de
participante sem conjunto).
"""
from __future__ import annotations


CONJUNTOS = ("treino", "teste", "consistencia")


def validar_conjunto(conjunto):
    """Valida o rótulo explícito de conjunto de uma gravação."""
    if conjunto not in CONJUNTOS:
        raise ValueError(
            "Conjunto inválido: {!r}, cada gravação pertence a um de {}.".format(
                conjunto, list(CONJUNTOS)
            )
        )
    return conjunto


def montar_divisao(conjuntos):
    """Monta a divisão a partir dos conjuntos explícitos por gravação.

    `conjuntos[i]` é o conjunto da gravação i (vem do sidecar do exemplo, a fonte de verdade).
    Esta função só lê e respeita: nenhum sorteio, nenhuma regra global, nenhuma reatribuição.
    """
    conjuntos = list(conjuntos)
    if not conjuntos:
        raise ValueError("Não há gravações para montar a divisão (lista de conjuntos vazia).")
    divisao = {conjunto: [] for conjunto in CONJUNTOS}
    for indice, conjunto in enumerate(conjuntos):
        validar_conjunto(conjunto)
        divisao[conjunto].append(indice)
    return divisao


def sugerir_conjunto(fracoes, contagens, conjunto_da_sessao=None):
    """Sugere o conjunto do próximo exemplo de uma classe (modo auxiliar).

    `conjunto_da_sessao`: se esta mesma frase já tem gravação nesta sessão, a sugestão repete o
    conjunto dela; dentro de uma sessão, uma frase tem um conjunto só.
    """
    _validar_fracoes(fracoes)
    if conjunto_da_sessao is not None:
        validar_conjunto(conjunto_da_sessao)
        return conjunto_da_sessao
    atuais = {conjunto: int(contagens.get(conjunto, 0)) for conjunto in CONJUNTOS}
    if sum(atuais.values()) == 0:
        # garantia independente das frações (ex.: treino: 0.2, ou até 0.0): não existe
        # classificador sem exemplo de treino
        return "treino"
    total_novo = sum(atuais.values()) + 1
    deficits = {
        conjunto: float(fracoes[conjunto]) * total_novo - atuais[conjunto]
        for conjunto in CONJUNTOS
    }
    return max(CONJUNTOS, key=lambda c: (deficits[c], -CONJUNTOS.index(c)))


def _validar_fracoes(fracoes):
    """Recusa frações com chaves erradas, fora de 0 a 1 ou que não somam 1."""
    if set(fracoes) != set(CONJUNTOS):
        raise ValueError(
            "splits.fracoes deve ter as chaves {}; vieram {}.".format(
                sorted(CONJUNTOS), sorted(fracoes)
            )
        )
    for conjunto, fracao in fracoes.items():
        if not 0.0 <= float(fracao) <= 1.0:
            raise ValueError(
                "splits.fracoes.{} deve estar entre 0 e 1; veio {!r}.".format(conjunto, fracao)
            )
    soma = sum(float(f) for f in fracoes.values())
    if abs(soma - 1.0) > 1e-9:
        raise ValueError("splits.fracoes deve somar 1.0; soma {}.".format(soma))


# Divisão posicional dos bancos sintéticos de engenharia, que não têm sessões. Não é o desenho
# do estudo: no estudo, a sessão define o conjunto (pré-registro, campo 07) e a divisão vem de
# `montar_divisao`.
DIVISAO_DE_ENGENHARIA = {
    "esquema": "tres_vias",
    "fracoes": {"treino": 0.6, "teste": 0.2, "consistencia": 0.2},
    "estratificado_por_classe": True,
}


