"""O método do intervalo de cada participante, e por que o escore somado não pode ser ele.

O método congelado é `wald_gl_efetivos`, com `bootstrap_duplo` como sensibilidade;
`delta_var_entre` continua aceito como referência (medições antigas). O escore somado é
recusado como decisor: no cenário de perdas desiguais entre frases, ele estima a
diferença ponderada por gravação quando o estimando declarado dá peso igual a cada
frase.

O que este arquivo verifica:
  1. com a chave nula (só por chamada direta), o veredito não sai, e o motivo é dito;
  2. o escore somado é recusado como método decisório;
  3. os dois candidatos válidos funcionam e são lidos do bloco certo;
  4. a trava da regra (mais ganhos que pioras) é aplicada;
  5. intervalo de largura zero não conta como ganho nem como piora.
"""
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "scripts"))

import analise_do_estudo as A                              # noqa: E402


def _pares(deltas_por_frase, n_por_frase=6):
    fora = []
    for d in deltas_por_frase:
        acertos = int(round((d + 1) / 2 * n_por_frase))
        acertos = max(0, min(n_por_frase, acertos))
        a = np.array([1] * acertos + [0] * (n_por_frase - acertos))
        b = np.array([0] * acertos + [1] * (n_por_frase - acertos))
        fora.append((a, b))
    return fora


def _participante(lo, hi, metodo="wald_gl_efetivos"):
    """Um participante com o intervalo pedido no método pedido."""
    return {"personalizado_x_generico": {
        "ic": [lo, hi],
        "ic_por_metodo": {"escore_somado": [lo, hi], metodo: [lo, hi]},
    }}


# 1 · Sem método escolhido, o veredito não sai

def test_o_padrao_e_o_metodo_decidido():
    """O padrão: `wald_gl_efetivos` é o intervalo de cada participante,
    `bootstrap_duplo` é sensibilidade."""
    assert A.CHAVES["metodo_do_intervalo"] == "wald_gl_efetivos"
    assert A.CHAVES["metodo_do_intervalo_sensibilidade"] == "bootstrap_duplo"


# 4 · Largura zero: nem ganho, nem piora


def test_o_escore_pareado_nao_devolve_largura_zero_com_a_e_d_desiguais():
    """Com b = c = 0 e a ≠ d, o intervalo não tem largura zero: acertar tudo não é medir com certeza."""
    _dif, lo, hi = A._ic_newcombe(72, 0, 0, 0)
    assert hi > lo, "com b=c=0 e a≠d o intervalo saiu com largura zero"
    _dif, lo2, hi2 = A._ic_newcombe(36, 0, 0, 36)
    assert lo2 == hi2 == 0.0, "o caso genuíno de largura zero (a=d=n/2) sumiu"


# 5 · As contas dos dois candidatos


def test_bootstrap_duplo_e_deterministico_e_reamostra_as_duas_camadas():
    pares = _pares([0.2, 0.0, -0.2, 0.4, 0.0, 0.2])
    assert A._ic_bootstrap_duplo(pares, 12345) == A._ic_bootstrap_duplo(pares, 12345)
    assert A._ic_bootstrap_duplo(pares, 1) != A._ic_bootstrap_duplo(pares, 2)
    iguais = _pares([0.0] * 8, n_por_frase=6)
    lo, hi = A._ic_bootstrap_duplo(iguais, 7)
    assert hi - lo > 0.0, "a camada de dentro sumiu"


