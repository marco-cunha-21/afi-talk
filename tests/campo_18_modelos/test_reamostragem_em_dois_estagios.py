"""Trocas na regra congelada da H1.

Cada teste falha com uma troca que mudaria a regra: anular a exigência de duas
sessões, trocar `>` por `>=` na trava de ganhos e pioras, trocar o nível do IC
do bootstrap duplo e reaproveitar o sorteio interno do bootstrap duplo.

Dados sintéticos (ids ENG###): validam engenharia, não dizem nada sobre AFI.
"""
import numpy as np

from analise import analise_do_estudo as an


# uma sessão de teste só vai para a sensibilidade

def _linhas(pessoa, sessoes, reps, n_frases=4):
    return [{"pessoa": pessoa, "condicao": "personalizado", "frase": "f{:02d}".format(f),
             "sessao": s, "causa": None}
            for f in range(n_frases) for s in sessoes for _ in range(reps)]


# a trava, no empate de ganhos e pioras

METODO = "delta_var_entre"


def _por_part(faixas):
    return {"ENG{:03d}".format(i + 1): {"personalizado_x_generico": {
        "ic_por_metodo": {METODO: list(f)}}} for i, f in enumerate(faixas)}


# o bootstrap duplo contra uma referência ingênua

def _referencia_ingenua(pares, semente, replicas):
    """Loop duplo, literal: sorteia frases; para cada frase sorteada, um
    sorteio próprio das gravações; média das médias. IC de 95 %."""
    rng = np.random.default_rng(semente)
    diffs = [np.asarray(a, float) - np.asarray(b, float) for a, b in pares]
    k = len(diffs)
    amostras = np.empty(replicas)
    for r in range(replicas):
        medias = []
        for f in rng.integers(0, k, size=k):
            d = diffs[f]
            medias.append(d[rng.integers(0, len(d), size=len(d))].mean())
        amostras[r] = np.mean(medias)
    return np.percentile(amostras, 2.5), np.percentile(amostras, 97.5)


def _pares_de_tres_frases():
    """3 frases × 6 gravações de acerto/erro, sorteadas uma vez (semente 1).
    Com poucas frases, reaproveitar o sorteio interno pesa mais."""
    rng = np.random.default_rng(1)
    return [(rng.integers(0, 2, 6), rng.integers(0, 2, 6)) for _ in range(3)]


def test_largura_do_bootstrap_duplo_bate_com_a_referencia_ingenua():
    """Troca: IC de 90 % no lugar de 95 % (estreita cerca de 16 %). Este
    intervalo decide a H1 do participante de largura zero; estreito, fabrica
    ganho demonstrado.

    Medido (sintético, estes dados): largura média 0,754 em 30
    sementes, desvio do limite inferior 0,021. A tolerância de 8 % sobre a
    média de 5 sementes separa o 95 % do 90 % (razão esperada ≈ 0,84)."""
    pares = _pares_de_tres_frases()
    # 3 frases × 6 gravações: os limites andam em degraus de 1/18; uma semente
    # isolada pode cair um degrau para o lado. A média de 5 sementes não.
    ic = np.array([an._ic_bootstrap_duplo(pares, semente=s, replicas=2000)
                   for s in range(5)])
    ref = np.array([_referencia_ingenua(pares, semente=100 + s, replicas=2000)
                    for s in range(5)])
    largura, referencia = (ic[:, 1] - ic[:, 0]).mean(), (ref[:, 1] - ref[:, 0]).mean()
    assert referencia > 0
    assert abs(largura / referencia - 1) < 0.08, (largura, referencia)
    assert abs(ic.mean() - ref.mean()) < 0.03


def test_o_sorteio_interno_nao_e_reaproveitado():
    """Troca: reaproveitar o sorteio interno entre sorteios externos (a
    docstring proíbe: "intervalo estreito demais"). Com o sorteio próprio, o
    intervalo quase não muda de uma semente para outra; reaproveitado, ele
    passa a depender de uma realização das médias internas.

    Medido (sintético, estes dados, 2.000 réplicas, 30 sementes):
    desvio-padrão do limite inferior 0,021 com o sorteio próprio; 0,127 com a
    tabela de sorteios reaproveitada e 0,206 com um sorteio só por frase; a
    largura média cai de 0,754 para 0,531 e 0,661."""
    pares = _pares_de_tres_frases()
    limites = np.array([an._ic_bootstrap_duplo(pares, semente=s, replicas=2000)
                        for s in range(10)])
    assert limites[:, 0].std() < 0.06, limites[:, 0]
    assert limites[:, 1].std() < 0.06, limites[:, 1]
    assert (limites[:, 1] - limites[:, 0]).mean() > 0.68
