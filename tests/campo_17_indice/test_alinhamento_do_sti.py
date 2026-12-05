"""Efeito do desalinhamento e do silêncio residual sobre o STI.

Quatro repetições da mesma fala, idênticas amostra a amostra e diferentes só no
silêncio de borda, produzem STI da ordem de 8 depois do `cortar_silencio` do
sistema, e cerca de 0,001 se alinhadas pelo onset. Não é efeito do spline: com
`top_db=20` os quatro sinais saem do corte com comprimentos idênticos e o STI
continua alto. O que sobra é posição: o `librosa.effects.trim` deixa resíduo de
silêncio desigual no início, e a fala fica em lugares diferentes da janela.

Os testes não propõem correção. Os testes registram o fenômeno e falham se o corte
mudar sem que isto seja medido de novo.

Validação de engenharia com senoides moduladas (sintético); nenhum número aqui
diz algo sobre AFI.
"""
from __future__ import annotations

import numpy as np
import pytest

from inconsistencia.sti import calcular_sti
from src.config import carregar_config
from src.preprocess import cortar_silencio

TAXA = 16000


def _fala(freq=3.0, duracao_s=1.0):
    t = np.linspace(0.0, duracao_s, int(TAXA * duracao_s), endpoint=False)
    envoltoria = 0.55 + 0.45 * np.sin(2.0 * np.pi * freq * t)
    return (0.5 * envoltoria * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float64)


def _com_silencio_variavel(fala, n=4, semente=42):
    """A mesma fala, com silêncio de borda diferente em cada repetição."""
    rng = np.random.default_rng(semente)
    saida = []
    for _ in range(n):
        antes = int(TAXA * rng.uniform(0.05, 0.35))
        depois = int(TAXA * rng.uniform(0.05, 0.35))
        saida.append(
            np.concatenate([
                rng.normal(0, 3e-4, antes), fala, rng.normal(0, 3e-4, depois)
            ]).astype(np.float64)
        )
    return saida


def _alinhar_por_onset(sinais, fracao_do_pico=0.05):
    """Corta cada sinal na primeira amostra acima de 5% do pico."""
    cortados = []
    for s in sinais:
        envoltoria = np.abs(s)
        inicio = int(np.argmax(envoltoria > fracao_do_pico * envoltoria.max()))
        cortados.append(s[inicio:])
    n = min(len(s) for s in cortados)
    return [s[:n] for s in cortados]


@pytest.fixture
def config():
    return carregar_config()


def test_fala_identica_com_silencio_variavel_nao_da_sti_zero(config):
    """O fenômeno. Se este teste falhar, o corte de silêncio mudou e o efeito precisa ser medido de novo."""
    fala = _fala()
    reps = [cortar_silencio(s, top_db=30) for s in _com_silencio_variavel(fala)]
    sti = calcular_sti(reps, config)
    assert sti > 1.0, (
        "STI de {:.3f} para repetições idênticas: se ficou perto de zero, o corte "
        "de silêncio mudou e este achado precisa ser REMEDIDO, não apagado".format(sti)
    )


def test_o_alinhamento_pelo_onset_zera_o_mesmo_caso(config):
    """A causa é a posição da fala na janela, não o conteúdo."""
    fala = _fala()
    brutas = _com_silencio_variavel(fala)
    do_sistema = calcular_sti([cortar_silencio(s, top_db=30) for s in brutas], config)
    alinhadas = calcular_sti(_alinhar_por_onset(
        [cortar_silencio(s, top_db=30) for s in brutas]), config)

    assert alinhadas < 0.5, "alinhado pelo onset, a inconsistência some"
    assert do_sistema > 10 * max(alinhadas, 1e-3), (
        "o corte do sistema deu {:.3f} e o alinhamento deu {:.3f}, a diferença "
        "É o desalinhamento contado como fala".format(do_sistema, alinhadas)
    )


def test_nao_e_artefato_de_comprimento_diferente(config):
    """Comprimentos diferentes após o corte não explicam o efeito.

    A hipótese alternativa é que comprimentos diferentes fariam o spline
    reamostrar de formas diferentes. Com `top_db=20` os quatro comprimentos saem
    idênticos e o STI continua alto, logo não é o spline.
    """
    fala = _fala()
    reps = [cortar_silencio(s, top_db=20) for s in _com_silencio_variavel(fala)]
    comprimentos = {len(r) for r in reps}
    assert len(comprimentos) == 1, (
        "este teste só prova o que promete se os comprimentos forem iguais; "
        "vieram {}".format(sorted(comprimentos))
    )
    assert calcular_sti(reps, config) > 1.0


def test_silencio_constante_entre_repeticoes_da_sti_zero(config):
    """Controle: o que eleva o STI é a variação do silêncio, não o silêncio."""
    fala = _fala()
    padding = int(TAXA * 0.2)
    rng = np.random.default_rng(7)
    reps = [
        cortar_silencio(
            np.concatenate([
                rng.normal(0, 3e-4, padding), fala, rng.normal(0, 3e-4, padding)
            ]).astype(np.float64), top_db=30)
        for _ in range(4)
    ]
    assert calcular_sti(reps, config) < 0.5


def test_o_top_db_quase_nao_muda_o_efeito(config):
    """O `top_db` pouco altera o efeito.

    Entre `top_db` 20 e 60 o STI de repetições idênticas varia pouco; o que
    domina é o desalinhamento. Pré-especificar o `top_db` não resolve este
    problema.
    """
    fala = _fala()
    brutas = _com_silencio_variavel(fala)
    stis = [
        calcular_sti([cortar_silencio(s, top_db=t) for s in brutas], config)
        for t in (20, 30, 60)
    ]
    assert all(s > 1.0 for s in stis), "o efeito sobrevive a todos os top_db testados"
    amplitude = (max(stis) - min(stis)) / np.mean(stis)
    assert amplitude < 0.5, (
        "a variação entre top_db é de {:.0%}, pequena perto do efeito, que é o "
        "ponto".format(amplitude)
    )


# ---------------------------------------------------------------------------
# O silêncio dilui o STI
#
# O viés é para baixo: gravação com mais silêncio residual parece mais
# consistente, o que favorece a hipótese e por isso é fácil de não investigar.
#
# Os testes não propõem correção: cortar mais agressivamente trocaria diluição
# por truncamento. Eles registram o fenômeno.
# ---------------------------------------------------------------------------
def test_silencio_no_fim_derruba_o_sti_em_vez_de_aumentar(config):
    """Acrescentar silêncio ao fim da gravação baixa o STI, e baixa mais quanto
    mais silêncio entra.

    Aqui, em sinal sintético, o teste fixa a direção e uma queda mínima de 20 %
    ao dobrar a duração com silêncio.
    """
    rng = np.random.default_rng(21)
    reps = [_fala(freq=3.0 + rng.normal(0, 0.25)) for _ in range(6)]

    sem = calcular_sti(reps, config)
    com = calcular_sti(
        [np.concatenate([r, rng.normal(0, 3e-4, len(r))]) for r in reps], config
    )
    assert com < sem, (
        "acrescentar silêncio tem de baixar o STI ({:.2f} -> {:.2f}); se subiu, "
        "o mecanismo de diluição mudou e a medição da diluição precisa ser REFEITA".format(sem, com)
    )
    assert com < 0.8 * sem, (
        "a queda foi de apenas {:.0f}%, o teste exige mais de 20% ao dobrar a "
        "duração com silêncio"
        .format(100 * (1 - com / sem))
    )


def test_a_diluicao_cresce_com_a_quantidade_de_silencio(config):
    """A diluição é dose-resposta, não um efeito de limiar."""
    rng = np.random.default_rng(22)
    reps = [_fala(freq=3.0 + rng.normal(0, 0.25)) for _ in range(6)]
    valores = []
    for fator in (0.0, 1.0, 2.0):
        valores.append(calcular_sti(
            [np.concatenate([r, rng.normal(0, 3e-4, int(len(r) * fator))]) for r in reps],
            config,
        ))
    assert valores[0] > valores[1] > valores[2], (
        "a diluição tem de ser monotônica na quantidade de silêncio; veio {}"
        .format([round(v, 2) for v in valores])
    )


def test_o_vies_da_diluicao_e_para_baixo_e_quanto_ele_chega_a_apagar(config):
    """Quanto da inconsistência o silêncio consegue apagar.

    Cenário sintético (sementes deste teste):

    | | STI |
    |---|---:|
    | inconsistente, limpo | 38,13 |
    | inconsistente + 5× silêncio | 8,48 (queda de 78%) |
    | consistente, limpo | 3,76 |

    A inversão completa não aparece: mesmo com 5× de silêncio o inconsistente
    (8,48) fica acima do consistente (3,76). A margem, porém, encolhe de 10× para
    2,3×, e contra um participante moderadamente consistente a inversão é
    plausível; isso não foi medido.
    """
    rng = np.random.default_rng(23)
    inconsistente = [_fala(freq=3.0 + rng.normal(0, 0.8)) for _ in range(6)]
    consistente = [_fala(freq=3.0 + rng.normal(0, 0.05)) for _ in range(6)]

    limpo = calcular_sti(inconsistente, config)
    diluido = calcular_sti(
        [np.concatenate([r, rng.normal(0, 3e-4, 5 * len(r))]) for r in inconsistente],
        config,
    )
    referencia = calcular_sti(consistente, config)

    assert diluido < 0.30 * limpo, (
        "o silêncio apagou só {:.0f}% da inconsistência; foram 78% na medição de referência, "
        "se mudou, a medição da diluição precisa ser REFEITA".format(100 * (1 - diluido / limpo))
    )
    assert diluido > referencia, (
        "a inversão completa não era demonstrável na medição de referência ({:.2f} contra "
        "{:.2f}); se este teste falhar, ela passou a ser, e isso é notícia "
        "PIOR, não melhor".format(diluido, referencia)
    )
