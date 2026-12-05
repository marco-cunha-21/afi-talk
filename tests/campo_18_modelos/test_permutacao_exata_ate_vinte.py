"""Campo 18 e Protocolo, seção 3: a permutação de sinais ao lado da 1a é exata até vinte
participantes; acima disso, Monte Carlo."""
from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def test_exata_com_onze_doze_e_vinte_participantes():
    for n in (11, 12, 20):
        r = A.permutacao_de_sinais([0.1 + 0.01 * i for i in range(n)])
        assert r["exato"] is True and r["p_minimo"] == 1.0 / 2 ** n
        assert r["p"] == 1.0 / 2 ** n     # todos positivos: só o vetor observado empata


def test_monte_carlo_acima_de_vinte():
    r = A.permutacao_de_sinais([0.1] * 21)
    assert r["exato"] is False
