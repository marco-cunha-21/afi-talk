"""Quem entra no resultado do grupo, a marca "parcial" e a H2 entre participantes sem teste.

Pinam o que está no arquivo congelado e no pré-registro (campos 21 e 23):
- o participante entra no resultado do grupo da hipótese 1 com pelo menos 4
  frases avaliáveis; com menos, continua descrito em `por_participante`;
- o resultado do grupo é refeito só com quem tem 6 ou mais frases, sem decidir;
- quem perde mais de 3 das 12 frases por falta do treino mínimo tem o
  resultado marcado como parcial; a marca não tira ninguém de nada;
- entre participantes, a H2 é só descrição com qualquer N: os p saem do corpo
  e ficam em `auditoria`; o p da análise dentro da pessoa não se mexe.

Dados sintéticos montados à mão: validam engenharia, não dizem nada sobre AFI.
"""
import numpy as np
import pytest

from analise import analise_do_estudo as an

RAPIDO = dict(an.CHAVES, replicas_bootstrap=20, replicas_bootstrap_duplo=20)


def _linhas_da_pessoa(pessoa, n_frases, sem_treino=0, com_causa=True, semente=0):
    """12 frases; as `n_frases` primeiras com 6 gravações de teste nas três
    condições; das restantes, `sem_treino` saem marcadas `falta_de_treino` e as
    demais não têm linha nenhuma."""
    rng = np.random.default_rng(semente)
    linhas = []
    for j in range(12):
        frase = "F%02d" % j
        for g in range(6):
            for cond in ("personalizado", "generico", "entre_pessoas"):
                base = dict(pessoa=pessoa, frase=frase, condicao=cond,
                            sessao=5 + g % 2, sti=None,
                            gravacao="%s-%s-%d" % (pessoa, frase, g))
                if j >= n_frases:
                    if j - n_frases < sem_treino:
                        linhas.append(dict(base, acerto=0, causa="falta_de_treino"))
                    continue
                acerto = int(rng.random() < (0.9 if cond == "personalizado" else 0.4))
                causa = ("acertou" if acerto else "predicao_errada") if com_causa else None
                linhas.append(dict(base, acerto=acerto, causa=causa))
    return linhas


def _por_part(frases, sem_treino=None):
    sem_treino = sem_treino or {}
    linhas = []
    for i, (pessoa, n) in enumerate(sorted(frases.items())):
        linhas += _linhas_da_pessoa(pessoa, n, sem_treino.get(pessoa, 0), semente=i)
    return an.por_participante(linhas, sorted(frases), RAPIDO)


def test_arquivo_congelado_traz_o_minimo_de_quatro_frases_para_o_grupo():
    congeladas, _ = an.chaves_congeladas()
    assert congeladas["min_frases_no_grupo"] == 4
    assert an.CHAVES["min_frases_no_grupo"] == 4
    # campo 23: a sensibilidade de seis ou mais frases saiu
    assert not hasattr(an, "MINIMO_DE_FRASES_DA_SENSIBILIDADE_5")


def test_quatro_frases_entram_no_grupo_e_tres_ficam_fora_com_motivo():
    pp = {"A": {"n_frases": 4}, "B": {"n_frases": 3}, "C": {"n_frases": 12}}
    dentro, fora = an.participantes_no_grupo(pp, 4)
    assert dentro == ["A", "C"]
    assert list(fora) == ["B"]
    assert fora["B"]["n_frases"] == 3
    assert "mínimo de 4" in fora["B"]["motivo"]
    assert "descrito individualmente" in fora["B"]["motivo"]


@pytest.mark.parametrize("minimo", [0, -1, 4.0, None])
def test_minimo_de_frases_do_grupo_invalido_e_recusado(minimo):
    with pytest.raises(ValueError):
        an.participantes_no_grupo({"A": {"n_frases": 4}}, minimo)


def test_h2_de_dentro_da_pessoa_segue_unilateral_com_minimo_de_oito():
    # As regras da análise dentro da pessoa que o pré-registro fixa: unilateral,
    # alfa de 5 %, só com 8 ou mais participantes com célula.
    assert an.MINIMO_DE_PARTICIPANTES == 8
    assert an.CHAVES["metodo_da_h2"] == "freedman_lane_proporcao"


def test_h2_dentro_da_pessoa_embaralha_so_dentro_de_cada_participante(monkeypatch):
    """Os blocos da permutação são os participantes, de tamanhos possivelmente
    diferentes: cada bloco passado ao embaralhamento tem as células de uma só
    pessoa, e todas as células dela."""
    rng = np.random.default_rng(3)
    celulas = []
    for i in range(8):
        for j in range(4 + i % 3):
            celulas.append({"pessoa": "P%d" % i, "frase": "F%d" % j,
                            "sti": float(rng.normal()), "acertos": int(rng.integers(0, 7)),
                            "gravacoes": 6})
    vistos = []
    original = an._permuta_dentro

    def espiao(valores, grupos, rng_):
        vistos.append([np.asarray(g).tolist() for g in grupos])
        return original(valores, grupos, rng_)

    import estudo.h2
    monkeypatch.setattr(estudo.h2, "_permuta_dentro", espiao)
    r = an.h2_dentro_da_pessoa(celulas, dict(an.CHAVES, replicas_permutacao_h2=5))
    assert r["p"] is not None and r["unicaudal"] is True and "alfa" not in r
    pessoas = sorted({c["pessoa"] for c in celulas})
    assert vistos, "a permutação não rodou"
    for grupos in vistos:
        assert len(grupos) == len(pessoas)
        cobertas = sorted(i for g in grupos for i in g)
        assert cobertas == list(range(len(celulas)))
        for g in grupos:
            assert len({celulas[i]["pessoa"] for i in g}) == 1
