"""Campo 23, item 3, por participante: a fração sem resposta do Genérico, a diferença entre as
duas versões (um doze avos dessa fração), o número de cada causa e a acurácia do
Personalizado ao lado do acaso. Sintético; os valores esperados são contas à mão."""
import pytest

from apoio_do_programa import carregar as _carregar


@pytest.fixture(scope="module")
def an():
    return _carregar("analise_do_estudo")


def _linha(pessoa, frase, gravacao, acerto, causa):
    return {"pessoa": pessoa, "frase": frase, "gravacao": gravacao, "acerto": str(acerto),
            "causa": causa}


def test_contas_por_participante(an):
    # P001, frase A: 4 gravações, 1 sem saída; frase B: 2 gravações, 1 falha técnica.
    lg = [_linha("P001", "A", "a1", 0, "sem_saida"),
          _linha("P001", "A", "a2", 1, "acertou"),
          _linha("P001", "A", "a3", 1, "acertou"),
          _linha("P001", "A", "a4", 0, "predicao_errada"),
          _linha("P001", "B", "b1", 0, "falha_tecnica"),
          _linha("P001", "B", "b2", 1, "acertou")]
    # Personalizado: frase A, 3 de 4; frase B, 1 de 2.
    lp = [_linha("P001", "A", "a1", 1, "acertou"),
          _linha("P001", "A", "a2", 1, "acertou"),
          _linha("P001", "A", "a3", 1, "acertou"),
          _linha("P001", "A", "a4", 0, "predicao_errada"),
          _linha("P001", "B", "b1", 1, "acertou"),
          _linha("P001", "B", "b2", 0, "predicao_errada")]
    r = an.sem_resposta_do_generico_por_participante(lp, lg)["P001"]
    fracao = (1 / 4 + 1 / 2) / 2
    assert r["fracao_sem_resposta_do_generico"] == pytest.approx(fracao)
    assert r["diferenca_entre_as_versoes"] == pytest.approx(fracao / 12)
    assert r["gravacoes_por_causa"] == {"sem_saida": 1, "falha_tecnica": 1}
    assert r["acuracia_do_personalizado"] == pytest.approx((3 / 4 + 1 / 2) / 2)
    assert r["acaso"] == pytest.approx(1 / 12)


def test_so_conta_as_gravacoes_da_1a(an):
    """Gravação do Genérico sem par no Personalizado da 1a não entra."""
    lg = [_linha("P002", "A", "a1", 0, "sem_saida"),
          _linha("P002", "A", "fora", 0, "sem_saida")]
    lp = [_linha("P002", "A", "a1", 1, "acertou")]
    r = an.sem_resposta_do_generico_por_participante(lp, lg)["P002"]
    assert r["fracao_sem_resposta_do_generico"] == pytest.approx(1.0)
    assert r["gravacoes_por_causa"]["sem_saida"] == 1


def test_sem_a_coluna_causa_nao_calcula(an):
    lg = [{"pessoa": "P001", "frase": "A", "gravacao": "a1", "acerto": "0"}]
    assert an.sem_resposta_do_generico_por_participante(lg, lg) is None
