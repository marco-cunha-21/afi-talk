"""Fronteiras registradas: "vantagem" só com o limite inferior do IC 95% acima de zero
(campo 20), e o erro-padrão do jackknife da 1b tratado como zero abaixo de 1e-9 (campo 20)."""
from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def _por_part(limites, centro=0.15):
    return {"P001": {"personalizado_x_generico": {
        "ic_por_metodo": {"wald_gl_efetivos": limites},
        "wald_gl_efetivos_detalhe": {"centro": centro}}}}


def test_limite_inferior_igual_a_zero_nao_e_vantagem():
    r = A.categorias_individuais(_por_part([0.0, 0.3]), ["P001"], metodo="wald_gl_efetivos")
    assert r["por_participante"]["P001"]["categoria"] == "diferença não estabelecida"
    r = A.categorias_individuais(_por_part([1e-6, 0.3]), ["P001"], metodo="wald_gl_efetivos")
    assert r["por_participante"]["P001"]["categoria"] == "vantagem nestas sessões"


def test_limite_superior_igual_a_zero_nao_e_desvantagem():
    """Campo 20: "disadvantage in these sessions (upper limit below zero)"."""
    r = A.categorias_individuais(_por_part([-0.2, 0.0], centro=-0.1), ["P001"],
                                 metodo="wald_gl_efetivos")
    assert r["por_participante"]["P001"]["categoria"] == "diferença não estabelecida"
    r = A.categorias_individuais(_por_part([-0.2, -1e-6], centro=-0.1), ["P001"],
                                 metodo="wald_gl_efetivos")
    assert r["por_participante"]["P001"]["categoria"] == "desvantagem nestas sessões"


def test_ganho_zero_nao_e_destacado_como_piora():
    """Campo 20: "every decline is highlighted"; ganho zero não é piora."""
    zero = A.categorias_individuais(_por_part([-0.1, 0.1], centro=0.0), ["P001"],
                                    metodo="wald_gl_efetivos")["por_participante"]["P001"]
    assert zero["ganho"] == 0.0 and zero["piora"] is False
    abaixo = A.categorias_individuais(_por_part([-0.1, 0.1], centro=-1e-6), ["P001"],
                                      metodo="wald_gl_efetivos")["por_participante"]["P001"]
    assert abaixo["piora"] is True


def test_erro_padrao_do_jackknife_abaixo_da_tolerancia_e_degenerado():
    ganhos = {"P001": 0.10, "P002": 0.20, "P003": 0.15, "P004": 0.25}
    medias = {"P001": 0.2, "P002": 0.2 + 1e-11, "P003": 0.2, "P004": 0.2 - 1e-11}
    r = A.teste_da_h1b_dois_metodos(ganhos, medias)
    assert r["status"] == "degenerado" and r["p"] is None
