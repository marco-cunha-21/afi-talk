"""Campo 15: a configuração é escolhida na lista registrada. O programa de seleção aceita uma
segunda lista, de engenharia (`usar: pontos_em_verificacao`); no modo pré-registrado a análise a
recusa no config.yaml."""
import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def _config(usar=None):
    grade = {"ativa": True, "criterio": "uar", "pontos": []}
    if usar is not None:
        grade["usar"] = usar
    return {"condicoes": {"grade_fixa": grade}}


def test_a_lista_registrada_passa_em_todos_os_modos():
    for modo in ("pre_registrado", "em_verificacao", "exploratorio"):
        assert A.conferir_lista_de_configuracoes_no_config(_config(), modo) == "pontos"
        assert A.conferir_lista_de_configuracoes_no_config(_config("pontos"), modo) == "pontos"


def test_a_lista_de_engenharia_e_recusada_no_modo_pre_registrado():
    with pytest.raises(ValueError, match="pontos_em_verificacao"):
        A.conferir_lista_de_configuracoes_no_config(_config("pontos_em_verificacao"),
                                                    "pre_registrado")
    assert A.conferir_lista_de_configuracoes_no_config(
        _config("pontos_em_verificacao"), "em_verificacao") == "pontos_em_verificacao"


def test_o_config_do_repositorio_usa_a_lista_registrada():
    import yaml
    from src.config import RAIZ_PROJETO
    config = yaml.safe_load((RAIZ_PROJETO / "config.yaml").read_text(encoding="utf-8"))
    assert A.conferir_lista_de_configuracoes_no_config(config, "pre_registrado") == "pontos"
