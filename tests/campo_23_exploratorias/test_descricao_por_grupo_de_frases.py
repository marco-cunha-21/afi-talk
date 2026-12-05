"""Campo 23, item 12: descrição por frase e por grupo de frases, em cada condição. Os grupos são
os quatro grupos de três do anexo da lista das doze frases. Dados sintéticos."""
import pytest
import yaml

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def test_os_grupos_cobrem_as_doze_frases_do_config():
    from src.config import RAIZ_PROJETO
    config = yaml.safe_load((RAIZ_PROJETO / "config.yaml").read_text(encoding="utf-8"))
    frases = [f for fs in A.GRUPOS_DE_FRASES.values() for f in fs]
    assert sorted(frases) == sorted(config["frases_alvo"]) and len(frases) == 12
    assert all(len(fs) == 3 for fs in A.GRUPOS_DE_FRASES.values())


def _matriz(acertos):
    """{condição: {frase: {predita: contagem}}} com `acertos[f]` de 10 certos."""
    return {"personalizado": {f: {f: float(a), "outra": 10.0 - a} for f, a in acertos.items()}}


def test_o_acerto_do_grupo_e_a_media_das_frases_dele():
    acertos = {f: 10 for fs in A.GRUPOS_DE_FRASES.values() for f in fs}
    acertos.update(me_ajuda=2, estou_com_dor=7)
    r = A.descricao_por_frase(_matriz(acertos))
    assert r["por_grupo_de_frases"]["executada"] is True
    g = r["personalizado"]["acerto_por_grupo_de_frases"]
    assert g["instrumental"] == {"acerto": pytest.approx((0.2 + 0.7 + 1.0) / 3), "frases": 3}
    assert g["pessoal"] == {"acerto": 1.0, "frases": 3}
    assert r["personalizado"]["acerto_por_frase"]["me_ajuda"] == pytest.approx(0.2)


def test_frase_ausente_fica_fora_da_media_do_grupo():
    acertos = {f: 5 for fs in A.GRUPOS_DE_FRASES.values() for f in fs if f != "vem_aqui"}
    g = A.descricao_por_frase(_matriz(acertos))["personalizado"]["acerto_por_grupo_de_frases"]
    assert g["interacional"] == {"acerto": 0.5, "frases": 2}


def test_rotulos_sinteticos_deixam_o_grupo_nao_executado():
    r = A.descricao_por_frase(_matriz({"a": 3, "b": 4}))
    assert r["por_grupo_de_frases"]["executada"] is False
    assert r["personalizado"]["acerto_por_grupo_de_frases"] is None
    assert r["personalizado"]["acerto_por_frase"]["a"] == pytest.approx(0.3)
