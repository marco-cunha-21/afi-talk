"""Sidecar do Drive com JSON válido que não é objeto.

Um sidecar como `[]`, `"x"`, `null` ou `3` é JSON válido, mas não traz os campos
esperados; tratado como legível, o `dados.get("pessoa")` seguinte derrubaria a
ingestão da pasta inteira com AttributeError, sem dizer o arquivo. Ele reprova a
trava "sidecar legivel", como o sidecar ausente ou truncado: a gravação fica
fora do banco, com motivo no registro, e as gravações boas da pasta entram.

Áudio sintético, caminhos temporários, códigos ENG###.
"""
import json

import pytest

import scripts.ingerir_do_drive as ingestao
from src import avaliacao_estudo as A

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive, config  # noqa: F401  (fixture)

NAO_OBJETOS = ["[]", "[1, 2]", "\"x\"", "null", "3"]


@pytest.mark.parametrize("conteudo", NAO_OBJETOS)
def test_sidecar_json_que_nao_e_objeto_vira_trava(config, tmp_path, conteudo):
    pasta = tmp_path / "drive"
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z", freq=350)
    (pasta / "ENG001" / "sessao_1" / "ENG001_s1_b_r01.json").write_text(conteudo)
    [linha] = ingestao.ingerir(config, str(pasta), aplicar=False)
    assert linha["destino"] == "reprovada" and "sidecar legível" in linha["travas"]
    assert "sidecar legível" in A._TRAVAS_DA_INGESTAO


@pytest.mark.parametrize("conteudo", NAO_OBJETOS)
def test_sidecar_que_nao_e_objeto_nao_derruba_a_pasta_e_fica_no_registro(
        config, tmp_path, conteudo):
    """A gravação boa ao lado entra; a ruim vai ao registro com o motivo."""
    pasta = tmp_path / "drive"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z")
    _no_drive(pasta, "ENG001", 1, "b", 1, "treino", "2026-10-01T13:01:00.000Z", freq=350)
    (pasta / "ENG001" / "sessao_1" / "ENG001_s1_b_r01.json").write_text(conteudo)

    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)

    por = {l["arquivo"].rsplit("/", 1)[-1]: l for l in linhas}
    assert por["ENG001_s1_a_r01.wav"]["destino"] == "ingerida"
    assert por["ENG001_s1_b_r01.wav"]["destino"] == "reprovada"
    registro = [json.loads(t) for t in ingestao.caminho_do_registro(config)
                .read_text(encoding="utf-8").splitlines() if t.strip()]
    [ruim] = [l for l in registro if l["arquivo"].endswith("ENG001_s1_b_r01.wav")]
    assert "sidecar legível: não é objeto JSON" in ruim["motivo"]
