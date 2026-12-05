"""O `motivo` das gravações reprovadas ou recusadas na ingestão não vai ao resultado.

O motivo do registro da ingestão leva nome de arquivo, caminho da pasta baixada
do Drive e texto livre; copiado para `results/`, anularia a máscara do nome. A
ingestão grava os nomes das travas (rótulos fixos) e só eles saem; o motivo
completo fica no registro. O primeiro teste usa o caminho real da ingestão, não
um motivo escrito à mão. Áudio sintético, caminhos temporários, ENG###.
"""
import json

import scripts.ingerir_do_drive as ingestao
from src import avaliacao_estudo as A

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive, config, drive  # noqa: F401


def test_caminho_real_motivo_sai_so_com_travas(config, drive):
    pasta, _silenciosa, _errada = drive
    ingestao.ingerir(config, str(pasta), aplicar=True)

    registro = [json.loads(l) for l in
                ingestao.caminho_do_registro(config).read_text(encoding="utf-8").splitlines()
                if l.strip()]
    fora_do_banco = [l for l in registro if l["destino"] in ("reprovada", "recusada")]
    assert fora_do_banco and all(l.get("travas") for l in fora_do_banco)

    fora = A._reprovadas_na_ingestao(config, "ENG001")
    assert fora
    texto = json.dumps(fora, ensure_ascii=False)
    assert str(pasta) not in texto
    assert "/Users/" not in texto and "sessao_" not in texto
    for item in fora:
        for trava in item["motivo"].split("; "):
            assert trava in A._TRAVAS_DA_INGESTAO


def test_motivo_livre_nunca_sai_e_trava_desconhecida_e_mascarada(config):
    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    linhas = [
        {"arquivo": "ENG001_s1_a_r01.wav", "pessoa": "ENG001", "sessao": 1,
         "rotulo": "a", "conjunto": "treino", "destino": "reprovada", "classe": 1,
         "motivo": "audio da classe 1: /Users/Fulana/Downloads/drive/quarto da vó"},
        {"arquivo": "ENG001_s1_a_r02.wav", "pessoa": "ENG001", "sessao": 1,
         "rotulo": "a", "conjunto": "treino", "destino": "recusada",
         "motivo": "texto livre", "travas": ["Fulana disse"]},
    ]
    caminho.write_text("".join(json.dumps(l) + "\n" for l in linhas), encoding="utf-8")
    fora = A._reprovadas_na_ingestao(config, "ENG001")
    texto = json.dumps(fora, ensure_ascii=False)
    assert "Fulana" not in texto and "quarto" not in texto and "texto livre" not in texto
    assert [f["motivo"] for f in fora] == ["[motivo só no registro da ingestão]",
                                           "[trava desconhecida]"]
