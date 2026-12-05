"""Identidade da gravação na ingestão e máscara dos campos da reprovada.

Identificar a gravação só pelo sha256 do áudio falha de dois modos:
(a) duas reprovadas diferentes com os mesmos bytes (duas silenciosas de mesma
duração) viram uma no resultado e no fluxo; (b) o mesmo áudio chegando com
outro rótulo, sessão ou conjunto vira 'ja_ingerida' sem aviso, e a gravação
some do fluxo (o teste poderia perder uma frase sem ninguém ver).

Sessão, rótulo e conjunto da reprovada não podem ir crus do sidecar para
`results/`: um rótulo livre pode conter um nome próprio.

Áudio sintético, caminhos temporários, ENG###.
"""
import json

import scripts.ingerir_do_drive as ingestao
from src import avaliacao_estudo as A, io_store

from tests.campo_11_coleta.test_ingestao_do_drive import _no_drive, config, drive  # noqa: F401


def _fluxo(config, fora):
    return A._fluxo_de_gravacoes(config, "ENG001", {
        "gravacoes_excluidas": [], "gravacoes_reprovadas_na_ingestao": fora})


def test_duas_silenciosas_iguais_continuam_duas(config, tmp_path):
    pasta = tmp_path / "drive_baixado"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=300)
    _no_drive(pasta, "ENG001", 1, "a", 2, "treino", "2026-10-01T13:01:00.000Z", silencio=True)
    _no_drive(pasta, "ENG001", 1, "b", 2, "treino", "2026-10-01T13:02:00.000Z", silencio=True)
    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)
    assert sorted(l["destino"] for l in linhas).count("reprovada") == 2

    fora = A._reprovadas_na_ingestao(config, "ENG001")
    assert sorted(f["arquivo"] for f in fora) == ["ENG001_s1_a_r02.wav",
                                                  "ENG001_s1_b_r02.wav"]
    por_rotulo = {c["rotulo"]: c for c in _fluxo(config, fora)}
    assert por_rotulo["a"]["recebidas"] == 2 and por_rotulo["a"]["excluidas_na_ingestao"] == 1
    assert por_rotulo["b"]["recebidas"] == 1 and por_rotulo["b"]["excluidas_na_ingestao"] == 1


def test_mesmo_audio_com_outro_rotulo_e_recusado_e_aparece(config, tmp_path):
    pasta = tmp_path / "drive_baixado"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=300)
    # os mesmos bytes, agora como a frase "b" no teste
    _no_drive(pasta, "ENG001", 2, "b", 1, "teste", "2026-10-03T13:00:00.000Z", freq=300)
    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)
    por = {l["arquivo"].rsplit("/", 1)[-1]: l for l in linhas}
    assert por["ENG001_s1_a_r01.wav"]["destino"] == "ingerida"
    conflito = por["ENG001_s2_b_r01.wav"]
    assert conflito["destino"] == "recusada"
    assert conflito["travas"] == ["mesmo áudio em outra posição"]
    assert len(io_store.listar_exemplos(config, "ENG001")) == 1

    fora = A._reprovadas_na_ingestao(config, "ENG001")
    assert [(f["arquivo"], f["motivo"]) for f in fora] == [
        ("ENG001_s2_b_r01.wav", "mesmo áudio em outra posição")]
    por_rotulo = {c["rotulo"]: c for c in _fluxo(config, fora)}
    assert por_rotulo["b"]["recebidas"] == 1 and por_rotulo["b"]["excluidas_na_ingestao"] == 1


def test_mesma_copia_por_outra_raiz_continua_ja_ingerida(config, drive):
    """Controle: a identificação por posição não pode transformar a reingestão
    legítima em recusa."""
    pasta, *_ = drive
    ingestao.ingerir(config, str(pasta), aplicar=True)
    linhas = ingestao.ingerir(config, str(pasta / "ENG001"), aplicar=True)
    assert not [l for l in linhas
                if "mesmo áudio em outra posição" in (l.get("travas") or [])]
    assert sum(l["destino"] == "ja_ingerida" for l in linhas) == 4


def test_mesma_posicao_com_nome_de_outra_repeticao_e_recusada(config, tmp_path):
    """Mesmo sha256, mesma posição, mas outro nome-base (r01 × r02): não é a mesma
    gravação vinda de outra raiz; é duplicata, e aparece."""
    pasta = tmp_path / "drive_baixado"
    _no_drive(pasta, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=300)
    _no_drive(pasta, "ENG001", 1, "a", 2, "treino", "2026-10-01T13:01:00.000Z", freq=300)
    linhas = ingestao.ingerir(config, str(pasta), aplicar=True)
    assert sorted(l["destino"] for l in linhas) == ["ingerida", "recusada"]


def test_posicao_crua_do_sidecar_nao_vai_ao_resultado(config):
    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    linhas = [
        {"arquivo": "ENG001_s1_a_r01.wav", "pessoa": "ENG001", "sessao": "Fulana de Tal",
         "rotulo": "Fulana", "conjunto": "casa da Fulana", "destino": "reprovada",
         "classe": 1, "sha256_audio": "1" * 64, "travas": ["áudio da classe 1"]},
        {"arquivo": "ENG001_s2_b_r01.wav", "pessoa": "ENG001", "sessao": "2",
         "rotulo": "b", "conjunto": "teste", "destino": "reprovada", "classe": 1,
         "sha256_audio": "2" * 64, "travas": ["áudio da classe 1"]},
        {"arquivo": "ENG001_s3_c_r01.wav", "pessoa": "ENG001", "sessao": True,
         "rotulo": 7, "conjunto": None, "destino": "reprovada", "classe": 1,
         "sha256_audio": "3" * 64, "travas": ["áudio da classe 1"]},
    ]
    caminho.write_text("".join(json.dumps(l) + "\n" for l in linhas), encoding="utf-8")
    fora = A._reprovadas_na_ingestao(config, "ENG001")
    assert "Fulana" not in json.dumps(fora, ensure_ascii=False)
    por = {f["arquivo"]: f for f in fora}
    fp = "[fora do padrão]"
    assert (por["ENG001_s1_a_r01.wav"]["sessao"], por["ENG001_s1_a_r01.wav"]["rotulo"],
            por["ENG001_s1_a_r01.wav"]["conjunto"]) == (fp, fp, fp)
    assert (por["ENG001_s2_b_r01.wav"]["sessao"], por["ENG001_s2_b_r01.wav"]["rotulo"],
            por["ENG001_s2_b_r01.wav"]["conjunto"]) == (2, "b", "teste")
    assert (por["ENG001_s3_c_r01.wav"]["sessao"], por["ENG001_s3_c_r01.wav"]["rotulo"],
            por["ENG001_s3_c_r01.wav"]["conjunto"]) == (fp, fp, fp)


def test_mesmo_nome_e_audio_com_outro_conjunto_por_outra_raiz_e_recusado(config, tmp_path):
    """Mesmo nome-base e mesmos bytes, mas o sidecar da outra cópia diz outro
    conjunto: é conflito de metadado, e aparece."""
    um = tmp_path / "drive_1"
    _no_drive(um, "ENG001", 1, "a", 1, "treino", "2026-10-01T13:00:00.000Z", freq=300)
    ingestao.ingerir(config, str(um), aplicar=True)
    outra = tmp_path / "drive_2"
    rel = _no_drive(outra / "copia", "ENG001", 1, "a", 1, "treino",
                    "2026-10-01T13:00:00.000Z", freq=300)
    sidecar = (outra / "copia" / rel).with_suffix(".json")
    dados = json.loads(sidecar.read_text(encoding="utf-8"))
    dados["conjunto"] = "consistencia"
    sidecar.write_text(json.dumps(dados), encoding="utf-8")
    [linha] = ingestao.ingerir(config, str(outra), aplicar=True)
    assert linha["destino"] == "recusada"
    assert linha["travas"] == ["mesmo áudio em outra posição"]
