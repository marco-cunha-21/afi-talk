"""Campo 23, item 14, e campo 16: em cada categoria sai só o número de participantes, sem média
nem mediana. Com os ganhos individuais publicados por código, uma média por categoria devolvia o
ganho de alguém por diferença entre tabelas (4 × 0,125 − 3 × 0,100 = 0,200) ou achava os códigos
por soma de subconjunto; sem média, nenhuma conta parte de um valor de ganho por categoria. O
local das sessões vem do registro das sessões. Categoria com menos de três participantes ou com
o grupo inteiro sai só com a marca, com a supressão complementar (casos de borda em
test_item_14_supressao_complementar.py). Dados sintéticos.
"""
import csv
import json

import pytest

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")

GANHOS = {"P%03d" % i: g for i, g in enumerate(
    [.10, .20, .05, .30, .15, .25, .00, .12, .18, .22], 1)}
GRUPOS = {p: "afi" for p in GANHOS}


def _numeros(objeto):
    """Todos os números de um bloco, em qualquer profundidade."""
    if isinstance(objeto, bool):
        return []
    if isinstance(objeto, (int, float)):
        return [objeto]
    if isinstance(objeto, dict):
        return [x for v in objeto.values() for x in _numeros(v)]
    if isinstance(objeto, list):
        return [x for v in objeto for x in _numeros(v)]
    return []


def _chaves(objeto):
    if isinstance(objeto, dict):
        return [k for k in objeto] + [c for v in objeto.values() for c in _chaves(v)]
    if isinstance(objeto, list):
        return [c for v in objeto for c in _chaves(v)]
    return []


def test_cada_categoria_sai_so_com_o_n():
    """Serviços S1 (5), S2 (4), S3 (1): S3 só com a marca, S2 (a menor das outras) também, S1
    com o n, e nenhum outro valor."""
    servico = {p: ("S1" if i < 5 else "S2" if i < 9 else "S3")
               for i, p in enumerate(sorted(GANHOS))}
    r = A._n_por_categoria(servico, sorted(GANHOS), GRUPOS)
    assert r == {"afi": {"S1": {"n": 5}, "S2": {"suprimida": True}, "S3": {"suprimida": True}}}


def test_tres_participantes_bastam_para_o_n():
    servico = {p: ("S1" if i < 3 else "S2" if i < 6 else "S3")
               for i, p in enumerate(sorted(GANHOS))}
    r = A._n_por_categoria(servico, sorted(GANHOS), GRUPOS)["afi"]
    assert r == {"S1": {"n": 3}, "S2": {"n": 3}, "S3": {"n": 4}}


def test_quem_nao_tem_categoria_nao_entra_e_os_grupos_ficam_separados():
    """Cada grupo conta só os seus; quem não tem categoria não entra no total do grupo, e a
    categoria com todos os que têm categoria no grupo sai só com a marca."""
    servico = {p: "S1" for p in sorted(GANHOS)[:8]}
    servico.update({p: "S2" for p in sorted(GANHOS)[:3]})
    grupos = dict(GRUPOS, **{p: "tipico" for p in sorted(GANHOS)[5:]})
    r = A._n_por_categoria(servico, sorted(GANHOS), grupos, {"S1", "S2"})
    assert r == {"afi": {"S1": {"suprimida": True},
                         "S2": {"suprimida": True}},
                 "tipico": {"S1": {"suprimida": True}, "S2": {"suprimida": True}}}


def test_o_bloco_nao_traz_media_nem_valor_de_ganho(tmp_path):
    """A conta por diferença (aparelho e local juntos devolvem um ganho por diferença) não tem de
    onde partir: os únicos números do bloco são os n das categorias e o mínimo por categoria."""
    with open(tmp_path / "servico_por_participante.csv", "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "servico"])
        w.writeheader()
        w.writerows({"pessoa": p, "servico": "S1" if i < 6 else "S2"}
                    for i, p in enumerate(sorted(GANHOS)))
    locais = {p: ("casa" if i < 4 else "consultorio") for i, p in enumerate(sorted(GANHOS))}
    _sessoes(tmp_path, [{"pessoa": p, "sessao": 1, "local": l} for p, l in locais.items()])
    r = A.servico_plataforma_e_local(str(tmp_path), sorted(GANHOS), GRUPOS)
    texto = json.dumps(r)
    chaves = set(_chaves(r))
    for proibida in ("media", "mediana", "ganho_contra_o_generico", "ganho_contra_o_igualado"):
        assert proibida not in chaves, proibida
    blocos = {k: r[k]["por_categoria"] for k in ("servico", "local_das_sessoes")}
    # serviço S1 6 e S2 4 com o n; local: casa_e_consultorio (0) suprimida, sem puxar outra;
    # casa 4 e consultorio 6 com o n
    assert sorted(_numeros(blocos)) == [4, 4, 6, 6]
    assert r["minimo_por_categoria"] == 3
    assert not [p for p in GANHOS if p in texto]


def _sessoes(pasta, linhas):
    with open(pasta / "sessoes_por_participante.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "sessao", "local"])
        w.writeheader()
        w.writerows(linhas)


def test_o_item_14_le_o_local_das_sessoes(tmp_path):
    locais = {p: ("casa" if i < 4 else "consultorio") for i, p in enumerate(sorted(GANHOS))}
    linhas = [{"pessoa": p, "sessao": s, "local": l} for p, l in locais.items() for s in (1, 2)]
    # P010 fez a sessão 2 em casa: muda de categoria
    linhas[-1]["local"] = "casa"
    _sessoes(tmp_path, linhas)
    r = A.servico_plataforma_e_local(str(tmp_path), sorted(GANHOS), GRUPOS)
    bloco = r["local_das_sessoes"]
    assert bloco["registrado"] is True
    cat = bloco["por_categoria"]["afi"]
    assert cat == {"casa": {"suprimida": True}, "consultorio": {"n": 5},
                   "casa_e_consultorio": {"suprimida": True}}
    texto = str(r)
    assert not [p for p in GANHOS if "'{}'".format(p) in texto]


def test_sem_o_registro_das_sessoes_o_local_nao_e_executado(tmp_path):
    r = A.servico_plataforma_e_local(str(tmp_path), sorted(GANHOS), GRUPOS)
    assert r["local_das_sessoes"]["registrado"] is False
    assert "sessoes_por_participante.csv" in r["local_das_sessoes"]["motivo"]


def test_local_fora_da_lista_recusa_sem_mostrar_o_valor(tmp_path):
    _sessoes(tmp_path, [{"pessoa": "P001", "sessao": 1, "local": "Rua X 123"}])
    with pytest.raises(SystemExit) as e:
        A.ler_local_por_participante(str(tmp_path))
    assert isinstance(e.value.code, str) and "fora da lista" in e.value.code
    assert "Rua" not in e.value.code


def test_local_fora_da_lista_sai_com_codigo_3_pela_linha_de_comando(tmp_path):
    """A recusa do arquivo da pesquisadora para a análise com código 3 e mensagem, sem traceback
    (docs/osf_map.md: as recusas saem com 3)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    from insumos_da_avaliacao import gravar_insumos
    raiz = Path(__file__).resolve().parents[2]
    dados = tmp_path / "dados"
    dados.mkdir()
    subprocess.run([sys.executable, str(raiz / "scripts" / "gerar_dados_sinteticos.py"),
                    str(dados), "--cenario", "homogeneo"], check=True, capture_output=True,
                   timeout=300)
    gravar_insumos(dados)
    _sessoes(dados, [{"pessoa": "P001", "sessao": 1, "local": "Rua X 123"}])
    r = subprocess.run([sys.executable, str(raiz / "analise" / "analise_do_estudo.py"),
                        str(dados), str(tmp_path / "r.json"), "--modo", "em_verificacao"],
                       capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=str(raiz)))
    assert r.returncode == 3, (r.returncode, r.stderr[-800:])
    assert "local fora da lista" in r.stderr and "Traceback" not in r.stderr
    assert "Rua" not in r.stderr + r.stdout
    assert not (tmp_path / "r.json").exists()
