"""Campo 23, item 1 (acerto absoluto) e a marca de sinais opostos entre sessões.

O que cada teste pina:
  · item 1: a UAR de cada participante em cada sistema, no total, por sessão de teste (5 e 6)
    e por subconjunto (as frases do bloco de consistência e as demais), com o acaso ao lado;
    o número de participantes com UAR de 95 % ou mais em cada sistema;
  · ganho P − G com sinais opostos entre as sessões é só marca; não altera o veredito.

Dados sintéticos: validam engenharia, não dizem nada sobre AFI.
"""
import csv
import json
import pathlib
import sys

import pytest

from analise import analise_do_estudo as an

RAIZ = pathlib.Path(__file__).resolve().parents[2]
FRASES = ["f{:02d}".format(i) for i in range(1, 13)]
PRATICADAS = FRASES[:8]


def _linhas(acerto_de, pessoa="P001"):
    """12 frases × sessões 5 e 6 × 3 repetições × 3 condições, STI só nas 8 primeiras."""
    linhas = []
    for f in FRASES:
        for s in (5, 6):
            for r in range(3):
                for cond in ("personalizado", "entre_pessoas", "generico"):
                    linhas.append({
                        "pessoa": pessoa, "grupo": "afi", "sessao": s, "frase": f,
                        "condicao": cond, "acerto": acerto_de(cond, f, s, r),
                        "predito": f, "sti": 10.0 if f in PRATICADAS else None,
                        "gravacao": "{}_{}_{}".format(f, s, r)})
    return linhas


def _item_1(linhas, tmp_path, pessoas=("P001",)):
    grupos = {p: "afi" for p in pessoas}
    return an.acerto_absoluto(linhas, str(tmp_path), list(pessoas), grupos, an.CHAVES,
                              {"executada": False})


# item 1: UAR por sessão e por subconjunto

def test_uar_por_subconjunto_separa_praticadas_das_demais(tmp_path):
    linhas = _linhas(lambda c, f, s, r: int(c == "personalizado" and f in PRATICADAS))
    r = _item_1(linhas, tmp_path)
    p = r["por_participante"]["P001"]
    assert p["frases_praticadas"] == PRATICADAS
    sub = p["uar"]["personalizado"]["por_subconjunto"]
    assert sub["praticadas"] == {"uar": 1.0, "n": 48}
    assert sub["nao_praticadas"] == {"uar": 0.0, "n": 24}
    assert p["uar"]["personalizado"]["uar"] == pytest.approx(8 / 12)
    assert p["uar"]["generico"]["por_subconjunto"]["praticadas"]["uar"] == 0.0
    assert r["acaso"] == pytest.approx(1 / 12)


def test_uar_por_sessao_de_teste(tmp_path):
    linhas = _linhas(lambda c, f, s, r: int(c == "generico" and s == 5))
    p = _item_1(linhas, tmp_path)["por_participante"]["P001"]
    assert p["uar"]["generico"]["por_sessao"] == {"5": {"uar": 1.0, "n": 36},
                                                   "6": {"uar": 0.0, "n": 36}}
    assert p["uar"]["personalizado"]["por_sessao"]["5"]["uar"] == 0.0
    assert p["uar"]["entre_pessoas_completo"]["uar"] == 0.0


def test_usa_so_linhas_que_sao_gravacao(tmp_path):
    """A linha de ausência não é tentativa: a gravação sai das três condições."""
    linhas = _linhas(lambda c, f, s, r: 1)
    assert linhas[2]["condicao"] == "generico" and linhas[2]["gravacao"] == "f01_5_0"
    for l in linhas:
        l["causa"] = "acertou"
    linhas[2] = dict(linhas[2], causa="gravacao_ausente", acerto=0)
    an._normalizar_causa(linhas, True)
    p = _item_1(linhas, tmp_path)["por_participante"]["P001"]
    assert p["uar"]["personalizado"]["por_sessao"]["5"] == {"uar": 1.0, "n": 35}
    assert p["uar"]["generico"]["por_sessao"]["5"] == {"uar": 1.0, "n": 35}


def test_conta_quem_tem_uar_de_95_ou_mais_em_cada_sistema(tmp_path):
    """P001 acerta tudo (1,0); P002 erra 3 das 72 (69/72 = 0,958); P003 erra 4 (68/72 = 0,944).
    O Genérico acerta tudo nos três."""
    erros = {"P001": 0, "P002": 3, "P003": 4}
    linhas = []
    for p, n in erros.items():
        linhas += _linhas(lambda c, f, s, r, n=n: int(
            c != "personalizado" or not (f in FRASES[:n] and s == 5 and r == 0)), pessoa=p)
    r = _item_1(linhas, tmp_path, tuple(erros))
    uar = {p: r["por_participante"][p]["uar"]["personalizado"]["uar"] for p in erros}
    assert uar == pytest.approx({"P001": 1.0, "P002": 69 / 72, "P003": 68 / 72})
    alta = r["uar_de_95_ou_mais"]["por_grupo"]["afi"]
    assert alta["personalizado"] == {"com_uar": 3, "com_uar_de_95_ou_mais": 2,
                                     "participantes": ["P001", "P002"], "fora_da_uar": 0}
    assert r["fora_da_uar"] == {}
    assert alta["generico"]["com_uar_de_95_ou_mais"] == 3
    assert r["uar_de_95_ou_mais"]["limiar"] == 0.95
    # sem os arquivos, os demais sistemas saem com o motivo, sem número
    assert "escolha_forcada_soma" in r["sistemas_sem_resultado"]
    assert "item_15" in r["sistemas_sem_resultado"]


# sinais opostos do ganho entre sessões

def _pp_da_sessao(g5, g6):
    """Personalizado acerta tudo; o Genérico tem UAR 1−g5 na sessão 5 e 1−g6 na 6."""
    def acerto(c, f, s, r):
        if c != "generico":
            return 1
        ganho = g5 if s == 5 else g6
        # ganho 1 → Genérico erra tudo; 0 → acerta tudo; −1 impossível aqui
        return int(ganho == 0)
    return an.por_participante(_linhas(acerto), ["P001"], an.CHAVES)["P001"]


def test_sinais_opostos_marca_e_zero_nao_conta():
    # sessão 5 com ganho +1, sessão 6 com ganho −1 (Personalizado erra tudo na 6)
    def acerto(c, f, s, r):
        if s == 5:
            return int(c != "generico")
        return int(c == "generico")
    pp = an.por_participante(_linhas(acerto), ["P001"], an.CHAVES)["P001"]
    assert pp["ganho_contra_o_generico_por_sessao"] == {"5": 1.0, "6": -1.0}
    assert pp["sessoes_divergem_em_sinal"] is True
    pp0 = _pp_da_sessao(1, 0)
    assert pp0["ganho_contra_o_generico_por_sessao"] == {"5": 1.0, "6": 0.0}
    assert pp0["sessoes_divergem_em_sinal"] is False
    s = an.sinais_opostos_entre_sessoes({"P001": pp, "P002": pp0})
    assert s["participantes"] == ["P001"] and s["n_marcados"] == 1
    assert s["n_com_duas_sessoes"] == 2


# item 1 e sinais opostos na saída da análise (main)

def test_main_publica_o_item_1_e_os_sinais_opostos(tmp_path, monkeypatch):
    linhas = []
    for p in ("P001", "P002", "P003"):
        linhas += [dict(l, pessoa=p) for l in _linhas(
            lambda c, f, s, r: int(c == "personalizado" or r == 0))]
    with open(tmp_path / "acertos.csv", "w", encoding="utf-8", newline="") as arq:
        w = csv.DictWriter(arq, fieldnames=list(linhas[0]))
        w.writeheader()
        for l in linhas:
            w.writerow(dict(l, sti="" if l["sti"] is None else l["sti"]))
    saida = tmp_path / "saida.json"
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path), str(saida),
                                      "--modo", "em_verificacao"])
    assert an.main() == 0
    res = json.loads(saida.read_text(encoding="utf-8"))
    assert set(res["acerto_absoluto"]["por_participante"]) == {"P001", "P002", "P003"}
    assert res["acerto_absoluto"]["fonte"] == "pré-registro, campo 23, item 1"
    assert res["sinais_opostos_entre_sessoes"]["n_marcados"] == 0
    assert "descritivos_exploratorios" not in res
    assert res["procedencia"]["hash_das_chaves"] == an.chaves_congeladas()[1]


def test_uar_de_95_no_limite_conta(tmp_path):
    """19 acertos em 20 gravações de uma frase: UAR 0,95, que conta como "95 % ou mais"."""
    linhas = [{"pessoa": "P001", "grupo": "afi", "sessao": 5 + r % 2, "frase": "f01",
               "condicao": c, "acerto": int(c != "personalizado" or r != 0), "predito": "f01",
               "sti": None, "gravacao": "f01_{}".format(r)}
              for r in range(20) for c in ("personalizado", "entre_pessoas", "generico")]
    r = _item_1(linhas, tmp_path)
    assert r["por_participante"]["P001"]["uar"]["personalizado"]["uar"] == pytest.approx(0.95)
    alta = r["uar_de_95_ou_mais"]["por_grupo"]["afi"]["personalizado"]
    assert alta["com_uar_de_95_ou_mais"] == 1
