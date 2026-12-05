"""Campo 22: falha do Genérico em todas as gravações de teste tira o participante da hipótese 1.

"If the Generic system fails on all test recordings of a participant, it is unavailable for that
participant, who ceases to be eligible for Hypothesis 1 and remains in the other analyses, with
the reason stated." Dois caminhos levam a isso no `acertos.csv`: o participante sem linhas do
Genérico (o que o exportador grava) e o participante com todas as linhas do Genérico em
`falha_tecnica`. Nos dois, ele sai da 1a (e, por ela, da 1b e da 1c), com o motivo, e as falhas
não contam como erro. Falha em parte das gravações continua contando como erro.

Regra irmã: falha de qualquer versão da nota da escolha forçada em todas as gravações tira o
participante só da 1c.

Dados sintéticos: validam engenharia, não dizem nada sobre AFI.
"""
import csv
import json
import os
import subprocess
import sys

import numpy as np

from apoio_do_programa import RAIZ, carregar

A = carregar("analise_do_estudo")

FRASES = ["f%02d" % i for i in range(1, 13)]
PESSOAS = ["P1", "P2", "P3", "P4"]


def _linhas(falha_do_p3="tudo", sem_generico_do_p4=False):
    """Quatro participantes, 12 frases, sessões 5 e 6, três repetições. O Personalizado acerta
    as duas últimas repetições e o Genérico só a primeira. O Genérico de P3 falha em todas as
    gravações (`tudo`), em todas menos uma (`menos_uma`) ou em nenhuma (`nada`)."""
    L = []
    primeira = True
    for p in PESSOAS:
        for f in FRASES:
            for s in (5, 6):
                for r in range(3):
                    for c in ("personalizado", "entre_pessoas", "generico"):
                        if c == "generico" and p == "P4" and sem_generico_do_p4:
                            continue
                        falha = (c == "generico" and p == "P3" and falha_do_p3 != "nada")
                        if falha and falha_do_p3 == "menos_uma" and primeira:
                            falha, primeira = False, False
                        ac = 0 if falha else ((1 if c == "personalizado" else 0) if r else 1)
                        L.append(dict(pessoa=p, grupo="afi", sessao=s, frase=f, condicao=c,
                                      acerto=ac, predito="" if falha else f, sti=None,
                                      causa="falha_tecnica" if falha else (
                                          "acertou" if ac else "predicao_errada"),
                                      gravacao="{}_{}_{}_{}".format(p, f, s, r)))
    return L


def _h1a(linhas):
    ch = dict(A.CHAVES)
    pp = A.por_participante(linhas, PESSOAS, ch)
    return pp, A.teste_da_h1a(pp, ch)


def test_generico_todo_em_falha_tecnica_tira_da_1a_com_o_motivo():
    pp, h = _h1a(_linhas("tudo"))
    assert h["participantes_usados"] == ["P1", "P2", "P4"]
    motivo = h["fora_e_por_que"]["P3"]
    assert "falha do programa em todas as 72 gravações" in motivo
    assert "deixa de ser elegível para a hipótese 1" in motivo
    assert "continua nas outras análises" in motivo
    assert "P3" not in h["ganho_por_participante"]
    d = pp["P3"]
    assert d["generico_falhou_em_todas_as_gravacoes"] == 72
    # as falhas não viram erro: sem UAR do Genérico, sem ganho, sem ganho por sessão
    assert not np.isfinite(d["uar"]["generico"])
    assert not np.isfinite(d["ganho_contra_o_generico"])
    assert all(v is None for v in d["ganho_contra_o_generico_por_sessao"].values())
    assert d["personalizado_x_generico"]["falha_em_todas_as_gravacoes"] == 72
    # continua descrito: UAR do Personalizado pelos pares com o Entre-pessoas, falhas contadas
    assert np.isfinite(d["uar"]["personalizado"])
    assert "entre_pessoas" in d["origem_da_uar_personalizado"]
    assert d["causas"]["falha_tecnica"] == 72
    for p in ("P1", "P2", "P4"):
        assert pp[p]["generico_falhou_em_todas_as_gravacoes"] == 0


def test_sem_linhas_do_generico_tambem_sai_da_1a():
    _pp, h = _h1a(_linhas("nada", sem_generico_do_p4=True))
    assert h["participantes_usados"] == ["P1", "P2", "P3"]
    assert h["fora_e_por_que"]["P4"] == "sem resultado do Genérico (campos 20 e 22)"


def test_os_dois_caminhos_juntos():
    _pp, h = _h1a(_linhas("tudo", sem_generico_do_p4=True))
    assert h["participantes_usados"] == ["P1", "P2"]
    assert set(h["fora_e_por_que"]) == {"P3", "P4"}


def test_falha_em_todas_menos_uma_continua_contando_como_erro():
    pp, h = _h1a(_linhas("menos_uma"))
    assert h["participantes_usados"] == PESSOAS
    d = pp["P3"]
    assert d["generico_falhou_em_todas_as_gravacoes"] == 0
    # uma gravação do Genérico acertou (1 de 6 na frase f01) e as outras 71 são erro
    assert d["uar"]["generico"] == np.mean([1 / 6] + [0.0] * 11)
    assert h["ganho_por_participante"]["P3"] > h["ganho_por_participante"]["P1"]


def test_sem_a_coluna_causa_a_falha_nao_se_le():
    linhas = _linhas("tudo")
    for l in linhas:
        l.pop("causa")
    pp, h = _h1a(linhas)
    assert pp["P3"]["generico_falhou_em_todas_as_gravacoes"] == 0
    assert "P3" in h["participantes_usados"]


# De ponta a ponta, pela linha de comando ─────────────────────────────────────────────────

def _rodar(tmp_path, alvo_do_generico, alvo_da_escolha):
    d = tmp_path / "dados"
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(d), "--cenario", "homogeneo"], check=True, capture_output=True)
    with open(d / "acertos.csv", encoding="utf-8", newline="") as f:
        linhas = list(csv.DictReader(f))
    for l in linhas:
        if l["pessoa"] == alvo_do_generico and l["condicao"] == "generico" and (
                l["causa"] != "gravacao_ausente"):
            l.update(acerto="0", predito="", causa="falha_tecnica")
    with open(d / "acertos.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    # escolha forçada nas três versões, com o acerto do Genérico; a versão media_por_token de
    # `alvo_da_escolha` falha em todas as gravações
    ef = []
    for l in linhas:
        if l["condicao"] != "generico" or l["causa"] == "gravacao_ausente":
            continue
        for v in ("soma", "media_por_token", "calibrada_silencio"):
            falha = l["pessoa"] == alvo_da_escolha and v == "media_por_token"
            ef.append({"pessoa": l["pessoa"], "frase": l["frase"], "sessao": l["sessao"],
                       "gravacao": l["gravacao"], "versao": v,
                       "acerto": "0" if falha else str(int(float(l["acerto"]) == 1.0)),
                       "empate": "0", "falha": "1" if falha else "0"})
    with open(d / "escolha_forcada.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ef[0]))
        w.writeheader()
        w.writerows(ef)
    saida = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(RAIZ / "analise" / "analise_do_estudo.py"),
                        str(d), str(saida), "--modo", "em_verificacao"],
                       capture_output=True, text=True, timeout=900,
                       env=dict(os.environ, PYTHONPATH=str(RAIZ)))
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(saida.read_text(encoding="utf-8"))


def test_de_ponta_a_ponta_fora_da_h1_e_dentro_das_outras(tmp_path):
    j = _rodar(tmp_path, "P001", "P003")
    # Genérico todo em falha: fora da 1a, da 1b e da 1c (que recebem os elegíveis da 1a) e de
    # todas as sensibilidades da hipótese 1, com o motivo
    assert "P001" not in j["h1a"]["participantes_usados"]
    assert "P001" not in j["elegibilidade"]["elegiveis"]
    assert "falha do programa em todas as" in j["elegibilidade"]["fora"]["P001"]
    assert "P001" not in j["h1c"]["participantes_usados"]
    assert "P001" not in j["h1_registrada"]["partes"]["1a"]["ganho_por_participante"]
    assert "P001" not in json.dumps(j["sensibilidades_da_h1"]["partes"]["1a"])
    # continua nas outras análises: hipótese 2 e item 1 (sem a UAR do Genérico)
    assert "P001" in j["h2"]["entre_participantes"]["pares_por_participante"]
    assert "P001" in j["acerto_absoluto"]["por_participante"]
    assert "P001" in j["acerto_absoluto"]["fora_da_uar"]["generico"]["motivo_por_participante"]
    # regra irmã: a escolha forçada que falha em tudo numa versão tira P003 só da 1c
    assert "P003" in j["h1a"]["participantes_usados"]
    assert "P003" in j["elegibilidade"]["elegiveis"]
    assert "P003" not in j["h1c"]["participantes_usados"]
    assert "media_por_token" in j["h1c"]["fora_e_por_que"]["P003"]
    assert "P001" not in j["h1c"]["fora_e_por_que"]
