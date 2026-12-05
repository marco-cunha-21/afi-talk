"""Conferência técnica por sessão: conta, por código e sessão, o que entrou no
banco e o que a classe 1 reprovou, e marca orientar quando a classe
1 chega ao limite. Registro sintético, sem áudio.
"""
import json
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "scripts"))

import conferencia_tecnica as ct   # noqa: E402


def _linha(pessoa, sessao, destino, classe=None, sha="a", arquivo="x.wav", **extra):
    return dict(pessoa=pessoa, sessao=sessao, destino=destino, classe=classe,
                sha256_audio=sha, arquivo=arquivo, **extra)


def test_conta_e_marca_orientar_no_limite():
    linhas = ([_linha("P001", 1, "ingerida", sha=str(i), arquivo=f"{i}.wav") for i in range(46)]
              + [_linha("P001", 1, "reprovada", classe=1, sha="r1", arquivo="r1.wav"),
                 _linha("P001", 1, "reprovada", classe=1, sha="r2", arquivo="r2.wav"),
                 _linha("P002", 1, "reprovada", classe=1, sha="q", arquivo="q.wav"),
                 _linha("P002", 1, "recusada", sha="z", arquivo="z.wav")])
    esperado = {"P001": {1: 48, 2: 48}, "P002": {1: 48}}
    r = ct.conferir(linhas, esperado, limite=2)
    assert r == [
        {"pessoa": "P001", "sessao": 1, "esperadas": 48, "entraram": 46, "classe_1": 2,
         "outras_travas": 0, "orientar": True},
        {"pessoa": "P002", "sessao": 1, "esperadas": 48, "entraram": 0, "classe_1": 1,
         "outras_travas": 1, "orientar": False},
    ]
    # com limite 3, a mesma sessão não dispara
    assert not any(x["orientar"] for x in ct.conferir(linhas, esperado, limite=3))


def test_limite_e_positivo_e_a_linha_de_comando_usa_o_registrado():
    with pytest.raises(ValueError):
        ct.conferir([], {}, limite=0)
    # campo 11: "two or more"; a linha de comando não deixa o valor a cargo de quem roda
    assert ct.argumentos([]).limite == 2
    assert ct.argumentos(["--limite", "2"]).limite == 2
    for outro in ("1", "3"):
        with pytest.raises(SystemExit):
            ct.argumentos(["--limite", outro])


def test_vale_a_ultima_linha_de_cada_arquivo_e_ignora_registros_de_tomada(tmp_path):
    caminho = tmp_path / "ingestao_do_drive.jsonl"
    linhas = [
        _linha("P001", 1, "reprovada", classe=1, sha="s", arquivo="a.wav"),
        _linha("P001", 1, "ingerida", sha="s", arquivo="a.wav"),       # reingerida: entrou
        {"arquivo": "a.tomada_nao_guardada_1.json", "tipo": "registro_de_tomada",
         "pessoa": "P001", "sessao": 1, "destino": "registro_ingerido"},
    ]
    caminho.write_text("\n".join(json.dumps(l) for l in linhas) + "\n", encoding="utf-8")
    ultimas = ct._ultimas_linhas(caminho)
    r = ct.conferir(ultimas, {"P001": {1: 48}}, limite=1)
    assert r == [{"pessoa": "P001", "sessao": 1, "esperadas": 48, "entraram": 1,
                  "classe_1": 0, "outras_travas": 0, "orientar": False}]


def test_saida_nao_leva_nome_de_arquivo_nem_motivo():
    linhas = [_linha("P001", 1, "reprovada", classe=1, arquivo="P001_s1_me_ajuda_r01.wav",
                     motivo="audio da classe 1: saturacao em P001_s1_me_ajuda_r01.wav")]
    texto = json.dumps(ct.conferir(linhas, {"P001": {1: 48}}, limite=1))
    assert "me_ajuda" not in texto and "saturacao" not in texto and ".wav" not in texto
