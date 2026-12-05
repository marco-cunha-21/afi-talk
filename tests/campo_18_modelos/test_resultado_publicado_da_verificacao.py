"""O resultado publicado da verificação da regra dos dois métodos (campo 18; Protocolo, seção 8),
`simulacoes/verificacao_dois_metodos/verificacao.json`, e a chave `h1b_verificacao_dos_dois_metodos`
de `analise/chaves.json` ficam presos ao código: a chave vale "aprovada" só se o resultado
publicado aprovou a regra com os parâmetros registrados, e a identidade gravada nele (o SHA-256 de
cada arquivo carregado ou lido e o dos valores lidos do config.yaml) é a que esta versão imprime.
Mudou um arquivo da identidade, este teste falha até a verificação ser refeita e publicada (campo
18: "If any of these functions changes before the freeze, the verification is redone"). As
versões das bibliotecas, que entram na identidade, são conferidas à parte contra
requirements.lock."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
PUBLICADO = RAIZ / "simulacoes" / "verificacao_dois_metodos" / "verificacao.json"
VERSOES = "versões (python, numpy, scipy, scikit-learn)"


def _publicado():
    return json.loads(PUBLICADO.read_text(encoding="utf-8"))


def _chave():
    return json.loads((RAIZ / "analise" / "chaves.json").read_text(encoding="utf-8"))[
        "h1b_verificacao_dos_dois_metodos"]


def test_a_chave_segue_o_resultado_publicado():
    r = _publicado()
    assert r["parcial"] is False and r["completa_como_registrada"] is True
    assert r["criterio"] == "taxa_observada_5" and len(r["celulas"]) == 24
    assert all(c["replicas"] == 2000 and c["piloto"] == 2000 for c in r["celulas"])
    reprova = any(c["rejeicoes_a_4pct"] / c["replicas"] > 0.05 for c in r["celulas"])
    assert r["resultado"] == ("reprovada" if reprova else "aprovada")
    if _chave() == "aprovada":
        assert r["resultado"] == "aprovada"
    else:
        assert _chave() == "pendente" or _chave().startswith("reprovada:")


def test_a_identidade_publicada_e_a_desta_versao():
    """Os arquivos e os valores do config.yaml da identidade gravada no resultado são os desta
    versão (a verificação imprime a sua com `--identidade`)."""
    saida = subprocess.run([sys.executable, "-B", str(RAIZ / "scripts" /
                                                      "verificar_regra_dois_metodos.py"),
                            "-", "--identidade"], capture_output=True, text=True, timeout=900,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert saida.returncode == 0, saida.stderr[-1000:]
    agora = json.loads(saida.stdout)
    gravada = _publicado()["sha256"]
    sem_versoes = {k: v for k, v in gravada.items() if k != VERSOES}
    assert {k: v for k, v in agora.items() if k != VERSOES} == sem_versoes, (
        "a identidade mudou desde a verificação publicada: refaça-a (docs/reproduce.md, seção 3)")


def test_as_versoes_da_identidade_sao_as_do_lock():
    python, numpy, scipy, sklearn = (v.strip() for v in _publicado()["sha256"][VERSOES].split(","))
    lock = (RAIZ / "requirements.lock").read_text(encoding="utf-8")
    for pacote, versao in (("numpy", numpy), ("scipy", scipy), ("scikit-learn", sklearn)):
        assert re.search(r"(?m)^{}=={}$".format(re.escape(pacote), re.escape(versao)), lock), pacote
    assert python.startswith("3.12.")
