"""Largura zero com tolerância numérica e participante sem índice fora só da H2.

- Largura zero: a largura zero do intervalo `delta_var_entre` é detectada com tolerância
  numérica, não por igualdade exata de ponto flutuante. Doze frases todas com diferença 1/6, de
  composições diferentes, dão um intervalo de largura ~6e-17 que, sem tolerância, escaparia da
  troca pela reamostragem dupla e contaria como "ganho demonstrado".
- Participante sem índice: pré-registro, campo 22 ("Participante sem índice fica fora só das
  análises que usam o índice"). Ele sai só da H2, com motivo no JSON, em vez de abortar a
  análise inteira. Abaixo do mínimo de frases com índice (`h2_minimo_de_frases_com_indice`)
  a pessoa sai da H2; no mínimo ou acima, fica com as frases que têm índice.

Dados sintéticos (gerador `scripts/gerar_dados_sinteticos.py`, cenário `n12`, e intervalos montados
à mão): validam engenharia, não dizem nada sobre AFI.
"""
import csv
import json
import os
import subprocess
import sys

import pytest

from analise import analise_do_estudo as A

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GERADOR = os.path.join(RAIZ, "scripts", "gerar_dados_sinteticos.py")
ANALISE = os.path.join(RAIZ, "analise", "analise_do_estudo.py")


# participante sem índice sai só da H2 (linha de comando real)

@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """CSV sintético `n12` (6 AFI + 6 típicos), semente fixa, e a análise dele."""
    d = tmp_path_factory.mktemp("rep5_04_base")
    r = subprocess.run([sys.executable, GERADOR, str(d), "--cenario", "n12",
                        "--semente", "1"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 0, r.stderr[-500:]
    saida = _rodar(d, d / "r.json")
    return d, saida


def _rodar(dados, destino):
    env = dict(os.environ, PYTHONPATH=RAIZ)
    r = subprocess.run([sys.executable, ANALISE, str(dados), str(destino),
                        "--modo", "em_verificacao"],
                       capture_output=True, text=True, timeout=600, env=env)
    assert r.returncode == 0, (
        "a análise abortou (código {}): {}".format(r.returncode, r.stderr[-800:]))
    assert os.path.exists(destino), "a análise não gravou o JSON"
    with open(destino, encoding="utf-8") as f:
        return json.load(f)


def _copiar_com_indice(origem, destino, pessoa, frases_com_indice):
    """Copia o acertos.csv deixando `pessoa` com índice só em
    `frases_com_indice` das suas frases com índice (0 = sem índice nenhum)."""
    os.makedirs(destino, exist_ok=True)
    with open(os.path.join(origem, "acertos.csv"), encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        colunas = leitor.fieldnames
        linhas = list(leitor)
    frases = sorted({l["frase"] for l in linhas
                     if l["pessoa"] == pessoa and l["sti"].strip()})
    manter = set(frases[:frases_com_indice])
    for l in linhas:
        if l["pessoa"] == pessoa and l["frase"] not in manter:
            l["sti"] = ""
    with open(os.path.join(destino, "acertos.csv"), "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, colunas)
        w.writeheader()
        w.writerows(linhas)
    return len(frases)


def _pessoa_afi(saida):
    return saida["grupo_confirmatorio"]["participantes"][0]


def test_sem_indice_nenhum_sai_so_da_h2_e_a_h1_roda_com_ele(base, tmp_path):
    origem, saida_base = base
    pessoa = _pessoa_afi(saida_base)
    _copiar_com_indice(origem, tmp_path / "dados", pessoa, 0)
    s = _rodar(tmp_path / "dados", tmp_path / "r.json")

    # fora só da H2, com o motivo em PT-BR
    motivo = s["h2"]["fora_da_h2"][pessoa]
    assert "fora só da H2" in motivo and "H1" in motivo and "0 de 8" in motivo
    assert list(s["h2"]["fora_da_h2"]) == [pessoa]
    assert pessoa not in s["h2"]["cobertura_da_h2"]["celulas_por_pessoa"]
    assert s["h2"]["entre_participantes"]["n"] == saida_base["h2"]["entre_participantes"]["n"] - 1
    # a H1 roda com ele, e sai idêntica à do banco completo (ela não usa o índice)
    assert pessoa in s["grupo_confirmatorio"]["participantes"]
    assert s["h1a"] == saida_base["h1a"]
    assert s["por_participante"][pessoa] == saida_base["por_participante"][pessoa]
    assert saida_base["h2"]["fora_da_h2"] == {}


def test_indice_parcial_abaixo_do_minimo_sai_so_da_h2(base, tmp_path):
    """Índice faltando onde deveria haver: índice em 3 das 8 frases, abaixo do mínimo de 4
    (pré-registro, campo 22); sem o filtro, a H2 usaria as 3 células que sobraram."""
    origem, saida_base = base
    pessoa = _pessoa_afi(saida_base)
    assert A.CHAVES["h2_minimo_de_frases_com_indice"] == 4
    n_bloco = _copiar_com_indice(origem, tmp_path / "dados", pessoa, 3)
    assert n_bloco == A.CHAVES["frases_de_consistencia"] == 8
    s = _rodar(tmp_path / "dados", tmp_path / "r.json")
    motivo = s["h2"]["fora_da_h2"][pessoa]
    assert "3 de 8" in motivo and "faltou onde deveria haver" in motivo
    assert pessoa not in s["h2"]["cobertura_da_h2"]["celulas_por_pessoa"], (
        "o participante abaixo do mínimo continuou na H2 com as células parciais")
    assert s["h1a"] == saida_base["h1a"]


def test_indice_a_mais_continua_parando():
    """O excesso é circularidade (índice de gravação que não é de consistência)
    e continua abortando; tirar só da H2 vale para a falta, não para o excesso."""
    linhas = [{"pessoa": "ENG001", "frase": "f{:02d}".format(f), "sti": 10.0}
              for f in range(10)]
    with pytest.raises(SystemExit) as e:
        A._exigir_indice_nas_frases_de_consistencia(linhas, dict(A.CHAVES))
    assert "circularidade" in str(e.value)
