"""Campos 15, 18 e 22: a análise reconfere, contra o `avaliacao.json` e o registro dos sorteios,
o que a avaliação fez no Entre-pessoas igualado, e recusa o registro adulterado.

Lote sintético de P001 e P002 com P003 só doador. Cada caso altera uma coisa e acerta o
SHA-256 declarado, para a recusa vir da regra e não do hash:
- no jackknife, o participante deixado de fora doa (campo 18: "k neither donates recordings");
- rodada com células completadas por repetição (campo 15: "without replacement");
- bloco com mínimo por célula (campo 22: "even if it is zero").
"""
import csv
import hashlib
import json
import shutil

import pytest

from apoio_dos_dados_faltantes import SO_TREINO, linhas_da_analise, lote, montar
from apoio_do_programa import carregar

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

A = carregar("analise_do_estudo")
AVALIADOS = ["P001", "P002"]


@pytest.fixture(scope="module")
def saida_oficial(tmp_path_factory):
    config = montar(tmp_path_factory.mktemp("banco"), planos={"P003": SO_TREINO},
                    avaliados=AVALIADOS)
    linhas, pasta = linhas_da_analise(config, lote(config, AVALIADOS))
    return linhas, pasta


def _copia(saida_oficial, tmp_path):
    linhas, pasta = saida_oficial
    destino = tmp_path / "saida"
    shutil.copytree(pasta, destino)
    return linhas, destino


def _procedencia(linhas, pasta):
    r = A.h1b_na_analise(AVALIADOS, linhas, dict(A.CHAVES), str(pasta), modo="em_verificacao")
    return r["procedencia_dos_sorteios"]


def _avaliacao(pasta, mudar):
    caminho = pasta / "avaliacao.json"
    documento = json.loads(caminho.read_text(encoding="utf-8"))
    mudar(documento)
    caminho.write_text(json.dumps(documento), encoding="utf-8")


def _sorteios(pasta, mudar):
    caminho = pasta / A.ARQUIVO_DOS_SORTEIOS_DO_IGUALADO
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas, linhas = leitor.fieldnames, list(leitor)
    mudar(linhas)
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)
    sha = hashlib.sha256(caminho.read_bytes()).hexdigest()
    _avaliacao(pasta, lambda d: d["metadados"]["entre_pessoas_igualado"].update(
        sha256_dos_sorteios=sha))


def _bloco(documento, alvo):
    return next(r for r in documento["registros"]
                if r["participante"] == alvo)["entre_pessoas_igualado"]


def test_a_saida_oficial_passa_na_conferencia(saida_oficial):
    assert _procedencia(*saida_oficial)["conferida"] is True


def test_o_participante_deixado_de_fora_nao_doa_no_jackknife(saida_oficial, tmp_path):
    linhas, pasta = _copia(saida_oficial, tmp_path)

    def doa_quem_saiu(sorteios):
        linha = next(l for l in sorteios if l["pessoa"] == "P001" and l["sem"] == "P002"
                     and l["braco"] == "igualado")
        linha["doadora"] = "P002"
    _sorteios(pasta, doa_quem_saiu)
    r = _procedencia(linhas, pasta)
    assert r["conferida"] is False
    assert "a doadora P002 é o alvo ou o participante deixado de fora" in r["motivo"]


def test_rodada_com_celulas_completadas_por_repeticao_e_recusada(saida_oficial, tmp_path):
    linhas, pasta = _copia(saida_oficial, tmp_path)
    _avaliacao(pasta, lambda d: _bloco(d, "P001")["rodadas"][0].update(
        completadas=[{"frase": "grave", "sessao": 1}]))
    r = _procedencia(linhas, pasta)
    assert r["conferida"] is False and "completadas por repetição" in r["motivo"]


def test_bloco_com_minimo_por_celula_e_recusado(saida_oficial, tmp_path):
    linhas, pasta = _copia(saida_oficial, tmp_path)
    _avaliacao(pasta, lambda d: _bloco(d, "P002").update(minimo_por_celula=1))
    r = _procedencia(linhas, pasta)
    assert r["conferida"] is False and "mínimo por célula 1" in r["motivo"]
