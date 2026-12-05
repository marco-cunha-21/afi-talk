"""Campo 23, item 8: o Personalizado contra o Entre-pessoas completo sai com o ganho médio e o
intervalo de 95 % com o maior dos dois erros-padrão, sem valor p, com qualquer número de
participantes. Sintético."""
import csv
import subprocess
import sys

import pytest
from scipy import stats

from apoio_do_programa import RAIZ, carregar

A = carregar("analise_do_estudo")


@pytest.fixture(scope="module")
def dados(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("n8")
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(pasta), "--cenario", "n12"], check=True, capture_output=True)
    with open(pasta / "acertos.csv", encoding="utf-8", newline="") as f:
        linhas = list(csv.DictReader(f))
    # a fronteira é de contagem: oito participantes com as três condições, de qualquer grupo
    pessoas = sorted({l["pessoa"] for l in linhas if l["condicao"] == "entre_pessoas"})
    assert len(pessoas) >= 8
    pessoas = pessoas[:8]
    lp = A.linhas_do_personalizado_da_1a(linhas, pessoas, A.CHAVES)
    saida = []
    for k in pessoas:
        for i, l in enumerate(x for x in lp if x["pessoa"] != k):
            saida.append({"pessoa": l["pessoa"], "versao": "completo", "sem": k, "sorteio": 0,
                          "frase": l["frase"], "sessao": l["sessao"],
                          "gravacao": l["gravacao"], "acerto": (i + len(k)) % 2})
    with open(pasta / A.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(saida[0]))
        w.writeheader()
        w.writerows(saida)
    return pasta, linhas, pessoas


def test_sem_valor_p_com_oito_e_com_sete_e_intervalo_de_95_pelo_maior_erro_padrao(dados):
    pasta, linhas, pessoas = dados
    for quem in (pessoas, pessoas[:7]):
        r = A.entre_pessoas_completo_exploratorio(quem, linhas, A.CHAVES, str(pasta))
        assert r["motivo"] == "", r["motivo"]
        assert not any(k == "p" or k.startswith("p_") or k.startswith("t_") for k in r)
        assert "intervalo" not in r and r["intervalo_95"]["nivel"] == 0.95
        ep = max(r["erro_padrao_nadeau_bengio"], r["erro_padrao_jackknife"])
        assert r["erro_padrao_usado"] == pytest.approx(ep)
        q = stats.t.ppf(0.975, len(quem) - 1)
        assert r["intervalo_95"]["limites"] == pytest.approx(
            [r["ganho_medio"] - q * ep, r["ganho_medio"] + q * ep])
