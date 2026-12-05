"""Campo 23 (dezenove itens) e os pontos dos campos 17 a 20 que mudam o que a análise publica.

Numa análise inteira de dados sintéticos, pelo `main`:
  · nenhum bloco do campo 23 traz valor p ("No analysis in this list has a p value");
  · os blocos citam os itens pela numeração de dezenove (`fonte`), sem item 20 a 27;
  · as sensibilidades da hipótese 1 são os itens 2 a 7, em todas as partes;
  · a hipótese 2 tem três sensibilidades, na ordem do campo 20, sem rótulo de decisão a 5 %;
  · nada de Wilcoxon; a parte com veredito sai só com o intervalo de 92 %.

Dados sintéticos: validam engenharia, não dizem nada sobre AFI.
"""
import json
import re
import subprocess
import sys

import pytest

from apoio_do_programa import RAIZ, tem_valor_p

BLOCOS_DO_CAMPO_23 = ("acerto_absoluto", "entre_pessoas_completo_exploratorio",
                      "centragem_por_falante", "grupo_tipico", "curva_de_treino", "por_frase",
                      "servico_plataforma_e_local", "comparacoes_15_a_18",
                      "inteligibilidade_e_ganho", "ics_e_acerto")


@pytest.fixture(scope="module")
def resultado(tmp_path_factory):
    pasta = tmp_path_factory.mktemp("campo23")
    dados = pasta / "d"
    subprocess.run([sys.executable, str(RAIZ / "scripts" / "gerar_dados_sinteticos.py"),
                    str(dados), "--cenario", "n12"], check=True, capture_output=True)
    saida = pasta / "r.json"
    subprocess.run([sys.executable, str(RAIZ / "analise" / "analise_do_estudo.py"),
                    str(dados), str(saida), "--modo", "em_verificacao"],
                   check=True, capture_output=True)
    return json.loads(saida.read_text(encoding="utf-8"))


def test_nenhum_bloco_do_campo_23_traz_valor_p(resultado):
    for nome in BLOCOS_DO_CAMPO_23:
        assert nome in resultado, nome
        assert not tem_valor_p(resultado[nome]), nome


def test_os_blocos_citam_a_numeracao_de_dezenove_itens(resultado):
    texto = json.dumps({k: resultado[k] for k in BLOCOS_DO_CAMPO_23}, ensure_ascii=False)
    # "item N" e "itens N": a expressão antiga, `itens? `, só casava "itens"
    itens = {int(n) for n in re.findall(r"campo 23, ite(?:m|ns) (\d+)", texto)}
    assert itens and max(itens) <= 19, sorted(itens)
    assert {1, 8, 9, 10, 11, 12, 13, 14, 15, 19} <= itens, sorted(itens)
    assert resultado["ics_e_acerto"]["executado"] is True
    for antigo in ("exploratorias_22_a_27", "descritivos_exploratorios", "servico",
                   "local_da_sessao", "sistema_do_aparelho", "igualado_menos_generico"):
        assert antigo not in resultado, antigo
    assert resultado["acerto_absoluto"]["igualado_menos_generico"]["fonte"] == (
        "pré-registro, campo 23, item 1")
    assert set(resultado["comparacoes_15_a_18"]) >= {"15", "16", "17", "18"}


def test_sensibilidades_da_h1_sao_os_itens_2_a_7_em_todas_as_partes(resultado):
    partes = resultado["sensibilidades_da_h1"]["partes"]
    tabelas = [partes["1a"], partes["1b"]] + list(partes["1c"]["por_versao"].values())
    assert len(tabelas) == 5
    for t in tabelas:
        assert list(t["linhas"]) == ["2", "3", "4", "5", "6", "7"]
        assert not tem_valor_p(t["linhas"])


def test_h2_com_as_tres_sensibilidades_e_sem_rotulo_de_decisao(resultado):
    h2 = resultado["h2"]
    assert [l["sensibilidade"] for l in h2["tabela_das_sensibilidades"]["linhas"]] == [
        "covariável: sessão do bloco (3 ou 4)", "só blocos completos",
        "começo da fala: critério do marco de voz"]
    assert "sensibilidades_de_escala_e_minimo" not in h2
    assert set(h2["sensibilidades_da_principal"]) == {"sessao_do_bloco"}
    assert set(h2["inicio_da_fala"]) == {"marco_de_voz"}
    texto = json.dumps(h2, ensure_ascii=False)
    for fora in ("resultado_do_teste", "robusta", "logit", "como referência"):
        assert fora not in texto, fora


def test_sem_wilcoxon_e_parte_com_veredito_so_com_o_intervalo_de_92(resultado):
    assert "wilcoxon" not in json.dumps(resultado).lower()
    h1a = resultado["h1a"]
    if h1a["estado"] in ("sustentada", "nao_sustentada"):
        assert "intervalo_95" not in h1a["teste"]
        assert h1a["teste"]["intervalo_do_teste"]["nivel"] == pytest.approx(0.92)
        assert set(h1a["testes_ao_lado"]) >= {"permutacao_de_sinais"}
    for nome in ("1a", "1b"):
        parte = resultado["h1_registrada"]["partes"][nome]
        if parte["estado"] in ("sustentada", "nao_sustentada"):
            assert "intervalo_95" not in (parte["teste"] or {}), nome
