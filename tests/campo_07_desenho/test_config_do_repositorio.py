"""O config.yaml do repositório diz o desenho registrado, e só ele (pré-registro, campos 07 e 15).

Lê o arquivo direto, sem as chaves de engenharia que o conftest acrescenta para os outros testes.
"""
from pathlib import Path

import yaml

RAIZ = Path(__file__).resolve().parents[2]
CONFIG = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))


def test_sessoes_e_repeticoes_do_campo_07():
    sessoes = [(s["numero"], s["conjunto"], s["repeticoes"]) for s in CONFIG["coleta"]["sessoes"]]
    assert sessoes == [(1, "treino", 4), (2, "treino", 4), (3, "consistencia", 12),
                       (4, "consistencia", 12), (5, "teste", 3), (6, "teste", 3)]


def test_doze_frases_e_oito_nos_blocos_de_consistencia():
    assert len(CONFIG["frases_alvo"]) == 12
    bloco = CONFIG["coleta"]["subconjunto_consistencia"]
    assert len(bloco) == 8 and set(bloco) <= set(CONFIG["frases_alvo"])


def test_nao_ha_divisao_aleatoria_nem_chave_de_trabalho():
    assert CONFIG["escuta"] == {"exigir": True}
    for secao in ("splits", "analise_em_verificacao", "interface", "abstencao", "engenharia"):
        assert secao not in CONFIG, secao
    assert "protocolo_provisorio" not in CONFIG["coleta"]
    assert "elegibilidade_de_blocos" not in CONFIG["inconsistencia"]


def test_classificadores_e_grade_do_campo_15():
    assert CONFIG["classificadores"]["knn"]["valores_k"] == [1]
    rl = CONFIG["classificadores"]["regressao_logistica"]
    assert (rl["C"], rl["max_iter"]) == (1.0, 2000)
    pontos = [(p["camada"], p["classificador"]) for p in CONFIG["condicoes"]["grade_fixa"]["pontos"]]
    assert pontos == [(12, "knn_k1"), (12, "regressao_logistica"),
                      (18, "knn_k1"), (18, "regressao_logistica")]
    assert CONFIG["condicoes"]["grade_fixa"]["minimo_por_frase_na_sessao"] == 2
    assert CONFIG["reprodutibilidade"]["seed"] == 42


def test_generico_e_escolha_forcada_do_campo_15():
    generico = CONFIG["condicoes"]["generico"]
    assert (generico["modelo"], generico["idioma"]) == ("medium", "pt")
    forcado = CONFIG["condicoes"]["whisper_forcado"]
    assert forcado["normalizacao"] == "media_por_token" and forcado["executor"] == "pytorch"


def test_o_config_bate_com_as_chaves_congeladas():
    import json
    chaves = json.loads((RAIZ / "analise" / "chaves.json").read_text(encoding="utf-8"))
    assert chaves["pesos_xlsr53_revisao"] == CONFIG["embeddings"]["revisoes"]["facebook/wav2vec2-large-xlsr-53"]
    assert chaves["pesos_whisper_revisao"] == CONFIG["condicoes"]["generico"]["revisao"]
    assert chaves["large_v3_revisao"] == CONFIG["condicoes"]["generico_large_v3"]["revisao"]
    classe_1 = CONFIG["audio"]["criterios_da_classe_1"]
    assert chaves["classe_1_saturacao_fracao_maxima"] == classe_1["saturacao"]
    assert chaves["classe_3_duracao_contada_acima_de_s"] == classe_1["classe_3_duracao_contada_acima_de_s"]


def test_valores_do_indice_do_campo_17():
    opcoes = CONFIG["inconsistencia"]
    assert (opcoes["pontos_no_tempo"], opcoes["pontos_do_desvio"]) == (1000, 50)
    assert opcoes["suavizacao"] == {"metodo": "meia_onda", "frequencia_de_corte_hz": 15,
                                    "ordem_do_filtro": 4}
    assert (opcoes["ddof"], opcoes["taxa_amostragem"], opcoes["agregacao"]) == (1, 16000, "mediana")
    assert CONFIG["audio"]["cortar_silencio"] == {"ativo": True, "top_db": 30}
