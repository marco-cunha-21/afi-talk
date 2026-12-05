"""A H2: escala do acerto na célula, mínimo de frases com índice e piso de gravações.

Pinam o que está no arquivo congelado (pré-registro, campos 18, 19, 20 e 22):
- o acerto da célula entra como proporção, sem logit (campo 19);
- a pessoa entra na H2 com pelo menos 4 frases com índice, contadas nas células
  que chegam ao modelo; os mínimos de 5 e 6 frases não são sensibilidade (campo 20);
- o piso de gravações de teste por frase é o de `n_min_por_frase`, e a H2 grava
  no resultado qual piso usou.

Dados sintéticos montados à mão: validam engenharia, não dizem nada sobre AFI.
"""
import numpy as np

from analise import analise_do_estudo as an

PISO_DE_GRAVACOES = 3

RAPIDO = dict(an.CHAVES, replicas_permutacao_h2=49, replicas_bootstrap=20)


def _linhas(n_pessoas=9, frases_por_pessoa=None, gravacoes_por_celula=None, semente=0):
    """Linhas do Personalizado: 8 frases com índice por pessoa, 6 gravações por
    frase, salvo o que `frases_por_pessoa` ({pessoa: n}) e
    `gravacoes_por_celula` ({(pessoa, frase): n}) mudarem."""
    rng = np.random.default_rng(semente)
    frases_por_pessoa = frases_por_pessoa or {}
    gravacoes_por_celula = gravacoes_por_celula or {}
    linhas, por_part = [], {}
    for i in range(n_pessoas):
        p = "P%02d" % i
        por_part[p] = {"uar": {"personalizado": rng.random(), "generico": rng.random()},
                       "ganho_contra_o_generico": rng.normal()}
        for j in range(frases_por_pessoa.get(p, 8)):
            f = "F%d" % j
            sti = float(rng.normal())
            for g in range(gravacoes_por_celula.get((p, f), 6)):
                linhas.append({"pessoa": p, "frase": f, "condicao": "personalizado",
                               "sessao": "5", "acerto": int(rng.random() < 0.7),
                               "sti": sti, "causa": None,
                               "gravacao": "%s-%s-%d" % (p, f, g)})
    return linhas, por_part


def test_arquivo_congelado_traz_escala_minimo_e_piso():
    congeladas, _ = an.chaves_congeladas()
    assert congeladas["metodo_da_h2"] == "freedman_lane_proporcao"
    assert congeladas["h2_minimo_de_frases_com_indice"] == 4
    for fora in ("h2_minimo_de_frases_maximo_da_sensibilidade", "h2_escala_de_sensibilidade",
                 "h2_gravacoes_minimas_da_sensibilidade_de_escala"):
        assert fora not in congeladas
    assert congeladas["n_min_por_frase"] == PISO_DE_GRAVACOES


def test_frase_no_piso_de_gravacoes_e_avaliavel_e_abaixo_nao():
    linhas, _ = _linhas(n_pessoas=1, frases_por_pessoa={"P00": 2},
                        gravacoes_por_celula={("P00", "F0"): PISO_DE_GRAVACOES,
                                              ("P00", "F1"): PISO_DE_GRAVACOES - 1})
    avaliaveis = an.frases_avaliaveis(linhas, dict(an.CHAVES))
    assert avaliaveis["P00"] == {"F0"}


def test_pessoa_com_indice_em_quatro_frases_fica_na_h2_e_com_tres_sai():
    def com_indice(n):
        return [{"pessoa": "P00", "frase": "F%02d" % f,
                 "sti": 1.0 if f < n else None} for f in range(12)]
    chaves = dict(an.CHAVES)
    for n in (4, 5, 7, 8):
        assert an._exigir_indice_nas_frases_de_consistencia(com_indice(n), chaves) == {}, n
    fora = an._exigir_indice_nas_frases_de_consistencia(com_indice(3), chaves)
    assert list(fora) == ["P00"] and "mínimo de 4" in fora["P00"]


def test_minimo_conta_as_celulas_que_chegam_ao_modelo():
    celulas = ([{"pessoa": "A", "frase": "F%d" % j} for j in range(4)]
               + [{"pessoa": "B", "frase": "F%d" % j} for j in range(3)])
    ficam, fora = an._celulas_com_minimo_de_frases(celulas, 4)
    assert {c["pessoa"] for c in ficam} == {"A"}
    assert list(fora) == ["B"] and "3 frase(s)" in fora["B"]


def test_decisora_usa_proporcao_e_grava_piso_e_quem_saiu_pelo_minimo():
    linhas, por_part = _linhas(
        frases_por_pessoa={"P08": 4},
        gravacoes_por_celula={("P08", "F0"): PISO_DE_GRAVACOES - 1})
    r = an.h2(linhas, por_part, RAPIDO)
    d = r["principal"]
    assert d["metodo"] == "freedman_lane_proporcao"
    assert d["piso_de_gravacoes_por_frase"] == PISO_DE_GRAVACOES
    assert d["minimo_de_frases_com_indice"] == 4
    assert list(d["fora_pelo_minimo_de_frases"]) == ["P08"]
    assert d["participantes"] == 8 and d["celulas"] == 64
    assert d["p"] is not None


def test_por_participante_lista_as_frases_que_ficaram_fora_da_conta():
    linhas = []
    for f, n in (("F0", 6), ("F1", PISO_DE_GRAVACOES - 1), ("F2", 6)):
        for cond in ("personalizado", "entre_pessoas", "generico"):
            for g in range(n):
                linhas.append({"pessoa": "P00", "frase": f, "condicao": cond,
                               "sessao": 5 + g % 2, "acerto": g % 2, "sti": None,
                               "causa": None, "gravacao": "%s-%d" % (f, g)})
    r = an.por_participante(linhas, ["P00"], dict(RAPIDO))["P00"]
    assert r["frases_fora_da_conta"] == ["F1"]
    assert r["n_frases"] == 2
    assert r["piso_de_gravacoes_por_frase"] == PISO_DE_GRAVACOES
