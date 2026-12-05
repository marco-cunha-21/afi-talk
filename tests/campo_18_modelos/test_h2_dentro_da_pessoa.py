"""Testes da análise decisora da H2: Freedman e Lane dentro da pessoa, por célula.

Pinam o que está decidido: unidade célula participante x frase, efeitos de
participante e de frase, teste unilateral na direção negativa, análise entre
pessoas só descritiva.

Dados sinteticos: validam engenharia, não dizem nada sobre AFI.
"""
import numpy as np
import pytest

from analise import analise_do_estudo as an

LF = dict(an.CHAVES, metodo_da_h2="freedman_lane_proporcao",
          replicas_permutacao_h2=199)


def _tabela(rng, n_pessoas=10, n_frases=8, gravacoes=6, beta=0.0,
            efeito_pessoa=0.0, faltam=0.0):
    """Gera células sintéticas. `beta` liga STI e acerto dentro da pessoa;
    `efeito_pessoa` é um fator por participante que move os dois juntos."""
    celulas = []
    for i in range(n_pessoas):
        fator = rng.normal() * efeito_pessoa
        for j in range(n_frases):
            if rng.random() < faltam:
                continue
            sti = rng.normal() + fator
            logito = 0.5 + 0.3 * (j - n_frases / 2) / n_frases \
                - fator + beta * (sti - fator)
            k = rng.binomial(gravacoes, 1 / (1 + np.exp(-logito)))
            celulas.append({"pessoa": "P%02d" % i, "frase": "F%d" % j,
                            "sti": float(sti), "acertos": int(k),
                            "gravacoes": gravacoes})
    return celulas


def test_sem_metodo_escolhido_o_veredito_da_h2_nao_sai():
    r = an.h2_dentro_da_pessoa(_tabela(np.random.default_rng(1)),
                               dict(an.CHAVES, metodo_da_h2=None))
    assert "resultado_do_teste" not in r and r["p"] is None
    assert "metodo_da_h2" in r["motivo"]


def test_metodo_inexistente_e_recusado():
    with pytest.raises(ValueError, match="metodo_da_h2"):
        an.h2_dentro_da_pessoa([], dict(an.CHAVES, metodo_da_h2="spearman"))


def test_o_ajuste_por_regressao_zera_os_efeitos_mesmo_com_celulas_faltando():
    """O ajuste por regressão zera os efeitos; dupla centralização de uma passada não faz isto com tabela incompleta."""
    rng = np.random.default_rng(2)
    cel = _tabela(rng, faltam=0.25)
    pessoas = sorted({c["pessoa"] for c in cel})
    frases = sorted({c["frase"] for c in cel})
    li = np.array([pessoas.index(c["pessoa"]) for c in cel])
    co = np.array([frases.index(c["frase"]) for c in cel])
    v = np.array([c["sti"] for c in cel])
    res, _ = an._residuo_efeitos_aditivos(v, li, co, len(pessoas), len(frases))
    for i in range(len(pessoas)):
        assert abs(res[li == i].sum()) < 1e-9
    for j in range(len(frases)):
        assert abs(res[co == j].sum()) < 1e-9


def test_com_tabela_completa_o_ajuste_e_a_dupla_centralizacao():
    rng = np.random.default_rng(3)
    M = rng.normal(size=(5, 4))
    li, co = np.divmod(np.arange(20), 4)
    res, _ = an._residuo_efeitos_aditivos(M.ravel(), li, co, 5, 4)
    dc = M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
    assert np.allclose(res, dc.ravel())


def test_associacao_negativa_dentro_da_pessoa_e_detectada():
    r = an.h2_dentro_da_pessoa(_tabela(np.random.default_rng(4), beta=-1.5), LF)
    assert r["correlacao_parcial"] < 0
    assert r["p"] < 0.05 and "resultado_do_teste" not in r


def test_o_teste_e_unilateral_associacao_positiva_nao_sustenta():
    r = an.h2_dentro_da_pessoa(_tabela(np.random.default_rng(4), beta=+1.5), LF)
    assert r["correlacao_parcial"] > 0
    assert r["p"] > 0.5 and "resultado_do_teste" not in r


def test_confundidor_constante_por_participante_e_absorvido():
    """Um fator por participante que move STI e acerto juntos não fabrica a H2 dentro da pessoa.

    A proteção vem de duas peças, e este teste não separa as duas: o efeito
    de participante no ajuste e a permutação dentro da pessoa, que conserva o
    nível de cada um. Tirar só o efeito de participante não faz este teste
    falhar; quem pega essa troca são os dois testes do ajuste.
    Cada réplica usa B = 99 para caber na suíte."""
    chaves = dict(LF, replicas_permutacao_h2=99)
    rejeita = 0
    replicas = 60
    for s in range(replicas):
        r = an.h2_dentro_da_pessoa(
            _tabela(np.random.default_rng(100 + s), efeito_pessoa=2.0), chaves,
            semente=s)
        rejeita += r["p"] < 0.05
    # Nulo dentro da pessoa: taxa esperada 5%; 60 réplicas -> teto folgado.
    assert rejeita / replicas <= 0.15, rejeita


def test_mesma_semente_mesmo_p_e_sem_escala_logit():
    """Campo 19: o acerto da célula entra como proporção, sem logit."""
    cel = _tabela(np.random.default_rng(5), beta=-0.5, faltam=0.1)
    a = an.h2_dentro_da_pessoa(cel, LF)
    b = an.h2_dentro_da_pessoa(cel, LF)
    assert a["p"] == b["p"] and a["sorteios"] == 199
    assert an.METODOS_DA_H2 == ("freedman_lane_proporcao",)
    with pytest.raises(ValueError, match="não existe"):
        an.h2_dentro_da_pessoa(cel, dict(LF, metodo_da_h2="freedman_lane_logito"))


def test_celulas_insuficientes_dao_motivo_e_nao_p():
    cel = [{"pessoa": "P1", "frase": "F1", "sti": 1.0, "acertos": 3,
            "gravacoes": 6},
           {"pessoa": "P2", "frase": "F2", "sti": 2.0, "acertos": 2,
            "gravacoes": 6}]
    r = an.h2_dentro_da_pessoa(cel, LF)
    assert r["p"] is None and "insuficientes" in r["motivo"]


def test_a_saida_da_h2_rotula_o_spearman_como_descritivo():
    """O Spearman entre pessoas continua saindo, com `papel` que diz que ele
    não decide; a decisora vem ao lado."""
    rng = np.random.default_rng(6)
    linhas, por_part = [], {}
    # 8 pessoas: com menos, a regra do mínimo de participantes tira o p (ver o
    # teste do mínimo de participantes).
    for i in range(8):
        p = "P%d" % i
        por_part[p] = {"uar": {"personalizado": rng.random(),
                               "generico": rng.random()},
                       "ganho_contra_o_generico": rng.normal()}
        for j in range(8):
            for g in range(6):
                linhas.append({"pessoa": p, "frase": "F%d" % j,
                               "condicao": "personalizado", "sessao": "1",
                               "acerto": int(rng.random() < 0.6),
                               "sti": float(rng.normal()), "causa": None,
                               "gravacao": "%s-%d-%d" % (p, j, g)})
    r = an.h2(linhas, por_part, dict(an.CHAVES, metodo_da_h2=None))
    assert "sem teste" in r["entre_participantes"]["papel"]
    assert "p" not in r["entre_participantes"]
    assert "resultado_do_teste" not in r["principal"]
    r2 = an.h2(linhas, por_part, dict(LF))
    assert r2["principal"]["celulas"] == 64
    assert r2["principal"]["p"] is not None


def test_a_permutacao_fica_dentro_de_cada_participante():
    rng = np.random.default_rng(7)
    valores = np.arange(12, dtype=float)
    grupos = [np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7, 8]),
              np.array([9, 10, 11])]
    mudou = False
    for _ in range(50):
        out = an._permuta_dentro(valores, grupos, rng)
        for g in grupos:
            assert sorted(out[g]) == sorted(valores[g])
        mudou |= not np.array_equal(out, valores)
    assert mudou, "a permutação não embaralhou nada"
