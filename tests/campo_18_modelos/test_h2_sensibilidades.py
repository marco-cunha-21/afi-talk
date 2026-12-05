"""A covariável de célula da H2 exploratória (Freedman-Lane), pelo pré-registro.

Campo 18: "Sensitivity analysis with a cell covariate: the session of the block (3 or 4)".
Protocolo detalhado, seção 7: o programa lê a covariável de um arquivo por célula, sem
transformá-la.

O que se trava: a sessão do bloco e só ela; a covariável entra no modelo reduzido; chave
nula, arquivo ausente e célula sem covariável saem com motivo; a análise principal não muda.

Dados sintéticos (ids ENG...): validam engenharia, não dizem nada sobre AFI.
"""
import numpy as np
import pytest

from analise import analise_do_estudo as an

LIGADAS = dict(an.CHAVES, metodo_da_h2="freedman_lane_proporcao",
               replicas_permutacao_h2=199)
REGISTRADAS = ("sessao_do_bloco",)


def _celulas(seed, causa_comum, n_pessoas=10, n_frases=8, gravacoes=12):
    """STI e acerto movidos por uma causa comum Z de célula, sem efeito direto
    do STI. Devolve (celulas, Z por célula, covariável independente)."""
    rng = np.random.default_rng(seed)
    cel, z, indep = [], {}, {}
    for i in range(1, n_pessoas + 1):
        for j in range(n_frases):
            zz = rng.normal()
            sti = rng.normal() + causa_comum * zz
            logito = 1.0 - causa_comum * zz
            k = rng.binomial(gravacoes, 1 / (1 + np.exp(-logito)))
            p, f = "ENG%03d" % i, "F%d" % j
            cel.append({"pessoa": p, "frase": f, "sti": float(sti),
                        "acertos": int(k), "gravacoes": gravacoes})
            z[(p, f)] = float(zz)
            indep[(p, f)] = float(rng.normal())
    return cel, z, indep


def test_a_covariavel_que_e_a_causa_comum_reduz_a_associacao():
    """(a) A covariável entra no modelo: ajustar pela causa comum derruba a
    correlação parcial que a principal mostra."""
    cel, z, _ = _celulas(1, causa_comum=1.5)
    principal = an.h2_dentro_da_pessoa(cel, LIGADAS)
    s = an.h2_sensibilidades(cel, LIGADAS, {"sessao_do_bloco": z})
    q = s["sessao_do_bloco"]
    assert q["executada"] is True
    r = q["resultado"]
    assert r["covariavel_no_modelo_reduzido"] is True
    assert principal["correlacao_parcial"] < -0.3
    assert abs(r["correlacao_parcial"]) < 0.5 * abs(principal["correlacao_parcial"])
    assert r["gl_do_residuo"] == principal["gl_do_residuo"] - 1
    # sem célula perdida, a principal nas mesmas células é a própria principal
    assert q["correlacao_parcial_principal_nas_mesmas_celulas"] == pytest.approx(
        principal["correlacao_parcial"], abs=1e-12)


def test_a_covariavel_independente_deixa_o_resultado_perto_do_principal():
    """(b)"""
    cel, _, indep = _celulas(2, causa_comum=1.5)
    principal = an.h2_dentro_da_pessoa(cel, LIGADAS)
    s = an.h2_sensibilidades(cel, LIGADAS, {"sessao_do_bloco": indep})
    r = s["sessao_do_bloco"]["resultado"]
    assert abs(r["correlacao_parcial"] - principal["correlacao_parcial"]) < 0.05
    # sensibilidade não decide: sem `veredito` e sem rótulo de decisão a 5 %
    assert "veredito" not in r and "resultado_do_teste" not in r
    assert s["sessao_do_bloco"]["papel"].startswith("sensibilidade")
    assert "não decide nada" in s["sessao_do_bloco"]["papel"]


def test_a_do_registro_e_so_ela():
    assert tuple(an.SENSIBILIDADES_DA_H2) == REGISTRADAS
    for fora in ("qualidade_tecnica", "fracao_saturada", "barulho_relatado", "duracao"):
        assert fora not in an.SENSIBILIDADES_DA_H2
        assert "sensibilidade_h2_" + fora not in an.CHAVES
    for d in an.SENSIBILIDADES_DA_H2.values():
        assert an.CHAVES[d["chave"]].endswith("_por_celula.csv")


def test_chave_nula_sai_nao_executada_com_motivo():
    cel, z, indep = _celulas(4, causa_comum=1.0)
    chaves = dict(LIGADAS, **{d["chave"]: None
                              for d in an.SENSIBILIDADES_DA_H2.values()})
    s = an.h2_sensibilidades(cel, chaves, {n: z for n in REGISTRADAS})
    for nome, d in an.SENSIBILIDADES_DA_H2.items():
        assert s[nome]["executada"] is False
        assert "não executada" in s[nome]["motivo"]
        assert d["chave"] in s[nome]["motivo"]
        assert "resultado" not in s[nome]


def test_arquivo_ausente_sai_nao_executada_com_o_motivo_do_carregamento(tmp_path):
    cel, _, _ = _celulas(11, causa_comum=1.0)
    entradas = an.carregar_entradas_da_h2(str(tmp_path), LIGADAS)
    assert entradas["covariaveis"] == {}
    assert set(entradas["ausentes"]) == set(REGISTRADAS)
    s = an.h2_sensibilidades(cel, LIGADAS, entradas["covariaveis"],
                             ausentes=entradas["ausentes"])
    for nome in REGISTRADAS:
        assert s[nome]["executada"] is False
        assert "não existe no diretório de dados" in s[nome]["motivo"]
        assert an.CHAVES[an.SENSIBILIDADES_DA_H2[nome]["chave"]] in s[nome]["motivo"]


def test_sem_metodo_da_h2_a_sensibilidade_tambem_nao_roda():
    cel, z, _ = _celulas(5, causa_comum=1.0)
    s = an.h2_sensibilidades(cel, dict(LIGADAS, metodo_da_h2=None),
                             {"sessao_do_bloco": z})
    assert s["sessao_do_bloco"]["executada"] is False
    assert "metodo_da_h2" in s["sessao_do_bloco"]["motivo"]


def test_chave_ligada_sem_covariavel_carregada_declara_o_motivo():
    cel, _, _ = _celulas(6, causa_comum=1.0)
    s = an.h2_sensibilidades(cel, LIGADAS, None)
    assert s["sessao_do_bloco"]["executada"] is False
    assert "nenhuma covariável foi carregada" in s["sessao_do_bloco"]["motivo"]


def test_celula_sem_covariavel_sai_com_motivo_e_sem_imputacao():
    """(d)"""
    cel, z, _ = _celulas(7, causa_comum=1.5)
    z = dict(z)
    del z[("ENG001", "F0")]                  # ausente do arquivo
    z[("ENG002", "F3")] = None               # vazio no arquivo
    s = an.h2_sensibilidades(cel, LIGADAS, {"sessao_do_bloco": z})
    q = s["sessao_do_bloco"]
    assert q["executada"] is True
    faltas = {(c["pessoa"], c["frase"]): c["motivo"]
              for c in q["celulas_sem_covariavel"]}
    assert set(faltas) == {("ENG001", "F0"), ("ENG002", "F3")}
    assert "ausente do arquivo" in faltas[("ENG001", "F0")]
    assert "vazio" in faltas[("ENG002", "F3")]
    assert all("sem imputação" in m for m in faltas.values())
    assert q["celulas_com_covariavel"] == len(cel) - 2
    assert q["resultado"]["celulas"] == len(cel) - 2
    # a principal nas mesmas células sai ao lado, e difere da principal inteira
    inteira = an.h2_dentro_da_pessoa(cel, LIGADAS)["correlacao_parcial"]
    mesmas = q["correlacao_parcial_principal_nas_mesmas_celulas"]
    assert mesmas is not None and mesmas != inteira


def test_quem_fica_com_menos_de_quatro_celulas_sai_da_sensibilidade_de_covariavel():
    """Campos 18 e 20: só entra quem tem pelo menos quatro células, e o teste exige oito
    participantes assim. Oito participantes com quatro células; a célula sem covariável deixa
    um deles com três: ele sai, e com sete o resultado é descritivo, sem p."""
    rng = np.random.default_rng(1)
    cel = [{"pessoa": "ENG%03d" % i, "frase": "F%d" % f, "sti": float(rng.normal()),
            "acertos": int(rng.integers(0, 7)), "gravacoes": 6}
           for i in range(1, 9) for f in range(4)]
    cov = {(c["pessoa"], c["frase"]): 3.0 + (k % 2) for k, c in enumerate(cel)}
    cov[("ENG001", "F0")] = None
    q = an.h2_sensibilidades(cel, LIGADAS, {"sessao_do_bloco": cov})["sessao_do_bloco"]
    assert an.CHAVES["h2_minimo_de_frases_com_indice"] == 4
    assert set(q["fora"]) == {"ENG001"}
    assert "3 frase(s)" in q["fora"]["ENG001"]
    assert q["celulas_com_covariavel"] == 28
    r = q["resultado"]
    assert r["participantes"] == 7
    assert r["p"] is None and "resultado_do_teste" not in r
    assert "abaixo do mínimo de 8" in r["motivo"]
    # com a covariável em todas as células, os oito entram e o teste sai
    cov[("ENG001", "F0")] = 3.0
    r8 = an.h2_sensibilidades(cel, LIGADAS, {"sessao_do_bloco": cov})["sessao_do_bloco"]
    assert r8["fora"] == {} and r8["resultado"]["participantes"] == 8
    assert r8["resultado"]["p"] is not None


def test_celula_sem_covariavel_nunca_chega_ao_modelo():
    cel, _, _ = _celulas(8, causa_comum=1.0)
    with pytest.raises(ValueError, match="imputada"):
        an.h2_dentro_da_pessoa([dict(c, covariavel=None) for c in cel],
                               LIGADAS, com_covariavel=True)


def test_a_principal_nao_muda_com_as_sensibilidades():
    """(e) O mesmo resultado, campo a campo, com ou sem as chaves das
    sensibilidades ligadas, e sem o campo novo."""
    cel, z, indep = _celulas(9, causa_comum=1.5)
    sem = an.h2_dentro_da_pessoa(cel, dict(LIGADAS, **{
        d["chave"]: None for d in an.SENSIBILIDADES_DA_H2.values()}))
    com = an.h2_dentro_da_pessoa(cel, LIGADAS)
    assert sem == com
    assert "covariavel_no_modelo_reduzido" not in sem


def test_residuo_sem_extra_e_identico_ao_de_antes():
    """(e) `extra=None` monta a mesma matriz: o resíduo é bit a bit o mesmo
    que o de indicadoras de linha e coluna sozinhas."""
    rng = np.random.default_rng(10)
    li, co = np.divmod(np.arange(40), 8)
    v = rng.normal(size=40)
    a, aj_a = an._residuo_efeitos_aditivos(v, li, co, 5, 8)
    X = np.zeros((40, 13))
    X[np.arange(40), li] = 1.0
    X[np.arange(40), 5 + co] = 1.0
    beta, *_ = np.linalg.lstsq(X, v, rcond=None)
    assert np.array_equal(a, v - X @ beta)


def test_leitor_do_arquivo(tmp_path):
    (tmp_path / "q.csv").write_text(
        "pessoa,frase,valor\nENG001,F0,1.5\nENG001,F1,\n", encoding="utf-8")
    v = an.ler_covariavel_por_celula(str(tmp_path), "q.csv")
    assert v == {("ENG001", "F0"): 1.5, ("ENG001", "F1"): None}
    with pytest.raises(SystemExit, match="não existe"):
        an.ler_covariavel_por_celula(str(tmp_path), "falta.csv")
    (tmp_path / "d.csv").write_text(
        "pessoa,frase,valor\nENG001,F0,1\nENG001,F0,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="aparece de novo"):
        an.ler_covariavel_por_celula(str(tmp_path), "d.csv")
    (tmp_path / "x.csv").write_text(
        "pessoa,frase,valor\nENG001,F0,abc\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="não é número"):
        an.ler_covariavel_por_celula(str(tmp_path), "x.csv")


@pytest.mark.parametrize("nome,fora,dentro", [
    ("sessao_do_bloco", "5", "4"),
    ("sessao_do_bloco", "2", "3"),
])
def test_valor_fora_do_dominio_da_secao_7_para(tmp_path, nome, fora, dentro):
    d = an.SENSIBILIDADES_DA_H2[nome]
    arq = an.CHAVES[d["chave"]]
    (tmp_path / arq).write_text("pessoa,frase,valor\nENG001,F0,{}\n".format(dentro),
                                encoding="utf-8")
    e = an.carregar_entradas_da_h2(str(tmp_path), an.CHAVES)
    assert e["covariaveis"][nome] == {("ENG001", "F0"): float(dentro)}
    (tmp_path / arq).write_text("pessoa,frase,valor\nENG001,F0,{}\n".format(fora),
                                encoding="utf-8")
    with pytest.raises(SystemExit, match="fora do domínio"):
        an.carregar_entradas_da_h2(str(tmp_path), an.CHAVES)
