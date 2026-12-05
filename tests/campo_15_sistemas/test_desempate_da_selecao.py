"""Campo 15: na escolha da configuração, empate na UAR é decidido pela acurácia, depois pela
identificação correta entre as três primeiras, e por fim pela ordem da lista."""
from src.config import carregar_config
from src.selecao import chave_de_ordenacao_na_grade, grade_do_config


def _linha(ponto, uar, acuracia, top3):
    return {"camada": ponto["camada"], "classificador": ponto["classificador"],
            "checkpoint": None, "uar": uar, "acuracia": acuracia, "top3": top3}


def _vencedora(linhas, grade):
    return sorted(linhas, key=chave_de_ordenacao_na_grade(grade))[0]


def test_uar_empatada_decide_a_acuracia_antes_do_top3():
    grade = grade_do_config(carregar_config())
    primeira, ultima = grade[0], grade[-1]
    linhas = [_linha(primeira, 0.8, 0.80, 0.99), _linha(ultima, 0.8, 0.85, 0.90)]
    v = _vencedora(linhas, grade)
    assert (v["camada"], v["classificador"]) == (ultima["camada"], ultima["classificador"])


def test_uar_e_acuracia_empatadas_decide_o_top3_e_depois_a_ordem():
    grade = grade_do_config(carregar_config())
    primeira, ultima = grade[0], grade[-1]
    v = _vencedora([_linha(primeira, 0.8, 0.8, 0.90), _linha(ultima, 0.8, 0.8, 0.95)], grade)
    assert v["classificador"] == ultima["classificador"] and v["camada"] == ultima["camada"]
    v = _vencedora([_linha(ultima, 0.8, 0.8, 0.9), _linha(primeira, 0.8, 0.8, 0.9)], grade)
    assert (v["camada"], v["classificador"]) == (primeira["camada"], primeira["classificador"])


# ----------------------------------------------------------------------------
# UAR igual em aritmética exata: o empate vai para a acurácia, não para o último bit
# ----------------------------------------------------------------------------
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from src import evaluate  # noqa: E402

FRASES = ["f{:02d}".format(i) for i in range(1, 13)]

# Mesmas gravações de teste (n por frase fixo, com exclusões em três frases); B troca 7 de 7
# acertos numa frase de sete gravações por 8 de 8 numa de oito: mesma UAR exata, um acerto a
# mais. Com a média em ponto flutuante, a UAR de A sai um bit acima da de B.
N_POR_FRASE = [8, 8, 7, 8, 7, 8, 8, 7, 8, 8, 7, 8]
ACERTOS_A = [6, 4, 4, 0, 1, 3, 4, 0, 5, 0, 7, 2]
ACERTOS_B = [6, 4, 4, 8, 1, 3, 4, 0, 5, 0, 0, 2]

# As mesmas revocações por frase, trocadas entre frases com denominadores diferentes (7 e 8).
PAR_COM_DENOMINADORES_DIFERENTES = (
    [(8, 8), (5, 8), (1, 7), (3, 7), (2, 8), (4, 7), (0, 7), (7, 8), (1, 7), (3, 8), (8, 8),
     (6, 7)],
    [(7, 8), (4, 7), (2, 8), (7, 7), (3, 8), (7, 7), (0, 8), (3, 7), (1, 7), (6, 7), (1, 7),
     (5, 8)])


def _resultado(acertos_e_n):
    verdadeiros, predicoes = [], []
    for i, (acertos, n) in enumerate(acertos_e_n):
        verdadeiros += [FRASES[i]] * n
        predicoes += [FRASES[i]] * acertos + [FRASES[(i + 1) % 12]] * (n - acertos)
    probabilidades = [[1.0 if c == p else 0.0 for c in FRASES] for p in predicoes]
    return evaluate._resultado("loso", verdadeiros, predicoes, probabilidades, FRASES)


def _pares():
    return {
        "mesmas_gravacoes": ([(a, n) for a, n in zip(ACERTOS_A, N_POR_FRASE)],
                             [(b, n) for b, n in zip(ACERTOS_B, N_POR_FRASE)]),
        "denominadores_diferentes": PAR_COM_DENOMINADORES_DIFERENTES,
    }


@pytest.fixture(params=sorted(_pares()))
def par(request):
    """(resultado da configuração de menor acurácia, resultado da de maior acurácia)."""
    a, b = (_resultado(x) for x in _pares()[request.param])
    return (a, b) if a["acuracia"] < b["acuracia"] else (b, a)


def test_a_uar_exata_e_a_mesma_e_a_soma_em_ponto_flutuante_discordaria(par):
    menor, maior = par
    assert menor["uar"] == maior["uar"]
    assert menor["acuracia"] < maior["acuracia"]
    recalls = [[np.mean([v == p for v, p in zip(r["verdadeiros"], r["predicoes"]) if v == f])
                for f in FRASES] for r in (menor, maior)]
    assert float(np.mean(recalls[0])) != float(np.mean(recalls[1]))


def _linha_da_varredura(condicao, ponto, r):
    return {"condicao": condicao, "status": "ok", "checkpoint": None,
            "camada": ponto["camada"], "classificador": ponto["classificador"],
            "esquema": r["esquema"], "uar": r["uar"], "acuracia": r["acuracia"],
            "top3": r["top3"], "taxa_de_empate": r["taxa_de_empate"], "n": r["n"]}


def test_personalizado_e_completo_na_varredura_ficam_com_a_de_maior_acuracia(par):
    """Seleção do Personalizado e do Entre-pessoas completo (`selecao.escolher_melhores`): a
    de maior acurácia está depois na lista, para que nem a ordem nem o último bit a escolham."""
    from src.selecao import escolher_melhores
    grade = grade_do_config(carregar_config())
    menor, maior = par
    for condicao in ("personalizado", "entre_pessoas"):
        linhas = [_linha_da_varredura(condicao, grade[0], menor),
                  _linha_da_varredura(condicao, grade[1], maior)]
        v = escolher_melhores(linhas, grade=grade)[condicao]
        assert (v["camada"], v["classificador"]) == (grade[1]["camada"],
                                                   grade[1]["classificador"])


def test_completo_e_igualado_sem_o_alvo_ficam_com_a_de_maior_acuracia(par, monkeypatch):
    """Seleções do Entre-pessoas completo (`escolher_configuracao`) e do igualado
    (`escolher_configuracao_igualada`), com a avaliação de cada configuração trocada pelo par."""
    from collections import Counter

    from src import entre_pessoas_igualado as epi
    from src.classifier import criar_classificadores
    config = carregar_config()
    grade = grade_do_config(config)
    menor, maior = par
    vencedora = (grade[1]["camada"], grade[1]["classificador"])
    nome_de = {}
    original = criar_classificadores

    def classificadores(cfg):
        c = original(cfg)
        nome_de.update({id(v): k for k, v in c.items()})
        return c
    monkeypatch.setattr("src.classifier.criar_classificadores", classificadores)

    def avaliar(classificador, X, rotulos, pessoas, agregacao="agrupada", treino_da_dobra=None):
        camada = X.shape[1]
        return maior if (camada, nome_de[id(classificador)]) == vencedora else menor
    monkeypatch.setattr(evaluate, "avaliar_entre_os_outros", avaliar)

    pool = [{"pessoa": p, "frase": "f01", "sessao": s, "arquivo": "{}_{}".format(p, s)}
            for p in ("P002", "P003", "P004") for s in (1, 2)]
    # a camada vai na largura da matriz, para a avaliação falsa saber qual configuração é
    X = {c: np.zeros((len(pool), c)) for c in (12, 18)}
    camada, nome, _ = epi.escolher_configuracao(
        config, X, [g["frase"] for g in pool], [g["pessoa"] for g in pool], None,
        (grade[0]["camada"], grade[0]["classificador"]))
    assert (camada, nome) == vencedora
    camada, nome, _, dobras = epi.escolher_configuracao_igualada(
        config, X, pool, Counter({("f01", 1): 1, ("f01", 2): 1}), "P001", "", None,
        (grade[0]["camada"], grade[0]["classificador"]), 20260925)
    assert dobras and (camada, nome) == vencedora
