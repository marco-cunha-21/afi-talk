"""Campo 20: "A training session counts as done when some phrase has at least two valid
recordings in it." A contagem é por frase: doze frases com uma gravação válida cada não fazem a
sessão. Lido do `treino_por_sessao.csv` que o exportador grava. Sintético."""
import csv

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")

FRASES = ["f{:02d}".format(i) for i in range(1, 13)]


def _treino(pasta, validas):
    """`validas`: {(pessoa, sessão): [válidas de cada frase]}."""
    with open(pasta / A.ARQUIVO_DO_TREINO_POR_SESSAO, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "frase", "sessao", "validas"])
        w.writeheader()
        for (pessoa, sessao), ns in validas.items():
            for frase, n in zip(FRASES, ns):
                w.writerow({"pessoa": pessoa, "frase": frase, "sessao": sessao, "validas": n})


def _linhas():
    linhas = []
    for p in ("P001", "P002"):
        for sessao in (5, 6):
            for frase in FRASES[:4]:
                for r in range(2):
                    linhas.append({"pessoa": p, "grupo": "afi", "sessao": sessao,
                                   "frase": frase, "condicao": "personalizado", "acerto": 1.0,
                                   "gravacao": "{}_s{}_{}_{}".format(p, sessao, frase, r),
                                   "causa": "acertou"})
    return linhas


def test_doze_frases_com_uma_gravacao_nao_fazem_a_sessao_de_treino(tmp_path):
    _treino(tmp_path, {("P001", 1): [1] * 12, ("P001", 2): [2] + [0] * 11,
                       ("P002", 1): [0] * 11 + [2], ("P002", 2): [2] * 12})
    treino = A.ler_treino_por_sessao(str(tmp_path))
    assert treino == {"P001": {1: 1, 2: 2}, "P002": {1: 2, 2: 2}}
    assert A.sessoes_de_treino_feitas(treino["P001"]) == {1: False, 2: True}
    dentro, _sem, motivos = A.elegiveis(_linhas(), dict(A.CHAVES), treino)
    assert dentro == ["P002"]
    assert "sessão(ões) de treino [1] não feita(s)" in motivos["P001"]


def test_uma_frase_com_duas_gravacoes_basta(tmp_path):
    _treino(tmp_path, {("P001", 1): [0] * 5 + [2] + [1] * 6, ("P001", 2): [3] + [0] * 11})
    treino = A.ler_treino_por_sessao(str(tmp_path))
    assert A.sessoes_de_treino_feitas(treino["P001"]) == {1: True, 2: True}
