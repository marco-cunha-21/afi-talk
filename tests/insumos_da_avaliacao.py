"""Os quatro arquivos que a avaliação oficial sempre grava para a hipótese 1, montados a partir de
um `acertos.csv` sintético, para os testes que rodam o modo pré-registrado até o fim.

O modo pré-registrado para sem eles (`estudo/principal.py:INSUMOS_OBRIGATORIOS`). Os valores
são fixos e não dizem nada sobre AFI: quatro gravações válidas por frase nas sessões 1 e 2; o
Entre-pessoas igualado, a escolha forçada e o large-v3 erram todas as gravações de teste do
Personalizado do grupo com AFI.

O igualado vem com as rodadas do jackknife e com a procedência que o modo pré-registrado
confere (`avaliacao.json` com o bloco de cada participante e o registro dos sorteios, com as
sementes da fórmula registrada): sem ela a análise para, porque a procedência recusada não é
motivo registrado de "sem veredito". Cada sorteio doa uma gravação de um doador fictício.
"""
import csv
import hashlib
import json
from pathlib import Path

SORTEIOS = 20
VERSOES = ("soma", "media_por_token", "calibrada_silencio")
SEMENTE_BASE = 20260921
FALTANTE = "reduz_os_dois_ate_zero_sem_reposicao_pareado_por_sorteio"
DOADOR = "D900"


def _semente(alvo, sem):
    """A fórmula registrada da entropia dos sorteios (`h1b.semente_do_sorteio_do_igualado`)."""
    def _int(texto):
        return int.from_bytes(hashlib.sha256(str(texto).encode("utf-8")).digest()[:8], "big")
    return [SEMENTE_BASE, _int(alvo), _int("sem:" + (sem or ""))]


def _procedencia_do_igualado(pasta, afi, frase):
    """O registro dos sorteios e o `avaliacao.json` coerentes com o entre_pessoas_igualado.csv."""
    sorteios, registros = [], []
    for alvo in afi:
        rodadas = []
        for sem in [""] + [k for k in afi if k != alvo]:
            semente = _semente(alvo, sem)
            rodadas.append({"sem": sem, "semente": semente, "sorteios": SORTEIOS})
            for k in range(1, SORTEIOS + 1):
                sorteios.append([alvo, sem, "igualado", k, DOADOR,
                                 "{}_{}_{}.wav".format(DOADOR, sem or "principal", k), frase, 1,
                                 "-".join(str(v) for v in semente)])
        registros.append({"participante": alvo, "entre_pessoas_igualado": {
            "K": SORTEIOS, "semente_base": SEMENTE_BASE, "faltante": FALTANTE,
            "minimo_por_celula": 0, "contagem_do_alvo": [{"frase": frase, "sessao": 1, "n": 1}],
            "rodadas": rodadas}})
    _gravar(pasta / "entre_pessoas_igualado_sorteios.csv",
            ["pessoa", "sem", "braco", "sorteio", "doadora", "arquivo_doado", "frase_doada",
             "sessao_doada", "semente"], sorteios)
    caminho = pasta / "avaliacao.json"
    documento = json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else {}
    documento.setdefault("metadados", {})["entre_pessoas_igualado"] = {
        "sha256": hashlib.sha256((pasta / "entre_pessoas_igualado.csv").read_bytes()).hexdigest(),
        "sha256_dos_sorteios": hashlib.sha256(
            (pasta / "entre_pessoas_igualado_sorteios.csv").read_bytes()).hexdigest()}
    documento["registros"] = registros
    caminho.write_text(json.dumps(documento), encoding="utf-8")


def _gravar(caminho, colunas, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(colunas)
        w.writerows(linhas)


def gravar_insumos(pasta, sem=()):
    """Grava em `pasta` os arquivos ao lado do `acertos.csv`, menos os nomeados em `sem`."""
    pasta = Path(pasta)
    with open(pasta / "acertos.csv", encoding="utf-8", newline="") as f:
        linhas = list(csv.DictReader(f))
    pessoas = sorted({l["pessoa"] for l in linhas})
    frases = sorted({l["frase"] for l in linhas})
    afi = sorted({l["pessoa"] for l in linhas if l.get("grupo", "afi") == "afi"})
    teste = [(l["pessoa"], l["frase"], l["sessao"], l["gravacao"]) for l in linhas
             if l["condicao"] == "personalizado" and l.get("causa") != "gravacao_ausente"]
    arquivos = {
        "treino_por_sessao.csv": (["pessoa", "frase", "sessao", "validas"],
                                  [[p, f, s, 4] for p in pessoas for f in frases for s in (1, 2)]),
        "entre_pessoas_igualado.csv": (
            ["pessoa", "versao", "sem", "sorteio", "frase", "sessao", "gravacao", "acerto",
             "calculavel"],
            [[p, "igualado", sem, k, f, s, g, 0, 1]
             for p, f, s, g in teste if p in afi
             for sem in [""] + [o for o in afi if o != p] for k in range(1, SORTEIOS + 1)]),
        "escolha_forcada.csv": (
            ["pessoa", "frase", "sessao", "gravacao", "versao", "acerto", "empate", "falha"],
            [[p, f, s, g, v, 0, 0, 0] for p, f, s, g in teste for v in VERSOES]),
        "generico_large_v3.csv": (["pessoa", "frase", "sessao", "gravacao", "acerto", "falha"],
                                  [[p, f, s, g, 0, 0] for p, f, s, g in teste]),
    }
    for nome, (colunas, conteudo) in arquivos.items():
        if nome not in sem:
            _gravar(pasta / nome, colunas, conteudo)
    if "entre_pessoas_igualado.csv" not in sem and afi:
        _procedencia_do_igualado(pasta, afi, frases[0])
    return pasta
