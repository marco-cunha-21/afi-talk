"""O `fluxo_de_gravacoes` que o lote oficial grava, de ponta a ponta.

O fluxo "recebidas → excluídas → analisadas" é exigido pelo pré-registro, campo 21.
Outros testes do lote trocam `_fluxo_de_gravacoes` por um dublê que devolve `[]`,
e assim não pegariam um lote que calculasse o fluxo sem as excluídas na leitura,
sem as reprovadas na ingestão, ou que nem o calculasse. Aqui o lote roda de ponta
a ponta, sem dublê de fluxo nem de conferência, com uma gravação muda que a
leitura exclui e uma linha reprovada no registro da ingestão.

Áudio sintético (senoides) e wav2vec minúsculo aleatório, tudo em tmp_path:
vale para o encanamento, não diz nada sobre AFI. Ids P001/P002 com grupo "afi"
porque o lote oficial recusa voz de engenharia.
"""
import copy
import json

import numpy as np
import soundfile as sf
import yaml

import scripts.ingerir_do_drive as ingestao
from conftest import (banco_sintetico_com_grade_rasa,
                      criterios_da_classe_1_que_nao_reprovam)
from apoio_do_banco import ESCOLHA, FREQUENCIAS, fabrica_extrator_minusculo, seno

from src import avaliacao_estudo, avaliacoes_do_teste as T, io_store
from src.config import carregar_config
from src.pipeline import treinar_para_pessoa

import pytest

# As fixtures daqui criam sessões seguidas no mesmo instante, e
# cada uma dispara o aviso de sessão nova logo depois da anterior. O filtro vale
# só para essa mensagem e só neste arquivo. Os testes que conferem o aviso usam
# `pytest.warns` ou `simplefilter("always")`, que este filtro não alcança.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")

PESSOAS = ["P001", "P002"]
PLANO = [(1, "treino", {"grave": 2, "media": 2, "aguda": 2}),
         (2, "treino", {"grave": 2, "media": 2, "aguda": 2}),
         (3, "consistencia", {"grave": 1, "media": 1, "aguda": 1}),
         (4, "consistencia", {"grave": 1, "media": 1, "aguda": 1}),
         (5, "teste", {"grave": 1, "media": 1, "aguda": 1}),
         (6, "teste", {"media": 1})]


class _TranscritorPelaFrequencia:
    def transcrever(self, sinal, taxa):
        espectro = np.abs(np.fft.rfft(sinal))
        freq = np.fft.rfftfreq(len(sinal), d=1 / taxa)[int(np.argmax(espectro))]
        return min(FREQUENCIAS, key=lambda k: abs(FREQUENCIAS[k] - freq))


def _montar(tmp_path):
    config = copy.deepcopy(carregar_config())
    banco_sintetico_com_grade_rasa(config)  # ver conftest: extrator com poucas camadas
    criterios_da_classe_1_que_nao_reprovam(config)  # ver conftest: a trava da regra 3
    config["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    config["caminhos"]["store"] = str(tmp_path / "store")
    config["caminhos"]["resultados"] = str(tmp_path / "results")
    config["frases_alvo"] = {r: r for r in FREQUENCIAS}
    config["pictogramas"] = {r: [r] for r in FREQUENCIAS}
    for p in PESSOAS:
        i = 0
        for sessao, conjunto, reps in PLANO:
            for rotulo, n in reps.items():
                for _ in range(n):
                    io_store.salvar_exemplo(
                        config, p, seno(FREQUENCIAS[rotulo],
                                        amplitude=0.30 + 0.02 * i + 0.005 * PESSOAS.index(p)),
                        16000, rotulo, conjunto, grupo="afi", sessao=sessao)
                    i += 1
    # a gravação de consistência "grave" da sessão 3 de P001 fica muda depois de
    # salva (o caso do Drive): a leitura do banco a exclui (classe 1), e o
    # treino já grava essa exclusão no modelo
    muda = next(e for e in io_store.listar_exemplos(config, "P001")
                if e["sessao"] == 3 and e["rotulo"] == "grave")["caminho"]
    sf.write(muda, np.zeros(8000, dtype=np.float32), 16000, subtype="PCM_16")

    pasta_sel = tmp_path / "results" / "selecao_treino"
    pasta_sel.mkdir(parents=True)
    (pasta_sel / "config_usado.yaml").write_text(
        yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (pasta_sel / "varredura.json").write_text(json.dumps({
        "melhores": {
            "personalizado": {**ESCOLHA, "condicao": "personalizado"},
            "entre_pessoas": {**ESCOLHA, "condicao": "entre_pessoas"},
            "generico": {"condicao": "generico", "checkpoint": None,
                         "camada": None, "classificador": "casamento_de_texto"},
        },
        "metadados": {"participantes_da_varredura": PESSOAS},
    }), encoding="utf-8")
    for p in PESSOAS:
        saida = treinar_para_pessoa(config, p, escolha=ESCOLHA,
                                    fabrica_extrator=fabrica_extrator_minusculo,
                                    participantes=PESSOAS)
        caminho_meta = saida["pasta_modelo"] / "modelo.json"
        meta = json.loads(caminho_meta.read_text(encoding="utf-8"))
        meta["varredura"] = str(pasta_sel)
        caminho_meta.write_text(json.dumps(meta), encoding="utf-8")

    # uma reprovada na ingestão do Drive: teste "grave" da sessão 5 de P001
    caminho = ingestao.caminho_do_registro(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(json.dumps({
        "arquivo": "P001/sessao_5/P001_s5_grave_r02.wav", "pessoa": "P001",
        "sessao": 5, "rotulo": "grave", "conjunto": "teste", "sha256_audio": "f" * 64,
        "destino": "reprovada", "classe": 1, "travas": ["áudio da classe 1"],
        "motivo": "audio da classe 1: silêncio"}) + "\n", encoding="utf-8")
    return config


def test_fluxo_do_lote_leva_excluidas_na_leitura_e_na_ingestao(tmp_path):
    config = _montar(tmp_path)
    lote = avaliacao_estudo.avaliar_estudo_em_lote(
        config, PESSOAS, fabrica_extrator=fabrica_extrator_minusculo,
        transcritor=_TranscritorPelaFrequencia())
    registro = {r["participante"]: r for r in lote["registros"]}

    fluxo = registro["P001"]["fluxo_de_gravacoes"]
    assert fluxo, "o lote tem de gravar o fluxo"
    celula = {(str(c["sessao"]), c["conjunto"], c["rotulo"]): c for c in fluxo}
    muda = celula[("3", "consistencia", "grave")]
    assert (muda["recebidas"], muda["excluidas_na_leitura"], muda["analisadas"]) == (
        1, 1, 0), "a excluída na leitura não pode contar como analisada"
    reprovada = celula[("5", "teste", "grave")]
    assert (reprovada["recebidas"], reprovada["excluidas_na_ingestao"],
            reprovada["analisadas"]) == (2, 1, 1), (
        "a reprovada na ingestão entra em recebidas e em excluídas")
    total = {k: sum(c[k] for c in fluxo) for k in (
        "recebidas", "excluidas_na_ingestao", "excluidas_na_leitura", "analisadas")}
    assert total["analisadas"] == total["recebidas"] - 2
    assert (total["excluidas_na_ingestao"], total["excluidas_na_leitura"]) == (1, 1)

    # a outra pessoa não herda nada de P001
    assert all(c["excluidas_na_ingestao"] == 0 and c["excluidas_na_leitura"] == 0
               for c in registro["P002"]["fluxo_de_gravacoes"])

    # uma olhada do lote é uma linha na trilha, e uma vez por pessoa
    avaliacoes = [l for l in T.ler(config) if l["evento"] == "avaliacao"]
    assert [l["porta"] for l in avaliacoes] == ["lote"]
    assert all(T.vezes_avaliado(config, p) == 1 for p in PESSOAS)
    assert lote["trilha_do_teste"]["vez_por_participante"] == {p: 1 for p in PESSOAS}
