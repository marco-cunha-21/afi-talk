"""O cálculo de uma célula da verificação da regra dos dois métodos (campo 18; Protocolo,
seção 8), conferido contra uma conta feita aqui, passo a passo. Sintético."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[2]


def _carregar():
    spec = importlib.util.spec_from_file_location(
        "verificar_regra_dois_metodos_celula",
        RAIZ / "scripts" / "verificar_regra_dois_metodos.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V = _carregar()

MUNDO, N, REPLICAS, PILOTO, INDICE = "entre_media", 3, 1, 3, 7


@pytest.fixture(scope="module")
def config():
    from src.config import carregar_config
    return carregar_config()


def _estudos(config, fase, quantos):
    """Os estudos de uma fase, com o gerador do Protocolo, seção 8:
    SeedSequence([20261120, índice da célula, 0]) no piloto e [..., 1] nas réplicas."""
    G = V.G
    mu = G.centros(np.random.SeedSequence([20261005, 99, list(G.MUNDOS).index(MUNDO)]))
    rng = np.random.default_rng(np.random.SeedSequence([20261120, INDICE, fase]))
    return [V.gerar(G.MUNDOS[MUNDO], mu, N, rng, config, "iguais") for _ in range(quantos)]


def _conta_independente(config):
    piloto = [float(np.mean(list(e.ganhos(jackknife=False)[0].values())))
              for e in _estudos(config, 0, PILOTO)]
    verdadeiro = sum(piloto) / len(piloto)
    centrados, rejeicoes, degenerados = [], 0, 0
    for e in _estudos(config, 1, REPLICAS):
        g, medias = e.ganhos(jackknife=True)
        g = {k: v - verdadeiro for k, v in g.items()}
        medias = {k: v - verdadeiro for k, v in medias.items()}
        centrados.append(sorted(g.items()))
        r = V.H.teste_da_h1b_dois_metodos(g, medias, alfa=0.04)
        if r["status"] != "calculado":
            degenerados += 1
        else:
            rejeicoes += int(bool(r["passou"]))
    return piloto, verdadeiro, centrados, rejeicoes, degenerados


def test_a_celula_reproduz_a_conta_independente(config, monkeypatch):
    """Ganho verdadeiro pela média do piloto, réplicas num fluxo separado e ganhos das réplicas
    menos o ganho verdadeiro: a célula dá os mesmos números que a conta feita aqui."""
    piloto, verdadeiro, centrados, rejeicoes, degenerados = _conta_independente(config)
    # com três estudos no piloto, a média e a mediana diferem
    assert verdadeiro != pytest.approx(float(np.median(piloto)), abs=1e-12)
    vistos = []
    teste = V.H.teste_da_h1b_dois_metodos

    def _registrar(g, medias, alfa):
        vistos.append(sorted(g.items()))
        return teste(g, medias, alfa=alfa)

    monkeypatch.setattr(V.H, "teste_da_h1b_dois_metodos", _registrar)
    r = V.celula(config, MUNDO, N, REPLICAS, PILOTO, "iguais", INDICE)
    assert r["ganho_verdadeiro_estimado"] == pytest.approx(verdadeiro, abs=1e-12)
    assert len(vistos) == REPLICAS
    for obtido, esperado in zip(vistos, centrados):
        assert [k for k, _ in obtido] == [k for k, _ in esperado]
        assert [v for _, v in obtido] == pytest.approx([v for _, v in esperado], abs=1e-12)
    assert r["rejeicoes_a_4pct"] == rejeicoes
    assert r["degenerados_sem_veredito"] == degenerados
    assert r["taxa"] == rejeicoes / REPLICAS


def test_estudo_degenerado_conta_como_nao_rejeicao(config, monkeypatch):
    """Erro-padrão zero, sem veredito: entra no denominador e não conta como rejeição."""
    monkeypatch.setattr(V.H, "teste_da_h1b_dois_metodos",
                        lambda g, medias, alfa: {"status": "degenerado", "motivo": "ep zero"})
    r = V.celula(config, "nulo_exato", 3, 2, 0, "iguais", 0)
    assert r["degenerados_sem_veredito"] == 2
    assert r["rejeicoes_a_4pct"] == 0 and r["taxa"] == 0.0


def test_criterio_de_wilson_nao_e_execucao_registrada():
    tudo = (V.REPLICAS_REGISTRADAS, V.PILOTO_REGISTRADO, list(V.G.MUNDOS), list(V.NS))
    assert V._como_registrada(*tudo, V.CRITERIO_REGISTRADO)
    assert not V._como_registrada(*tudo, "wilson_4")


def _rodadas_sem_a_frase(frase):
    """`Estudo.rodadas` com os doadores sem as gravações de treino de uma frase."""
    def rodadas(self, alvo, pers, jackknife):
        outros = [q for q in self.pessoas if q != alvo]
        ficam = [i for i in range(len(self.y_tr)) if self.y_tr[i] != frase]
        pool = [{"pessoa": q, "arquivo": "{}_{}".format(q, i), "frase": self.y_tr[i],
                 "sessao": self.s_tr[i]} for q in outros for i in ficam]
        X_pool = {c: np.vstack([self.Xtr[q][c][ficam] for q in outros]) for c in V.CAMADAS}
        return V.EI.rodadas_do_alvo(
            self.config, alvo, V.EI.contagem_do_alvo(self.y_tr, self.s_tr), pool, X_pool,
            self.Xte[alvo], self.y_te, self.padrao, self.checkpoint, self.padrao, 20,
            V.C.SEMENTE, outros if jackknife else [], personalizado=pers, com_completo=False)
    return rodadas


def test_rodadas_com_o_reduzido_sao_contadas(config):
    """Nos mundos da verificação os doadores têm todas as frases e o reduzido não é acionado;
    com os doadores sem uma frase, toda rodada usa o reduzido e a contagem mostra isso."""
    G = V.G
    mu = G.centros(np.random.SeedSequence([20261005, 99, 0]))
    normal = V.gerar(G.MUNDOS["nulo_exato"], mu, 3, np.random.default_rng(1), config, "iguais")
    normal.ganhos(jackknife=True)
    assert normal.exercicio["rodadas"] == 9
    assert normal.exercicio["rodadas_com_personalizado_reduzido"] == 0
    sem = V.gerar(G.MUNDOS["nulo_exato"], mu, 3, np.random.default_rng(1), config, "iguais")
    sem.rodadas = _rodadas_sem_a_frase(sem.y_tr[0]).__get__(sem)
    sem.ganhos(jackknife=True)
    assert sem.exercicio["rodadas_com_personalizado_reduzido"] == 9
    assert sum(sem.exercicio["configuracoes_do_igualado"].values()) == 9


def test_a_celula_grava_o_piloto_e_as_replicas_com_as_configuracoes(config):
    """Protocolo, seção 8: por célula, as configurações escolhidas e as rodadas com o reduzido,
    no piloto e nas réplicas."""
    r = V.celula(config, "nulo_exato", 3, 2, 2, "iguais", 0)
    piloto, replicas = r["exercicio_no_piloto"], r["exercicio_nas_replicas"]
    # piloto sem jackknife: uma rodada por participante; réplicas: a principal e as sem k
    assert piloto["rodadas"] == 2 * 3 and replicas["rodadas"] == 2 * 3 * 3
    assert sum(piloto["configuracoes_escolhidas"].values()) == 2 * 3
    assert sum(piloto["configuracoes_do_igualado"].values()) == 2 * 3
    assert sum(replicas["configuracoes_do_igualado"].values()) == 2 * 3 * 3
    assert piloto["rodadas_com_personalizado_reduzido"] == 0
    assert replicas["rodadas_com_personalizado_reduzido"] == 0


def test_o_indice_da_celula_segue_os_mundos_e_dentro_de_cada_mundo_o_n(tmp_path, monkeypatch):
    """Protocolo, seção 8: "the cell index follows the order of the worlds in the generator and,
    within each world, of N". O índice entra na semente de cada célula; aqui se confere o que
    `main` passa a `celula`, na execução inteira e numa execução de uma célula só."""
    vistas = []

    def falsa(config, mundo, N, replicas, piloto, camadas, indice, **_):
        vistas.append((mundo, N, indice))
        return {"mundo": mundo, "N": N, "indice": indice, "rejeicoes_a_4pct": 0,
                "replicas": replicas, "wilson95": [None, None], "segundos_piloto": 0.0,
                "segundos_replicas": 0.0}

    monkeypatch.setattr(V, "celula", falsa)
    monkeypatch.setattr(V, "aquecer", lambda config: None)
    monkeypatch.setattr(V, "carregar_config", lambda: {})
    monkeypatch.setattr(V, "_gravar", lambda *a, **k: {"resultado": "teste"})
    assert V.main([str(tmp_path / "todas.json"), "--replicas", "1", "--piloto", "1"]) == 0
    esperado = [(m, n, i * len(V.NS) + j) for i, m in enumerate(V.G.MUNDOS)
                for j, n in enumerate(V.NS)]
    assert vistas == esperado
    assert vistas[0] == ("nulo_exato", 3, 0) and vistas[-1] == ("pior_caso", 12, 23)
    vistas.clear()
    V.main([str(tmp_path / "uma.json"), "--mundos", "entre_baixa", "--n", "5",
            "--replicas", "1", "--piloto", "1"])
    assert vistas == [("entre_baixa", 5, 9)]
