"""Critério e invocação da verificação da regra dos dois métodos (campo 18). Sintético."""
import importlib.util
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]


def _carregar():
    spec = importlib.util.spec_from_file_location(
        "verificar_regra_dois_metodos", RAIZ / "scripts" / "verificar_regra_dois_metodos.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V = _carregar()


def test_criterio_registrado_pela_taxa_observada_acima_de_5pct():
    # campo 18: 2.000 réplicas; reprova se a taxa observada passar de 5 %
    assert V.reprova_pela_taxa_observada(101, 2000)
    assert not V.reprova_pela_taxa_observada(100, 2000)  # 5 % exato não reprova
    assert not V.reprova_pela_taxa_observada(0, 2000)
    assert V.CRITERIOS[V.CRITERIO_REGISTRADO][0] is V.reprova_pela_taxa_observada


def test_criterio_anterior_pelo_limite_de_wilson_nao_e_o_registrado():
    # 30/500 = 6 %: Wilson inferior ~4,2 % > 4 % -> reprova; 26/500 = 5,2 %: não
    assert V.wilson(30, 500)[0] == pytest.approx(0.0423, abs=5e-4)
    assert V.reprova_pelo_limite_de_wilson(30, 500)
    assert not V.reprova_pelo_limite_de_wilson(26, 500)
    assert V.reprova_pela_taxa_observada(26, 500)
    assert V.CRITERIO_REGISTRADO != "wilson_4"


def test_parametros_registrados():
    assert V.SEMENTE == 20261120 and V.SEMENTE_DOS_MUNDOS == 20261005
    assert V.NS == (3, 5, 8, 12) and V.CAMADAS == (12, 18)
    assert V.REPLICAS_REGISTRADAS == 2000 and V.PILOTO_REGISTRADO == 2000


def test_padroes_da_linha_de_comando_sao_os_registrados_e_batem_com_as_chaves():
    """Réplicas, piloto, critério, camadas e sementes do Protocolo, seção 8, são os padrões, e
    as chaves congeladas dizem o mesmo."""
    import argparse
    capturado = {}
    original = argparse.ArgumentParser.parse_args

    def _captura(self, argv=None, namespace=None):
        a = original(self, argv, namespace)
        capturado.update(vars(a))
        raise SystemExit(0)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(argparse.ArgumentParser, "parse_args", _captura)
        with pytest.raises(SystemExit):
            V.main(["x.json"])
    assert capturado["replicas"] == 2000 and capturado["piloto"] == 2000
    assert capturado["criterio"] == "taxa_observada_5"
    assert capturado["camadas"] == "iguais" and capturado["sementes"] == "registro"
    ch = V.C.CHAVES
    assert ch["verificacao_dois_metodos_replicas"] == V.REPLICAS_REGISTRADAS
    assert ch["verificacao_dois_metodos_piloto"] == V.PILOTO_REGISTRADO
    assert ch["verificacao_dois_metodos_semente"] == V.SEMENTE
    assert "acima_de_5pct" in ch["verificacao_dois_metodos_criterio"]
    assert ch["verificacao_dois_metodos_camadas"].startswith("iguais")
    assert "0_no_piloto_e_1_nas_replicas" in ch["verificacao_dois_metodos_sementes"]


def test_ganho_da_rodada_usa_o_personalizado_reduzido_quando_existe():
    y = ["a", "a", "b", "b"]
    est = V.Estudo.__new__(V.Estudo)
    est.y_te = y
    est.exercicio = V._exercicio_vazio()
    rodada = {"configuracao": {"camada": 12, "classificador": "knn_k1"},
              "sorteios": [{"acertos": [0, 0, 1, 1]}, {"acertos": [0, 0, 0, 1]}],
              "personalizado_reduzido": {"sorteios": [{"acertos": [1, 0, 1, 1]},
                                                      {"acertos": [1, 0, 1, 1]}]}}
    pers = {"acertos": [1, 1, 1, 1]}
    # reduzido: a=0,5 b=1 -> 0,75; igualado: a=0 b=0,75 -> 0,375
    assert est.ganho_da_rodada(rodada, pers) == pytest.approx(0.375)
    assert est.exercicio["rodadas_com_personalizado_reduzido"] == 1
    rodada["personalizado_reduzido"] = None
    assert est.ganho_da_rodada(rodada, pers) == pytest.approx(1 - 0.375)
    assert est.exercicio["rodadas"] == 2
    assert est.exercicio["rodadas_com_personalizado_reduzido"] == 1
    assert est.exercicio["configuracoes_do_igualado"] == {"12/knn_k1": 2}


# resultado parcial por célula e retomada

def _celula_falsa(mundo, N, rejeicoes=10, replicas=2000, piloto=2000):
    return {"mundo": mundo, "N": N, "replicas": replicas, "piloto": piloto,
            "rejeicoes_a_4pct": rejeicoes, "wilson95": V.wilson(rejeicoes, replicas),
            "reprova": V.reprova_pela_taxa_observada(rejeicoes, replicas),
            "segundos_piloto": 1.0, "segundos_replicas": 1.0}


def _argumentos(tmp_path, replicas=2000, piloto=2000):
    import argparse
    return argparse.Namespace(saida=str(tmp_path / "v.json"), camadas="iguais",
                              sementes="registro", replicas=replicas, piloto=piloto)


def test_resultado_parcial_nao_tem_veredito_e_o_final_tem(tmp_path):
    import json
    a = _argumentos(tmp_path)
    celulas = [_celula_falsa("nulo_exato", 3)]
    parcial = V._gravar(a, celulas, {"x": "1"}, registrado=True, parcial=True)
    assert parcial["resultado"] == "parcial" and parcial["completa_como_registrada"] is False
    assert json.load(open(a.saida, encoding="utf-8"))["parcial"] is True
    final = V._gravar(a, celulas, {"x": "1"}, registrado=True, parcial=False)
    assert final["resultado"] == "aprovada" and final["completa_como_registrada"] is True
    reprovada = V._gravar(a, celulas + [_celula_falsa("nulo_exato", 5, rejeicoes=101)],
                          {"x": "1"}, registrado=True, parcial=False)
    assert reprovada["resultado"] == "reprovada"
    reduzida = V._gravar(a, celulas, {"x": "1"}, registrado=False, parcial=False)
    assert reduzida["resultado"] == "nao_conclusiva_execucao_reduzida"


def test_retomada_so_reaproveita_celulas_com_os_mesmos_parametros_e_arquivos(tmp_path):
    a = _argumentos(tmp_path)
    assert V._celulas_ja_gravadas(a, {"x": "1"}) == {}
    V._gravar(a, [_celula_falsa("nulo_exato", 3), _celula_falsa("nulo_exato", 5)],
              {"x": "1"}, registrado=True, parcial=True)
    assert sorted(V._celulas_ja_gravadas(a, {"x": "1"})) == [("nulo_exato", 3),
                                                             ("nulo_exato", 5)]
    # outro número de réplicas ou de estudos do piloto: refaz; outra identidade: recusa
    with pytest.raises(ValueError, match="outra identidade"):
        V._celulas_ja_gravadas(a, {"x": "2"})
    assert V._celulas_ja_gravadas(_argumentos(tmp_path, replicas=100), {"x": "1"}) == {}
    assert V._celulas_ja_gravadas(_argumentos(tmp_path, piloto=10), {"x": "1"}) == {}


# critério e junção das células rodadas em separado

def test_o_resultado_grava_o_criterio_aplicado(tmp_path):
    # 26/500 = 5,2 %: reprova pela taxa observada; o limite inferior de Wilson (~3,6 %) não
    a = _argumentos(tmp_path)
    celulas = [_celula_falsa("nulo_exato", 3, rejeicoes=26, replicas=500)]
    r = V._gravar(a, celulas, {"x": "1"}, registrado=True, parcial=False)
    assert r["resultado"] == "reprovada" and r["criterio"] == "taxa_observada_5"
    a.criterio = "wilson_4"
    r = V._gravar(a, celulas, {"x": "1"}, registrado=True, parcial=False)
    assert r["resultado"] == "aprovada" and r["criterio"] == "wilson_4"
    assert "não registrado" in r["texto_do_criterio"]


def _parte(tmp_path, nome, celulas, hashes=None, parcial=False):
    a = _argumentos(tmp_path)
    a.saida = str(tmp_path / nome)
    V._gravar(a, celulas, hashes or {"x": "1"}, registrado=False, parcial=parcial)
    return a.saida


def _todas(rejeicoes=10):
    return [_celula_falsa(m, n, rejeicoes=rejeicoes) for m in V.G.MUNDOS for n in V.NS]


def test_juntar_as_24_celulas_da_o_veredito_registrado(tmp_path):
    todas = _todas()
    partes = [_parte(tmp_path, "p{}.json".format(i), todas[i::4]) for i in range(4)]
    r = V.juntar(str(tmp_path / "v.json"), partes)
    assert r["completa_como_registrada"] is True and r["resultado"] == "aprovada"
    assert [(c["mundo"], c["N"]) for c in r["celulas"]] == [
        (m, n) for m in V.G.MUNDOS for n in V.NS]
    # uma célula que reprova decide
    todas[5] = _celula_falsa(todas[5]["mundo"], todas[5]["N"], rejeicoes=101)
    partes = [_parte(tmp_path, "q{}.json".format(i), todas[i::4]) for i in range(4)]
    assert V.juntar(str(tmp_path / "w.json"), partes)["resultado"] == "reprovada"


def test_juntar_sem_todas_as_celulas_fica_parcial(tmp_path):
    parte = _parte(tmp_path, "p.json", _todas()[:5])
    r = V.juntar(str(tmp_path / "v.json"), [parte])
    assert r["parcial"] is True and r["resultado"] == "parcial"


def test_juntar_recusa_partes_incompativeis(tmp_path):
    todas = _todas()
    a = _parte(tmp_path, "a.json", todas[:12])
    outro_programa = _parte(tmp_path, "b.json", todas[12:], hashes={"x": "2"})
    with pytest.raises(ValueError, match="sha256"):
        V.juntar(str(tmp_path / "v.json"), [a, outro_programa])
    repetida = _parte(tmp_path, "c.json", todas[11:])
    with pytest.raises(ValueError, match="célula"):
        V.juntar(str(tmp_path / "v.json"), [a, repetida])
    inacabada = _parte(tmp_path, "d.json", todas[12:], parcial=True)
    with pytest.raises(ValueError, match="parcial"):
        V.juntar(str(tmp_path / "v.json"), [a, inacabada])
    poucas_replicas = _parte(tmp_path, "e.json", [_celula_falsa(c["mundo"], c["N"], replicas=500)
                                                  for c in todas[12:]])
    with pytest.raises(ValueError, match="réplicas"):
        V.juntar(str(tmp_path / "v.json"), [a, poucas_replicas])


def test_juntar_pela_linha_de_comando(tmp_path, capsys):
    todas = _todas()
    partes = [_parte(tmp_path, "p{}.json".format(i), todas[i::2]) for i in range(2)]
    assert V.main([str(tmp_path / "v.json"), "--juntar"] + partes) == 0
    assert "resultado: aprovada" in capsys.readouterr().out


# retomada dentro da célula

class _Interrompe(Exception):
    pass


def test_celula_interrompida_e_retomada_da_os_mesmos_numeros(tmp_path, monkeypatch):
    """Interrompida no piloto e de novo nas réplicas, a célula retomada pelo ponto gravado
    produz os mesmos ganhos, na mesma ordem, que a célula feita de uma vez."""
    from src.config import carregar_config
    config = carregar_config()
    gerar_de_verdade = V.gerar
    vistos = []
    teste_de_verdade = V.H.teste_da_h1b_dois_metodos

    def _registrar(g, medias, alfa):
        vistos.append(sorted(g.items()))
        return teste_de_verdade(g, medias, alfa=alfa)

    monkeypatch.setattr(V.H, "teste_da_h1b_dois_metodos", _registrar)
    args = ("entre_media", 3, 4, 3, "iguais", 9)
    inteira = V.celula(config, *args)
    de_uma_vez = list(vistos)

    vistos.clear()
    chamadas = {"n": 0}

    def _gerar_que_para(limite):
        def g(*a, **k):
            chamadas["n"] += 1
            if chamadas["n"] > limite:
                raise _Interrompe()
            return gerar_de_verdade(*a, **k)
        return g

    ponto = str(tmp_path / "celula.retomada")
    for limite in (2, 4):  # para no meio do piloto (3 estudos), depois no meio das réplicas
        chamadas["n"] = 0
        monkeypatch.setattr(V, "gerar", _gerar_que_para(limite))
        with pytest.raises(_Interrompe):
            V.celula(config, *args, ponto_de_retomada=ponto, a_cada=1, identidade={"x": "1"})
    monkeypatch.setattr(V, "gerar", gerar_de_verdade)
    retomada = V.celula(config, *args, ponto_de_retomada=ponto, a_cada=1, identidade={"x": "1"})
    assert vistos[-4:] == de_uma_vez
    for chave in ("ganho_verdadeiro_estimado", "rejeicoes_a_4pct", "degenerados_sem_veredito"):
        assert retomada[chave] == inteira[chave]


def test_ponto_de_outra_celula_nao_e_usado_e_de_outra_identidade_e_recusado(tmp_path):
    ponto = str(tmp_path / "p.retomada")
    V._gravar_ponto(ponto, {"identidade": {"x": "1", "N": 3}, "fase": "replicas"})
    assert V._ler_ponto(ponto, {"x": "1", "N": 3})["fase"] == "replicas"
    assert V._ler_ponto(ponto, {"x": "1", "N": 5}) is None
    with pytest.raises(ValueError, match="outra identidade.*x"):
        V._ler_ponto(ponto, {"x": "2", "N": 3})


def test_a_celula_grava_o_que_foi_exercido():
    """Configurações escolhidas e rodadas com o Personalizado reduzido, por célula (o campo 18
    nomeia a escolha de configuração e o reduzido entre as peças verificadas)."""
    from src.config import carregar_config
    r = V.celula(carregar_config(), "nulo_exato", 3, 2, 1, "iguais", 0)
    ex = r["exercicio_nas_replicas"]
    # 2 réplicas × 3 participantes, cada um com a rodada principal e as dos outros 2 sem ele
    assert ex["rodadas"] == 2 * 3 * 3
    assert sum(ex["configuracoes_escolhidas"].values()) == 2 * 3
    assert 0 <= ex["rodadas_com_personalizado_reduzido"] <= ex["rodadas"]
    # campo 15: os ajustes da regressão logística e os que não convergiram, por célula
    conv = r["convergencia_da_regressao_logistica"]
    assert set(conv) == {"piloto", "replicas"}
    for fase in ("piloto", "replicas"):
        assert conv[fase]["ajustes"] > 0
        assert 0 <= conv[fase]["ajustes_sem_convergir"] <= conv[fase]["ajustes"]


def test_a_celula_conta_os_avisos_de_nao_convergencia():
    """Com max_iter = 1, todo ajuste da regressão logística deixa de convergir: a célula conta
    cada um, na fase em que ocorreu, e o estudo com aviso (campo 15)."""
    import copy
    import warnings
    from src.config import carregar_config
    config = copy.deepcopy(carregar_config())
    config["classificadores"]["regressao_logistica"]["max_iter"] = 1
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = V.celula(config, "nulo_exato", 3, 1, 1, "iguais", 0)
    conv = r["convergencia_da_regressao_logistica"]
    for fase in ("piloto", "replicas"):
        assert conv[fase]["ajustes"] > 0
        assert conv[fase]["ajustes_sem_convergir"] == conv[fase]["ajustes"]
        assert conv[fase]["estudos_com_aviso"] == 1
        assert conv[fase]["avisos"]


def test_o_resultado_identifica_classificador_config_gerador_e_o_proprio_script(tmp_path):
    import json
    V.main([str(tmp_path / "v.json"),
            "--mundos", "nulo_exato", "--n", "3", "--replicas", "1", "--piloto", "1"])
    saida = json.load(open(tmp_path / "v.json", encoding="utf-8"))
    assert saida["escolhas_declaradas"]["camadas"] == "iguais"
    assert saida["escolhas_declaradas"]["sementes"] == "registro"
    assert saida["resultado"] == "nao_conclusiva_execucao_reduzida"
    assert any("reduzido não é exercido" in t for t in saida["leituras_da_execucao"])
    sha = saida["sha256"]
    for arquivo in ("src/classifier.py", "simulacoes/entre_pessoas/gerador.py",
                    "scripts/verificar_regra_dois_metodos.py", "analise/estudo/h1b.py",
                    "config.yaml (valores lidos)"):
        assert len(sha[arquivo]) == 64
    assert "analise (conjunto)" not in sha


def test_juntar_com_erro_sai_pela_linha_de_comando_sem_traceback(tmp_path, capsys):
    todas = _todas()
    a = _parte(tmp_path, "a.json", todas[:12])
    repetida = _parte(tmp_path, "b.json", todas[11:])
    with pytest.raises(SystemExit) as saida:
        V.main([str(tmp_path / "v.json"), "--juntar", a, repetida])
    assert saida.value.code == 2 and "célula" in capsys.readouterr().err
