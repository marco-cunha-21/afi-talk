from __future__ import annotations

import csv
import copy
import hashlib
import json
import stat
from pathlib import Path

import pytest

from src import avaliacao_estudo
from src.config import carregar_config
from conftest import criterios_da_classe_1_que_nao_reprovam, lote_sintetico_sem_escolha_forcada
from scripts import avaliar_estudo as cli_avaliar


@pytest.fixture
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    # ver conftest: o lote oficial recusa sem os valores da classe 1 (regra 3)
    return criterios_da_classe_1_que_nao_reprovam(lote_sintetico_sem_escolha_forcada(cfg))


def _resultado(condicao, transcricoes=None):
    resultado = {
        "esquema": "transcricao" if condicao == "generico" else "treino_teste",
        "n": 2,
        "classes": ["a", "b"],
        "acuracia": 0.5,
        "uar": 0.5,
        "top3": 1.0,
        "matriz_confusao": [[1, 0], [1, 0]],
        "verdadeiros": ["a", "b"],
        "predicoes": ["a", "a"],
        # o motor devolve o crédito por gravação e as empatadas no topo
        "acertos": [1.0, 0.0],
        "empatadas_no_topo": [[], []],
        "probabilidades": [[1.0, 0.0], [1.0, 0.0]],
        "condicao": condicao,
        "alvo": "P001",
    }
    if transcricoes is not None:
        resultado.update(
            transcricoes=transcricoes,
            similaridades=[1.0, 0.5],
            rankings=[[['a', 1.0], ['b', 0.0]], [['a', 0.5], ['b', 0.4]]],
        )
    return resultado


def _lote():
    resultados = {
        "generico": _resultado("generico", ["texto pessoal um", "texto pessoal dois"]),
        "entre_pessoas": _resultado("entre_pessoas"),
        "personalizado": _resultado("personalizado"),
    }
    return {
        "esquema": "avaliacao_oficial",
        "participantes": ["P001"],
        "condicoes": list(avaliacao_estudo.CONDICOES_OFICIAIS),
        "registros": [{
            "participante": "P001",
            "grupo": "afi",
            "resultados": resultados,
            "classificador_por_condicao": {
                "personalizado": "knn", "entre_pessoas": "knn", "generico": None,
            },
            "contrastes_uar": avaliacao_estudo._contrastes_uar(resultados),
            "indisponiveis": {},
            "procedencia_do_generico": {
                "modelo": "medium", "versoes": {"whisperx": "3.8.6"},
                "decodificacao": {"tamanho_do_lote": 8}, "estado": "lida da saudação da ponte",
            },
            "indices_teste": [2, 3],
            "arquivos_teste": [
                {"indice": 2, "arquivo": "exemplo_0003.wav", "sha256": "a" * 64, "rotulo": "a",
                 "sessao": 5},
                {"indice": 3, "arquivo": "exemplo_0004.wav", "sha256": "b" * 64, "rotulo": "b",
                 "sessao": 5},
            ],
            "classes": ["a", "b"],
            "n": 2,
        }],
        # 8 gravações de treino por frase, 4 em cada sessão de treino, para o
        # exportador aplicar o treino mínimo por sessão. Sintético.
        "entradas": {"P001": [
            {"arquivo": "treino_{}_{}.wav".format(f, k),
             "sha256_audio": "{}{}".format(f, k), "rotulo": f,
             "conjunto": "treino", "grupo": "afi", "sessao": 1 + k % 2}
            for f in ("a", "b") for k in range(8)]},
    }


def test_contrastes_uar_usam_as_duas_bases_decididas():
    resultados = {
        "generico": {"uar": 0.20},
        "entre_pessoas": {"uar": 0.55},
        "personalizado": {"uar": 0.85},
    }

    assert avaliacao_estudo._contrastes_uar(resultados) == {
        "principal_personalizado_menos_generico": pytest.approx(0.65),
        "interpretavel_personalizado_menos_entre_pessoas": pytest.approx(0.30),
    }


def test_saida_oficial_separa_transcricao_em_area_protegida(config, tmp_path):
    config["caminhos"]["resultados"] = str(tmp_path / "results")
    config["caminhos"]["store"] = str(tmp_path / "store")

    lote = _lote()
    lote["metadados"] = {"falso": "não pode sobrescrever os oficiais"}
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(
        config,
        lote,
        metadados={
            "git_commit": "abc123",
            "gerado_em_utc": "falso",
            "auditoria_protegida": "falso",
        },
    )

    pasta = saidas["resultados"]
    assert {"avaliacao.json", "metricas.csv", "contrastes.csv", "tabela_resumo.md", "config_usado.yaml"} <= {
        item.name for item in pasta.iterdir()
    }
    documento = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    serializado = json.dumps(documento, ensure_ascii=False)
    assert "texto pessoal" not in serializado
    generico_publico = documento["registros"][0]["resultados"]["generico"]
    assert "transcricoes" not in generico_publico
    # versão e decodificação do Genérico chegam ao JSON oficial
    procedencia = documento["registros"][0]["procedencia_do_generico"]
    assert procedencia["versoes"] == {"whisperx": "3.8.6"}
    assert procedencia["decodificacao"] == {"tamanho_do_lote": 8}
    assert documento["metadados"]["git_commit"] == "abc123"
    assert documento["metadados"]["gerado_em_utc"] != "falso"
    assert documento["metadados"]["auditoria_protegida"] != "falso"
    assert "falso" not in documento["metadados"]
    # campos 11 e 16: medidas da página e registro das sessões, gravados e declarados
    assert {"medidas_da_pagina.csv", "sessoes_por_participante.csv",
            "fala_cortada_nas_sessoes_3_a_6.csv"} <= {item.name for item in pasta.iterdir()}
    assert documento["metadados"]["medidas_da_pagina"]["arquivo"] == "medidas_da_pagina.csv"
    assert documento["metadados"]["registro_das_sessoes"]["arquivos"] == [
        "sessoes_por_participante.csv", "fala_cortada_nas_sessoes_3_a_6.csv"]

    auditoria = json.loads(
        saidas["auditoria_protegida"].read_text(encoding="utf-8")
    )
    assert auditoria["participantes"][0]["gravacoes"][0]["transcricao"] == "texto pessoal um"
    assert stat.S_IMODE(saidas["auditoria_protegida"].stat().st_mode) == 0o600
    with open(pasta / "metricas.csv", encoding="utf-8", newline="") as arquivo:
        linhas = list(csv.DictReader(arquivo))
    # uma linha por condição, só o sistema registrado (campo 15); nenhuma repetição com outro
    # classificador, que o registro não prevê
    assert [(l["condicao"], l["papel"]) for l in linhas] == [
        ("generico", "principal"),
        ("entre_pessoas", "principal"),
        ("personalizado", "principal"),
    ]
    principal = next(l for l in linhas if l["condicao"] == "personalizado")
    assert principal["classificador"] == "knn"
    generico = next(l for l in linhas if l["condicao"] == "generico")
    assert generico["classificador"] == "n/d", (
        "o Genérico não tem classificador; inventar um nome ali seria falso"
    )

    tabela = (pasta / "tabela_resumo.md").read_text(encoding="utf-8")
    assert "| classificador | papel |" in tabela
    assert "repeticao" not in tabela and "robustez" not in tabela
    # Com kNN k=1 o top-3 é idêntico ao top-1 por construção; a tabela diz isso a quem lê.
    assert "idêntica ao top-1" in tabela
    with open(pasta / "contrastes.csv", encoding="utf-8", newline="") as arquivo:
        contrastes = list(csv.DictReader(arquivo))
    assert {linha["contraste"] for linha in contrastes} == {
        "principal_personalizado_menos_generico",
        "interpretavel_personalizado_menos_entre_pessoas",
    }
    assert len(list(pasta.glob("matriz_P001_*.png"))) == 3


def test_lote_oficial_recusa_engenharia_e_resultado_parcial(monkeypatch, config):
    # dublê sem modelo em disco; a conferência e o fluxo têm testes próprios
    monkeypatch.setattr(avaliacao_estudo, "_conferir_modelos_do_lote", lambda *_a, **_k: None)
    monkeypatch.setattr(avaliacao_estudo, "_fluxo_de_gravacoes", lambda *_a: [])
    monkeypatch.setattr(
        avaliacao_estudo,
        "_identidades_da_populacao",
        lambda _config, _pessoas: {"ENG900": [{"grupo": "engenharia"}]},
    )
    with pytest.raises(ValueError, match="voz de engenharia"):
        avaliacao_estudo.avaliar_estudo_em_lote(config, ["ENG900"])

    monkeypatch.setattr(
        avaliacao_estudo,
        "_identidades_da_populacao",
        lambda _config, _pessoas: {"P001": [{"grupo": "afi", "arquivo": "a.wav",
                                             "sha256_audio": "a" * 64,
                                             "conjunto": "teste", "sessao": 5}]},
    )
    monkeypatch.setattr(
        avaliacao_estudo,
        "avaliar_condicoes_no_teste",
        lambda *_args, **_kwargs: {
            "resultados": {"personalizado": {}},
            "indisponiveis": {"generico": "sem transcritor"},
        },
    )
    with pytest.raises(ValueError, match="não pode ser parcial"):
        avaliacao_estudo.avaliar_estudo_em_lote(config, ["P001"])


def test_lote_registra_todas_as_entradas_e_recusa_banco_que_muda(monkeypatch, config):
    # dublê sem modelo em disco; a conferência e o fluxo têm testes próprios
    monkeypatch.setattr(avaliacao_estudo, "_conferir_modelos_do_lote", lambda *_a, **_k: None)
    monkeypatch.setattr(avaliacao_estudo, "_fluxo_de_gravacoes", lambda *_a: [])
    fotos = [
        {"P001": [{"grupo": "afi", "arquivo": "a.wav", "sha256": "a" * 64,
                   "sha256_audio": "a" * 64, "conjunto": "teste"}]},
        {"P001": [{"grupo": "afi", "arquivo": "a.wav", "sha256": "b" * 64,
                   "sha256_audio": "b" * 64, "conjunto": "teste"}]},
    ]
    monkeypatch.setattr(
        avaliacao_estudo,
        "_identidades_da_populacao",
        lambda _config, _pessoas: fotos.pop(0),
    )
    registro = copy.deepcopy(_lote()["registros"][0])
    registro.pop("participante")
    registro.pop("grupo")
    monkeypatch.setattr(
        avaliacao_estudo,
        "avaliar_condicoes_no_teste",
        lambda *_args, **_kwargs: registro,
    )

    with pytest.raises(RuntimeError, match="mudaram durante a avaliação"):
        avaliacao_estudo.avaliar_estudo_em_lote(config, ["P001"])


def test_identidade_da_populacao_inclui_audio_e_sidecar(monkeypatch, config, tmp_path):
    wav = tmp_path / "exemplo_0001.wav"
    sidecar = tmp_path / "exemplo_0001.json"
    wav.write_bytes(b"audio")
    sidecar.write_bytes(b'{"rotulo":"a"}')
    monkeypatch.setattr(
        avaliacao_estudo.io_store,
        "listar_exemplos",
        lambda _config, _pessoa: [{
            "caminho": Path(wav),
            "rotulo": "a",
            "conjunto": "treino",
            "grupo": "afi",
            "sessao": 1,
        }],
    )

    item = avaliacao_estudo._identidades_da_populacao(config, ["P001"])["P001"][0]

    assert len(item["sha256_audio"]) == 64
    assert len(item["sha256_sidecar"]) == 64
    assert item["sha256_audio"] != item["sha256_sidecar"]


def test_falha_na_figura_nao_deixa_saida_final_nem_transcricao(config, tmp_path, monkeypatch):
    config["caminhos"]["resultados"] = str(tmp_path / "results")
    config["caminhos"]["store"] = str(tmp_path / "store")

    def falhar(*_args, **_kwargs):
        raise RuntimeError("figura falhou")

    monkeypatch.setattr(avaliacao_estudo.evaluate, "figura_matriz_confusao", falhar)
    with pytest.raises(RuntimeError, match="figura falhou"):
        avaliacao_estudo.gravar_avaliacao_oficial(config, _lote())

    assert list((tmp_path / "results").iterdir()) == []
    assert list((tmp_path / "store" / "transcricoes").iterdir()) == []


def test_cli_recusa_arvore_git_suja_antes_de_criar_transcritor(monkeypatch):
    monkeypatch.setattr(cli_avaliar, "_git", lambda *_args: " M arquivo.py")
    chamado = {"transcritor": False}

    def criar(_config):
        chamado["transcritor"] = True

    monkeypatch.setattr(cli_avaliar, "criar_transcritor", criar)

    with pytest.raises(SystemExit) as saida:
        cli_avaliar.main(["P001"])

    assert saida.value.code == 2
    assert chamado["transcritor"] is False


def test_cli_passa_populacao_explicita_e_fecha_transcritor(monkeypatch, tmp_path):
    class Transcritor:
        fechado = False

        def fechar(self):
            self.fechado = True

    transcritor = Transcritor()
    observado = {}
    monkeypatch.setattr(cli_avaliar, "_git", lambda *_args: "")
    monkeypatch.setattr(cli_avaliar, "carregar_config", lambda _caminho: {"cfg": True})
    # o config falso não tem grade; a conferência da seleção registrada tem
    # teste próprio
    monkeypatch.setattr(cli_avaliar, "conferir_selecao_registrada", lambda _config: [])
    monkeypatch.setattr(cli_avaliar, "criar_transcritor", lambda _config: transcritor)
    # a trava da divisão (campo 07) tem teste próprio
    monkeypatch.setattr(cli_avaliar, "_conferir_divisao_registrada", lambda c, p: None)
    monkeypatch.setattr(
        cli_avaliar,
        "_metadados_do_ambiente",
        lambda: {"git_commit": "abc123"},
    )

    # os executores do campo 22 têm teste próprio (test_escrita_contra_leitura)
    monkeypatch.setattr(cli_avaliar, "_sistemas_do_campo_22", lambda c, t, p: {})

    def avaliar(config, participantes, transcritor=None, pontuador_forcado=None,
                sistemas_do_whisper=None):
        observado.setdefault("ordem", []).append("lote")
        observado.update(
            config=config,
            participantes=participantes,
            transcritor=transcritor,
        )
        return {"esquema": "avaliacao_oficial"}

    def sti_do_banco(config, participantes):
        observado.update(sti_pedido_para=list(participantes))
        return {"P001": {"a": 0.1}}, {"P002": "ValueError: sem consistência"}

    def gravar(config, lote, metadados=None, sti=None, sti_ausente=None,
               variacao=None, variacao_ausente=None, datas_das_sessoes=None,
               sensibilidades_declaradas=None, inteligibilidade_no_treino=None,
               entradas_da_h2=None):
        observado.update(lote=lote, metadados=metadados, sti=sti,
                         sti_ausente=sti_ausente, datas=datas_das_sessoes,
                         sens45=sensibilidades_declaradas,
                         inteligibilidade=inteligibilidade_no_treino)
        return {
            "resultados": tmp_path / "resultados",
            "auditoria_protegida": tmp_path / "auditoria.json",
        }

    monkeypatch.setattr(cli_avaliar, "avaliar_estudo_em_lote", avaliar)
    monkeypatch.setattr(cli_avaliar, "gravar_avaliacao_oficial", gravar)
    monkeypatch.setattr(cli_avaliar, "sti_do_banco", sti_do_banco)
    monkeypatch.setattr(cli_avaliar, "variacao_do_banco", lambda c, p: ({}, {}))

    def inteligibilidade(config, participantes, transcritor_usado):
        # a medida lê só treino e é pedida antes do lote, com o mesmo
        # transcritor do Genérico
        observado.setdefault("ordem", []).append("inteligibilidade")
        observado.update(intel_para=list(participantes),
                         intel_transcritor=transcritor_usado)
        return [{"pessoa": "P001"}]

    monkeypatch.setattr(cli_avaliar, "inteligibilidade_no_treino", inteligibilidade)

    assert cli_avaliar.main(["P001", "P002", "--config", str(tmp_path / "c.yaml")]) == 0
    assert observado["ordem"] == ["inteligibilidade", "lote"]
    assert observado["intel_para"] == ["P001", "P002"]
    assert observado["intel_transcritor"] is transcritor
    assert observado["inteligibilidade"] == [{"pessoa": "P001"}]
    # o STI do acertos.csv é pedido para a mesma população e chega ao gravador
    assert observado["sti_pedido_para"] == ["P001", "P002"]
    assert observado["sti"] == {"P001": {"a": 0.1}}
    assert observado["sti_ausente"] == {"P002": "ValueError: sem consistência"}
    assert observado["participantes"] == ["P001", "P002"]
    assert observado["transcritor"] is transcritor
    assert observado["metadados"] == {"git_commit": "abc123"}
    assert transcritor.fechado is True


# A saída oficial grava o acertos.csv ao lado do avaliacao.json. Lote de
# engenharia, sem dado real.

def _ler_acertos(pasta):
    with open(pasta / "acertos.csv", encoding="utf-8") as arq:
        return list(csv.DictReader(arq))


def test_saida_oficial_grava_o_acertos_csv_com_o_sti_recebido(config):
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(
        config, _lote(), metadados={"git_commit": "abc123"},
        sti={"P001": {"a": 0.25}}, sti_ausente={})
    pasta = saidas["resultados"]
    linhas = _ler_acertos(pasta)
    # 2 gravações de teste × 3 condições, uma linha cada
    assert len(linhas) == 6
    assert {l["condicao"] for l in linhas} == set(avaliacao_estudo.CONDICOES_OFICIAIS)
    # o acerto é o vetor pessimista [1, 0], não predição == rótulo
    assert [l["acerto"] for l in linhas if l["condicao"] == "personalizado"] == ["1", "0"]
    assert {l["frase"]: l["sti"] for l in linhas} == {"a": "0.25", "b": ""}
    assert {l["sessao"] for l in linhas} == {"5"}
    assert "texto pessoal" not in (pasta / "acertos.csv").read_text(encoding="utf-8")
    documento = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    declarado = documento["metadados"]["acertos_csv"]
    assert declarado["arquivo"] == "acertos.csv"
    assert "consistencia" in declarado["origem_do_sti"]
    assert declarado["sti_ausente"] == {}
    # campos 18 e 22: a análise pré-registrada confere o acertos.csv contra este sha256
    assert declarado["sha256"] == hashlib.sha256((pasta / "acertos.csv").read_bytes()).hexdigest()
    assert not list(pasta.glob("*.parcial"))


def test_saida_oficial_sem_sti_declara_a_ausencia_por_pessoa(config):
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(config, _lote())
    pasta = saidas["resultados"]
    assert {l["sti"] for l in _ler_acertos(pasta)} == {""}
    documento = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    declarado = documento["metadados"]["acertos_csv"]
    assert declarado["origem_do_sti"] is None
    assert "não fornecido" in declarado["sti_ausente"]["P001"]


def test_inteligibilidade_que_nao_saiu_leva_o_motivo_de_quem_pediu(config):
    motivo = "falha ao calcular a medida (OSError); medida não calculada"
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(
        config, _lote(), inteligibilidade_no_treino=motivo)
    pasta = saidas["resultados"]
    documento = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    assert documento["metadados"]["inteligibilidade_no_treino"] == {
        "arquivo": None, "motivo": motivo}
    assert not (pasta / "inteligibilidade_no_treino.csv").exists()


def test_lote_sem_sessao_nao_deixa_saida_oficial_nem_transcricao(config):
    lote = _lote()
    del lote["registros"][0]["arquivos_teste"][0]["sessao"]
    with pytest.raises(ValueError, match="sessão"):
        avaliacao_estudo.gravar_avaliacao_oficial(config, lote)
    for pasta in (Path(config["caminhos"]["resultados"]),
                  Path(config["caminhos"]["store"]) / "transcricoes"):
        assert not pasta.exists() or not any(pasta.iterdir()), pasta


def test_saida_oficial_grava_as_entradas_da_h2_e_declara(config, tmp_path):
    """Pré-registro, campo 18: os arquivos por célula da H2 saem ao lado do
    acertos.csv, com os nomes das chaves congeladas; sem entradas, o
    avaliacao.json diz por quê.
    """
    from src import entradas_da_h2 as eh2

    config["caminhos"]["resultados"] = str(tmp_path / "results")
    config["caminhos"]["store"] = str(tmp_path / "store")
    linhas = {m: [{"pessoa": "P001", "frase": "a", "valor": v}]
              for m, v in {"sessao_do_bloco": 3, "fracao_saturada": 0.0,
                           "barulho_relatado": 0.5, "duracao": 1.2,
                           "repeticoes_do_bloco": 12}.items()}
    declaracao = {"celulas_vazias": {}, "pessoas_fora": {},
                  "nao_gravados": {"indice_marco_de_voz": "motivo"}}
    saidas = avaliacao_estudo.gravar_avaliacao_oficial(
        config, _lote(), entradas_da_h2=(linhas, declaracao))
    pasta = saidas["resultados"]
    nomes = eh2.nomes_dos_arquivos()
    assert set(nomes.values()) <= {item.name for item in pasta.iterdir()}
    doc = json.loads((pasta / "avaliacao.json").read_text(encoding="utf-8"))
    assert set(doc["metadados"]["entradas_da_h2"]["arquivos"]) == set(nomes)
    sem = avaliacao_estudo.gravar_avaliacao_oficial(config, _lote())
    doc2 = json.loads((sem["resultados"] / "avaliacao.json").read_text(encoding="utf-8"))
    assert doc2["metadados"]["entradas_da_h2"]["arquivos"] == {}
    assert doc2["metadados"]["entradas_da_h2"]["motivo"]


def test_lote_oficial_recusa_conjunto_fora_do_protocolo(config):
    """Campo 07: a divisão do lote oficial é a das sessões (1 e 2 treino, 3 e 4
    consistência, 5 e 6 teste).
    """
    certo = {"P001": [{"arquivo": "a.wav", "conjunto": "teste", "sessao": 5},
                      {"arquivo": "b.wav", "conjunto": "consistencia", "sessao": 3},
                      {"arquivo": "c.wav", "conjunto": "treino", "sessao": 2}]}
    avaliacao_estudo.conferir_conjuntos_pelo_protocolo(config, certo)
    for errado in ({"arquivo": "d.wav", "conjunto": "teste", "sessao": 2},
                   {"arquivo": "e.wav", "conjunto": "treino", "sessao": None},
                   {"arquivo": "f.wav", "conjunto": "consistencia", "sessao": 5}):
        with pytest.raises(ValueError, match="conjunto fora do protocolo"):
            avaliacao_estudo.conferir_conjuntos_pelo_protocolo(
                config, {"P001": certo["P001"] + [errado]})
    protocolo = {int(s["numero"]): s["conjunto"] for s in config["coleta"]["sessoes"]}
    assert protocolo == {1: "treino", 2: "treino", 3: "consistencia",
                         4: "consistencia", 5: "teste", 6: "teste"}


def test_cli_oficial_chama_a_trava_da_divisao_antes_do_lote():
    import inspect
    fonte = inspect.getsource(cli_avaliar.main)
    assert fonte.index("_conferir_divisao_registrada(") < fonte.index(
        "avaliar_estudo_em_lote(")
    trava = inspect.getsource(cli_avaliar._conferir_divisao_registrada)
    assert "conferir_conjuntos_pelo_protocolo" in trava
