"""Retirada de participante.

O invariante não é "a pasta sumiu": depois da retirada, nenhum artefato do
sistema contém informação derivada daquele participante. A parte difícil é que
o dado de quem se retira vive dentro do modelo de outras pessoas, pela condição
Entre-pessoas.

Tudo em tmp_path, com senoides. Nenhum dado real é tocado.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from src import io_store, retirada
from src.classifier import criar_knn
from src.config import carregar_config


@pytest.fixture()
def config(tmp_path):
    cfg = copy.deepcopy(carregar_config())
    cfg["caminhos"]["exemplos"] = str(tmp_path / "exemplos")
    cfg["caminhos"]["store"] = str(tmp_path / "store")
    cfg["caminhos"]["resultados"] = str(tmp_path / "results")
    return cfg


def seno(freq, duracao_s=0.4, taxa=16000):
    t = np.linspace(0, duracao_s, int(taxa * duracao_s), endpoint=False)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _gravar(config, pessoa, quantas=2, grupo="engenharia"):
    for i in range(quantas):
        io_store.salvar_exemplo(
            config, pessoa, seno(300 + 40 * i), 16000,
            rotulo="frase_{}".format(i % 2), conjunto="treino", grupo=grupo,
            condicoes={
                "dispositivo": "sintetico", "ambiente": "teste",
                "houve_ruido": "não", "houve_intercorrencia": "não",
            },
        )


def _modelo(config, pessoa, populacao):
    modelo = criar_knn(3)
    modelo.fit(np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]]), ["a", "b", "a"])
    io_store.salvar_classificador(config, pessoa, modelo, {
        "checkpoint": "x", "camada": 1, "classificador": "knn",
        "pooling": "media", "classes": ["a", "b"],
        "audio": config["audio"], "participantes_da_varredura": sorted(populacao),
    })


def _cache(config, quantas=3):
    for i in range(quantas):
        io_store.gravar_embedding_no_cache(
            config, "x", "media", "chave{}".format(i), np.zeros((2, 4), dtype=np.float32)
        )


# ----------------------------------------------------------------------------
# o invariante
# ----------------------------------------------------------------------------
def test_depois_da_retirada_nenhum_artefato_sobra(config):
    _gravar(config, "ENG001")
    _modelo(config, "ENG001", ["ENG001"])
    _cache(config)

    retirada.executar_retirada(config, "ENG001", confirmar=True)

    assert retirada.verificar_retirada(config, "ENG001") == []
    assert not (io_store.pasta_exemplos(config, "ENG001") / "ENG001").exists()
    assert not (io_store.pasta_store(config) / "modelos" / "ENG001").exists()
    assert not list((io_store.pasta_store(config) / "embeddings").rglob("*.npy"))


def _medidas_derivadas(config):
    """O que o programa grava de ENG001 e ENG002 fora das gravações, dos modelos e do cache:
    fichas da escuta, registro de integridade (gravado por `salvar_exemplo`), registro de
    exclusões na leitura, auditoria protegida das transcrições e pastas de `results/`."""
    store = io_store.pasta_store(config)
    for pessoa in ("ENG001", "ENG002"):
        (store / "escuta" / pessoa).mkdir(parents=True)
        (store / "escuta" / pessoa / "fichas.json").write_text("{}", encoding="utf-8")
    io_store._registrar_exclusao_na_leitura(config, "ENG001", "exemplo_0001.wav", "classe_1", "x")
    io_store._registrar_exclusao_na_leitura(config, "ENG002", "exemplo_0001.wav", "classe_1", "x")
    (store / "transcricoes").mkdir(parents=True)
    (store / "transcricoes" / "2026_avaliacao_oficial.json").write_text(json.dumps({
        "esquema": "auditoria", "participantes": [
            {"participante": "ENG001", "gravacoes": [{"transcricao": "vem aqui"}]},
            {"participante": "ENG002", "gravacoes": [{"transcricao": "por favor"}]},
        ]}), encoding="utf-8")
    (store / "transcricoes" / "2026_varredura_generico.json").write_text(
        json.dumps({"alvo": "ENG001", "gravacoes": []}), encoding="utf-8")
    resultados = Path(config["caminhos"]["resultados"])
    (resultados / "2026_avaliacao_oficial").mkdir(parents=True)
    (resultados / "2026_avaliacao_oficial" / "acertos.csv").write_text(
        "participante,acerto\nENG001,1\nENG002,0\n", encoding="utf-8")
    (resultados / "2026_varredura_ENG002").mkdir()
    (resultados / "2026_varredura_ENG002" / "varredura.json").write_text(
        json.dumps({"alvo": "ENG002", "participantes_da_varredura": ["ENG002"]}),
        encoding="utf-8")


def test_a_retirada_apaga_as_medidas_derivadas_e_so_as_do_participante(config):
    """Campo 22: a retirada apaga as medidas derivadas."""
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    _medidas_derivadas(config)
    store = io_store.pasta_store(config)
    resultados = Path(config["caminhos"]["resultados"])
    assert (store / "integridade" / "ENG001.jsonl").exists()

    plano = retirada.planejar_retirada(config, "ENG001")
    acoes = {(acao, str(c.relative_to(c.parents[1]))) for acao, c in plano["medidas_derivadas"]}
    assert acoes == {
        ("apagar", "escuta/ENG001"),
        ("apagar", "integridade/ENG001.jsonl"),
        ("tirar as linhas", "integridade/exclusoes_na_leitura.jsonl"),
        ("tirar o participante", "transcricoes/2026_avaliacao_oficial.json"),
        ("apagar", "transcricoes/2026_varredura_generico.json"),
        ("apagar", "results/2026_avaliacao_oficial"),
    }
    assert (store / "escuta" / "ENG001").is_dir()  # o plano não apaga

    registro = retirada.executar_retirada(config, "ENG001", confirmar=True)

    assert retirada.verificar_retirada(config, "ENG001") == []
    assert len(registro["medidas_derivadas"]) == 6
    assert not (store / "escuta" / "ENG001").exists()
    assert not (store / "integridade" / "ENG001.jsonl").exists()
    assert not (store / "transcricoes" / "2026_varredura_generico.json").exists()
    assert not (resultados / "2026_avaliacao_oficial").exists()
    # o que é só de ENG002 fica
    assert (store / "escuta" / "ENG002" / "fichas.json").exists()
    assert (store / "integridade" / "ENG002.jsonl").exists()
    assert (resultados / "2026_varredura_ENG002" / "varredura.json").exists()
    linhas = (store / "integridade" / "exclusoes_na_leitura.jsonl").read_text(
        encoding="utf-8").splitlines()
    assert [json.loads(linha)["pessoa"] for linha in linhas] == ["ENG002"]
    auditoria = json.loads((store / "transcricoes" / "2026_avaliacao_oficial.json").read_text(
        encoding="utf-8"))
    assert [p["participante"] for p in auditoria["participantes"]] == ["ENG002"]
    # e nenhum arquivo do store nomeia ENG001, fora o registro da retirada
    restos = [a for a in store.rglob("*") if a.is_file() and "retiradas" not in a.parts
              and ("ENG001" in str(a) or "ENG001" in a.read_text(errors="ignore"))]
    assert restos == []


def test_verificar_retirada_acusa_medida_derivada_que_sobrou(config):
    _gravar(config, "ENG001")
    _medidas_derivadas(config)
    retirada.executar_retirada(config, "ENG001", confirmar=True)
    store = io_store.pasta_store(config)
    (store / "escuta" / "ENG001").mkdir(parents=True)
    (store / "escuta" / "ENG001" / "sorteio.json").write_text("{}", encoding="utf-8")
    resultados = Path(config["caminhos"]["resultados"])
    (resultados / "outra").mkdir()
    (resultados / "outra" / "tabela.csv").write_text("ENG001_s5_f00_0,1\n", encoding="utf-8")

    sobras = retirada.verificar_retirada(config, "ENG001")

    assert sobras == [
        "medida derivada em {}".format(store / "escuta" / "ENG001"),
        "medida derivada em {}".format(resultados / "outra"),
    ]
    # o código como palavra: ENG0011 não é ENG001
    (resultados / "outra" / "tabela.csv").write_text("ENG0011,1\n", encoding="utf-8")
    assert retirada.verificar_retirada(config, "ENG001") == [
        "medida derivada em {}".format(store / "escuta" / "ENG001")]


def test_arquivo_ilegivel_do_store_entra_no_plano(config):
    """Ilegível não prova que não nomeia o código: entra no plano e é apagado (campo 22)."""
    import os
    _gravar(config, "ENG001")
    store = io_store.pasta_store(config)
    (store / "outros").mkdir(parents=True)
    trancado = store / "outros" / "notas.txt"
    trancado.write_text("sem código\n", encoding="utf-8")
    os.chmod(trancado, 0)
    try:
        if os.access(trancado, os.R_OK):
            pytest.skip("o usuário lê arquivo sem permissão (root)")
        plano = retirada.planejar_retirada(config, "ENG001")
        assert ("apagar", trancado) in plano["medidas_derivadas"]
        retirada.executar_retirada(config, "ENG001", confirmar=True)
        assert not trancado.exists()
    finally:
        if trancado.exists():
            os.chmod(trancado, 0o600)


def test_auditoria_com_o_codigo_fora_da_lista_sai_inteira(config):
    """Tirar o participante da lista não basta quando o código aparece em outro campo: o
    arquivo sai inteiro, e o outro participante sai junto (campo 22)."""
    _gravar(config, "ENG001")
    store = io_store.pasta_store(config)
    (store / "transcricoes").mkdir(parents=True)
    auditoria = store / "transcricoes" / "2026_avaliacao_oficial.json"
    auditoria.write_text(json.dumps({
        "esquema": "auditoria", "observacao": "ENG001 regravou a sessão 5",
        "participantes": [{"participante": "ENG001", "gravacoes": []},
                          {"participante": "ENG002", "gravacoes": []}]}), encoding="utf-8")
    plano = retirada.planejar_retirada(config, "ENG001")
    assert ("tirar o participante", auditoria) in plano["medidas_derivadas"]
    retirada.executar_retirada(config, "ENG001", confirmar=True)
    assert not auditoria.exists()
    assert retirada.verificar_retirada(config, "ENG001") == []


def test_registro_da_pesquisadora_perde_so_as_linhas_do_participante(config):
    """Os CSV da pesquisadora (local e acompanhante, orientação técnica) são compartilhados:
    a retirada tira as linhas do código e mantém o cabeçalho e os outros participantes; o
    relato da sessão fica na pasta das gravações e sai com ela (campo 22)."""
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    io_store.anotar_relato_da_sessao(config, "ENG001", {
        "pessoa": "ENG001", "sessao": 1, "ajuda_alem_do_modelo": "nao"})
    pasta = io_store.pasta_store(config) / "registro_da_pesquisadora"
    pasta.mkdir(parents=True)
    local = pasta / "local_e_acompanhante.csv"
    local.write_text("pessoa,a_partir_da_sessao,local,acompanhante\n"
                     "ENG001,1,casa,familiar\nENG002,1,consultorio,fonoaudiologa\n",
                     encoding="utf-8")
    orientacao = pasta / "orientacao_tecnica.csv"
    orientacao.write_text("pessoa,depois_da_sessao,data,itens\n"
                          "ENG001,2,2026-12-01,mesmo_navegador\n", encoding="utf-8")
    plano = retirada.planejar_retirada(config, "ENG001")
    assert ("tirar as linhas", local) in plano["medidas_derivadas"]
    assert ("tirar as linhas", orientacao) in plano["medidas_derivadas"]
    retirada.executar_retirada(config, "ENG001", confirmar=True)
    assert local.read_text(encoding="utf-8") == (
        "pessoa,a_partir_da_sessao,local,acompanhante\nENG002,1,consultorio,fonoaudiologa\n")
    assert orientacao.read_text(encoding="utf-8") == "pessoa,depois_da_sessao,data,itens\n"
    assert not io_store.caminho_dos_relatos_da_sessao(config, "ENG001").exists()
    assert retirada.verificar_retirada(config, "ENG001") == []


def test_modelo_com_meta_ilegivel_conta_como_contaminado(config):
    """Meta corrompido não prova que o modelo não usou a pessoa retirada (campo 22)."""
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    _modelo(config, "ENG001", ["ENG001"])
    _modelo(config, "ENG002", ["ENG002"])
    caminho = io_store.pasta_store(config) / "modelos" / "ENG002" / "modelo.json"
    caminho.write_text("{ corrompido", encoding="utf-8")
    contaminados = dict(retirada.modelos_contaminados(config, "ENG001"))
    assert contaminados.get("ENG002") == "o meta do modelo não pôde ser lido"


def test_csv_compartilhado_do_store_perde_so_as_linhas_do_participante(config):
    """Campo 22: um CSV do store com vários participantes (a escala ICS, o serviço), fora da
    pasta da pesquisadora, perde só as linhas do código; um CSV só do participante sai inteiro."""
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    store = io_store.pasta_store(config)
    ics = store / "ics.csv"
    ics.write_text("pessoa,ics_media\nENG001,3.5\nENG002,4.0\n", encoding="utf-8")
    so_dele = store / "so_ENG001.csv"
    so_dele.write_text("pessoa,x\nENG001,1\n", encoding="utf-8")
    plano = retirada.planejar_retirada(config, "ENG001")
    assert ("tirar as linhas", ics) in plano["medidas_derivadas"]
    assert ("apagar", so_dele) in plano["medidas_derivadas"]
    retirada.executar_retirada(config, "ENG001", confirmar=True)
    assert ics.read_text(encoding="utf-8") == "pessoa,ics_media\nENG002,4.0\n"
    assert not so_dele.exists()
    assert retirada.verificar_retirada(config, "ENG001") == []


def test_o_modelo_de_outra_pessoa_treinado_com_a_retirada_tambem_cai(config):
    """A metade que apagar a pasta não resolve.

    `ENG002` foi selecionado numa varredura que usou `ENG001`. O modelo dele
    carrega informação derivada de `ENG001`; apagar `exemplos/ENG001/` não o
    toca, e o participante continuaria dentro do sistema depois de "retirado".
    """
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    _modelo(config, "ENG001", ["ENG001", "ENG002"])
    _modelo(config, "ENG002", ["ENG001", "ENG002"])

    contaminados = retirada.modelos_contaminados(config, "ENG001")
    assert [p for p, _ in contaminados] == ["ENG002"]

    registro = retirada.executar_retirada(config, "ENG001", confirmar=True)

    assert not (io_store.pasta_store(config) / "modelos" / "ENG002").exists()
    assert [m["pessoa"] for m in registro["modelos_invalidados"]] == ["ENG002"]
    assert retirada.verificar_retirada(config, "ENG001") == []
    # e o áudio de quem não se retirou continua intacto
    assert (io_store.pasta_exemplos(config, "ENG002") / "ENG002").is_dir()
    assert len(io_store.listar_exemplos(config, "ENG002")) == 2


def test_modelo_de_outra_pessoa_que_nao_usou_a_retirada_fica_de_pe(config):
    """O lado oposto: a retirada não pode virar 'apaga tudo por precaução'."""
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    _modelo(config, "ENG001", ["ENG001"])
    _modelo(config, "ENG002", ["ENG002"])

    retirada.executar_retirada(config, "ENG001", confirmar=True)

    assert (io_store.pasta_store(config) / "modelos" / "ENG002").is_dir()


def test_modelo_sem_populacao_registrada_conta_como_contaminado(config):
    """Modelo sem população registrada não prova que não usou a pessoa.

    Um meta sem `participantes_da_varredura` não consegue demonstrar que não
    usou a pessoa. Presumir que está limpo destruiria a garantia, e sem aviso,
    porque o modelo continuaria de pé sem ninguém saber por quê.
    """
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    _modelo(config, "ENG001", ["ENG001"])
    _modelo(config, "ENG002", ["ENG002"])
    caminho = io_store.pasta_store(config) / "modelos" / "ENG002" / "modelo.json"
    meta = json.loads(caminho.read_text(encoding="utf-8"))
    meta.pop("participantes_da_varredura")
    caminho.write_text(json.dumps(meta), encoding="utf-8")

    contaminados = dict(retirada.modelos_contaminados(config, "ENG001"))
    assert "ENG002" in contaminados
    assert "não registra participantes_da_varredura" in contaminados["ENG002"]


# ----------------------------------------------------------------------------
# as recusas: a retirada não pode rodar pela metade nem na pessoa errada
# ----------------------------------------------------------------------------
def test_sem_confirmar_nao_apaga_nada(config):
    _gravar(config, "ENG001")
    with pytest.raises(retirada.RetiradaRecusada, match="confirmar=True"):
        retirada.executar_retirada(config, "ENG001")
    assert (io_store.pasta_exemplos(config, "ENG001") / "ENG001").is_dir()


def test_pessoa_inexistente_e_recusa_e_nao_sucesso_vazio(config):
    """Digitar o identificador errado não pode devolver 'pronto, retirado'."""
    _gravar(config, "ENG001")
    with pytest.raises(retirada.RetiradaRecusada, match="Confirme o identificador"):
        retirada.executar_retirada(config, "ENG099", confirmar=True)
    assert (io_store.pasta_exemplos(config, "ENG001") / "ENG001").is_dir()


def test_o_plano_nao_apaga_nada(config):
    _gravar(config, "ENG001", quantas=3)
    _modelo(config, "ENG001", ["ENG001"])
    _cache(config, quantas=2)

    plano = retirada.planejar_retirada(config, "ENG001")

    assert plano["gravacoes"] == 3
    assert plano["entradas_de_cache"] == 2
    assert plano["modelo_proprio"] is not None
    assert (io_store.pasta_exemplos(config, "ENG001") / "ENG001").is_dir()
    assert io_store.listar_exemplos(config, "ENG001")


# ----------------------------------------------------------------------------
# o registro
# ----------------------------------------------------------------------------
def test_o_registro_fica_no_store_protegido_e_nunca_em_results(config):
    """O registro nomeia um participante; `results/` tem rota para o git."""
    import stat

    _gravar(config, "ENG001")
    registro = retirada.executar_retirada(config, "ENG001", confirmar=True)

    caminho = registro["registro"]
    assert caminho.parent == io_store.pasta_store(config) / "retiradas"
    assert stat.S_IMODE(caminho.stat().st_mode) == 0o600
    # Troca sem efeito visível aqui: remover o `os.chmod(..., 0o600)` do `retirada.py`
    # não faz este teste falhar, porque `tempfile.NamedTemporaryFile` já cria
    # o arquivo com 0600. O chmod fica como defesa em profundidade: se o
    # tempfile for trocado por um `open()` simples, a permissão passaria a
    # seguir o umask.
    gravado = json.loads(caminho.read_text(encoding="utf-8"))
    assert gravado["pessoa"] == "ENG001"
    assert "motivo" not in gravado          # campo 22: "without justification"
    assert gravado["gravacoes_apagadas"] == 2
    assert gravado["em_utc"].endswith("+00:00")
    # e nada com o identificador foi parar em results/
    resultados = Path(config["caminhos"]["resultados"])
    vazados = [
        arquivo for arquivo in resultados.rglob("*") if arquivo.is_file()
        and "ENG001" in arquivo.read_text(encoding="utf-8", errors="ignore")
    ] if resultados.exists() else []
    assert vazados == []


def test_verificar_retirada_acusa_quando_sobra_artefato(config):
    """O verificador precisa falhar quando deve, senão não verifica nada."""
    _gravar(config, "ENG001")
    _modelo(config, "ENG001", ["ENG001"])
    sobras = retirada.verificar_retirada(config, "ENG001")
    assert any("gravações originais" in s for s in sobras)
    assert any("modelo próprio" in s for s in sobras)


def test_duas_retiradas_seguidas_geram_dois_registros(config):
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    retirada.executar_retirada(config, "ENG001", confirmar=True)
    retirada.executar_retirada(config, "ENG002", confirmar=True)
    base = io_store.pasta_store(config) / "retiradas"
    assert len(list(base.glob("*.json"))) == 2


# ----------------------------------------------------------------------------
# a linha de comando: sem motivo e sem afirmar o que não conferiu
# ----------------------------------------------------------------------------
def _script(monkeypatch, config):
    import importlib.util
    raiz = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "retirar_participante", raiz / "scripts" / "retirar_participante.py")
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    monkeypatch.setattr(modulo, "carregar_config", lambda: config)
    return modulo


def test_o_comando_nao_aceita_motivo(monkeypatch, config):
    """Campo 22: a retirada é "without justification"; o comando não guarda texto livre."""
    modulo = _script(monkeypatch, config)
    with pytest.raises(SystemExit) as saida:
        modulo.main(["ENG001", "--motivo", "qualquer texto"])
    assert saida.value.code == 2


@pytest.mark.parametrize("modo", ["executar", "verificar"])
def test_a_saida_diz_o_que_o_comando_nao_alcanca(monkeypatch, config, capsys, modo):
    """A conferência cobre o banco local e results/. A saída não diz "Verificado" sobre o
    resto: lembra o Drive com a lixeira, a cópia baixada e as propriedades CANAL_<código>_*
    do Apps Script, e aponta o procedimento de docs/data_policy.md."""
    _gravar(config, "ENG001")
    _gravar(config, "ENG002")
    _modelo(config, "ENG002", ["ENG001", "ENG002"])
    modulo = _script(monkeypatch, config)
    argumentos = (["ENG001", "--executar", "--confirmo", "ENG001"] if modo == "executar"
                  else ["ENG001", "--verificar"])
    if modo == "verificar":
        retirada.executar_retirada(config, "ENG001", confirmar=True)
    assert modulo.main(argumentos) == 0
    texto = capsys.readouterr().out
    assert "Verificado" not in texto
    assert "Banco local e results/ conferidos" in texto
    for trecho in ("ainda não está completa", "lixeira do Drive", "cópia baixada",
                   "CANAL_ENG001_*", "RELATO_ENG001_*", "INICIO_ENG001_*", "docs/data_policy.md"):
        assert trecho in texto, trecho
    # o link é revogado antes de apagar o resto das propriedades
    assert texto.index("SEGREDO_ENG001") < texto.index("CANAL_ENG001_*")
    if modo == "executar":
        assert "Antes da execução única, retreine: ENG002" in texto
        assert "campo 22" in texto
