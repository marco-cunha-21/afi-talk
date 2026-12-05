"""A identidade da verificação da regra dos dois métodos (campo 18; Protocolo, seção 8): os hashes
que o resultado e os pontos de retomada gravam. Os arquivos saem da própria execução
(`sys.modules` e os arquivos abertos), não de uma lista escrita à mão: um módulo carregado tarde,
fora da identidade, para a execução, e a retomada com um arquivo mudado é recusada. As peças
pendentes do congelamento ficam num módulo que a verificação não carrega, e os valores
preenchidos no congelamento ficam só em analise/chaves.json. Do config.yaml entram só os valores
que a verificação lê, anotados pela própria execução; mudar outro valor (por exemplo, as bordas da
fala cortada ou o checkpoint da escolha forçada) não muda a identidade, e mudar um valor lido
muda. Sintético."""
import copy
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]


def _carregar():
    spec = importlib.util.spec_from_file_location(
        "verificar_regra_dois_metodos_identidade",
        RAIZ / "scripts" / "verificar_regra_dois_metodos.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


V = _carregar()


@pytest.fixture(scope="module")
def config():
    from src.config import carregar_config
    return carregar_config()


def test_a_celula_le_so_o_que_a_identidade_anotou(config):
    """Os valores do config.yaml que outras células leem (outro mundo, outro N) já estão na
    identidade calculada depois do aquecimento."""
    lido = V.ConfigLido(copy.deepcopy(config))
    base = V.identidade(lido)
    assert lido.lidos, "a célula não leu o config"
    assert base[V.CHAVE_DOS_CAMINHOS] != "(nenhum)"
    V.celula(lido, list(V.G.MUNDOS)[4], 5, 1, 1, "iguais", 17)
    V.conferir_identidade(base, lido)


def test_valor_lido_fora_da_identidade_para_a_execucao(config):
    lido = V.ConfigLido(copy.deepcopy(config))
    base = V.identidade(lido)
    lido["audio"].get("valor_que_as_celulas_nao_leem")
    with pytest.raises(V.IdentidadeMudou, match="config.yaml lidos fora da identidade"):
        V.conferir_identidade(base, lido)


def _so_config(ident):
    return {k: v for k, v in ident.items() if k.startswith("config.yaml")}


def test_o_que_a_verificacao_nao_le_nao_muda_a_identidade(config):
    """As bordas da fala cortada (`audio`) e o checkpoint da escolha forçada
    (`condicoes.whisper_forcado`, uma peça pendente do congelamento) não são lidos: preenchê-los
    não muda a identidade."""
    base = V.identidade(V.ConfigLido(copy.deepcopy(config)))
    outro = copy.deepcopy(config)
    outro["audio"]["parametro_que_nao_existe"] = 123
    outro["escuta"] = {"qualquer": "coisa"}
    outro["condicoes"]["whisper_forcado"] = dict(outro["condicoes"].get("whisper_forcado") or {},
                                                 checkpoint="x.pt", sha256_do_checkpoint="0" * 64)
    nova = V.identidade(V.ConfigLido(outro))
    assert _so_config(nova) == _so_config(base)
    assert "whisper_forcado" not in base[V.CHAVE_DOS_CAMINHOS]


@pytest.mark.parametrize("caminho, valor", [
    (("classificadores", "regressao_logistica", "C"), 0.123),
    (("classificadores", "regressao_logistica", "max_iter"), 7),
    (("condicoes", "grade_fixa", "criterio"), "outro"),
    (("reprodutibilidade", "seed"), 1),
    (("embeddings", "checkpoints"), ["outro"]),
])
def test_valor_lido_muda_a_identidade(config, caminho, valor):
    lido = V.ConfigLido(copy.deepcopy(config))
    base = V.identidade(lido)
    assert "/".join(caminho) in base[V.CHAVE_DOS_CAMINHOS]
    outro = copy.deepcopy(config)
    bloco = outro
    for chave in caminho[:-1]:
        bloco = bloco[chave]
    bloco[caminho[-1]] = valor
    mudado = V.ConfigLido(outro)
    mudado.lidos = set(lido.lidos)
    assert V.identidade_do_config(mudado)[V.CHAVE_DO_CONFIG] != base[V.CHAVE_DO_CONFIG]


def test_o_config_inteiro_nao_entra_e_as_versoes_entram(config):
    ident = V.identidade(V.ConfigLido(copy.deepcopy(config)))
    assert "config.yaml" not in ident
    import scipy
    import sklearn
    assert ident[V.CHAVE_DAS_VERSOES].endswith(", {}, {}".format(scipy.__version__,
                                                                 sklearn.__version__))
    with pytest.raises(TypeError):
        V.identidade(copy.deepcopy(config))


# ------------------------------------------------- os arquivos saem da execução

def _python(codigo, *args, timeout=600):
    """Roda `codigo` num processo novo (sys.modules limpo), da raiz da árvore."""
    r = subprocess.run([sys.executable, "-B", "-c", codigo, str(RAIZ), *args],
                       capture_output=True, text=True, timeout=timeout, cwd=str(RAIZ),
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout


CARREGAR = """
import importlib.util, json, sys
raiz = sys.argv[1]
spec = importlib.util.spec_from_file_location(
    "verificar_regra_dois_metodos", raiz + "/scripts/verificar_regra_dois_metodos.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
config = V.ConfigLido(V.carregar_config())
"""


@pytest.fixture(scope="module")
def identidade_real():
    """A identidade num processo novo, como a execução a calcula, e os módulos carregados
    depois de mais duas células (outro mundo, outros N), que precisam estar todos nela."""
    saida = _python(CARREGAR + """
ident = V.identidade(config)
V.celula(config, list(V.G.MUNDOS)[3], 5, 2, 2, "iguais", 13)
V.celula(config, list(V.G.MUNDOS)[5], 8, 1, 1, "iguais", 22)
depois = V.modulos_da_arvore()
V.conferir_identidade(ident, config)
print(json.dumps({"identidade": ident, "depois": depois,
                  "pendencias_carregado": any(m.endswith("pendencias")
                                              for m in sys.modules)}))
""")
    return json.loads(saida)


def test_a_identidade_cobre_todo_modulo_carregado_pelas_celulas(identidade_real):
    ident, depois = identidade_real["identidade"], identidade_real["depois"]
    assert set(depois) <= set(ident), sorted(set(depois) - set(ident))
    # o import tardio de dentro de src/evaluate.py entra pelo aquecimento
    assert "src/transcritor.py" in ident
    for arquivo in ("scripts/verificar_regra_dois_metodos.py", "analise/estudo/h1b.py",
                    "src/entre_pessoas_igualado.py", "simulacoes/entre_pessoas/gerador.py"):
        assert arquivo in ident, arquivo


def test_cada_hash_da_identidade_e_o_do_arquivo(identidade_real):
    import hashlib
    for nome, sha in identidade_real["identidade"].items():
        if nome.startswith("config.yaml") or nome.startswith("versões"):
            continue
        assert hashlib.sha256((RAIZ / nome).read_bytes()).hexdigest() == sha, nome


def test_a_identidade_nao_inclui_as_pecas_pendentes_nem_o_resto_da_analise(identidade_real):
    """Resolver uma peça pendente do congelamento (tirá-la de `estudo/pendencias.py`) não muda a
    identidade: a verificação não carrega esse módulo, nem as análises que não usa."""
    ident = identidade_real["identidade"]
    assert identidade_real["pendencias_carregado"] is False
    for fora in ("analise/estudo/pendencias.py", "analise/estudo/principal.py",
                 "analise/estudo/exploratorias.py", "analise/estudo/h2.py",
                 "analise/analise_do_estudo.py"):
        assert fora not in ident, fora
    from apoio_do_programa import carregar
    A = carregar("analise_do_estudo")
    assert A.PECAS_SEM_IMPLEMENTACAO is A.pendencias.PECAS_SEM_IMPLEMENTACAO
    assert not hasattr(A.chaves, "PECAS_SEM_IMPLEMENTACAO")
    assert not hasattr(A.chaves, "pendencias_do_congelamento")


def test_a_linha_de_comando_imprime_a_identidade(identidade_real):
    r = subprocess.run([sys.executable, "-B", str(RAIZ / "scripts" /
                                                   "verificar_regra_dois_metodos.py"),
                        "-", "--identidade"], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    assert r.returncode == 0, r.stderr[-1000:]
    impressa = json.loads(r.stdout)
    # o processo da linha de comando carrega o script como __main__, com o mesmo arquivo
    assert impressa == identidade_real["identidade"]


def test_preencher_o_resultado_da_verificacao_nao_muda_a_identidade(tmp_path):
    """O resultado da verificação (`h1b_verificacao_dos_dois_metodos`) fica só em
    `analise/chaves.json`, que a verificação não carrega: num clone, trocar o valor preenchido
    ("aprovada", o do repositório, por "pendente") e o SHA-256 das listas deixa a identidade
    igual, e a análise lê o valor do arquivo."""
    import shutil
    clone = tmp_path / "clone"
    ignorar = shutil.ignore_patterns("__pycache__", ".venv*", "tests", "pagina_coleta")
    shutil.copytree(RAIZ, clone, ignore=ignorar, symlinks=True)

    def _identidade():
        r = subprocess.run([sys.executable, "-B", str(clone / "scripts" /
                                                       "verificar_regra_dois_metodos.py"),
                            "-", "--identidade"], capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        assert r.returncode == 0, r.stderr[-1000:]
        return json.loads(r.stdout)

    antes = _identidade()
    arquivo = clone / "analise" / "chaves.json"
    chaves = json.loads(arquivo.read_text(encoding="utf-8"))
    assert chaves["h1b_verificacao_dos_dois_metodos"] == "aprovada"
    chaves["h1b_verificacao_dos_dois_metodos"] = "pendente"
    chaves["h1c_sha256_das_listas_de_tokens"] = "ab" * 32
    arquivo.write_text(json.dumps(chaves, ensure_ascii=False, indent=2), encoding="utf-8")
    assert _identidade() == antes
    assert "h1b_verificacao_dos_dois_metodos" not in (RAIZ / "analise" / "estudo" /
                                                       "chaves.py").read_text(
        encoding="utf-8").split("CHAVES_SO_NO_ARQUIVO")[0]
    r = subprocess.run([sys.executable, "-B", "-c",
                        "import sys; sys.path.insert(0, sys.argv[1]); "
                        "import analise_do_estudo as A; c, _ = A.chaves_congeladas(); "
                        "print(A.chaves_do_programa(c)['h1b_verificacao_dos_dois_metodos'], "
                        "list(A.pendencias_do_congelamento(A.chaves_do_programa(c), None)))",
                        str(clone / "analise")], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1000:]
    assert r.stdout.startswith("pendente") and "verificacao_dos_dois_metodos" in r.stdout
    assert "listas_de_tokens" not in r.stdout


# ------------------------------------------------- módulo carregado tarde e arquivo mudado

@pytest.fixture
def arvore_falsa(tmp_path, monkeypatch):
    """Uma raiz falsa com um módulo em src/ que ninguém carregou ainda."""
    (tmp_path / "src").mkdir()
    tardio = tmp_path / "src" / "tardio_da_identidade.py"
    tardio.write_text("VALOR = 1\n", encoding="utf-8")
    monkeypatch.setattr(V, "RAIZ", str(tmp_path))
    yield tardio
    sys.modules.pop("tardio_da_identidade", None)


def _importar(caminho):
    spec = importlib.util.spec_from_file_location("tardio_da_identidade", caminho)
    m = importlib.util.module_from_spec(spec)
    sys.modules["tardio_da_identidade"] = m
    spec.loader.exec_module(m)
    return m


def test_modulo_carregado_depois_da_identidade_para_a_execucao(arvore_falsa):
    hashes = V.modulos_da_arvore()
    assert "src/tardio_da_identidade.py" not in hashes
    V.conferir_identidade(hashes)
    _importar(arvore_falsa)
    with pytest.raises(V.IdentidadeMudou, match="carregados depois da identidade: "
                                                "src/tardio_da_identidade.py"):
        V.conferir_identidade(hashes)


def test_ambiente_virtual_dentro_da_arvore_nao_entra_na_identidade(arvore_falsa, tmp_path):
    """Um pacote instalado num ambiente virtual dentro da raiz (por exemplo, `src/.venv/...` ou
    `.../site-packages/...`) não é código da árvore."""
    for relativo in ("src/.venv/lib/pacote_da_identidade.py",
                     "src/lib/site-packages/pacote_da_identidade.py"):
        arquivo = tmp_path / relativo
        arquivo.parent.mkdir(parents=True)
        arquivo.write_text("X = 1\n", encoding="utf-8")
        _importar(arquivo)
        assert V.modulos_da_arvore() == {} or relativo not in V.modulos_da_arvore()
        assert not [k for k in V.modulos_da_arvore() if "pacote_da_identidade" in k]
        sys.modules.pop("tardio_da_identidade", None)


def test_link_simbolico_para_fora_da_arvore_continua_na_identidade(arvore_falsa, tmp_path):
    """Um módulo da árvore que é link para um arquivo de fora entra pelo caminho em que foi
    carregado, com o hash do conteúdo."""
    import hashlib
    fora = tmp_path / "fora_da_arvore.py"
    fora.write_text("Y = 2\n", encoding="utf-8")
    link = tmp_path / "src" / "ligado_da_identidade.py"
    link.symlink_to(fora)
    _importar(link)
    assert V.modulos_da_arvore()["src/ligado_da_identidade.py"] == hashlib.sha256(
        fora.read_bytes()).hexdigest()


def test_dado_lido_e_modulo_por_spec_e_fora_das_pastas_entram_na_identidade(arvore_falsa,
                                                                            tmp_path):
    """Um arquivo de dados aberto para leitura, um módulo carregado por spec sem registro em
    `sys.modules` e um módulo na raiz da árvore entram na identidade; um arquivo escrito pela
    execução, o config.yaml e o que está em `EXCLUIDOS` não entram."""
    hashes = V.modulos_da_arvore()
    (tmp_path / "parametros.json").write_text("{}", encoding="utf-8")
    with open(tmp_path / "parametros.json", encoding="utf-8") as f:
        f.read()
    (tmp_path / "aux_por_spec.py").write_text("Z = 3\n", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("aux_por_spec_sem_registro",
                                                  tmp_path / "aux_por_spec.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    with open(tmp_path / "gravado.json", "w", encoding="utf-8") as f:
        f.write("{}")
    (tmp_path / "config.yaml").write_text("x: 1\n", encoding="utf-8")
    with open(tmp_path / "config.yaml", encoding="utf-8") as f:
        f.read()
    agora = V.modulos_da_arvore()
    assert {"parametros.json", "aux_por_spec.py"} <= set(agora)
    assert "gravado.json" not in agora and "config.yaml" not in agora
    with pytest.raises(V.IdentidadeMudou, match="parametros.json"):
        V.conferir_identidade(hashes)
    V.EXCLUIDOS[:] = [str(tmp_path / "parametros")]
    try:
        assert "parametros.json" not in V.modulos_da_arvore()
    finally:
        V.EXCLUIDOS[:] = []


def test_modulo_com_arquivo_relativo_ou_inexistente_fica_fora(arvore_falsa, monkeypatch):
    """Alguns pacotes registram módulos com `__file__` relativo (por exemplo, "_ops.py") ou que
    não existe; eles não são arquivos da árvore e não quebram a identidade."""
    import types
    falso = types.ModuleType("modulo_falso_da_identidade")
    falso.__file__ = "_ops.py"
    sumido = types.ModuleType("modulo_sumido_da_identidade")
    sumido.__file__ = str(arvore_falsa.parent / "nao_existe.py")
    monkeypatch.setitem(sys.modules, "modulo_falso_da_identidade", falso)
    monkeypatch.setitem(sys.modules, "modulo_sumido_da_identidade", sumido)
    monkeypatch.chdir(arvore_falsa.parent.parent)
    (arvore_falsa.parent.parent / "_ops.py").write_text("", encoding="utf-8")
    hashes = V.modulos_da_arvore()
    assert "_ops.py" not in hashes and "src/nao_existe.py" not in hashes


def test_arquivo_da_identidade_mudado_no_disco_para_a_execucao(arvore_falsa):
    _importar(arvore_falsa)
    hashes = V.modulos_da_arvore()
    assert "src/tardio_da_identidade.py" in hashes
    arvore_falsa.write_text("VALOR = 2\n", encoding="utf-8")
    with pytest.raises(V.IdentidadeMudou, match="mudaram no disco: src/tardio_da_identidade.py"):
        V.conferir_identidade(hashes)


ARGS = ["--mundos", "nulo_exato", "--n", "3", "--replicas", "1", "--piloto", "1"]


def test_import_tardio_dentro_da_celula_para_sem_gravar_a_celula(tmp_path, monkeypatch,
                                                                 capsys):
    """A célula importa um módulo da árvore que o aquecimento não carregou: a execução sai com
    código 3 e não grava a célula."""
    (tmp_path / "raiz" / "src").mkdir(parents=True)
    tardio = tmp_path / "raiz" / "src" / "tardio_da_identidade.py"
    tardio.write_text("VALOR = 1\n", encoding="utf-8")
    monkeypatch.setattr(V, "RAIZ", str(tmp_path / "raiz"))
    celula_de_verdade = V.celula
    chamadas = {"n": 0}

    def _celula_com_import_tardio(*a, **k):
        chamadas["n"] += 1
        if chamadas["n"] == 2:          # a primeira é a do aquecimento
            _importar(tardio)
        return celula_de_verdade(*a, **k)

    monkeypatch.setattr(V, "celula", _celula_com_import_tardio)
    try:
        assert V.main([str(tmp_path / "v.json")] + ARGS) == 3
    finally:
        sys.modules.pop("tardio_da_identidade", None)
    assert "src/tardio_da_identidade.py" in capsys.readouterr().err
    assert not (tmp_path / "v.json").exists()


def test_retomada_com_modulo_alterado_e_recusada(tmp_path, monkeypatch, capsys):
    saida = str(tmp_path / "v.json")
    assert V.main([saida] + ARGS) == 0
    gravada = json.load(open(saida, encoding="utf-8"))["sha256"]
    assert "analise/estudo/h1b.py" in gravada
    # mesma identidade: a célula é reaproveitada
    assert V.main([saida, "--retomar"] + ARGS) == 0
    assert "reaproveitada" in capsys.readouterr().out
    original = V.modulos_da_arvore

    def _h1b_mudado():
        return dict(original(), **{"analise/estudo/h1b.py": "0" * 64})

    monkeypatch.setattr(V, "modulos_da_arvore", _h1b_mudado)
    with pytest.raises(SystemExit) as e:
        V.main([saida, "--retomar"] + ARGS)
    erro = capsys.readouterr().err
    assert e.value.code == 2 and "outra identidade" in erro and "analise/estudo/h1b.py" in erro
    assert json.load(open(saida, encoding="utf-8"))["sha256"] == gravada


def test_retomada_com_ponto_de_outra_identidade_e_recusada(tmp_path, monkeypatch, capsys):
    """O ponto de retomada da célula interrompida, gravado com outro arquivo, também é
    recusado (antes de o resultado da célula existir)."""
    from src.config import carregar_config
    saida = str(tmp_path / "v.json")
    hashes = V.identidade(V.ConfigLido(carregar_config()))
    indice = [(m, n) for m in V.G.MUNDOS for n in V.NS].index(("nulo_exato", 3))
    identidade_do_ponto = dict(hashes, **{"src/evaluate.py": "1" * 64}, mundo="nulo_exato", N=3,
                               replicas=1, piloto=1, camadas="iguais", indice=indice)
    V._gravar_ponto("{}.celula_{}.retomada".format(saida, indice),
                    {"identidade": identidade_do_ponto, "fase": "piloto"})
    with pytest.raises(SystemExit) as e:
        V.main([saida, "--retomar"] + ARGS)
    assert e.value.code == 2 and "src/evaluate.py" in capsys.readouterr().err


def test_o_config_lido_anota_cada_forma_de_leitura():
    """`in`, a pergunta se o bloco está vazio, `get` de chave ausente, `setdefault`, `pop`,
    comparação e `repr` ficam anotados; um bloco percorrido inteiro fica anotado inteiro."""
    def novo():
        return V.ConfigLido({"a": {"b": 1, "c": [2]}, "d": {}})
    c = novo()
    "b" in c["a"]
    assert ("a", "b") in c.lidos and ("a",) not in c.lidos
    c = novo()
    bool(c["d"])
    assert c.lidos == {("d", V.NAO_VAZIO)}
    c = novo()
    c["a"].get("x")
    assert c.lidos == {("a", "x")}
    for forma in (lambda b: b.setdefault("b"), lambda b: b.pop("b"), lambda b: b == {},
                  lambda b: repr(b), lambda b: list(b.items()), lambda b: len(b)):
        c = novo()
        forma(c["a"])
        assert c.lidos and all(p[0] == "a" for p in c.lidos), c.lidos
    c = novo()
    c["a"]["c"]
    assert V.identidade_do_config(c)[V.CHAVE_DOS_CAMINHOS] == "a/c"


def test_a_saida_dentro_da_arvore_nao_entra_na_identidade(tmp_path, monkeypatch):
    """Com a saída dentro da árvore, a retomada lê o resultado gravado antes; esse arquivo é da
    execução e não entra na identidade (senão a célula seguinte pararia)."""
    monkeypatch.setattr(V, "RAIZ", str(tmp_path))
    saida = tmp_path / "resultados" / "v.json"
    saida.parent.mkdir()
    base = ["--mundos", "nulo_exato", "--replicas", "1", "--piloto", "1"]
    assert V.main([str(saida), "--n", "3"] + base) == 0
    assert V.main([str(saida), "--retomar", "--n", "3", "5"] + base) == 0
    gravada = json.load(open(saida, encoding="utf-8"))
    assert [c["N"] for c in gravada["celulas"]] == [3, 5]
    assert not [k for k in gravada["sha256"] if "resultados" in k]
