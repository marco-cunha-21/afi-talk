"""Campos 18 e 24: cada resultado grava o SHA-256 de cada arquivo do programa de análise e
um hash do conjunto. Os testes conferem os hashes contra uma conta independente e contra uma
cópia alterada do programa.
"""
import hashlib
import shutil
from pathlib import Path

from apoio_do_programa import carregar

RAIZ = Path(__file__).resolve().parents[2]
PASTA = RAIZ / "analise"
A = carregar("analise_do_estudo")


def _copia(tmp_path):
    destino = tmp_path / "analise"
    shutil.copytree(PASTA, destino, ignore=shutil.ignore_patterns("__pycache__"))
    return destino


def test_todo_arquivo_python_do_programa_esta_na_lista():
    no_disco = {"analise/analise_do_estudo.py"} | {
        "analise/estudo/" + p.name for p in (PASTA / "estudo").glob("*.py")}
    # e o código de src/ que a análise importa
    assert set(A.hashes_do_programa()["arquivos"]) == no_disco | {"src/escolha_forcada.py"}
    assert "analise/estudo/sequencia_h1.py" in no_disco
    assert "analise/estudo/principal.py" in no_disco


def test_o_hash_de_cada_arquivo_e_o_sha256_do_conteudo():
    for caminho, sha in A.hashes_do_programa()["arquivos"].items():
        assert sha == hashlib.sha256((RAIZ / caminho).read_bytes()).hexdigest(), caminho


def test_o_hash_do_conjunto_e_o_sha256_das_linhas_caminho_e_hash():
    programa = A.hashes_do_programa()
    texto = "".join("{} {}\n".format(c, s) for c, s in sorted(programa["arquivos"].items()))
    assert programa["sha256_do_conjunto"] == hashlib.sha256(texto.encode("utf-8")).hexdigest()


def test_um_byte_a_mais_num_modulo_muda_o_hash_dele_e_o_do_conjunto(tmp_path):
    copia = _copia(tmp_path)
    antes = A.hashes_do_programa(str(copia))
    assert antes == A.hashes_do_programa()
    for nome in ("sequencia_h1.py", "h2.py"):
        with open(copia / "estudo" / nome, "ab") as f:
            f.write(b"\n")
        depois = A.hashes_do_programa(str(copia))
        chave = "analise/estudo/" + nome
        assert depois["arquivos"][chave] != antes["arquivos"][chave]
        assert depois["sha256_do_conjunto"] != antes["sha256_do_conjunto"]
        mudaram = [c for c in antes["arquivos"] if antes["arquivos"][c] != depois["arquivos"][c]]
        assert mudaram == [chave]
        antes = depois


def test_arquivo_novo_em_estudo_entra_na_lista_e_muda_o_conjunto(tmp_path):
    copia = _copia(tmp_path)
    antes = A.hashes_do_programa(str(copia))
    (copia / "estudo" / "outro.py").write_text("", encoding="utf-8")
    depois = A.hashes_do_programa(str(copia))
    assert "analise/estudo/outro.py" in depois["arquivos"]
    assert depois["sha256_do_conjunto"] != antes["sha256_do_conjunto"]


def test_todo_import_de_src_na_analise_entra_no_manifesto():
    importados = set()
    for p in [PASTA / "analise_do_estudo.py"] + sorted((PASTA / "estudo").glob("*.py")):
        for linha in p.read_text(encoding="utf-8").splitlines():
            partes = linha.split()
            if partes[:1] == ["from"] and partes[1].startswith("src."):
                importados.add(partes[1].replace(".", "/") + ".py")
            elif partes[:1] == ["import"] and partes[1].startswith("src."):
                importados.add(partes[1].replace(".", "/") + ".py")
    assert importados == set(A.ARQUIVOS_DE_SRC_DO_PROGRAMA)


def test_um_byte_a_mais_em_src_escolha_forcada_muda_o_conjunto(tmp_path):
    raiz = tmp_path / "repo"
    copia = raiz / "analise"
    shutil.copytree(PASTA, copia, ignore=shutil.ignore_patterns("__pycache__"))
    (raiz / "src").mkdir()
    shutil.copy(RAIZ / "src" / "escolha_forcada.py", raiz / "src" / "escolha_forcada.py")
    antes = A.hashes_do_programa(str(copia))
    assert antes == A.hashes_do_programa()
    with open(raiz / "src" / "escolha_forcada.py", "ab") as f:
        f.write(b"\n")
    depois = A.hashes_do_programa(str(copia))
    assert depois["sha256_do_conjunto"] != antes["sha256_do_conjunto"]
    assert [c for c in antes["arquivos"] if antes["arquivos"][c] != depois["arquivos"][c]] \
        == ["src/escolha_forcada.py"]


def test_procedencia_tem_o_hash_de_todo_arquivo_que_a_analise_le():
    import re
    lidos = set()
    for p in sorted((PASTA / "estudo").glob("*.py")):
        lidos |= set(re.findall(r'"([a-z_0-9]+\.(?:csv|json))"', p.read_text(encoding="utf-8")))
    lidos |= {v for v in A.CHAVES.values() if isinstance(v, str) and v.endswith(".csv")}
    assert lidos - {"chaves.json"} == set(A.arquivos_de_entrada(dict(A.CHAVES)))
