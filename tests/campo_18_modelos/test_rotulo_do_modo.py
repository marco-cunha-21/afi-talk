"""O rótulo da execução e as peças pendentes do congelamento (pré-registro, campo 18).

Só o modo pré-registrado, com as chaves congeladas e sem peça pendente, sai rotulado como a
análise do estudo. O campo 18 condiciona o congelamento ao resultado da verificação da regra
dos dois métodos; o campo 15 e o Protocolo (seção 6) pedem o SHA-256 do checkpoint da
escolha forçada e as listas de tokens.
"""
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "analise"))
import analise_do_estudo as A  # noqa: E402

CONFIG_COMPLETO = {"condicoes": {"whisper_forcado": {"checkpoint": "medium.pt",
                                                     "sha256_do_checkpoint": "ab" * 32}}}
CHAVES_COMPLETAS = dict(A.CHAVES, h1b_verificacao_dos_dois_metodos="aprovada",
                        h1c_sha256_das_listas_de_tokens="cd" * 32)


@pytest.mark.parametrize("fora_do_arquivo, modo, pendencias, esperado", [
    ([], "pre_registrado", {}, "pre_registrada"),
    ([], "pre_registrado", {"verificacao_dos_dois_metodos": "..."}, "incompleta"),
    ([], "em_verificacao", {}, "em_verificacao"),
    ([], "em_verificacao", {"listas_de_tokens": "..."}, "em_verificacao"),
    ([], "exploratorio", {}, "exploratoria"),
    (["min_frases_no_grupo"], "exploratorio", {}, "exploratoria"),
    (["min_frases_no_grupo"], "pre_registrado", {}, "exploratoria"),
])
def test_rotulo_por_modo(fora_do_arquivo, modo, pendencias, esperado):
    assert A.rotulo_do_modo(fora_do_arquivo, modo, pendencias) == A.ROTULOS_DO_MODO[esperado]


def test_os_rotulos_sao_diferentes_e_so_um_diz_analise_do_estudo():
    rotulos = list(A.ROTULOS_DO_MODO.values())
    assert len(set(rotulos)) == len(rotulos) == 4
    assert A.MODOS == ("pre_registrado", "em_verificacao", "exploratorio")
    assert "não é a análise do estudo" in A.ROTULOS_DO_MODO["incompleta"]


SEM_IMPLEMENTACAO = list(A.PECAS_SEM_IMPLEMENTACAO)


def _das_chaves_e_do_config(pendencias):
    """As pendências lidas das chaves e do config.yaml, sem as peças ainda não implementadas,
    que estão sempre na lista (teste abaixo)."""
    assert list(pendencias)[-len(SEM_IMPLEMENTACAO):] == SEM_IMPLEMENTACAO
    return list(pendencias)[:-len(SEM_IMPLEMENTACAO)]


def test_sem_pendencia_das_chaves_quando_as_tres_pecas_estao_no_lugar():
    assert _das_chaves_e_do_config(
        A.pendencias_do_congelamento(CHAVES_COMPLETAS, CONFIG_COMPLETO)) == []


@pytest.mark.parametrize("chaves, config, peca", [
    (dict(CHAVES_COMPLETAS, h1b_verificacao_dos_dois_metodos="pendente"), CONFIG_COMPLETO,
     "verificacao_dos_dois_metodos"),
    (dict(CHAVES_COMPLETAS, h1c_sha256_das_listas_de_tokens="A PREENCHER"), CONFIG_COMPLETO,
     "listas_de_tokens"),
    (CHAVES_COMPLETAS, {"condicoes": {"whisper_forcado": {
        "checkpoint": "medium.pt", "sha256_do_checkpoint": "A PREENCHER"}}},
     "checkpoint_da_escolha_forcada"),
    (CHAVES_COMPLETAS, {"condicoes": {"whisper_forcado": {
        "checkpoint": "A PREENCHER", "sha256_do_checkpoint": "ab" * 32}}},
     "checkpoint_da_escolha_forcada"),
    (CHAVES_COMPLETAS, None, "checkpoint_da_escolha_forcada"),
    (dict(CHAVES_COMPLETAS, pesos_whisper_revisao="A PREENCHER"), CONFIG_COMPLETO,
     "valores_a_preencher"),
])
def test_cada_peca_pendente_e_listada(chaves, config, peca):
    assert _das_chaves_e_do_config(A.pendencias_do_congelamento(chaves, config)) == [peca]


def test_reprovada_nao_e_pendencia():
    """A verificação reprovada é um resultado: a 1b sai da sequência (campo 18)."""
    chaves = dict(CHAVES_COMPLETAS, h1b_verificacao_dos_dois_metodos="reprovada: célula N3")
    assert _das_chaves_e_do_config(A.pendencias_do_congelamento(chaves, CONFIG_COMPLETO)) == []


def test_as_chaves_do_repositorio_ainda_tem_as_pecas_pendentes():
    """Enquanto este teste passar, o programa do repositório não é o congelado. A verificação
    dos dois métodos já está preenchida ("aprovada"); quando as outras peças forem preenchidas,
    o teste sai junto, no mesmo commit."""
    import yaml
    config = yaml.safe_load((RAIZ / "config.yaml").read_text(encoding="utf-8"))
    chaves = A.chaves_do_programa(A.chaves_congeladas()[0])
    assert chaves["h1b_verificacao_dos_dois_metodos"] == "aprovada"
    assert list(A.pendencias_do_congelamento(chaves, config)) == [
        "checkpoint_da_escolha_forcada", "listas_de_tokens"] + SEM_IMPLEMENTACAO


def test_as_pecas_sem_implementacao_sao_as_do_mapa_do_registro():
    """Campo 18 e docs/osf_map.md: cada peça que o texto promete antes da execução única e que o
    mapa lista como não implementada é uma pendência, com os mesmos campos; as linhas do campo 23
    (análises exploratórias, relatadas como não executadas), as duas peças das chaves e do
    config.yaml que ainda faltam e a versão do pacote openai-whisper, fixada junto com o
    checkpoint, ficam de fora. A tabela seguinte do mapa (regras implementadas em parte ou de
    outra forma) não é lista de pendências do congelamento."""
    import re
    mapa = (RAIZ / "docs" / "osf_map.md").read_text(encoding="utf-8")
    secao = mapa.split("## Registered and not implemented in this version", 1)[1]
    secao = secao.split("\n## ", 1)[0]
    campos = [re.match(r"\| ([0-9, ]+?(?: \(item \d+\))?)(?: /| \|)", linha).group(1)
              for linha in secao.splitlines() if re.match(r"\| [0-9]", linha)]
    das_chaves = ["15", "15", "15"]
    for c in das_chaves:
        campos.remove(c)
    sem_23 = [c for c in campos if c != "23"]
    assert sorted(sem_23) == sorted(c for c, _d in A.PECAS_SEM_IMPLEMENTACAO.values())
    pend = A.pendencias_do_congelamento(CHAVES_COMPLETAS, CONFIG_COMPLETO)
    for chave, (c, descricao) in A.PECAS_SEM_IMPLEMENTACAO.items():
        assert pend[chave] == descricao
        assert "campo" in descricao


def test_o_resultado_da_verificacao_so_existe_no_arquivo_e_ausente_e_pendente():
    """O valor de `h1b_verificacao_dos_dois_metodos` não está no programa (`CHAVES`): vem do
    arquivo congelado; sem ele, a verificação conta como pendente."""
    assert "h1b_verificacao_dos_dois_metodos" in A.CHAVES_SO_NO_ARQUIVO
    assert "h1b_verificacao_dos_dois_metodos" not in A.CHAVES
    assert "verificacao_dos_dois_metodos" in A.pendencias_do_congelamento(A.CHAVES, None)
    assert A.chaves_do_programa({})["h1b_verificacao_dos_dois_metodos"] == "pendente"
    assert A.chaves_do_programa({"h1b_verificacao_dos_dois_metodos": "aprovada"})[
        "h1b_verificacao_dos_dois_metodos"] == "aprovada"


def test_o_arquivo_sem_o_resultado_da_verificacao_e_recusado(tmp_path):
    import json
    chaves = json.loads((RAIZ / "analise" / "chaves.json").read_text(encoding="utf-8"))
    del chaves["h1b_verificacao_dos_dois_metodos"]
    (tmp_path / "c.json").write_text(json.dumps(chaves), encoding="utf-8")
    with pytest.raises(ValueError, match="faltam.*h1b_verificacao_dos_dois_metodos"):
        A.chaves_congeladas(str(tmp_path / "c.json"))


def test_nenhum_valor_do_programa_fica_a_preencher():
    """O que se preenche no congelamento fica só no arquivo congelado (`CHAVES_SO_NO_ARQUIVO`):
    `analise/estudo/chaves.py`, carregado pela verificação da regra dos dois métodos, não muda
    quando uma peça é preenchida."""
    assert not [k for k, v in A.CHAVES.items() if A.MARCA_A_PREENCHER in str(v)]
    assert set(A.CHAVES_SO_NO_ARQUIVO) == set(A.AUSENTES_DO_ARQUIVO)
    assert A.chaves_do_programa({})["h1c_sha256_das_listas_de_tokens"] == A.MARCA_A_PREENCHER
    assert "listas_de_tokens" in A.pendencias_do_congelamento(A.chaves_do_programa({}), None)


@pytest.mark.parametrize("chave, valor", [
    ("h1b_verificacao_dos_dois_metodos", "pendente"),
    ("h1c_sha256_das_listas_de_tokens", "ab" * 32),
])
def test_chave_so_do_arquivo_pela_linha_de_comando_e_recusada_e_so_vale_no_exploratorio(
        tmp_path, chave, valor):
    """O resultado da verificação e o SHA-256 das listas de tokens não podem ser trocados pela
    linha de comando nos modos que exigem as chaves congeladas; no exploratório, a troca sai
    rotulada."""
    import subprocess
    import sys
    base = [sys.executable, "-B", str(RAIZ / "analise" / "analise_do_estudo.py"),
            str(tmp_path / "sem_dados"), str(tmp_path / "r.json"), "--" + chave, valor]
    r = subprocess.run(base + ["--modo", "em_verificacao"], capture_output=True, text=True,
                       timeout=300)
    assert r.returncode == 2 and chave in r.stderr, r.stderr[-500:]
    r = subprocess.run(base + ["--modo", "exploratorio"], capture_output=True, text=True,
                       timeout=300)
    assert "modo exploratório, chaves fora do registro: {}".format(chave) in r.stdout
    assert not (tmp_path / "r.json").exists()


@pytest.mark.parametrize("chave, valor", [
    ("h1b_verificacao_dos_dois_metodos", "aprovada: mas falhou"),
    ("h1b_verificacao_dos_dois_metodos", "reprovada:"),
    ("h1b_verificacao_dos_dois_metodos", ""),
    ("h1c_sha256_das_listas_de_tokens", ""),
    ("h1c_sha256_das_listas_de_tokens", None),
    ("h1c_sha256_das_listas_de_tokens", 123),
    ("h1c_sha256_das_listas_de_tokens", "x"),
    ("h1c_sha256_das_listas_de_tokens", "AB" * 32),
])
def test_valor_fora_do_formato_no_arquivo_e_recusado(tmp_path, chave, valor):
    import json
    chaves = json.loads((RAIZ / "analise" / "chaves.json").read_text(encoding="utf-8"))
    chaves[chave] = valor
    (tmp_path / "c.json").write_text(json.dumps(chaves), encoding="utf-8")
    with pytest.raises(ValueError, match="fora do formato.*" + chave):
        A.chaves_congeladas(str(tmp_path / "c.json"))
    chaves[chave] = {"h1b_verificacao_dos_dois_metodos": "reprovada: taxa acima de 5%",
                     "h1c_sha256_das_listas_de_tokens": "ab" * 32}[chave]
    (tmp_path / "c.json").write_text(json.dumps(chaves), encoding="utf-8")
    assert A.chaves_congeladas(str(tmp_path / "c.json"))[0][chave] == chaves[chave]
