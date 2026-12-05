"""Campo 15: a fração de participantes que recebem a configuração padrão é relatada por grupo;
campo 18: o número de doadores não elegíveis da 1b é relatado. Sintético."""
import csv
import json

from apoio_do_programa import carregar

A = carregar("analise_do_estudo")


def _escrever(caminho, linhas):
    with open(caminho, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def test_fracao_da_configuracao_padrao_por_grupo(tmp_path):
    assert A.configuracao_padrao_por_grupo(str(tmp_path), {"P001": "afi"})["executada"] is False
    _escrever(tmp_path / "selecao_por_participante.csv", [
        {"pessoa": "P001", "usa_configuracao_padrao": "1", "uar_da_escolha": "0.5"},
        {"pessoa": "P002", "usa_configuracao_padrao": "0", "uar_da_escolha": "0.6"},
        {"pessoa": "P003", "usa_configuracao_padrao": "0", "uar_da_escolha": "0.7"},
        {"pessoa": "P004", "usa_configuracao_padrao": "", "uar_da_escolha": "0.7"},
        {"pessoa": "P101", "usa_configuracao_padrao": "1", "uar_da_escolha": "0.4"}])
    grupos = {"P001": "afi", "P002": "afi", "P003": "afi", "P004": "afi", "P005": "afi",
              "P101": "tipico"}
    r = A.configuracao_padrao_por_grupo(str(tmp_path), grupos)["por_grupo"]
    assert r["afi"]["fracao"] == 1 / 3
    assert r["afi"]["com_a_configuracao_padrao"] == ["P001"]
    assert r["afi"]["sem_registro"] == ["P004", "P005"]
    assert r["tipico"]["fracao"] == 1.0


def test_numero_de_doadores_nao_elegiveis(tmp_path):
    assert A.doadores_nao_elegiveis(str(tmp_path), ["P001"])["n"] is None
    _escrever(tmp_path / A.ARQUIVO_DOS_SORTEIOS_DO_IGUALADO, [
        {"pessoa": "P001", "braco": "igualado", "doadora": "P002"},
        {"pessoa": "P001", "braco": "igualado", "doadora": "P007"},
        {"pessoa": "P002", "braco": "igualado", "doadora": "P007"},
        {"pessoa": "P002", "braco": "personalizado_reduzido", "doadora": "P009"}])
    r = A.doadores_nao_elegiveis(str(tmp_path), ["P001", "P002"])
    assert r["n"] == 1 and r["participantes"] == ["P007"]


def test_doador_sem_sorteio_conta_entre_os_nao_elegiveis(tmp_path):
    """A população de doadores vem do avaliacao.json, não das doadoras sorteadas: P003, doador
    fora da lista que nenhum sorteio usou, conta; o típico avaliado não doa."""
    _escrever(tmp_path / A.ARQUIVO_DOS_SORTEIOS_DO_IGUALADO, [
        {"pessoa": "P001", "braco": "igualado", "doadora": "P002"},
        {"pessoa": "P002", "braco": "igualado", "doadora": "P001"}])
    (tmp_path / "avaliacao.json").write_text(json.dumps({
        "registros": [{"participante": "P001", "grupo": "afi"},
                      {"participante": "P002", "grupo": "afi"},
                      {"participante": "P101", "grupo": "tipico"}],
        "doadores_fora_da_lista": ["P003"]}), encoding="utf-8")
    r = A.doadores_nao_elegiveis(str(tmp_path), ["P001"])
    assert r["n"] == 2 and r["participantes"] == ["P002", "P003"]
