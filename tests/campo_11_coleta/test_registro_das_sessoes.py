"""Promessas dos campos 11 e 16 sobre a coleta, por participante e sessão (seção 10): duração
de cada sessão, fala cortada nas sessões 3 a 6 por sessão e frase, orientação técnica dada,
local e quem acompanha, e mudança de local, aparelho ou cômodo no meio do estudo
(`src/registro_das_sessoes.py`). Senoides sintéticas, P001, tmp_path.
"""
import csv
import json

import pytest

from apoio_do_banco import config, seno  # noqa: F401
from src import io_store, registro_das_sessoes as R
from src.registro_de_integridade import pasta_do_registro

pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")
CONJUNTO = {1: "treino", 2: "treino", 3: "consistencia", 4: "consistencia"}


def _gravar(cfg, sessao, quando, ambiente="quarto", rotulo="a", posicao="apoiado"):
    io_store.salvar_exemplo(
        cfg, "P001", seno(440.0), 16000, rotulo, CONJUNTO[sessao], grupo="afi", sessao=sessao,
        condicoes={"dispositivo": "iphone 12", "ambiente": ambiente, "posicao": posicao},
        gravado_em=quando)


def _csv(cfg, nome, linhas):
    pasta = R.pasta_da_pesquisadora(cfg)
    pasta.mkdir(parents=True, exist_ok=True)
    with open(pasta / nome, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


@pytest.fixture()
def banco(config):  # noqa: F811
    _gravar(config, 1, "2027-01-04T10:00:00-03:00")
    _gravar(config, 1, "2027-01-04T10:12:30-03:00", rotulo="b")
    # sessão 2 em dois dias (interrompida): 3 min no primeiro, 2 no segundo
    _gravar(config, 2, "2027-01-06T10:00:00-03:00")
    _gravar(config, 2, "2027-01-06T10:03:00-03:00", rotulo="b")
    _gravar(config, 2, "2027-01-07T09:00:00-03:00", rotulo="a")
    _gravar(config, 2, "2027-01-07T09:02:00-03:00", rotulo="b")
    _gravar(config, 3, "2027-01-09T10:00:00-03:00")
    _gravar(config, 4, "2027-01-11T10:00:00-03:00", ambiente="sala")
    _csv(config, R.ARQUIVO_DO_LOCAL, [
        {"pessoa": "P001", "a_partir_da_sessao": 1, "local": "casa", "acompanhante": "familiar"},
        {"pessoa": "P001", "a_partir_da_sessao": 3, "local": "consultorio",
         "acompanhante": "fonoaudiologa"}])
    _csv(config, R.ARQUIVO_DA_ORIENTACAO, [
        {"pessoa": "P001", "depois_da_sessao": 2, "data": "2027-01-08",
         "itens": "distancia_20_30_cm|mesmo_navegador"},
        {"pessoa": "P001", "depois_da_sessao": 3, "data": "2027-01-10",
         "itens": "falar mais alto"}])
    registro = pasta_do_registro(config) / "ingestao_do_drive.jsonl"
    registro.parent.mkdir(parents=True, exist_ok=True)
    linhas = [
        {"arquivo": "P001/sessao_4/P001_s4_a_r03.wav", "pessoa": "P001", "sessao": 4,
         "rotulo": "a", "destino": "ingerida"},
        {"arquivo": "P001/sessao_4/P001_s4_a_r04.wav", "pessoa": "P001", "sessao": 4,
         "rotulo": "a", "destino": "reprovada", "classe": 1, "travas": ["áudio da classe 1"],
         "motivo": "áudio da classe 1: Classe 1 (fala cortada): folga de 0.000 s"},
        # a mesma gravação ingerida de novo: vale a última linha
        {"arquivo": "P001/sessao_4/P001_s4_a_r04.wav", "pessoa": "P001", "sessao": 4,
         "rotulo": "a", "destino": "reprovada", "classe": 1, "travas": ["áudio da classe 1"],
         "motivo": "áudio da classe 1: Classe 1 (fala cortada): folga de 0.000 s"},
        {"arquivo": "P001/sessao_3/P001_s3_b_r01.wav", "pessoa": "P001", "sessao": 3,
         "rotulo": "b", "destino": "reprovada", "classe": 1, "travas": ["áudio da classe 1"],
         "motivo": "áudio da classe 1: Classe 1 (saturada): fração no teto"},
        {"arquivo": "P001/sessao_2/P001_s2_a_r01.wav", "pessoa": "P001", "sessao": 2,
         "rotulo": "a", "destino": "reprovada", "classe": 1, "travas": ["áudio da classe 1"],
         "motivo": "áudio da classe 1: Classe 1 (fala cortada): folga"},
        {"arquivo": "P001/sessao_4/P001_s4_relato_da_sessao.json", "tipo": "relato_da_sessao",
         "pessoa": "P001", "sessao": 4, "destino": "relato_ingerido"}]
    registro.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas),
                        encoding="utf-8")
    return config


def test_sessoes_por_participante(banco):
    linhas = {l["sessao"]: l for l in R.sessoes_por_participante(banco, ["P001"])}
    assert sorted(linhas) == [1, 2, 3, 4]
    assert linhas[1]["duracao_entre_recebimentos_min"] == "12.5"
    assert (linhas[2]["dias_com_gravacao"], linhas[2]["duracao_entre_recebimentos_min"]) == (
        2, "5.0")
    assert [linhas[s]["mudou_aparelho_ou_comodo_desde_a_sessao_1"] for s in (1, 2, 3, 4)] == [
        "nao", "nao", "nao", "sim"]
    assert (linhas[4]["dispositivo"], linhas[4]["ambiente"]) == ("iphone 12", "sala")
    assert [(linhas[s]["local"], linhas[s]["acompanhante"], linhas[s]["mudou_local_ou_acompanhante"])
            for s in (1, 2, 3)] == [("casa", "familiar", ""), ("casa", "familiar", "nao"),
                                    ("consultorio", "fonoaudiologa", "sim")]
    assert linhas[2]["orientacao_tecnica_depois_da_sessao"] == "distancia_20_30_cm|mesmo_navegador"
    assert linhas[1]["orientacao_tecnica_depois_da_sessao"] == "nenhuma"
    # a linha fora da lista não é copiada: sai como motivo
    assert linhas[3]["orientacao_tecnica_depois_da_sessao"] == "nenhuma"
    assert "orientacao_tecnica.csv: linha 3 fora da forma" in linhas[3]["motivo"]
    texto = json.dumps(list(linhas.values()), ensure_ascii=False)
    assert "falar mais alto" not in texto


def test_sem_os_arquivos_da_pesquisadora_diz_o_motivo(config):  # noqa: F811
    _gravar(config, 1, "2027-01-04T10:00:00-03:00")
    [linha] = R.sessoes_por_participante(config, ["P001"])
    assert (linha["local"], linha["orientacao_tecnica_depois_da_sessao"]) == ("", "")
    assert "local_e_acompanhante.csv ausente" in linha["motivo"]
    assert "orientacao_tecnica.csv ausente" in linha["motivo"]


@pytest.mark.parametrize("local, acompanhante", [("praca", "familiar"), ("casa", "vizinho")])
def test_local_ou_acompanhante_fora_da_lista_nao_e_copiado(config, local, acompanhante):  # noqa: F811
    _gravar(config, 1, "2027-01-04T10:00:00-03:00")
    _csv(config, R.ARQUIVO_DO_LOCAL, [{"pessoa": "P001", "a_partir_da_sessao": 1,
                                       "local": local, "acompanhante": acompanhante}])
    [linha] = R.sessoes_por_participante(config, ["P001"])
    assert (linha["local"], linha["acompanhante"]) == ("", "")
    assert "local_e_acompanhante.csv: linha 2 fora da forma" in linha["motivo"]


def test_fala_cortada_por_sessao_e_frase_so_nas_sessoes_3_a_6(banco):
    linhas = R.fala_cortada_nas_sessoes_3_a_6(banco, ["P001"])
    assert [(l["sessao"], l["frase"], l["gravacoes_recebidas"], l["reprovadas_por_fala_cortada"])
            for l in linhas] == [(3, "b", 1, 0), (4, "a", 2, 1)]


def test_a_avaliacao_oficial_grava_os_dois_arquivos(banco, tmp_path):
    a, b = R.gravar_csvs(banco, ["P001"], tmp_path)
    assert (a.name, b.name) == (R.ARQUIVO_DAS_SESSOES, R.ARQUIVO_DA_FALA_CORTADA)
    with open(a, encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4


def _gravar_da_pagina(cfg, sessao, quando, dispositivo, rotulo="a", algo_diferente=None):
    """Uma gravação com as condições como a ingestão as guarda: reduzidas, com a impressão."""
    da_pagina = {"dispositivo": dispositivo, "ambiente": "quarto", "posicao": "apoiado"}
    if algo_diferente is not None:
        da_pagina["algo_diferente"] = algo_diferente
    io_store.salvar_exemplo(
        cfg, "P001", seno(440.0), 16000, rotulo, CONJUNTO[sessao], grupo="afi", sessao=sessao,
        condicoes=io_store.condicoes_sem_texto_livre(
            da_pagina, sal=io_store.sal_das_impressoes(cfg)),
        gravado_em=quando)


def test_troca_de_aparelho_sem_marca_sai_como_mudanca(config):  # noqa: F811
    """Campo 11: a mudança no meio do estudo é relatada. "celular da mãe" e "celular do pai"
    viram o mesmo valor no banco ([sem marca ou sistema]); a impressão do texto original os
    separa, e nenhum dos dois textos fica no banco."""
    _gravar_da_pagina(config, 1, "2027-01-04T10:00:00-03:00", "celular da mãe")
    _gravar_da_pagina(config, 2, "2027-01-06T10:00:00-03:00", "Celular  da mae.")
    _gravar_da_pagina(config, 3, "2027-01-09T10:00:00-03:00", "celular do pai")
    linhas = {l["sessao"]: l for l in R.sessoes_por_participante(config, ["P001"])}
    assert {linhas[s]["dispositivo"] for s in (1, 2, 3)} == {io_store.SEM_MARCA_OU_SISTEMA}
    assert [linhas[s]["mudou_aparelho_ou_comodo_desde_a_sessao_1"] for s in (1, 2, 3)] == [
        "nao", "nao", "sim"]
    banco = "".join(p.read_text(encoding="utf-8")
                    for p in io_store.pasta_exemplos(config, "P001").rglob("*.json"))
    assert "mãe" not in banco and "mae" not in banco and "pai" not in banco
    assert io_store.CAMPO_DA_IMPRESSAO_DO_APARELHO in banco


def test_a_impressao_depende_do_sal_e_nao_guarda_o_texto():
    a = io_store.impressao_do_aparelho("celular da mãe", "sal1")
    assert a == io_store.impressao_do_aparelho("Celular da MAE!", "sal1")
    assert a != io_store.impressao_do_aparelho("celular da mãe", "sal2")
    assert a != io_store.impressao_do_aparelho("celular do pai", "sal1")
    assert len(a) == 16 and io_store.impressao_do_aparelho("  ", "sal1") == ""


@pytest.mark.parametrize("um, outro", [
    ("iPhone 13", "iphone13"), ("Galaxy A14", "Samsung Galaxy A14"),
    ("Samsung A14", "Galaxy A14"), ("Moto G84", "motorola g84"),
    ("A14 Samsung", "Samsung A14"), ("Redmi Note 12", "Xiaomi Redmi Note 12"),
    ("iPhone 13.", "IPHONE  13 "),
])
def test_a_impressao_ignora_espacos_e_a_marca(um, outro):
    """Campo 11: a mesma resposta escrita de outro jeito (espaços, marca presente ou ausente,
    marca antes ou depois) não conta como troca de aparelho."""
    assert (io_store.impressao_do_aparelho(um, "sal1")
            == io_store.impressao_do_aparelho(outro, "sal1"))


@pytest.mark.parametrize("um, outro", [
    ("celular da mãe", "o celular da mãe"), ("iPhone 13", "13 iPhone"),
    ("iPhone 13", "iPad 13"), ("Moto G84", "Moto G54"), ("Samsung", "Motorola"),
    ("celular da mãe", "celular do pai"),
])
def test_continua_troca_o_que_muda_alem_da_marca(um, outro):
    assert (io_store.impressao_do_aparelho(um, "sal1")
            != io_store.impressao_do_aparelho(outro, "sal1"))


def test_o_sal_e_criado_so_para_o_dono(config):  # noqa: F811
    import stat
    io_store.sal_das_impressoes(config)
    caminho = io_store.pasta_store(config) / io_store.ARQUIVO_DO_SAL_DAS_IMPRESSOES
    assert stat.S_IMODE(caminho.stat().st_mode) == 0o600


def test_sal_ausente_com_impressoes_no_banco_para(config):  # noqa: F811
    """Store movido ou restaurado sem o sal: um sal novo faria toda sessão seguinte sair como
    troca. A ingestão para com o motivo, e o sal não é recriado."""
    _gravar_da_pagina(config, 1, "2027-01-04T10:00:00-03:00", "iPhone 12")
    caminho = io_store.pasta_store(config) / io_store.ARQUIVO_DO_SAL_DAS_IMPRESSOES
    destino = caminho.parent / "_fora"
    destino.mkdir()
    caminho.rename(destino / caminho.name)
    with pytest.raises(io_store.SalDasImpressoesAusente, match="restaure o arquivo do sal"):
        io_store.sal_das_impressoes(config)
    assert not caminho.exists()
    with pytest.raises(io_store.SalDasImpressoesAusente):
        _gravar_da_pagina(config, 2, "2027-01-06T10:00:00-03:00", "iPhone 12")


def test_sal_ausente_com_o_banco_sem_impressao_e_criado(config):  # noqa: F811
    caminho = io_store.pasta_store(config) / io_store.ARQUIVO_DO_SAL_DAS_IMPRESSOES
    assert not caminho.exists()
    assert len(io_store.sal_das_impressoes(config)) == 64 and caminho.exists()


def test_algo_diferente_por_sessao(config):  # noqa: F811
    """Campo 16: "whether anything is different that day" sai no registro das sessões."""
    _gravar_da_pagina(config, 1, "2027-01-04T10:00:00-03:00", "iPhone 12", algo_diferente="nao")
    _gravar_da_pagina(config, 2, "2027-01-06T10:00:00-03:00", "iPhone 12", algo_diferente="nao")
    _gravar_da_pagina(config, 2, "2027-01-06T10:01:00-03:00", "iPhone 12", rotulo="b",
                      algo_diferente="resfriado")
    _gravar_da_pagina(config, 3, "2027-01-09T10:00:00-03:00", "iPhone 12")
    linhas = {l["sessao"]: l for l in R.sessoes_por_participante(config, ["P001"])}
    assert [linhas[s]["algo_diferente"] for s in (1, 2, 3)] == ["nao", "sim", "sem resposta"]
    assert "algo_diferente" in R.COLUNAS_DAS_SESSOES
    assert "resfriado" not in json.dumps(list(linhas.values()), ensure_ascii=False)


def test_so_a_posicao_mudada_nao_e_mudanca_de_aparelho_ou_comodo(config):  # noqa: F811
    _gravar(config, 1, "2027-01-04T10:00:00-03:00")
    _gravar(config, 2, "2027-01-06T10:00:00-03:00", posicao="na_mao")
    linhas = {l["sessao"]: l for l in R.sessoes_por_participante(config, ["P001"])}
    assert linhas[2]["posicao"] == "na_mao"
    assert linhas[2]["mudou_aparelho_ou_comodo_desde_a_sessao_1"] == "nao"


def test_troca_so_de_acompanhante_conta_como_mudanca(config):  # noqa: F811
    _gravar(config, 1, "2027-01-04T10:00:00-03:00")
    _gravar(config, 2, "2027-01-06T10:00:00-03:00")
    _csv(config, R.ARQUIVO_DO_LOCAL, [
        {"pessoa": "P001", "a_partir_da_sessao": 1, "local": "casa", "acompanhante": "familiar"},
        {"pessoa": "P001", "a_partir_da_sessao": 2, "local": "casa",
         "acompanhante": "fonoaudiologa"}])
    linhas = {l["sessao"]: l for l in R.sessoes_por_participante(config, ["P001"])}
    assert linhas[2]["mudou_local_ou_acompanhante"] == "sim"


def test_fala_cortada_vale_a_ultima_linha_do_registro(config):  # noqa: F811
    """Reingestão: a primeira linha diz ingerida, a última reprovada por fala cortada."""
    registro = pasta_do_registro(config) / "ingestao_do_drive.jsonl"
    registro.parent.mkdir(parents=True, exist_ok=True)
    base = {"arquivo": "P001/sessao_3/P001_s3_a_r01.wav", "pessoa": "P001", "sessao": 3,
            "rotulo": "a"}
    linhas = [dict(base, destino="ingerida"),
              dict(base, destino="reprovada", classe=1,
                   motivo="áudio da classe 1: Classe 1 (fala cortada): folga")]
    registro.write_text("".join(json.dumps(l, ensure_ascii=False) + "\n" for l in linhas),
                        encoding="utf-8")
    assert R.fala_cortada_nas_sessoes_3_a_6(config, ["P001"]) == [
        {"pessoa": "P001", "sessao": 3, "frase": "a", "gravacoes_recebidas": 1,
         "reprovadas_por_fala_cortada": 1}]
