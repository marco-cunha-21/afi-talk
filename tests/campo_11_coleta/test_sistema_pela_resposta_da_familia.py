"""O sistema do aparelho vem da resposta da família; o navegador confere.

A resposta à pergunta "Em que aparelho?" decide quando nomeia o sistema ou uma
marca reconhecida. A identificação do navegador só decide quando a resposta não
nomeia. Quando as duas nomeiam sistemas diferentes, vale a da família, a
gravação fica e a discordância é registrada na linha e contada na análise.

Dados sintéticos (senoides): validam engenharia, não dizem nada sobre aparelho.
"""
import csv

import pytest

from src import exportar_acertos as E
from src.io_store import salvar_exemplo

from tests.campo_17_indice.test_ausencia_de_sti_sem_caminho import TAXA, _fala, config  # noqa: F401
from apoio_do_programa import carregar as _carregar
from tests.campo_23_exploratorias.test_sistema_do_aparelho import UA_ANDROID, UA_IPHONE_SAFARI

pytestmark = pytest.mark.filterwarnings(
    r"ignore:A sessão \d+ de .* começou \d+s depois da sessão:UserWarning")


@pytest.mark.parametrize("texto,sistema", [
    ("iPhone 13", "ios"), ("IPHONE13", "ios"), ("iPad da escola", "ios"),
    ("celular Apple", "ios"), ("Samsung A54", "android"),
    ("Galaxy-S23", "android"), ("Moto G", "android"), ("Motorola", "android"),
    ("xiaomi redmi", "android"), ("android", "android"),
    ("celular da mãe", "indeterminado"), ("motorista", "indeterminado"),
    ("", "indeterminado"), (None, "indeterminado"),
    ("iPhone e Samsung", "indeterminado"),
])
def test_classe_pela_resposta_da_familia(texto, sistema):
    assert E.sistema_pela_resposta_da_familia(texto)[0] == sistema


def test_familia_decide_mesmo_contra_o_navegador():
    r = E.sistema_da_gravacao({"dispositivo": "Samsung A54",
                               "navegador": UA_IPHONE_SAFARI})
    assert r["sistema"] == "android" and r["fonte"] == E.FONTE_FAMILIA
    assert r["sistema_pela_familia"] == "android"
    assert r["sistema_pelo_navegador"] == "ios"
    assert r["discordancia"] == "sim"


def test_familia_e_navegador_concordam():
    r = E.sistema_da_gravacao({"dispositivo": "iPhone 14",
                               "navegador": UA_IPHONE_SAFARI})
    assert (r["sistema"], r["fonte"], r["discordancia"]) == ("ios", "familia", "nao")


def test_resposta_sem_sistema_usa_o_navegador_e_diz_a_fonte():
    r = E.sistema_da_gravacao({"dispositivo": "celular da mãe",
                               "navegador": UA_ANDROID})
    assert (r["sistema"], r["fonte"], r["discordancia"]) == (
        "android", E.FONTE_NAVEGADOR, "nao")
    assert r["motivo"] == ""


def test_nenhuma_das_duas_identifica():
    r = E.sistema_da_gravacao({"dispositivo": "celular", "navegador": None})
    assert (r["sistema"], r["fonte"]) == ("indeterminado", E.FONTE_NENHUMA)
    assert E.MOTIVO_FAMILIA_SEM_SISTEMA in r["motivo"]
    assert E.MOTIVO_SEM_IDENTIFICACAO in r["motivo"]


def test_csv_registra_a_discordancia_sem_o_texto_da_familia(config, tmp_path):  # noqa: F811
    salvar_exemplo(config, "P001", _fala(3.0), TAXA, "agua", conjunto="treino",
                   grupo="afi", sessao=1,
                   condicoes={"dispositivo": "Samsung A54 do pai", "ambiente": "quarto",
                              "posicao": "mesa", "navegador": UA_IPHONE_SAFARI})
    linhas = E.sistema_do_aparelho_por_gravacao(config, ["P001"])
    assert [(l["sistema"], l["fonte"], l["discordancia"]) for l in linhas] == [
        ("android", "familia", "sim")]
    destino = E.gravar_sistema_do_aparelho_csv(linhas, tmp_path)
    texto = destino.read_text(encoding="utf-8")
    assert "Samsung" not in texto and "pai" not in texto and "Mozilla" not in texto
    with open(destino, encoding="utf-8") as f:
        lido = list(csv.DictReader(f))
    assert lido[0]["discordancia"] == "sim"


def test_analise_conta_a_discordancia_por_participante(tmp_path):
    an = _carregar("analise_do_estudo")
    with open(tmp_path / an.ARQUIVO_DO_SISTEMA_DO_APARELHO, "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(E.COLUNAS_DO_SISTEMA))
        w.writeheader()
        w.writerow({"pessoa": "A", "gravacao": "1", "sessao": "1", "sistema": "android",
                    "motivo": "", "fonte": "familia", "sistema_pela_familia": "android",
                    "sistema_pelo_navegador": "ios", "discordancia": "sim"})
        w.writerow({"pessoa": "A", "gravacao": "2", "sessao": "2", "sistema": "android",
                    "motivo": "", "fonte": "familia", "sistema_pela_familia": "android",
                    "sistema_pelo_navegador": "android", "discordancia": "nao"})
    linhas, motivo = an.ler_sistema_do_aparelho(str(tmp_path))
    assert motivo is None
    m = an.sistema_por_participante(linhas, ["A"])["A"]
    # a família decide: a pessoa é Android, não "misto"
    assert m["sistema"] == "android"
    assert m["discordancias_familia_x_navegador"] == [
        {"gravacao": "1", "sessao": "1", "pela_familia": "android",
         "pelo_navegador": "ios"}]
    assert m["fontes_da_classe"] == {"familia": 2}


def test_discordancia_com_valor_estranho_nao_e_lida(tmp_path):
    an = _carregar("analise_do_estudo")
    with open(tmp_path / an.ARQUIVO_DO_SISTEMA_DO_APARELHO, "w", encoding="utf-8",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(E.COLUNAS_DO_SISTEMA))
        w.writeheader()
        w.writerow({"pessoa": "A", "gravacao": "1", "sessao": "1", "sistema": "android",
                    "discordancia": "talvez"})
    linhas, motivo = an.ler_sistema_do_aparelho(str(tmp_path))
    assert linhas is None and "discordância" in motivo
