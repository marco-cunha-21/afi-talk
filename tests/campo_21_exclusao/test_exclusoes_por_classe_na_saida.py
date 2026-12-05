"""Campo 21: "The flow of recordings (received, excluded by class, and analyzed) is reported by
participant, session and phrase"; "The number of exclusions for the voice of another person is
reported by participant." O lote grava as duas coisas no `avaliacao.json`, e a análise leva as
contagens por participante a `fluxo_de_participantes`. Sintético."""
import json

from apoio_do_programa import carregar

from src import avaliacao_estudo as AE
from src.conferencia_humana import MOTIVO_DA_OUTRA_VOZ, MOTIVO_SEM_FALA

A = carregar("analise_do_estudo")


def _celula(ingestao, c1, c2, analisadas):
    return {"sessao": 5, "conjunto": "teste", "rotulo": "f01",
            "recebidas": ingestao + c1 + c2 + analisadas, "excluidas_na_ingestao": ingestao,
            "excluidas_na_leitura": c1 + c2, "excluidas_na_leitura_classe_1": c1,
            "excluidas_na_leitura_classe_2": c2, "fora_da_divisao": 0,
            "analisadas": analisadas}


def test_contagem_por_voz_de_outra_pessoa_nao_conta_sem_fala_nem_classe_1():
    registro = {"gravacoes_excluidas": [
        {"arquivo": "a.wav", "classe": 2, "motivo": MOTIVO_DA_OUTRA_VOZ},
        {"arquivo": "b.wav", "classe": 2, "motivo": MOTIVO_DA_OUTRA_VOZ},
        {"arquivo": "c.wav", "classe": 2, "motivo": MOTIVO_SEM_FALA},
        {"arquivo": "d.wav", "classe": 1, "motivo": "falha técnica: saturacao"}]}
    assert AE._exclusoes_por_voz_de_outra_pessoa(registro) == 2


def test_a_analise_relata_as_exclusoes_por_classe_e_por_outra_voz(tmp_path):
    lote = {"registros": [
        {"participante": "P001", "exclusoes_por_voz_de_outra_pessoa": 2,
         "gravacoes_com_duracao_acima_do_limite": [{"arquivo": "a"}, {"arquivo": "b"}],
         "fluxo_de_gravacoes": [_celula(1, 0, 2, 5), _celula(0, 3, 1, 4)]}],
        "nao_avaliados": {
            "P002": {"grupo": "afi", "motivo": "parou antes do teste",
                     "exclusoes_por_voz_de_outra_pessoa": 0,
                     "fluxo_de_gravacoes": [_celula(0, 1, 0, 6)]}}}
    (tmp_path / "avaliacao.json").write_text(json.dumps(lote), encoding="utf-8")
    assert A.exclusoes_do_lote(str(tmp_path)) == {
        "P001": {"classe_1_na_ingestao": 1, "classe_1_na_leitura": 3, "classe_2": 3,
                 "por_voz_de_outra_pessoa": 2, "classe_3_acima_do_limite_de_duracao": 2},
        "P002": {"classe_1_na_ingestao": 0, "classe_1_na_leitura": 1, "classe_2": 0,
                 "por_voz_de_outra_pessoa": 0, "classe_3_acima_do_limite_de_duracao": None}}
    linhas = [{"pessoa": "P001", "condicao": "personalizado", "causa": "acertou"}]
    fluxo = A.fluxo_de_participantes(str(tmp_path), linhas, {"P001": "afi"}, {}, {})
    assert fluxo["participantes"]["P001"]["exclusoes"]["por_voz_de_outra_pessoa"] == 2
    assert fluxo["participantes"]["P002"]["exclusoes"]["classe_1_na_leitura"] == 1
    assert "campo 21" in fluxo["exclusoes_fonte"]


def test_resultado_de_outra_versao_sem_as_chaves_sai_nulo(tmp_path):
    antigo = {"participante": "P001", "fluxo_de_gravacoes": [
        {k: v for k, v in _celula(0, 1, 1, 3).items() if "classe" not in k}]}
    (tmp_path / "avaliacao.json").write_text(json.dumps({"registros": [antigo]}),
                                             encoding="utf-8")
    assert A.exclusoes_do_lote(str(tmp_path)) == {"P001": {
        "classe_1_na_ingestao": 0, "classe_1_na_leitura": None, "classe_2": None,
        "por_voz_de_outra_pessoa": None, "classe_3_acima_do_limite_de_duracao": None}}
    assert A.exclusoes_do_lote(str(tmp_path / "nada")) == {}
