"""Inteligibilidade para a máquina (taxa de erro do Genérico no treino) × ganho.

A medida sai só do treino das sessões 1 e 2; o ganho, do teste das sessões 5 e
6. Estes testes conferem que nenhuma gravação de teste chega ao transcritor,
que falha do transcritor não vira taxa, que quem fica sem medida aparece com
motivo, que o CSV não leva texto transcrito, e que a análise exploratória só
calcula a correlação de postos a partir do mínimo de participantes, na direção
declarada (menos inteligível, mais ganho).
"""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from src import inteligibilidade as intel

RAIZ = Path(__file__).resolve().parents[2]


def _modulo(caminho, nome):
    spec = importlib.util.spec_from_file_location(nome, caminho)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def an():
    return _modulo(RAIZ / "analise" / "analise_do_estudo.py", "analise_do_estudo")


FRASES = {"agua": "quero beber agua", "banheiro": "preciso ir ao banheiro"}


class TranscritorDeMentira:
    """Devolve o texto guardado para o identificador que está no primeiro valor do sinal."""

    def __init__(self, textos, falha=()):
        self.textos, self.falha, self.vistos = textos, set(falha), []

    def transcrever(self, sinal, taxa):
        ident = int(sinal[0])
        self.vistos.append(ident)
        if ident in self.falha:
            raise RuntimeError("ponte caiu")
        return self.textos[ident]


def _dados(itens):
    """itens: [(ident, rótulo, conjunto, sessão)]."""
    return {"sinais": [np.full(10, float(i)) for i, _, _, _ in itens],
            "rotulos": [r for _, r, _, _ in itens],
            "conjuntos": [c for _, _, c, _ in itens],
            "sessoes": [s for _, _, _, s in itens]}


BANCO = [(0, "agua", "treino", 1),          # taxa 0
         (1, "banheiro", "treino", 2),      # taxa 0,5 (2 de 4 palavras)
         (2, "agua", "teste", 5),           # teste: não pode ser transcrita
         (3, "agua", "consistencia", 1),    # consistência: fora da medida
         (4, "agua", "treino", 3)]          # treino de outra sessão: fora
TEXTOS = {0: "quero beber agua", 1: "preciso ir", 2: "xxx", 3: "yyy", 4: "zzz"}


def test_so_treino_das_sessoes_1_e_2_chega_ao_transcritor():
    t = TranscritorDeMentira(TEXTOS)
    linha = intel.medida_da_pessoa("P001", _dados(BANCO), FRASES, t, 16000)
    assert t.vistos == [0, 1]
    assert linha["gravacoes"] == 2 and linha["gravacoes_com_taxa"] == 2
    assert linha["taxa_de_erro_media"] == pytest.approx(0.25)
    # campo 16: erros somados sobre o total de palavras das frases pedidas
    # (0 de 3 + 2 de 4), com o jiwer, e a fração de transcrições iguais à frase pedida (1 de 2);
    # sem a taxa de erro de caracteres
    assert linha["erros_de_palavra"] == 2 and linha["palavras"] == 7
    assert linha["taxa_de_erro_somada"] == pytest.approx(2 / 7)
    import jiwer
    ref = ["quero beber agua", "preciso ir ao banheiro"]
    hip = ["quero beber agua", "preciso ir"]
    assert linha["taxa_de_erro_somada"] == pytest.approx(jiwer.wer(ref, hip))
    assert linha["iguais_a_frase_pedida"] == 1
    assert linha["fracao_igual_a_frase_pedida"] == pytest.approx(0.5)
    assert not any("caractere" in c for c in intel.COLUNAS)
    assert linha["motivo"] == ""


def test_barreira_recusa_gravacao_de_teste():
    dados = _dados(BANCO)
    with pytest.raises(ValueError, match="teste"):
        intel.exigir_so_treino(dados, [0, 2])
    with pytest.raises(ValueError, match="sessão 3"):
        intel.exigir_so_treino(dados, [4])


def test_falha_do_transcritor_fica_contada_e_nao_vira_taxa():
    t = TranscritorDeMentira(TEXTOS, falha={1})
    linha = intel.medida_da_pessoa("P001", _dados(BANCO), FRASES, t, 16000)
    assert linha["falhas_do_transcritor"] == 1
    assert linha["gravacoes_com_taxa"] == 1
    assert linha["taxa_de_erro_media"] == pytest.approx(0.0)


def test_sem_medida_sai_com_motivo():
    t = TranscritorDeMentira(TEXTOS, falha={0, 1})
    linha = intel.medida_da_pessoa("P001", _dados(BANCO), FRASES, t, 16000)
    assert linha["taxa_de_erro_media"] == "" and linha["motivo"] == intel.MOTIVO_SO_FALHAS
    so_teste = _dados([(2, "agua", "teste", 5)])
    linha = intel.medida_da_pessoa("P002", so_teste, FRASES, t, 16000)
    assert linha["motivo"] == intel.MOTIVO_SEM_GRAVACAO


def test_banco_ilegivel_nao_some(monkeypatch):
    from src import io_store

    def ilegivel(config, pessoas):
        raise ValueError("Banco inconsistente: /caminho/secreto/exemplo_0001.wav")

    monkeypatch.setattr(io_store, "carregar_banco_de_sinais", ilegivel)
    linhas = intel.inteligibilidade_no_treino(
        {"audio": {"taxa_amostragem": 16000}}, ["P001"], TranscritorDeMentira({}))
    assert [l["pessoa"] for l in linhas] == ["P001"]
    assert "não pôde ser lido" in linhas[0]["motivo"]
    assert "secreto" not in linhas[0]["motivo"]


def test_csv_nao_leva_texto_transcrito(tmp_path):
    t = TranscritorDeMentira(TEXTOS)
    linha = intel.medida_da_pessoa("P001", _dados(BANCO), FRASES, t, 16000)
    destino = intel.gravar_inteligibilidade_csv([linha], tmp_path)
    conteudo = destino.read_text(encoding="utf-8")
    assert "preciso ir" not in conteudo and "quero beber" not in conteudo
    with open(destino, encoding="utf-8") as f:
        assert tuple(csv.DictReader(f).fieldnames) == intel.COLUNAS


def _escrever(tmp_path, nome, colunas, linhas):
    with open(tmp_path / nome, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=colunas)
        w.writeheader()
        w.writerows(linhas)


def _cenario(tmp_path, n):
    pessoas = ["P{:03d}".format(i) for i in range(1, n + 1)]
    _escrever(tmp_path, "inteligibilidade_no_treino.csv", intel.COLUNAS,
              [{"pessoa": p, "gravacoes": 10, "gravacoes_com_taxa": 10,
                "falhas_do_transcritor": 0, "taxa_de_erro_somada": 0.1 * i,
                "motivo": ""} for i, p in enumerate(pessoas, 1)]
              + [{"pessoa": "P099", "gravacoes": 0, "gravacoes_com_taxa": 0,
                  "falhas_do_transcritor": 0, "taxa_de_erro_somada": "",
                  "motivo": intel.MOTIVO_SEM_GRAVACAO}])
    # menos inteligível (taxa maior) com ganho maior; ICS menor com ganho maior
    _escrever(tmp_path, "ics.csv", ["pessoa", "ics_media"],
              [{"pessoa": p, "ics_media": 5 - 0.3 * i} for i, p in enumerate(pessoas, 1)])
    por_part = {p: {"ganho_contra_o_generico": 0.05 * i, "ganho_contra_o_entre_pessoas_completo": 0.02 * i}
                for i, p in enumerate(pessoas, 1)}
    por_part["P099"] = {"ganho_contra_o_generico": 0.1, "ganho_contra_o_entre_pessoas_completo": 0.1}
    grupos = {p: "AFI" for p in pessoas + ["P099"]}
    return pessoas + ["P099"], por_part, grupos


def test_sem_arquivo_declara_indisponivel(an, tmp_path):
    r = an.inteligibilidade_e_ganho(str(tmp_path), {}, [], {})
    assert r["disponivel"] is False and "ausente" in r["motivo"]


def test_figura_sai(an, tmp_path):
    pessoas, por_part, grupos = _cenario(tmp_path, 4)
    r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
    caminho = an.figura_inteligibilidade_e_ganho(r, tmp_path / "fig.png")
    assert Path(caminho).stat().st_size > 0


def test_barreira_vale_mesmo_se_o_filtro_deixar_passar_o_teste(monkeypatch):
    monkeypatch.setattr(intel, "gravacoes_da_medida", lambda dados: [0, 2])
    t = TranscritorDeMentira(TEXTOS)
    with pytest.raises(ValueError, match="teste"):
        intel.medida_da_pessoa("P001", _dados(BANCO), FRASES, t, 16000)
    assert t.vistos == []


def test_procedencia_sem_avaliacao_fica_nao_verificada(an, tmp_path):
    pessoas, por_part, grupos = _cenario(tmp_path, 3)
    r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
    assert r["procedencia"]["verificada"] is False
    assert "avaliacao.json ausente" in r["procedencia"]["motivo"]


def _avaliacao_com_hash(tmp_path, sha):
    import json
    (tmp_path / "avaliacao.json").write_text(json.dumps(
        {"metadados": {"inteligibilidade_no_treino": {"sha256": sha}}}),
        encoding="utf-8")


def test_procedencia_confere_o_sha256_declarado(an, tmp_path):
    import hashlib
    pessoas, por_part, grupos = _cenario(tmp_path, 3)
    sha = hashlib.sha256(
        (tmp_path / "inteligibilidade_no_treino.csv").read_bytes()).hexdigest()
    _avaliacao_com_hash(tmp_path, sha)
    r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
    assert r["procedencia"] == {"verificada": True, "sha256": sha}


def test_procedencia_acusa_csv_trocado(an, tmp_path):
    pessoas, por_part, grupos = _cenario(tmp_path, 3)
    _avaliacao_com_hash(tmp_path, "0" * 64)
    r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
    assert r["procedencia"]["verificada"] is False
    assert "difere" in r["procedencia"]["motivo"]
    assert r["procedencia"]["sha256_declarado"] == "0" * 64


def test_procedencia_sem_hash_declarado(an, tmp_path):
    pessoas, por_part, grupos = _cenario(tmp_path, 3)
    _avaliacao_com_hash(tmp_path, None)
    r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
    assert r["procedencia"]["verificada"] is False
    assert "sem sha256" in r["procedencia"]["motivo"]


def test_frases_alvo_indisponiveis_tiram_so_a_pessoa(monkeypatch):
    from src import io_store, transcritor

    monkeypatch.setattr(io_store, "carregar_banco_de_sinais",
                        lambda config, pessoas: {pessoas[0]: _dados(BANCO)})

    def sem_frases(config, rotulos, grupo=None):
        raise KeyError("frases_alvo")

    monkeypatch.setattr(transcritor, "frases_alvo_para", sem_frases)
    linhas = intel.inteligibilidade_no_treino(
        {"audio": {"taxa_amostragem": 16000}}, ["P001", "P002"],
        TranscritorDeMentira(TEXTOS))
    assert [l["pessoa"] for l in linhas] == ["P001", "P002"]
    assert all(l["motivo"] == intel.MOTIVO_SEM_FRASES_ALVO.format("KeyError")
               for l in linhas)


def test_falha_da_medida_leva_o_motivo_ao_avaliacao_json(monkeypatch):
    import scripts.avaliar_estudo as cli

    def vazou(config, pessoas, transcritor):
        raise intel.GravacaoForaDoTreino("posição 2 do conjunto 'teste'")

    monkeypatch.setattr(cli, "inteligibilidade_no_treino", vazou)
    motivo = cli._inteligibilidade_ou_nada({}, ["P001"], None)
    assert isinstance(motivo, str) and motivo.startswith("barreira de independência")

    def caiu(config, pessoas, transcritor):
        raise OSError("/caminho/secreto")

    monkeypatch.setattr(cli, "inteligibilidade_no_treino", caiu)
    motivo = cli._inteligibilidade_ou_nada({}, ["P001"], None)
    assert motivo == "falha ao calcular a medida (OSError); medida não calculada"
    assert "secreto" not in motivo


def test_arquivo_sem_a_taxa_somada_para(tmp_path, an):
    """Troca: um arquivo com só a média por gravação não é lido como a
    medida registrada (campo 16)."""
    _escrever(tmp_path, "inteligibilidade_no_treino.csv",
              ["pessoa", "gravacoes", "gravacoes_com_taxa", "falhas_do_transcritor",
               "taxa_de_erro_media", "motivo"],
              [{"pessoa": "P001", "gravacoes": 2, "gravacoes_com_taxa": 2,
                "falhas_do_transcritor": 0, "taxa_de_erro_media": 0.2, "motivo": ""}])
    with pytest.raises(SystemExit, match="taxa_de_erro_somada"):
        an.inteligibilidade_e_ganho(str(tmp_path), {"P001": {}}, ["P001"], {"P001": "AFI"})


def test_item_13_rho_de_spearman_sem_valor_p_qualquer_que_seja_o_n(an, tmp_path):
    """Campo 23, item 13: gráfico de dispersão e correlação de Spearman, sem valor p, entre a
    taxa de erro de palavras do Genérico no treino e o ganho sobre o Genérico no teste."""
    for n in (an.MINIMO_DE_PARTICIPANTES - 1, an.MINIMO_DE_PARTICIPANTES + 4):
        pessoas, por_part, grupos = _cenario(tmp_path, n)
        r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
        b = r["por_grupo"]["AFI"]
        assert b["n"] == n and b["rho"] == pytest.approx(1.0)
        assert not any(k.startswith("p") and k not in ("pares",) for k in b)
        assert r["sem_medida"] == {"P099": intel.MOTIVO_SEM_GRAVACAO}
        assert b["fora"] == {"P099": "sem a medida"}
        assert r["fonte"] == "pré-registro, campo 23, item 13"


def test_item_13_rho_com_valores_calculados_a_mao(an, tmp_path):
    """Postos da taxa 1, 2, 3, 4 e do ganho 2, 1, 4, 3: d = (1, 1, 1, 1), rho = 1 - 6·4/(4·15)
    = 0,6."""
    pessoas, por_part, grupos = _cenario(tmp_path, 4)
    for p, g in zip(pessoas[:4], (0.2, 0.1, 0.4, 0.3)):
        por_part[p]["ganho_contra_o_generico"] = g
    r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
    assert r["por_grupo"]["AFI"]["rho"] == pytest.approx(0.6)


def test_grupos_separados_e_ganho_ausente_com_motivo(an, tmp_path):
    pessoas, por_part, grupos = _cenario(tmp_path, an.MINIMO_DE_PARTICIPANTES)
    grupos["P001"] = "tipico"
    por_part["P002"]["ganho_contra_o_generico"] = None
    r = an.inteligibilidade_e_ganho(str(tmp_path), por_part, pessoas, grupos)
    assert sorted(r["por_grupo"]) == ["AFI", "tipico"]
    b = r["por_grupo"]["AFI"]
    assert "P001" not in [q["pessoa"] for q in b["pares"]]
    assert b["fora"]["P002"] == "sem o ganho contra o Genérico"
    assert b["rho"] == pytest.approx(1.0)


def test_escala_de_inteligibilidade_so_em_agregado(an, tmp_path):
    """Campo 16: a escala só caracteriza a amostra e sai em agregado, por grupo, sem valor por
    participante e sem médias de ganho ao lado."""
    pessoas, _por_part, _grupos = _cenario(tmp_path, 4)
    grupos = {p: an.GRUPO_CONFIRMATORIO for p in pessoas}   # só o grupo com AFI responde
    r = an.escala_de_inteligibilidade_em_contexto(str(tmp_path), pessoas, grupos)
    assert r["disponivel"] is True
    assert r["por_grupo"][an.GRUPO_CONFIRMATORIO] == {
        "n": 4, "media": pytest.approx(np.mean([5 - 0.3 * i for i in range(1, 5)]))}
    (tmp_path / "ics.csv").unlink()
    r = an.escala_de_inteligibilidade_em_contexto(str(tmp_path), pessoas, grupos)
    assert r["disponivel"] is False and "ausente" in r["motivo"]
