"""Qual bloco de repetições dá o índice de uma frase (pré-registro, campos 17 e 22).

O bloco de uma frase tem doze repetições previstas, gravadas numa sessão de consistência
(3 ou 4). As regras registradas:

- o bloco vale com seis ou mais repetições válidas e não junta repetições de dias
  diferentes;
- o bloco com seis ou mais repetições gravadas e menos de seis válidas não tem índice;
- o bloco da sessão 3 interrompido antes da sexta repetição gravada é refeito inteiro, uma
  vez, no dia de gravação seguinte (retomada da sessão 3 ou começo da sessão 4); o bloco da
  sessão 4 não é refeito;
- o bloco sem a identificação de sessão e data fica fora do índice.

`bloco_da_frase` só decide; não lê áudio nem calcula o índice.
"""
from __future__ import annotations

MINIMO_DE_REPETICOES_VALIDAS = 6
SESSOES_DE_CONSISTENCIA = (3, 4)
SESSAO_COM_BLOCO_REFEITO = 3

MOTIVO_SEM_IDENTIFICACAO = "gravação de consistência sem sessão ou sem data: bloco fora do índice"
MOTIVO_SESSAO_FORA = "gravação de consistência fora das sessões 3 e 4"
MOTIVO_INTERROMPIDO_NAO_REFEITO = (
    "bloco da sessão 3 interrompido antes da sexta repetição gravada e não refeito")
MOTIVO_INTERROMPIDO_NA_SESSAO_4 = (
    "bloco da sessão 4 interrompido antes da sexta repetição gravada; não é refeito")
MOTIVO_POUCAS_VALIDAS = "bloco com menos de seis repetições válidas"


def _sem_indice(motivo, gravacoes, bloco=None):
    return {"tem_indice": False, "motivo": motivo,
            "sessao": bloco[0]["sessao"] if bloco else None,
            "dia": bloco[0]["dia"] if bloco else None,
            "refeito": False,
            "n_gravadas": len(bloco) if bloco else 0,
            "n_validas": sum(1 for g in bloco if g["valida"]) if bloco else 0,
            "arquivos": [],
            "fora_do_bloco": [g["arquivo"] for g in gravacoes]}


def bloco_da_frase(gravacoes):
    """Decide o bloco de uma pessoa e frase.

    `gravacoes`: todas as gravações de consistência guardadas da frase, na ordem do banco,
    cada uma `{"arquivo", "sessao", "dia", "valida"}`; `dia` é a data da gravação
    (AAAA-MM-DD) e `valida` diz se ela passou nas exclusões do campo 21.

    Devolve `tem_indice`, `motivo` (vazio quando tem), `sessao` e `dia` do bloco, `refeito`,
    `n_gravadas` e `n_validas` do bloco, `arquivos` (as repetições válidas do bloco, na ordem
    do banco) e `fora_do_bloco` (as gravações da frase que não entram no índice).
    """
    gravacoes = list(gravacoes)
    if not gravacoes:
        raise ValueError("Sem gravações de consistência para decidir o bloco.")
    if any(g.get("sessao") is None or not g.get("dia") for g in gravacoes):
        return _sem_indice(MOTIVO_SEM_IDENTIFICACAO, gravacoes)
    if any(int(g["sessao"]) not in SESSOES_DE_CONSISTENCIA for g in gravacoes):
        return _sem_indice(MOTIVO_SESSAO_FORA, gravacoes)

    por_dia = {}
    for g in gravacoes:
        por_dia.setdefault((str(g["dia"]), int(g["sessao"])), []).append(g)
    tentativas = [por_dia[chave] for chave in sorted(por_dia)]

    primeira = tentativas[0]
    refeito = False
    if len(primeira) >= MINIMO_DE_REPETICOES_VALIDAS:
        bloco = primeira
    elif int(primeira[0]["sessao"]) != SESSAO_COM_BLOCO_REFEITO:
        return _sem_indice(MOTIVO_INTERROMPIDO_NA_SESSAO_4, gravacoes, primeira)
    elif len(tentativas) < 2:
        return _sem_indice(MOTIVO_INTERROMPIDO_NAO_REFEITO, gravacoes, primeira)
    else:
        bloco, refeito = tentativas[1], True

    validas = [g["arquivo"] for g in bloco if g["valida"]]
    if len(validas) < MINIMO_DE_REPETICOES_VALIDAS:
        saida = _sem_indice(MOTIVO_POUCAS_VALIDAS, gravacoes, bloco)
        saida["refeito"] = refeito
        return saida
    return {"tem_indice": True, "motivo": "",
            "sessao": int(bloco[0]["sessao"]), "dia": str(bloco[0]["dia"]),
            "refeito": refeito, "n_gravadas": len(bloco), "n_validas": len(validas),
            "arquivos": validas,
            "fora_do_bloco": [g["arquivo"] for g in gravacoes if g["arquivo"] not in validas]}
