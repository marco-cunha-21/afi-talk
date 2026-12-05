"""Do banco ao índice de cada frase: as repetições do bloco válido e o índice delas.

As gravações de consistência são lidas dos sidecars do banco, e não dos nomes de arquivo.
O bloco de cada frase é decidido por `inconsistencia.blocos.bloco_da_frase`, com as
gravações que a leitura do banco não excluiu (campo 21) contadas como válidas.
"""
from __future__ import annotations

from datetime import datetime

from inconsistencia.blocos import bloco_da_frase
from inconsistencia.sti import calcular_sti

MOTIVO_SEM_BLOCO_VALIDO = "nenhuma frase com bloco de consistência válido"


def _dia(carimbo):
    """A data (AAAA-MM-DD) de um carimbo ISO do banco, ou None."""
    if not carimbo:
        return None
    try:
        return datetime.fromisoformat(str(carimbo)).date().isoformat()
    except ValueError:
        return None


def blocos_de_consistencia_do_banco(config, pessoa):
    """`{frase: decisão}` de `bloco_da_frase`, com `caminhos` das repetições do bloco.

    Os imports são locais para o pacote `inconsistencia` continuar importável sem o resto
    do sistema.
    """
    from src.io_store import carregar_banco_de_sinais, listar_exemplos

    exemplos = [e for e in listar_exemplos(config, pessoa) if e["conjunto"] == "consistencia"]
    if not exemplos:
        raise ValueError(
            "Nenhuma gravação de {!r} está no conjunto 'consistencia'.".format(pessoa))
    validas = set(carregar_banco_de_sinais(config, [pessoa])[pessoa]["arquivos"])
    por_frase, caminho = {}, {}
    for e in exemplos:
        nome = e["caminho"].name
        caminho[nome] = e["caminho"]
        por_frase.setdefault(str(e["rotulo"]), []).append(
            {"arquivo": nome, "sessao": e["sessao"], "dia": _dia(e.get("gravado_em")),
             "valida": nome in validas})
    blocos = {}
    for frase in sorted(por_frase):
        decisao = bloco_da_frase(por_frase[frase])
        decisao["caminhos"] = [caminho[a] for a in decisao["arquivos"]]
        blocos[frase] = decisao
    return blocos


def gravacoes_de_consistencia(config, pessoa, blocos=None):
    """`{frase: [caminhos]}`: as repetições válidas do bloco de cada frase com índice."""
    if blocos is None:
        blocos = blocos_de_consistencia_do_banco(config, pessoa)
    por_frase = {frase: list(b["caminhos"]) for frase, b in blocos.items() if b["tem_indice"]}
    if not por_frase:
        raise ValueError("{}: {}".format(pessoa, MOTIVO_SEM_BLOCO_VALIDO))
    return por_frase


def stis_por_frase(gravacoes_por_frase, config):
    """O índice de cada frase: `{frase: {"sti", "n_repeticoes"}}`.

    O número de repetições sai ao lado do índice (campo 17). O índice precisa de duas ou
    mais repetições; quem aplica o mínimo de seis do bloco é `bloco_da_frase`.
    """
    if not gravacoes_por_frase:
        raise ValueError("Não há frases para calcular o índice (dict vazio).")
    resultado = {}
    for frase in sorted(gravacoes_por_frase):
        gravacoes = gravacoes_por_frase[frase]
        if len(gravacoes) < 2:
            raise ValueError(
                "A frase {!r} tem {} gravação(ões); o índice exige duas ou mais repetições "
                "da mesma frase.".format(frase, len(gravacoes)))
        resultado[frase] = {"sti": calcular_sti(gravacoes, config),
                            "n_repeticoes": len(gravacoes)}
    return resultado
