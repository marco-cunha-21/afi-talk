"""Os arquivos por célula que a hipótese 2 lê (campos 17, 18 e 20; Protocolo, seção 7).

A análise lê cada arquivo `pessoa,frase,valor`, uma linha por célula, sem transformá-lo. Este
módulo calcula os valores a partir do banco, para as frases com bloco válido
(`inconsistencia.agregar.blocos_de_consistencia_do_banco`):

- sessão do bloco: 3 ou 4, a do dia em que o bloco válido foi gravado (o bloco da sessão 3
  refeito no começo da sessão 4 conta como 4); é a covariável de célula da sensibilidade;
- repetições do bloco: o número de repetições válidas que deu o índice da célula (sensibilidade
  só com blocos completos).

A frase sem bloco válido não tem linha em nenhum arquivo; ela sai na declaração, em
`blocos_sem_indice`, com o motivo e as contagens.

O índice pelo critério do marco de voz (campos 17 e 20) não é gravado: os parâmetros do
critério ainda não estão fixados no programa. A declaração diz isso, e a análise relata a
sensibilidade como não executada.
"""
from __future__ import annotations

import json
from pathlib import Path

CHAVES_CONGELADAS = (Path(__file__).resolve().parent.parent / "analise"
                     / "chaves.json")

# nome da medida -> chave congelada que dá o nome do arquivo
CHAVES_DOS_ARQUIVOS = {
    "sessao_do_bloco": "sensibilidade_h2_sessao_do_bloco",
    "repeticoes_do_bloco": "h2_repeticoes_do_bloco",
}
CHAVES_NAO_GRAVADAS = {
    "indice_marco_de_voz": "h2_indice_marco_de_voz",
}
MOTIVO_DO_MARCO_DE_VOZ = (
    "não gravado: os parâmetros do critério do marco de voz ainda não estão fixados no "
    "programa; a análise relata a sensibilidade como não executada")


def nomes_dos_arquivos():
    """{medida: nome do arquivo} das chaves congeladas."""
    with open(CHAVES_CONGELADAS, encoding="utf-8") as f:
        chaves = json.load(f)
    return {medida: chaves[chave] for medida, chave in CHAVES_DOS_ARQUIVOS.items()}


def entradas_da_celula(bloco):
    """Os dois valores de uma célula: `bloco` é a decisão de `bloco_da_frase` (com índice)."""
    return {"sessao_do_bloco": int(bloco["sessao"]),
            "repeticoes_do_bloco": int(bloco["n_validas"])}


def entradas_do_banco(config, lote, blocos_do_banco=None):
    """`(linhas, declaração)` para todos os participantes do lote.

    `linhas = {medida: [{pessoa, frase, valor}]}`; a declaração traz as frases sem bloco
    válido, as pessoas cujo banco não foi lido e o índice não gravado.
    """
    if blocos_do_banco is None:
        from inconsistencia.agregar import blocos_de_consistencia_do_banco as blocos_do_banco
    linhas = {medida: [] for medida in CHAVES_DOS_ARQUIVOS}
    sem_indice = []
    pessoas_fora = {}
    for registro in lote.get("registros") or []:
        pessoa = registro["participante"]
        try:
            blocos = blocos_do_banco(config, pessoa)
        except ValueError as erro:
            pessoas_fora[pessoa] = "banco não lido ({})".format(type(erro).__name__)
            continue
        for frase in sorted(blocos):
            bloco = blocos[frase]
            if not bloco["tem_indice"]:
                sem_indice.append({"pessoa": pessoa, "frase": frase,
                                   "motivo": bloco["motivo"], "sessao": bloco["sessao"],
                                   "n_gravadas": bloco["n_gravadas"],
                                   "n_validas": bloco["n_validas"]})
                continue
            for medida, valor in entradas_da_celula(bloco).items():
                linhas[medida].append({"pessoa": pessoa, "frase": frase, "valor": valor})
    declaracao = {
        "blocos_sem_indice": sem_indice,
        "pessoas_fora": pessoas_fora,
        "nao_gravados": {medida: MOTIVO_DO_MARCO_DE_VOZ for medida in CHAVES_NAO_GRAVADAS},
    }
    return linhas, declaracao


def gravar_entradas_da_h2(linhas, diretorio, gravar_csv, mascarar=None):
    """Grava um arquivo `pessoa,frase,valor` por medida; devolve {medida: nome}."""
    nomes = nomes_dos_arquivos()
    gravados = {}
    for medida, nome in nomes.items():
        conteudo = linhas.get(medida)
        if conteudo is None:
            continue
        if mascarar is not None:
            conteudo = mascarar(conteudo)
        gravados[medida] = gravar_csv(conteudo, ("pessoa", "frase", "valor"),
                                      diretorio, nome).name
    return gravados
