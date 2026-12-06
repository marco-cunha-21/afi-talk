#!/usr/bin/env python3
"""Gera um diretório de dados sintéticos no formato que o programa de análise lê.

    python scripts/gerar_dados_sinteticos.py <saida> [--cenario NOME] [--semente N]

Não há áudio nem participante: os acertos e erros são sorteados de um modelo declarado em
`CENARIOS`. O diretório serve para rodar `analise/analise_do_estudo.py` antes da coleta.

Arquivos: `acertos.csv` (sessões 5 e 6), `consistencia.csv` (sessões 3 e 4), `ics.csv` (a
média da Escala de Inteligibilidade em Contexto do grupo com AFI, campo 23, item 19) e
`verdade.json` (os parâmetros de cada participante sintético). As colunas são as do
`acertos.csv` (`docs/input_files.md`):

    pessoa,grupo,sessao,frase,condicao,acerto,predito,sti,gravacao,causa

O índice (`sti`) varia por frase dentro de cada participante, porque a hipótese 2 é
analisada dentro da pessoa. O vocabulário da coluna `causa` é repetido aqui
(`CAUSAS`) e um teste confere que é o mesmo do programa de análise.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

# As colunas, num lugar só.
COLUNAS = ["pessoa", "grupo", "sessao", "frase", "condicao",
           "acerto", "predito", "sti", "gravacao", "causa"]


N_FRASES = 12
SESSOES_DE_TESTE = (5, 6)
REP_POR_SESSAO = 3          # 12 frases x 3 repetições x 2 sessões = 72

# As sessões de consistência, de onde o índice sai. O acerto vem das sessões de teste. É a
# separação que impede a circularidade: se o índice saísse da mesma fala que o acerto, a
# correlação seria em parte artefato, e na direção que faz a hipótese parecer sustentada.
SESSOES_DE_CONSISTENCIA = (3, 4)
FRASES_DE_CONSISTENCIA = 8      # subconjunto de consistência: 8 das 12
REP_CONSISTENCIA = 12           # 4 frases x 12 repetições por sessão

# O vocabulário da causa, o mesmo de `analise_do_estudo.CAUSAS`.
CAUSAS = ("acertou", "predicao_errada", "empate_no_topo", "sem_saida",
          "falha_tecnica", "gravacao_ausente")


# Cada cenário é um dicionário de parâmetros, não um ramo de código: é o que permite acrescentar
# cenário no teste de estresse sem tocar no gerador.
CENARIOS = {
    "homogeneo":        dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.00),
    "heterogeneo_010":  dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10),
    "heterogeneo_015":  dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.15),
    "nulo":             dict(n=10, base_g=0.40, d_pg=0.00, d_pe=0.00, tau=0.00),
    "teto_tipico":      dict(n=10, base_g=0.90, d_pg=0.05, d_pe=0.03, tau=0.05),
    "uma_sessao_so":    dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                             sem_sessao_6=[0]),
    "frases_fora_2":    dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                             frases_descartadas=2),
    "frases_fora_4":    dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                             frases_descartadas=4),
    "sti_inflado":      dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                             ruido_no_sti=0.5),
    # Cenários da H2 dentro da pessoa: movem o acerto com a variabilidade da frase
    # (`beta_sti_frase`, zero nos demais cenários). O sinal é negativo porque é o que a H2
    # prevê: frase mais variável, reconhecida menos.
    "h2_dentro_nulo":   dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                             beta_sti_frase=0.0),
    "h2_dentro_fraco":  dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                             beta_sti_frase=-0.05),
    "h2_dentro_forte":  dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                             beta_sti_frase=-0.12),
    "generico_forte":   dict(n=10, base_g=0.70, d_pg=0.10, d_pe=0.08, tau=0.10),
    "generico_fraco":   dict(n=10, base_g=0.20, d_pg=0.20, d_pe=0.12, tau=0.10),
    "n8":               dict(n=8,  base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10),
    "n12":              dict(n=12, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10),
    # Cenários da coluna `causa` (falha do programa, sistema sem resposta, gravação ausente).
    "pane_tecnica":       dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                               taxa_falha_tecnica=0.05),
    "reconhecedor_mudo":  dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                               taxa_sem_saida=0.05),
    "causas_misturadas":  dict(n=10, base_g=0.40, d_pg=0.15, d_pe=0.10, tau=0.10,
                               taxa_falha_tecnica=0.03,
                               taxa_sem_saida=0.03, taxa_gravacao_ausente=0.02),
}


def como_dicionarios(linhas):
    """As linhas como dicionários, com a largura conferida.

    Quem consome `gerar()` em memória chama isto, e uma coluna nova quebra com erro em vez de
    sumir: `zip` sozinho trunca sem dizer nada. Levanta ValueError se alguma linha não tem a
    largura do cabeçalho.
    """
    for l in linhas:
        if len(l) != len(COLUNAS):
            raise ValueError(
                "Linha com {} campos e o cabeçalho tem {}. Alguma coluna "
                "entrou ou saiu do gerador e este consumidor não soube: "
                "{!r}".format(len(l), len(COLUNAS), l))
    return [dict(zip(COLUNAS, l)) for l in linhas]


def gerar_ics(n, base_g, semente):
    """As linhas de `ics.csv` (`pessoa`, `ics_media`) do grupo com AFI.

    Sete itens de 1 a 5, maiores quando o Genérico acerta mais; a média é a dos sete itens. O
    primeiro participante com AFI tem um item sem resposta (média dos outros seis) e o segundo
    tem dois (média vazia: sai do item 19). Gerador próprio, de semente derivada, para não mudar
    o sorteio dos acertos.
    """
    rng = np.random.default_rng([semente, 19])
    linhas = []
    for k, i in enumerate(i for i in range(n) if i % 2 == 0):
        itens = np.clip(np.rint(1 + 4 * base_g[i] + rng.normal(0, 0.8, 7)), 1, 5)
        respondidos = itens[k + 1:] if k < 2 else itens
        media = "" if len(respondidos) <= 5 else round(float(np.mean(respondidos)), 4)
        linhas.append({"pessoa": "P{:03d}".format(i + 1), "ics_media": media})
    return linhas


def gerar(cenario, semente):
    """Devolve (linhas de teste, linhas de consistência, parâmetros verdadeiros)."""
    p = dict(CENARIOS[cenario])
    rng = np.random.default_rng(semente)
    n = p["n"]

    # piso 6/72: o menor acerto possível com uma gravação em cada frase.
    base_g = np.clip(rng.normal(p["base_g"], 0.12, n), 0.083, 0.95)
    p_pers = np.clip(base_g + rng.normal(p["d_pg"], p["tau"], n), 0.083, 0.98)
    p_entre = np.clip(p_pers - p["d_pe"], 0.083, 0.98)

    # O STI correlaciona negativamente com o ganho, que é o que a H2 prevê.
    ganho = p_pers - base_g
    # O índice tem duas camadas de variação: · entre pessoas: quem ganha mais tende a ser menos
    # variável · dentro da pessoa, entre frases: a camada que a H2 usa
    sti_pessoa = 40.0 - 60.0 * ganho + rng.normal(
        0, 3.0 + p.get("ruido_no_sti", 0.0) * 20, n)
    # `sd_dentro` é o desvio da frase em relação à média da pessoa. O parâmetro `beta_frase`
    # liga a variabilidade da frase ao acerto nela; é o efeito que a H2 procura, e ele é zero
    # por padrão.
    sd_dentro = p.get("sd_sti_dentro", 6.0)
    beta_frase = p.get("beta_sti_frase", 0.0)

    frases = ["f{:02d}".format(k) for k in range(N_FRASES)]
    # As frases sem treino mínimo são as do fim da lista, para não colidirem com as
    # `frases_descartadas`, que saem do começo.
    taxa_pane = p.get("taxa_falha_tecnica", 0.0)
    taxa_mudo = p.get("taxa_sem_saida", 0.0)
    taxa_sem_audio = p.get("taxa_gravacao_ausente", 0.0)
    # As frases que têm índice: as do bloco de consistência, e só elas. Mesma regra e mesma
    # ordem do bloco das sessões 3 e 4 mais abaixo: as descartadas não entram, porque não foram
    # gravadas.
    descartadas_ = set(frases[:p.get("frases_descartadas", 0)])
    com_indice = set([f for f in frases if f not in descartadas_
                      ][:FRASES_DE_CONSISTENCIA]) if p.get(
                          "com_consistencia", True) else set(frases)
    linhas = []
    # O índice de cada (pessoa, frase), guardado para as sessões 3 e 4. É a mesma grandeza nos
    # dois lugares: o que move o acerto na sessão de teste é o que a sessão de consistência
    # mede.
    sti_por_pessoa_frase = {}
    for i in range(n):
        pessoa = "P{:03d}".format(i + 1)
        grupo = "afi" if i % 2 == 0 else "tipico"
        fora = set(frases[:p.get("frases_descartadas", 0)])
        # O índice de cada frase desta pessoa: aqui nasce a variação dentro da pessoa, que é a
        # unidade da H2.
        sti_da_frase = {f: float(sti_pessoa[i] + rng.normal(0, sd_dentro))
                        for f in frases}
        sti_por_pessoa_frase[pessoa] = sti_da_frase
        sessoes = list(SESSOES_DE_TESTE)
        if i in p.get("sem_sessao_6", []):
            sessoes = [SESSOES_DE_TESTE[0]]
        for sessao in sessoes:
            for frase in frases:
                if frase in fora:
                    continue
                for rep in range(REP_POR_SESSAO):
                    # Coluna `gravacao`: as três condições são pareadas pela identidade do
                    # áudio, não pela posição na lista, em que uma gravação a menos numa
                    # condição deslizaria todas as seguintes (diferença verdadeira 0 viraria
                    # +0,500 com 24 pares discordantes que não existem).
                    gravacao = "{}_s{}_{}_{}".format(pessoa, sessao, frase, rep)
                    # As causas que valem para as três condições são sorteadas uma vez por
                    # gravação: sortear por condição seria dizer que a mesma gravação existiu
                    # para uma e não para outra, e as três avaliam a mesma gravação.
                    sem_audio = taxa_sem_audio > 0 and rng.random() < taxa_sem_audio
                    for cond, prob in (("personalizado", p_pers[i]),
                                       ("entre_pessoas", p_entre[i]),
                                       ("generico", base_g[i])):
                        # A ordem importa e é a da própria regra: o que não é gravação vem antes
                        # do que é tentativa.
                        if sem_audio:
                            acerto, predito, causa = 0, "", "gravacao_ausente"
                        elif taxa_pane > 0 and rng.random() < taxa_pane:
                            acerto, predito, causa = 0, "", "falha_tecnica"
                        elif taxa_mudo > 0 and rng.random() < taxa_mudo:
                            acerto, predito, causa = 0, "", "sem_saida"
                        else:
                            # O efeito que a H2 procura, zero por padrão. `beta_frase` liga a
                            # variabilidade daquela frase ao acerto nela, dentro da pessoa.
                            ajuste = 0.0
                            if beta_frase and cond == "personalizado":
                                z = (sti_da_frase[frase] - sti_pessoa[i]) / max(
                                    sd_dentro, 1e-9)
                                ajuste = beta_frase * z
                            pr = float(np.clip(prob + ajuste, 0.02, 0.98))
                            acerto = int(rng.random() < pr)
                            predito = frase if acerto else str(rng.choice(
                                [f for f in frases if f != frase]))
                            causa = "acertou" if acerto else "predicao_errada"
                        linhas.append([pessoa, grupo, sessao, frase, cond,
                                       acerto, predito,
                                       # vazio nas 4 frases fora do bloco de consistência: o
                                       # protocolo não mede índice nelas, e pôr índice nas 12
                                       # faria a H2 rodar com um terço a mais de células do que
                                       # o estudo terá.
                                       (round(sti_da_frase[frase], 3)
                                        if frase in com_indice else ""),
                                       gravacao, causa])
    # As sessões de consistência, 3 e 4 O índice sai daqui, e não das sessões de teste: é a
    # separação que impede a circularidade. Subconjunto de consistência: 8 das 12 frases, 4 em
    # cada sessão, 12 repetições cada.
    linhas_consistencia = []
    if p.get("com_consistencia", True):
        descartadas = set(frases[:p.get("frases_descartadas", 0)])
        # Frase descartada não pode virar frase de consistência: ela não foi gravada.
        sub = [f for f in frases if f not in descartadas][:FRASES_DE_CONSISTENCIA]
        metade = len(sub) // 2
        divisao = {SESSOES_DE_CONSISTENCIA[0]: sub[:metade],
                   SESSOES_DE_CONSISTENCIA[1]: sub[metade:]}
        for i in range(n):
            pessoa = "P{:03d}".format(i + 1)
            grupo = "afi" if i % 2 == 0 else "tipico"
            # O mesmo índice que gerou o acerto nas sessões 5-6. Um sorteio novo aqui não teria
            # relação com o que moveu o acerto: com `beta_sti_frase > 0` o cenário declararia
            # efeito e o arquivo não teria nenhum, e a H2 de ponta a ponta mediria zero sempre.
            sti_i = sti_por_pessoa_frase[pessoa]
            for sessao, do_bloco in divisao.items():
                for frase in do_bloco:
                    for rep in range(REP_CONSISTENCIA):
                        gravacao = "{}_s{}_{}_{}".format(pessoa, sessao, frase, rep)
                        # `causa` vazia, e não "acertou": a linha de consistência não é
                        # tentativa de reconhecimento, não há `acerto` nem `predito` nela.
                        linhas_consistencia.append(
                            [pessoa, grupo, sessao, frase, "consistencia",
                             "", "", round(sti_i[frase], 3), gravacao, ""])

    # O efeito verdadeiro de cada participante, não só a média do cenário. Medir a cobertura do
    # IC por participante contra a média do cenário daria cobertura baixa sempre que tau > 0, e
    # a queda seria artefato da medição, não do intervalo: o IC cobre o efeito daquela pessoa.
    por_pessoa = {"P{:03d}".format(i + 1): {
        "d_pg": float(p_pers[i] - base_g[i]),
        "d_pe": float(p_pers[i] - p_entre[i]),
        "sti": float(sti_pessoa[i]),
        # o índice verdadeiro de cada frase daquela pessoa: é contra ele que a recuperação do
        # efeito dentro da pessoa se mede.
        "sti_por_frase": {f: round(v, 3) for f, v in
                          sti_por_pessoa_frase["P{:03d}".format(i + 1)].items()},
    } for i in range(n)}
    return linhas, linhas_consistencia, {
        "cenario": cenario, "semente": semente, "parametros": p,
        "verdadeiro_d_pg": p["d_pg"], "verdadeiro_d_pe": p["d_pe"],
        "verdadeiro_beta_sti_frase": p.get("beta_sti_frase", 0.0),
        "por_pessoa": por_pessoa, "ics": gerar_ics(n, base_g, semente)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("saida")
    ap.add_argument("--cenario", default="heterogeneo_010", choices=sorted(CENARIOS))
    ap.add_argument("--semente", type=int, default=20260921)
    a = ap.parse_args()

    os.makedirs(a.saida, exist_ok=True)
    linhas, linhas_consistencia, meta = gerar(a.cenario, a.semente)
    cabecalho = COLUNAS
    caminho = os.path.join(a.saida, "acertos.csv")
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas)
    caminho_c = os.path.join(a.saida, "consistencia.csv")
    with open(caminho_c, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cabecalho)
        w.writerows(linhas_consistencia)
    caminho_i = os.path.join(a.saida, "ics.csv")
    with open(caminho_i, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["pessoa", "ics_media"])
        w.writeheader()
        w.writerows(meta["ics"])
    with open(os.path.join(a.saida, "verdade.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("{}: {} linhas, cenário {!r}, semente {}".format(
        caminho, len(linhas), a.cenario, a.semente))
    print("{}: {} linhas (sessões {}, {} frases x {} repetições)".format(
        caminho_c, len(linhas_consistencia), list(SESSOES_DE_CONSISTENCIA),
        FRASES_DE_CONSISTENCIA, REP_CONSISTENCIA))
    print("{}: {} linhas (grupo com AFI)".format(caminho_i, len(meta["ics"])))
    print("sintético: sem áudio e sem participante.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
