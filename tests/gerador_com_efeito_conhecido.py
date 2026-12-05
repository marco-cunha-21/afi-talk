"""Gerador de acertos sintéticos com efeito conhecido, para os testes da análise.

Tem índice de variabilidade por frase e gravações que faltam. Nada aqui é dado de
participante: são acertos sorteados de um modelo declarado, sem áudio.

Cenários: `nulo` (nenhum efeito), `h1_homogenea` (todos ganham igual), `h1_metade` (ganho
só em metade dos participantes), `h2_verdadeira` (o índice prediz o acerto do
Personalizado) e `h2_confundida` (um ambiente ruim aumenta o índice e derruba o acerto, sem
que um cause o outro).
"""
import numpy as np
from scipy.stats import norm

SEMENTE = 20260923
N_FRASES = 12
# Quantas das 12 frases têm índice: as do bloco de consistência. O número é repetido aqui,
# e não importado da análise, para o gerador não depender do código que ele testa.
FRASES_DE_CONSISTENCIA = 8
SESSOES_DE_TESTE = (5, 6)
REP_POR_SESSAO = 3                      # 12 x 3 x 2 = 72 por condição
CONDICOES = ("personalizado", "entre_pessoas", "generico")


def gerar(rng, n_part, cenario, rho_pareamento=0.5, perda_assim=0.0,
          n_tipicos=0):
    """Devolve as linhas do CSV e a verdade plantada.

    `n_part` é o número de participantes AFI, os que a análise confirmatória lê
    (`so_o_grupo_confirmatorio`). Típicos, se pedidos, vêm depois dos AFI
    (`n_tipicos`, padrão 0) e não entram na H1 nem na H2. Com `n_tipicos=0` o
    sorteio depende só de `n_part`.
    """
    n_total = n_part + int(n_tipicos)
    base_g = np.clip(rng.normal(0.40, 0.10, n_total), 0.10, 0.90)

    if cenario == "nulo":
        ganho = np.zeros(n_total)
    elif cenario == "h1_homogenea":
        ganho = np.full(n_total, 0.15)
    elif cenario == "h1_metade":
        # "metade" é metade dos AFI; típicos sem ganho neste cenário.
        ganho = np.array([0.30 if i < n_part // 2 else 0.0
                          for i in range(n_total)])
    else:
        ganho = np.full(n_total, 0.15)

    p_pers = np.clip(base_g + ganho, 0.05, 0.98)
    p_entre = np.clip(base_g + 0.05, 0.05, 0.98)

    # o STI, e é aqui que os cenários da H2 se separam
    if cenario == "h2_verdadeira":
        # o STI prediz a UAR do personalizado: relação real
        sti_pessoa = 60.0 - 40.0 * (p_pers - p_pers.mean()) / 0.3
    elif cenario == "h2_confundida":
        # ambiente ruim: infla o STI e derruba o acerto, sem causalidade.
        # A correlação vai aparecer, e a análise precisa não a chamar de H2.
        ambiente = rng.normal(0, 1, n_total)
        sti_pessoa = 40.0 + 12.0 * ambiente
        p_pers = np.clip(p_pers - 0.12 * ambiente, 0.05, 0.98)
        p_entre = np.clip(p_entre - 0.12 * ambiente, 0.05, 0.98)
        base_g = np.clip(base_g - 0.12 * ambiente, 0.05, 0.98)
    else:
        sti_pessoa = rng.normal(40.0, 10.0, n_total)

    verdade = {"cenario": cenario, "n_participantes": n_part,
               "n_afi": n_part, "n_tipicos": int(n_tipicos),
               "ganho_plantado_medio": float(ganho.mean()),
               "ganho_por_pessoa": [float(v) for v in ganho],
               "uar_personalizado": [float(v) for v in p_pers],
               "uar_generico": [float(v) for v in base_g]}

    cov = np.full((3, 3), rho_pareamento)
    np.fill_diagonal(cov, 1.0)
    frases = ["f{:02d}".format(k) for k in range(N_FRASES)]
    # Só as 8 frases do bloco de consistência têm índice. A análise
    # pré-registrada para quando um participante traz índice em mais frases que
    # o bloco de consistência, porque índice a mais quer dizer que ele veio de
    # gravação que não é de consistência (circularidade).
    #
    # Réplica que quebra é contada na coluna `quebrou`, em vez de virar taxa
    # zerada com cara de resultado.
    frases_com_indice = set(frases[:FRASES_DE_CONSISTENCIA])
    linhas = []
    for i in range(n_total):
        pessoa = "P{:03d}".format(i + 1)
        grupo = "afi" if i < n_part else "tipico"
        # STI por frase, com dispersão dentro da pessoa
        sti_frase = {f: float(sti_pessoa[i] + rng.normal(0, 4.0)) for f in frases}
        # faltantes realistas: 0 a 2 frases perdem gravações
        perdidas = set(rng.choice(frases, size=int(rng.integers(0, 3)), replace=False))
        for sessao in SESSOES_DE_TESTE:
            for frase in frases:
                reps = REP_POR_SESSAO
                if frase in perdidas:
                    reps = int(rng.integers(1, REP_POR_SESSAO + 1))
                for rep in range(reps):
                    z = rng.multivariate_normal([0, 0, 0], cov)
                    # coluna `gravacao`: o mesmo áudio nas três condições,
                    # porque as três o ouvem.
                    gravacao = "{}_s{}_{}_{}".format(pessoa, sessao, frase, rep)
                    # Perda assimétrica, a que a regra de faltantes existe para
                    # tratar. Perda simétrica (a gravação some das três ao
                    # mesmo tempo) não produz par incompleto. Na coleta real a
                    # perda é assimétrica: o áudio existe, o transcritor do
                    # genérico falha nele, e as outras duas condições continuam
                    # tendo aquela gravação.
                    perdida_em = None
                    if perda_assim and rng.random() < perda_assim:
                        perdida_em = "generico"
                    for k, (cond, prob) in enumerate(
                            (("personalizado", p_pers[i]),
                             ("entre_pessoas", p_entre[i]),
                             ("generico", base_g[i]))):
                        if cond == perdida_em:
                            continue
                        acerto = int(z[k] < norm.ppf(prob))
                        predito = frase if acerto else str(
                            rng.choice([f for f in frases if f != frase]))
                        linhas.append([pessoa, grupo, sessao, frase, cond,
                                       acerto, predito,
                                       (round(sti_frase[frase], 3)
                                        if frase in frases_com_indice else ""),
                                       gravacao])
    return linhas, verdade
