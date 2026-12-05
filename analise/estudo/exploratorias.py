"""Descrições e comparações exploratórias do campo 23 do pré-registro (dezenove itens). Nada aqui
tem valor p nem veredito; as sensibilidades da hipótese 1 (itens 2 a 7) ficam em
`sensibilidades_h1.py`.
"""
import csv
import json
import os
import re
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from .chaves import ACASO, CAUSAS_SEM_RESPOSTA_DO_GENERICO
from .leitura import (
    ARQUIVO_DA_AVALIACAO, GRUPO_CONFIRMATORIO, GRUPOS_VALIDOS, _e_gravacao, _ler_csv_opcional,
    _sha256_do_arquivo,
    acerto_do_completo_no_acertos_csv, acerto_do_generico_no_acertos_csv,
    empatadas_do_predito, hashes_das_entradas, ler_acerto, linhas_do_personalizado_da_1a)
from .h1a import participantes_no_grupo
from .h1b import (
    ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, PROCEDIMENTO_DOS_DOIS_METODOS, _descricao_dos_ganhos,
    _ganhos_contra, _ganhos_da_h1b, _medias_sem_cada_um, acerto_medio_por_gravacao,
    conferir_entre_pessoas_igualado, ganhos_da_tabela,
    tabela_contra_o_entre_pessoas, teste_da_h1b_dois_metodos)
from .h1 import (
    ARQUIVO_DA_ESCOLHA_FORCADA, ARQUIVO_DO_LARGE_V3, estimativa_com_95,
    ler_sistema_por_gravacao, tabela_contra_o_personalizado, uar_e_empates_por_participante)
from .h2 import indice_por_participante
from .sequencia_h1 import VERSOES_DA_1C


def entre_pessoas_completo_exploratorio(pessoas, linhas, chaves, diretorio):
    """Campo 23, item 8: o Personalizado contra o Entre-pessoas completo.

    Ganho médio e intervalo de 95 % com o maior dos dois erros-padrão (o da correção de Nadeau
    e Bengio e o do jackknife por participante), sem valor p e sem veredito.
    """
    K = int(chaves["h1b_igualado_sorteios"])
    base = {"nome": "Entre-pessoas completo (campo 23, item 8)",
            "papel": ("exploratório, sem valor p e sem veredito: Personalizado contra o "
                      "Entre-pessoas completo, treinado com todas as gravações de treino dos "
                      "outros participantes; ganho médio e intervalo de 95 % com o maior dos "
                      "dois erros-padrão"),
            "fonte": "pré-registro, campo 23, item 8",
            "procedimento": PROCEDIMENTO_DOS_DOIS_METODOS}
    try:
        linhas_p = linhas_do_personalizado_da_1a(linhas, pessoas, chaves)
        ref = acerto_do_completo_no_acertos_csv(linhas, set(pessoas))
        usados, _frases, ganhos = _ganhos_contra(linhas_p, ref, pessoas,
                                                 "Entre-pessoas completo do acertos.csv")
    except ValueError as erro:
        return dict(base, intervalo_95=None, motivo=str(erro))
    base.update(participantes_usados=usados, ganho_por_participante=ganhos,
                **_descricao_dos_ganhos(ganhos))
    try:
        brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO)
        if brutas is None:
            raise ValueError("sem o arquivo {}: sem as rodadas do jackknife".format(
                ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO))
        if len(usados) < 2:
            raise ValueError("menos de 2 participantes com ganho")
        linhas_ep = conferir_entre_pessoas_igualado(brutas, K)
        medias = _medias_sem_cada_um(linhas_p, linhas_ep, usados, "completo", K)
        teste = teste_da_h1b_dois_metodos(ganhos, medias)
    except (ValueError, RuntimeError) as erro:
        return dict(base, intervalo_95=None, motivo="intervalo não calculado: " + str(erro))
    if teste["status"] != "calculado":
        return dict(base, intervalo_95=None,
                    motivo="intervalo não calculado: " + teste["motivo"])
    return dict(base, intervalo_95=_intervalo_exploratorio(teste["intervalo_95"]),
                gl=teste["gl"],
                erro_padrao_nadeau_bengio=teste["nadeau_bengio"]["erro_padrao_corrigido"],
                erro_padrao_jackknife=teste["jackknife"]["erro_padrao"],
                erro_padrao_usado=teste["erro_padrao_usado"], motivo="")


def igualado_menos_generico(pessoas, linhas, chaves, diretorio):
    """Campo 23, item 1: por participante, a diferença entre o Entre-pessoas igualado e o
    Genérico.

    Nas gravações de teste da 1a, o acerto do igualado (média dos K sorteios da rodada
    principal) menos o do Genérico do acertos.csv, por frase e depois a média das frases. Só
    descrição: sem teste e sem p.
    """
    K = int(chaves["h1b_igualado_sorteios"])
    base = {"nome": "Entre-pessoas igualado menos Genérico",
            "papel": "descrição por participante, sem teste",
            "fonte": "pré-registro, campo 23, item 1"}
    try:
        brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO)
        if brutas is None:
            raise ValueError("sem {}".format(ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO))
        linhas_ep = conferir_entre_pessoas_igualado(brutas, K)
        do_igualado = acerto_medio_por_gravacao(linhas_ep, "igualado", "", K)
        com_igualado = {p for (p, _g) in do_igualado}
        linhas_p = [l for l in linhas_do_personalizado_da_1a(linhas, list(pessoas), chaves)
                    if l["pessoa"] in com_igualado]
        do_generico = acerto_do_generico_no_acertos_csv(linhas, set(pessoas))
        # o acerto do igualado entra no lugar do acerto do Personalizado
        usados, _fr, g = _ganhos_contra(linhas_p, do_generico, list(pessoas),
                                        "Genérico do acertos.csv",
                                        acerto_do_personalizado=do_igualado)
    except (ValueError, RuntimeError) as erro:
        return dict(base, executada=False, motivo=str(erro))
    return dict(base, executada=True, participantes=usados,
                diferenca_por_participante={p: float(g[p]) for p in usados},
                fora=sorted(set(pessoas) - set(usados)), motivo="")

ARQUIVO_DO_IGUALADO_CENTRADO = "entre_pessoas_igualado_centragem_por_falante.csv"

PAPEL_DA_CENTRAGEM_POR_FALANTE = (
    "exploratório, sem valor p e sem veredito: o ganho da 1b com o Entre-pessoas igualado "
    "refeito com as representações centradas por falante, ao lado do ganho da 1b "
    "principal nos mesmos participantes; descreve a sensibilidade do ganho a essa "
    "transformação, sem separar voz, aparelho e cômodo; não substitui o comparador "
    "registrado")


def _ganho_da_1b_num_arquivo(linhas_p, brutas, pessoas, K):
    """(usados, ganhos, linhas lidas) contra um arquivo no formato do
    `entre_pessoas_igualado.csv`.
    """
    linhas_ep = conferir_entre_pessoas_igualado(brutas, K)
    usados, _fr, g = _ganhos_da_h1b(linhas_p, linhas_ep, list(pessoas), "", K)
    return usados, g, linhas_ep


def centragem_por_falante_exploratoria(pessoas, linhas, chaves, diretorio):
    """Campo 23, item 9: o ganho da 1b com o igualado centrado por falante.

    Nos participantes com ganho nos dois arquivos (o principal e o centrado), sai, para cada
    versão, o ganho médio e o intervalo de 95 % da regra dos dois métodos (maior erro-padrão,
    jackknife com as rodadas sem k de cada arquivo), e, por participante, a diferença centrado −
    principal, com a média. Sem valor p: é descrição. Arquivo ausente ou recusado: "executada": False,
    com o motivo.
    """
    K = int(chaves["h1b_igualado_sorteios"])
    base = {"nome": "Centragem por falante (campo 23, item 9)",
            "papel": PAPEL_DA_CENTRAGEM_POR_FALANTE,
            "fonte": "pré-registro, campo 23, item 9",
            "arquivo": ARQUIVO_DO_IGUALADO_CENTRADO}
    try:
        brutas_c = _ler_csv_opcional(diretorio, ARQUIVO_DO_IGUALADO_CENTRADO)
        if brutas_c is None:
            raise ValueError("sem {}: a avaliação oficial não gravou o igualado "
                             "centrado".format(ARQUIVO_DO_IGUALADO_CENTRADO))
        brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO)
        if brutas is None:
            raise ValueError("sem {}".format(ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO))
        linhas_p = linhas_do_personalizado_da_1a(linhas, list(pessoas), chaves)
        u_p, g_p, ep_p = _ganho_da_1b_num_arquivo(linhas_p, brutas, pessoas, K)
        u_c, g_c, ep_c = _ganho_da_1b_num_arquivo(linhas_p, brutas_c, pessoas, K)
        comuns = sorted(set(u_p) & set(u_c))
        if not comuns:
            raise ValueError("nenhum participante com ganho nas duas versões")
        versoes = {}
        for nome, g, ep in (("principal", g_p, ep_p), ("centrado", g_c, ep_c)):
            gs = {p: float(g[p]) for p in comuns}
            bloco = {"ganho_medio": float(np.mean(list(gs.values()))),
                     "ganho_por_participante": gs, "intervalo_95": None}
            if len(comuns) >= 2:
                medias = _medias_sem_cada_um(linhas_p, ep, comuns, "igualado", K)
                t = teste_da_h1b_dois_metodos(gs, medias)
                if t.get("status") == "calculado":
                    bloco["intervalo_95"] = _intervalo_exploratorio(t["intervalo_95"])
                    bloco["erro_padrao_usado"] = t["erro_padrao_usado"]
                else:
                    bloco["motivo_sem_intervalo"] = t.get("motivo")
            else:
                bloco["motivo_sem_intervalo"] = "menos de 2 participantes"
            versoes[nome] = bloco
    except (ValueError, RuntimeError) as erro:
        return dict(base, executada=False, motivo=str(erro))
    dif = {p: versoes["centrado"]["ganho_por_participante"][p]
           - versoes["principal"]["ganho_por_participante"][p] for p in comuns}
    return dict(base, executada=True, n=len(comuns), participantes=comuns,
                fora_das_duas_versoes=sorted((set(u_p) | set(u_c)) - set(comuns)),
                principal=versoes["principal"], centrado=versoes["centrado"],
                diferenca_por_participante=dif,
                diferenca_media=float(np.mean(list(dif.values()))), motivo="")


def _intervalo_exploratorio(intervalo):
    """Um intervalo de 95 % com o maior dos dois erros-padrão, com rótulo de exploratório."""
    return {"nivel": intervalo["nivel"], "limites": list(intervalo["limites"]),
            "rotulo": ("intervalo exploratório de {:.0f}% (maior dos dois erros-padrão); "
                       "não decide".format(100 * intervalo["nivel"]))}

ARQUIVO_DO_SERVICO = "servico_por_participante.csv"

FORMATO_DO_CODIGO_DE_SERVICO = re.compile(r"^S[0-9]{1,3}$")

NAO_VERIFICAVEL_SEM_SERVICO = (
    "não verificável: sem a categoria pseudonimizada do serviço de cada participante "
    "({} ausente), a dependência entre participantes do mesmo serviço fica declarada "
    "e não pode ser verificada".format(ARQUIVO_DO_SERVICO))


def ler_servico_por_participante(diretorio):
    """({pessoa: código}, motivo). Arquivo ausente: (None, motivo).

    Código fora do formato pseudonimizado ("S" e 1 a 3 dígitos) recusa o arquivo inteiro, e o
    motivo não repete o valor que veio (pode ser um nome).
    """
    linhas = _ler_csv_opcional(diretorio, ARQUIVO_DO_SERVICO)
    if linhas is None:
        return None, NAO_VERIFICAVEL_SEM_SERVICO
    mapa = {}
    for i, l in enumerate(linhas, 2):
        pessoa = (l.get("pessoa") or "").strip()
        codigo = (l.get("servico") or "").strip()
        if not pessoa or "servico" not in l:
            raise ValueError("{}: linha {} sem as colunas 'pessoa' e 'servico'".format(
                ARQUIVO_DO_SERVICO, i))
        if codigo and not FORMATO_DO_CODIGO_DE_SERVICO.match(codigo):
            raise ValueError("{}: linha {} com serviço fora do código pseudonimizado "
                             "(S seguido de 1 a 3 dígitos); o valor não é mostrado"
                             .format(ARQUIVO_DO_SERVICO, i))
        if pessoa in mapa:
            raise ValueError("{}: {} aparece mais de uma vez".format(
                ARQUIVO_DO_SERVICO, pessoa))
        mapa[pessoa] = codigo or None
    return mapa, None


# Campo 23, item 14, local das sessões: o registro das sessões que a avaliação oficial grava
# (`src/registro_das_sessoes.py`), com o local de cada sessão lido do arquivo da pesquisadora.
ARQUIVO_DAS_SESSOES = "sessoes_por_participante.csv"
LOCAIS_DAS_SESSOES = ("casa", "consultorio")
LOCAL_QUE_MUDOU = "casa_e_consultorio"


def ler_local_por_participante(diretorio):
    """({pessoa: local}, motivo) do registro das sessões. O local do participante é o das
    sessões dele; quem fez sessões nos dois locais fica na categoria `LOCAL_QUE_MUDOU`; sessão
    sem local não conta. Arquivo ausente ou sem a coluna: (None, motivo). Valor fora da lista
    recusa o arquivo, sem repetir o valor (`SystemExit` com a mensagem: código 3)."""
    linhas = _ler_csv_opcional(diretorio, ARQUIVO_DAS_SESSOES)
    if linhas is None:
        return None, "não executada: sem {}".format(ARQUIVO_DAS_SESSOES)
    if linhas and "local" not in linhas[0]:
        return None, "não executada: {} sem a coluna local".format(ARQUIVO_DAS_SESSOES)
    locais = defaultdict(set)
    for i, l in enumerate(linhas, 2):
        local = (l.get("local") or "").strip()
        if local and local not in LOCAIS_DAS_SESSOES:
            # recusa de conteúdo: a linha de comando sai com código 3 e esta mensagem, sem
            # resultado (campo 20: "an input file that fails its checks")
            raise SystemExit("{}: linha {} com local fora da lista {}; o valor não é "
                             "mostrado".format(ARQUIVO_DAS_SESSOES, i, LOCAIS_DAS_SESSOES))
        if local:
            locais[(l.get("pessoa") or "").strip()].add(local)
    mapa = {p: (next(iter(v)) if len(v) == 1 else LOCAL_QUE_MUDOU)
            for p, v in locais.items() if p}
    if not mapa:
        return None, ("não executada: nenhuma sessão de {} traz o local (casa ou "
                      "consultório)".format(ARQUIVO_DAS_SESSOES))
    return mapa, None


def grupo_tipico_ao_lado(por_part, grupos, linhas, chaves):
    """Campo 23, item 10: em cada grupo, o ganho do Personalizado sobre o Genérico, a UAR dos dois
    sistemas e o índice de variabilidade, lado a lado, sem teste.

    Valem as regras de elegibilidade e de frase avaliável do grupo com AFI: entra quem passou em
    `elegiveis`, tem o mínimo de frases avaliáveis e resultado do Genérico.
    """
    def _resumo(valores):
        v = [float(x) for x in valores if x is not None and np.isfinite(x)]
        return {"n": len(v), "media": float(np.mean(v)) if v else None,
                "mediana": float(np.median(v)) if v else None}
    indice = indice_por_participante(linhas)
    dentro, fora = participantes_no_grupo(por_part, chaves["min_frases_no_grupo"])
    fora = {p: f["motivo"] for p, f in fora.items()}
    for p in dentro:
        if not np.isfinite(por_part[p]["ganho_contra_o_generico"]):
            fora[p] = "sem resultado do Genérico"
    saida = {"papel": "descrição, sem teste (campo 23, item 10)", "fora": fora,
             "fonte": "pré-registro, campo 23, item 10"}
    for g in GRUPOS_VALIDOS:
        dele = [p for p in dentro if grupos.get(p) == g and p not in fora]
        saida[g] = {
            "participantes": dele,
            "ganho_contra_o_generico": _resumo(
                [por_part[p]["ganho_contra_o_generico"] for p in dele]),
            "uar_personalizado": _resumo([por_part[p]["uar"]["personalizado"] for p in dele]),
            "uar_generico": _resumo([por_part[p]["uar"]["generico"] for p in dele]),
            "indice_de_variabilidade": _resumo([indice.get(p) for p in dele])}
    return saida


def resumo_do_empate(linhas, chaves):
    """A regra de empate e, por condição, quantas gravações empataram no topo.

    Só conta; não muda acerto nenhum. A taxa por condição é o peso que a regra tem em cada
    sistema.
    """
    por_condicao = {}
    for cond in ("personalizado", "entre_pessoas", "generico"):
        dela = [l for l in linhas if l["condicao"] == cond and _e_gravacao(l)]
        empatadas = [l for l in dela if empatadas_do_predito(l.get("predito"))]
        por_condicao[cond] = {
            "gravacoes": len(dela),
            "com_empate_no_topo": len(empatadas),
            "taxa_de_empate": (len(empatadas) / len(dela)) if dela else None,
            "com_a_frase_alvo_no_empate": sum(
                1 for l in empatadas
                if l["frase"] in empatadas_do_predito(l.get("predito"))),
        }
    return {"regra": chaves["empate"],
            "descricao": ("com t frases empatadas na maior nota, a gravação vale "
                          "1/t se a frase-alvo está entre elas e 0 se não está; "
                          "nas três condições e nas hipóteses 1a e 1c"),
            "por_condicao": por_condicao}


def matriz_de_confusao(linhas):
    """{condição: {frase pedida: {resposta: contagem}}}.

    Linha que não é gravação não entra. As gravações sem resposta do Genérico
    (`sem_saida` e `falha_tecnica`) vão para a coluna sem correspondência.
    """
    saida = {}
    for cond in ("personalizado", "entre_pessoas", "generico"):
        m = defaultdict(Counter)
        for l in linhas:
            if l["condicao"] != cond or not _e_gravacao(l):
                continue
            predito = l["predito"]
            if l.get("causa") in CAUSAS_SEM_RESPOSTA_DO_GENERICO:
                predito = "(sem saída)"
            empatadas = empatadas_do_predito(predito)
            if empatadas:
                for frase in empatadas:
                    m[l["frase"]][frase] += 1.0 / len(empatadas)
                continue
            m[l["frase"]][predito] += 1
        saida[cond] = {k: dict(v) for k, v in sorted(m.items())}
    return saida

# Campo 23, item 12: os grupos de frases são os quatro grupos de três do anexo da lista das doze
# frases (funções de Halliday, 1975: instrumental, regulatória, interacional e pessoal).
GRUPOS_DE_FRASES = {
    "instrumental": ("me_ajuda", "estou_com_dor", "preciso_descansar"),
    "regulatoria": ("nao_quero", "espera_um_pouco", "deixa_eu_fazer"),
    "interacional": ("vamos_conversar", "posso_ir_junto", "vem_aqui"),
    "pessoal": ("nao_estou_bem", "eu_nao_gosto", "eu_consigo"),
}


def _por_grupo_de_frases(acerto_por_frase):
    """{grupo: {"acerto", "frases"}}: a média, com peso igual, do acerto das frases do grupo
    presentes na condição; None se os rótulos não são os das doze frases registradas."""
    registradas = {f for fs in GRUPOS_DE_FRASES.values() for f in fs}
    if not set(acerto_por_frase) <= registradas:
        return None
    saida = {}
    for grupo, frases in GRUPOS_DE_FRASES.items():
        v = [acerto_por_frase[f] for f in frases if acerto_por_frase.get(f) is not None]
        saida[grupo] = {"acerto": float(np.mean(v)) if v else None, "frases": len(v)}
    return saida


def descricao_por_frase(matriz):
    """Campo 23, item 12 (descrição, sem teste): em cada condição, o acerto de cada frase e o de
    cada grupo de frases (`GRUPOS_DE_FRASES`, a média das frases do grupo, com peso igual), ao
    lado da matriz de confusão de cada sistema.
    """
    saida = {"papel": "exploratório, só descrição",
             "fonte": "pré-registro, campo 23, item 12",
             "por_grupo_de_frases": {
                 "executada": True,
                 "grupos": {g: list(fs) for g, fs in GRUPOS_DE_FRASES.items()},
                 "leitura": ("os quatro grupos de três do anexo da lista das doze frases; o "
                             "acerto do grupo é a média do acerto das frases dele, com peso "
                             "igual")}}
    fora = False
    for cond, m in matriz.items():
        total = {f: float(sum(linha.values())) for f, linha in m.items()}
        acerto = {f: (float(m[f].get(f, 0.0)) / total[f] if total[f] else None)
                  for f in sorted(m)}
        grupos = _por_grupo_de_frases(acerto)
        fora = fora or grupos is None
        saida[cond] = {"acerto_por_frase": acerto, "acerto_por_grupo_de_frases": grupos}
    if fora:
        saida["por_grupo_de_frases"] = {
            "executada": False,
            "motivo": ("não executada: os rótulos das frases não são os das doze frases "
                       "registradas (dado sintético)")}
    return saida

ARQUIVO_DO_PERSONALIZADO_SO_SESSAO_1 = "personalizado_so_sessao_1.csv"

COLUNAS_DO_PERSONALIZADO_SO_SESSAO_1 = ("pessoa", "frase", "sessao", "gravacao",
                                        "acerto", "configuracao",
                                        "gravacoes_de_treino")

PAPEL_DA_CURVA_DE_TREINO = (
    "exploratória (campo 23, item 11): Personalizado com as sessões 1 e 2 menos o "
    "Personalizado só com a sessão 1, nas mesmas gravações de teste; ganho médio e intervalo "
    "de 95 %, sem valor p")


def curva_de_treino_na_analise(fixas, linhas, chaves, diretorio):
    """O bloco `curva_de_treino` do JSON (campo 23, item 11)."""
    pessoas = list(fixas.get("participantes_usados") or [])
    base = {"papel": PAPEL_DA_CURVA_DE_TREINO}
    brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_PERSONALIZADO_SO_SESSAO_1)
    if brutas is None:
        return dict(base, executada=False,
                    motivo="sem o arquivo {}: a avaliação não treinou o Personalizado "
                           "só com a sessão 1".format(ARQUIVO_DO_PERSONALIZADO_SO_SESSAO_1))
    if brutas and any(c not in brutas[0] for c in COLUNAS_DO_PERSONALIZADO_SO_SESSAO_1):
        return dict(base, executada=False, motivo="{} sem as colunas {}".format(
            ARQUIVO_DO_PERSONALIZADO_SO_SESSAO_1,
            list(COLUNAS_DO_PERSONALIZADO_SO_SESSAO_1)))
    so_1 = {}
    for i, l in enumerate(brutas, 2):
        try:
            so_1[(l["pessoa"], l["gravacao"])] = (l["frase"], ler_acerto(l["acerto"]))
        except ValueError as e:
            return dict(base, executada=False, motivo="linha {} de {}: {}".format(
                i, ARQUIVO_DO_PERSONALIZADO_SO_SESSAO_1, e))
    com = sorted({p for (p, _g) in so_1} & set(pessoas))
    fora = {p: "sem o Personalizado só com a sessão 1" for p in pessoas if p not in com}
    try:
        linhas_p = linhas_do_personalizado_da_1a(linhas, set(com), chaves)
        usados, frases, D = tabela_contra_o_entre_pessoas(
            linhas_p, so_1, com, "Personalizado só com a sessão 1")
    except ValueError as e:
        return dict(base, executada=False, motivo=str(e))
    ganhos = ganhos_da_tabela(usados, D)
    saida = dict(base, executada=True, participantes=usados, n=len(usados),
                 fora=fora, ganho_por_participante=ganhos,
                 **_descricao_dos_ganhos(ganhos))
    v = np.array(list(ganhos.values()), dtype=float)
    if len(v) >= 2 and np.std(v, ddof=1) > 0:
        ep = float(np.std(v, ddof=1) / np.sqrt(len(v)))
        q = float(stats.t.ppf(0.975, len(v) - 1))
        saida["intervalo_95"] = [float(v.mean() - q * ep), float(v.mean() + q * ep)]
    else:
        saida["intervalo_95"] = None
        saida["motivo_sem_intervalo"] = "menos de dois ganhos ou variância nula"
    return saida

ARQUIVO_DA_INTELIGIBILIDADE = "inteligibilidade_no_treino.csv"

# Escala de Inteligibilidade em Contexto (campo 16; campo 23, item 19; Protocolo, seção 11):
# código do participante e média da ICS, sem nome e sem as respostas dos itens.
ARQUIVO_DA_ICS = "ics.csv"
COLUNAS_DA_ICS = ("pessoa", "ics_media")
# Protocolo, seção 11: limites tanh(z ± 1,96 × erro padrão).
QUANTIL_DO_IC_DA_ICS = 1.96
# Abaixo disto de distância de 1, |r_s| é tratado como 1 (erro de arredondamento do Pearson
# dos postos).
TOLERANCIA_DE_R_UM = 1e-12

LEITURA_DO_GANHO_PG = (
    "relação esperada em parte por construção: o ganho é medido contra o próprio Whisper, o "
    "mesmo transcritor da medida (campo 23, item 13)")


def _valor_por_pessoa(linhas, coluna):
    """{pessoa: float} das linhas com a coluna numérica; as demais ficam de fora."""
    saida = {}
    for l in linhas or []:
        try:
            v = float(l.get(coluna))
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            saida[l["pessoa"]] = v
    return saida


def _spearman_sem_p(pares):
    """Os pares e o rho de Spearman, sem valor p (campo 23: nenhuma análise tem valor p)."""
    x = [a for _, a, _ in pares]
    y = [b for _, _, b in pares]
    definido = len(pares) >= 2 and len(set(x)) >= 2 and len(set(y)) >= 2
    bloco = {"n": len(pares),
             "pares": [{"pessoa": p, "medida": a, "ganho": b} for p, a, b in sorted(pares)],
             "rho": float(stats.spearmanr(x, y).statistic) if definido else None}
    if not definido:
        bloco["motivo"] = "rho indefinido: menos de dois pares ou sem variação"
    return bloco


def procedencia_da_inteligibilidade(diretorio):
    """Confere o CSV da medida contra o sha256 declarado no `avaliacao.json`.

    A análise não recusa a medida exploratória por isso: rebaixa a origem a "não verificada" com
    o motivo, e a divergência fica visível no JSON.
    """
    caminho_csv = os.path.join(diretorio, ARQUIVO_DA_INTELIGIBILIDADE)
    caminho_av = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    if not os.path.exists(caminho_av):
        return {"verificada": False,
                "motivo": "{} ausente: origem não verificada".format(
                    ARQUIVO_DA_AVALIACAO)}
    try:
        with open(caminho_av, encoding="utf-8") as f:
            declarado = (json.load(f).get("metadados") or {}).get(
                "inteligibilidade_no_treino") or {}
    except (OSError, ValueError, AttributeError):
        return {"verificada": False,
                "motivo": "{} ilegível: origem não verificada".format(
                    ARQUIVO_DA_AVALIACAO)}
    esperado = declarado.get("sha256") if isinstance(declarado, dict) else None
    if not esperado:
        return {"verificada": False,
                "motivo": "{} sem sha256 da medida: origem não verificada".format(
                    ARQUIVO_DA_AVALIACAO)}
    obtido = _sha256_do_arquivo(caminho_csv)
    if obtido != esperado:
        return {"verificada": False, "sha256_declarado": esperado,
                "sha256_lido": obtido,
                "motivo": "sha256 do CSV difere do declarado em {}: origem não "
                          "verificada".format(ARQUIVO_DA_AVALIACAO)}
    return {"verificada": True, "sha256": obtido}


def inteligibilidade_e_ganho(diretorio, por_part, pessoas, grupos):
    """Campo 23, item 13: entre participantes, a taxa de erro de palavras do Genérico no treino e
    o ganho do Personalizado sobre o Genérico no teste, com o rho de Spearman e sem valor p.

    Lê `inteligibilidade_no_treino.csv` ao lado do `acertos.csv`. Quem fica sem medida ou sem
    ganho sai com o motivo.
    """
    medida_bruta = _ler_csv_opcional(diretorio, ARQUIVO_DA_INTELIGIBILIDADE)
    papel = ("exploratória (campo 23, item 13): gráfico de dispersão e correlação de Spearman, "
             "sem valor p; medida no treino (sessões 1 e 2), ganho no teste (sessões 5 e 6)")
    if medida_bruta is None:
        return {"papel": papel, "disponivel": False,
                "motivo": "{} ausente: medida de inteligibilidade não fornecida"
                          .format(ARQUIVO_DA_INTELIGIBILIDADE)}
    # campo 16: a taxa somada por participante (erros sobre o total de palavras); arquivo de
    # antes do pré-registro, sem a coluna, para em vez de usar a média
    if medida_bruta and "taxa_de_erro_somada" not in medida_bruta[0]:
        raise SystemExit(
            "{}: falta a coluna taxa_de_erro_somada (campo 16: erros somados por "
            "participante); a média por gravação não é a medida registrada."
            .format(ARQUIVO_DA_INTELIGIBILIDADE))
    medida = _valor_por_pessoa(medida_bruta, "taxa_de_erro_somada")
    sem_medida = {l["pessoa"]: (l.get("motivo") or "sem taxa de erro")
                  for l in medida_bruta if l["pessoa"] not in medida}
    saida = {"papel": papel, "disponivel": True,
             "fonte": "pré-registro, campo 23, item 13",
             "sentido_da_medida": "maior taxa = menos inteligível para o Whisper",
             "procedencia": procedencia_da_inteligibilidade(diretorio),
             "leitura": LEITURA_DO_GANHO_PG,
             "sem_medida": {p: sem_medida[p] for p in sorted(sem_medida)},
             "entradas": hashes_das_entradas(diretorio, [ARQUIVO_DA_INTELIGIBILIDADE]),
             "por_grupo": {}}
    for grupo in sorted({grupos.get(p) for p in pessoas}, key=str):
        pares, fora = [], {}
        for p in (q for q in pessoas if grupos.get(q) == grupo):
            g = (por_part.get(p) or {}).get("ganho_contra_o_generico")
            if p not in medida:
                fora[p] = "sem a medida"
            elif g is None or not np.isfinite(g):
                fora[p] = "sem o ganho contra o Genérico"
            else:
                pares.append((p, medida[p], float(g)))
        saida["por_grupo"][str(grupo)] = dict(_spearman_sem_p(pares), fora=fora)
    return saida


def ler_ics(diretorio):
    """{pessoa: média da ICS, ou None com a média vazia} de `ics.csv`, ou None sem o arquivo.

    O arquivo tem só as colunas `pessoa` e `ics_media` (Protocolo, seção 11: sem nome e sem as
    respostas dos itens). A média vem pronta: a dos sete itens, ou a dos outros seis com um
    item sem resposta; com dois ou mais sem resposta, `ics_media` fica vazia (campo 23, item
    19). Outra coluna, código vazio ou repetido, ou média fora de 1 a 5 para a análise, e a
    mensagem não mostra o valor.
    """
    caminho = os.path.join(diretorio, ARQUIVO_DA_ICS)
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        colunas = list(leitor.fieldnames or [])
        brutas = list(leitor)
    if sorted(colunas) != sorted(COLUNAS_DA_ICS):
        raise SystemExit(
            "{}: as colunas têm de ser só {} (Protocolo, seção 11: código e média, sem nome e "
            "sem as respostas dos itens); vieram {} coluna(s), e a análise para.".format(
                ARQUIVO_DA_ICS, ", ".join(COLUNAS_DA_ICS), len(colunas)))
    saida = {}
    for i, l in enumerate(brutas, 2):
        pessoa = (l.get("pessoa") or "").strip()
        if not pessoa:
            raise SystemExit("{}: linha {} sem o código do participante.".format(
                ARQUIVO_DA_ICS, i))
        if pessoa in saida:
            raise SystemExit("{}: linha {} repete um participante.".format(ARQUIVO_DA_ICS, i))
        bruto = (l.get("ics_media") or "").strip()
        if not bruto:
            saida[pessoa] = None
            continue
        try:
            valor = float(bruto)
        except ValueError:
            valor = float("nan")
        if not (np.isfinite(valor) and 1.0 <= valor <= 5.0):
            raise SystemExit("{}: linha {}: a média da ICS tem de ser um número de 1 a 5, ou "
                             "vazia com dois ou mais itens sem resposta.".format(
                                 ARQUIVO_DA_ICS, i))
        saida[pessoa] = valor
    return saida


def spearman_com_ic_de_bonett_wright(x, y, quantil=QUANTIL_DO_IC_DA_ICS):
    """r_s de Spearman com postos médios nos empates e o intervalo de Bonett e Wright (2000).

    Protocolo, seção 11: r_s é a correlação de Pearson dos postos; z = artanh(r_s), erro padrão
    √((1 + r_s²/2)/(n − 3)), limites tanh(z ∓ 1,96 × erro padrão); com n de três ou menos, o
    coeficiente sai sem intervalo. Sem valor p.

    Casos que o texto não cobre, tratados pela leitura conservadora e declarados no `motivo`:
    com menos de dois pares, ou sem variação numa das medidas, o coeficiente é indefinido e sai
    None; com |r_s| = 1 (a menos de `TOLERANCIA_DE_R_UM`), artanh(r_s) é infinito, a fórmula não
    dá intervalo, e o coeficiente sai sem intervalo.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = int(len(x))
    base = {"n": n, "coeficiente": None, "intervalo_95": None}
    if n < 2:
        return dict(base, motivo="coeficiente indefinido: menos de dois participantes")
    rx, ry = stats.rankdata(x, method="average"), stats.rankdata(y, method="average")
    if np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return dict(base, motivo="coeficiente indefinido: uma das medidas não varia entre os "
                                 "participantes")
    r = float(np.corrcoef(rx, ry)[0, 1])
    if abs(abs(r) - 1.0) <= TOLERANCIA_DE_R_UM:
        r = float(np.sign(r))
    r = float(np.clip(r, -1.0, 1.0))
    if n <= 3:
        return dict(base, coeficiente=r,
                    motivo="n de três ou menos: coeficiente sem intervalo (Protocolo, seção 11)")
    if abs(r) == 1.0:
        return dict(base, coeficiente=r,
                    motivo=("|r_s| = 1: artanh(r_s) é infinito e a fórmula da seção 11 do "
                            "Protocolo não dá intervalo; coeficiente sem intervalo (leitura "
                            "conservadora, a confirmar pelo autor)"))
    z = float(np.arctanh(r))
    ep = float(np.sqrt((1.0 + r * r / 2.0) / (n - 3)))
    return dict(base, coeficiente=r,
                intervalo_95=[float(np.tanh(z - quantil * ep)), float(np.tanh(z + quantil * ep))],
                motivo="")


MEDIDAS_DO_ITEM_19 = (
    # (chave, descrição, direção esperada registrada no campo 23, item 19)
    ("a_uar_do_generico", "UAR do Genérico, como na análise principal", "positiva"),
    ("b_ganho_do_personalizado_sobre_o_generico",
     "ganho do Personalizado sobre o Genérico, como na hipótese 1a", "negativa"),
    ("c_uar_do_personalizado", "UAR do Personalizado, como na análise principal", None),
)


def ics_e_acerto(diretorio, por_part, h1a):
    """Campo 23, item 19: Spearman, com postos médios nos empates, entre a média da ICS e (a) a
    UAR do Genérico, (b) o ganho do Personalizado sobre o Genérico, como na 1a, e (c) a UAR do
    Personalizado, as três como na análise principal (mesmas gravações e frases avaliáveis).

    Entram os elegíveis para a hipótese 1 (os usados na 1a, do grupo com AFI) com média da ICS.
    Sai só o agregado: coeficiente, intervalo de 95 % (Bonett e Wright, 2000; Protocolo, seção
    11) e n, sem valor p e sem valor por participante. Sem `ics.csv`, o item sai não executado,
    com o motivo.
    """
    base = {"papel": ("exploratória (campo 23, item 19): correlação de Spearman sem valor p, "
                      "só agregado (coeficiente, intervalo de 95 % e n)"),
            "fonte": "pré-registro, campo 23, item 19; Protocolo, seção 11"}
    ics = ler_ics(diretorio)
    if ics is None:
        return dict(base, executado=False,
                    motivo="não executado: sem {}".format(ARQUIVO_DA_ICS))
    elegiveis = list(h1a.get("participantes_usados") or [])
    ganhos = h1a.get("ganho_por_participante") or {}
    sem_media = sum(1 for p in elegiveis if p in ics and ics[p] is None)
    fora_do_arquivo = sum(1 for p in elegiveis if p not in ics)
    medidas = {}
    for p in elegiveis:
        if ics.get(p) is None:
            continue
        uar = (por_part.get(p) or {}).get("uar") or {}
        medidas[p] = {"a_uar_do_generico": uar.get("generico"),
                      "b_ganho_do_personalizado_sobre_o_generico": ganhos.get(p),
                      "c_uar_do_personalizado": uar.get("personalizado")}
    correlacoes = {}
    for chave, descricao, direcao in MEDIDAS_DO_ITEM_19:
        com = sorted(p for p in medidas
                     if medidas[p][chave] is not None and np.isfinite(medidas[p][chave]))
        r = spearman_com_ic_de_bonett_wright([ics[p] for p in com],
                                             [medidas[p][chave] for p in com])
        correlacoes[chave] = dict(
            r, medida=descricao, sem_a_medida=len(medidas) - len(com),
            direcao_esperada=direcao or "não registrada")
    return dict(
        base, executado=True,
        participantes=("elegíveis para a hipótese 1 (os usados na 1a, grupo com AFI) com média "
                       "da ICS"),
        elegiveis_da_h1=len(elegiveis),
        fora_sem_media_da_ics={
            "media_vazia": sem_media, "fora_do_arquivo": fora_do_arquivo,
            "total": sem_media + fora_do_arquivo,
            "regra": ("média dos sete itens; com um sem resposta, a dos outros seis; com dois "
                      "ou mais, o participante sai deste item (média vazia no {})".format(
                          ARQUIVO_DA_ICS))},
        metodo={"coeficiente": "Pearson dos postos, postos médios nos empates",
                "intervalo": ("Bonett e Wright (2000): z = artanh(r_s), erro padrão "
                              "√((1 + r_s²/2)/(n − 3)), limites tanh(z ∓ {} × erro "
                              "padrão)".format(str(QUANTIL_DO_IC_DA_ICS).replace(".", ","))),
                "sem_intervalo": "n de três ou menos (Protocolo, seção 11); |r_s| = 1",
                "valor_p": "nenhum (campo 23)"},
        entradas=hashes_das_entradas(diretorio, [ARQUIVO_DA_ICS]),
        correlacoes=correlacoes)


def escala_de_inteligibilidade_em_contexto(diretorio, pessoas, grupos):
    """Campo 16: a Escala de Inteligibilidade em Contexto só caracteriza a amostra e sai em
    agregado, por grupo (número de participantes e média), sem valor por participante. Média
    vazia no `ics.csv` (dois ou mais itens sem resposta) não entra.
    """
    base = {"papel": "caracterização da amostra, só em agregado (campo 16)",
            "fonte": "pré-registro, campo 16"}
    lidas = ler_ics(diretorio)
    if lidas is None:
        return dict(base, disponivel=False,
                    motivo="{} ausente".format(ARQUIVO_DA_ICS))
    escala = {p: v for p, v in lidas.items() if v is not None}
    # campo 16: só os responsáveis do grupo com AFI respondem a escala
    v = [escala[p] for p in pessoas if grupos.get(p) == GRUPO_CONFIRMATORIO and p in escala]
    fora = sorted(p for p in escala if p in pessoas and grupos.get(p) != GRUPO_CONFIRMATORIO)
    return dict(base, disponivel=True,
                por_grupo={GRUPO_CONFIRMATORIO: {"n": len(v),
                                                 "media": float(np.mean(v)) if v else None}},
                fora_do_grupo_com_afi=len(fora))


def figura_inteligibilidade_e_ganho(bloco, caminho, sistemas=None):
    """Item 13: dispersão da taxa de erro do Genérico no treino contra o ganho sobre o Genérico,
    um ponto por participante, marcador pelo grupo e cor pelo sistema do aparelho.
    """
    if not bloco.get("disponivel"):
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, eixo = plt.subplots(1, 1, figsize=(6, 4))
    for grupo, marca in zip(sorted(bloco["por_grupo"]), "os^D"):
        b = bloco["por_grupo"][grupo]
        if sistemas is None:
            eixo.scatter([q["medida"] for q in b["pares"]], [q["ganho"] for q in b["pares"]],
                         marker=marca, label="{} (n = {})".format(grupo, b["n"]))
            continue
        _pontos_por_sistema(eixo, b["pares"], "ganho", marca, grupo, sistemas)
    eixo.axhline(0, linewidth=0.8, color="0.5")
    eixo.set_xlabel("taxa de erro de palavras do Genérico no treino (sessões 1 e 2)")
    eixo.set_ylabel("ganho sobre o Genérico no teste")
    eixo.legend(fontsize=8)
    fig.suptitle("Exploratória (campo 23, item 13)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)
    plt.close(fig)
    return caminho


# Campo 23, item 1, e itens 15 a 18: os sistemas comparados por gravação de teste, cada um no
# seu arquivo (contrato de `ler_sistema_por_gravacao`).
ARQUIVOS_DOS_ITENS_15_A_18 = {
    "15": ("generico_com_frases_como_contexto.csv",
           "Whisper com as doze frases como texto inicial do decodificador"),
    "16": ("escolha_forcada_calibrada_no_participante.csv",
           "escolha forçada calibrada no participante (RL sobre as 12 médias por token)"),
    "17": ("molde_dtw.csv", "molde por alinhamento temporal dinâmico sobre MFCC"),
    "18": ("transcricao_livre_no_executor_da_escolha_forcada.csv",
           "transcrição livre no executor da escolha forçada, sem detector"),
}

ARQUIVO_DA_SELECAO_POR_PARTICIPANTE = "selecao_por_participante.csv"

# Item 1: a contagem de participantes com UAR de 95 % ou mais em cada sistema.
UAR_ALTA = 0.95

TOLERANCIA_DA_UAR_ALTA = 1e-12


def comparacoes_15_a_18(linhas, diretorio, pessoas, chaves):
    """Campo 23, itens 15 a 18: cada sistema contra o Personalizado nas mesmas gravações de
    teste, com ganho médio e intervalo de 95 %, sem valor p; por participante, a UAR do sistema
    nessas gravações e os empates no topo (campo 16).
    """
    lp = linhas_do_personalizado_da_1a(linhas, list(pessoas), chaves)
    saida = {"papel": "exploratório: ganho médio e intervalo de 95 %, sem valor p e sem "
                      "veredito",
             "fonte": "pré-registro, campo 23, itens 15 a 18"}
    for item, (arquivo, nome) in ARQUIVOS_DOS_ITENS_15_A_18.items():
        try:
            ls = ler_sistema_por_gravacao(diretorio, arquivo)
            if ls is None:
                saida[item] = {"nome": nome, "executada": False,
                               "motivo": "não executada: sem {}".format(arquivo)}
                continue
            usados, _f, D, fora = tabela_contra_o_personalizado(lp, ls, set(pessoas), nome)
        except ValueError as e:
            saida[item] = {"nome": nome, "executada": False, "motivo": str(e)}
            continue
        saida[item] = dict(estimativa_com_95(ganhos_da_tabela(usados, D)), nome=nome,
                           executada=True, fora_e_por_que=fora,
                           uar_e_empates=uar_e_empates_por_participante(lp, ls, set(usados)))
    return saida


def _uar_de(acertos, frase_de):
    """UAR (média, entre as frases, do acerto médio em cada frase) de {gravação: acerto}."""
    por_frase = defaultdict(list)
    for g, a in acertos.items():
        por_frase[frase_de[g]].append(a)
    return float(np.mean([np.mean(v) for v in por_frase.values()])) if por_frase else None


def _celula_de_uar(acertos, frase_de, gravacoes):
    dela = {g: acertos[g] for g in gravacoes if g in acertos}
    return {"uar": _uar_de(dela, frase_de), "n": len(dela)}


def _acertos_dos_sistemas(linhas, diretorio, pessoas, chaves):
    """({sistema: {(pessoa, gravação): acerto}}, {sistema: motivo}, {sistema: gravações com
    falha do programa}) dos sistemas do item 1. No acertos.csv, a falha é a causa
    `falha_tecnica`; nos arquivos por gravação, a coluna `falha`.
    """
    sistemas, motivos, falhas = {}, {}, defaultdict(set)
    pess = set(pessoas)
    for nome, condicao in (("personalizado", "personalizado"), ("generico", "generico"),
                           ("entre_pessoas_completo", "entre_pessoas")):
        dele = [l for l in linhas
                if l["condicao"] == condicao and l["pessoa"] in pess and _e_gravacao(l)]
        sistemas[nome] = {(l["pessoa"], l["gravacao"]): ler_acerto(l["acerto"]) for l in dele}
        falhas[nome] = {(l["pessoa"], l["gravacao"]) for l in dele
                        if l.get("causa") == "falha_tecnica"}
    K = int(chaves["h1b_igualado_sorteios"])
    try:
        brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO)
        if brutas is None:
            raise ValueError("sem {}".format(ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO))
        igualado = acerto_medio_por_gravacao(conferir_entre_pessoas_igualado(brutas, K),
                                             "igualado", "", K)
        sistemas["entre_pessoas_igualado"] = {c: a for c, (_f, a) in igualado.items()}
    except (ValueError, RuntimeError) as e:
        motivos["entre_pessoas_igualado"] = str(e)
    arquivos = [("generico_large_v3", ARQUIVO_DO_LARGE_V3, "")]
    arquivos += [("escolha_forcada_" + v, ARQUIVO_DA_ESCOLHA_FORCADA, v) for v in VERSOES_DA_1C]
    arquivos += [("item_" + item, arquivo, "")
                 for item, (arquivo, _n) in ARQUIVOS_DOS_ITENS_15_A_18.items()]
    lidos = {}
    for nome, arquivo, versao in arquivos:
        try:
            if arquivo not in lidos:
                lidos[arquivo] = ler_sistema_por_gravacao(diretorio, arquivo)
            ls = lidos[arquivo]
        except ValueError as e:
            motivos[nome] = str(e)
            continue
        if ls is None:
            motivos[nome] = "sem {}".format(arquivo)
            continue
        dele = [l for l in ls if l["versao"] == versao and l["pessoa"] in pess]
        sistemas[nome] = {(l["pessoa"], l["gravacao"]): l["acerto"] for l in dele}
        falhas[nome] = {(l["pessoa"], l["gravacao"]) for l in dele if l["falha"]}
    return sistemas, motivos, falhas


def _fora_da_uar(nome, chaves_da_1a, acertos, falhas):
    """O motivo de o participante ficar sem a UAR do sistema no item 1, ou "" quando fica.

    Campo 22: falha do programa em todas as gravações de teste indica defeito na entrada, não
    desempenho; o sistema fica indisponível para o participante, com o motivo, e as falhas não
    entram como erro. Vale para cada sistema da tabela, como nas comparações (large-v3, itens
    15 a 18) e na 1c.
    """
    com = [c for c in chaves_da_1a if c in acertos]
    if not com:
        return ("sem resultado do sistema nas gravações da 1a do participante"
                + ("; o Genérico fica indisponível para ele (campo 22)"
                   if nome == "generico" else ""))
    if all(c in falhas for c in com):
        return ("falha do programa em todas as {} gravações de teste ({}): defeito na "
                "entrada, não desempenho; sistema indisponível para o participante, fora "
                "desta UAR (campo 22)".format(len(com), nome))
    return ""


def acerto_absoluto(linhas, diretorio, pessoas, grupos, chaves, igualado_menos_generico_bloco):
    """Campo 23, item 1 (descrição, sem teste): a UAR de cada participante em cada sistema, com o
    acaso (1/12) ao lado, no total, por sessão de teste e nos dois subconjuntos de frases (as
    oito do bloco de consistência e as outras quatro); por participante, o Entre-pessoas
    igualado menos o Genérico; e, por grupo, o número de participantes com UAR de 95 % ou mais
    em cada sistema.

    As gravações são as do Personalizado na 1a (frases avaliáveis, sem as marcadas ausentes); em
    cada sistema entram as que têm resultado nele. Quem não tem resultado num sistema, ou tem
    falha do programa em todas as gravações dele, fica sem a UAR daquele sistema e entra em
    `fora_da_uar` com o motivo (campo 22). Frase praticada é a que tem índice (STI) no
    participante, isto é, a do bloco de consistência.
    """
    lp = linhas_do_personalizado_da_1a(linhas, list(pessoas), chaves)
    frase_de = {(l["pessoa"], l["gravacao"]): l["frase"] for l in lp}
    sessao_de = {(l["pessoa"], l["gravacao"]): str(l["sessao"]) for l in lp}
    sistemas, motivos, falhas = _acertos_dos_sistemas(linhas, diretorio, pessoas, chaves)
    praticadas = defaultdict(set)
    for l in linhas:
        if l.get("sti") is not None and np.isfinite(l["sti"]):
            praticadas[l["pessoa"]].add(l["frase"])
    por_participante = {}
    fora = defaultdict(dict)
    for p in sorted(pessoas):
        dele = [c for c in frase_de if c[0] == p]
        sessoes = sorted({sessao_de[c] for c in dele}, key=lambda x: (len(x), x))
        linha = {"grupo": grupos.get(p),
                 "frases_praticadas": sorted({frase_de[c] for c in dele
                                              if frase_de[c] in praticadas[p]}),
                 "uar": {}}
        for nome, acertos in sistemas.items():
            if not dele:
                continue
            motivo = _fora_da_uar(nome, dele, acertos, falhas[nome])
            if motivo:
                fora[nome][p] = motivo
                continue
            total = _celula_de_uar(acertos, frase_de, dele)
            linha["uar"][nome] = dict(
                total,
                por_sessao={s: _celula_de_uar(acertos, frase_de,
                                              [c for c in dele if sessao_de[c] == s])
                            for s in sessoes},
                por_subconjunto={
                    "praticadas": _celula_de_uar(
                        acertos, frase_de, [c for c in dele if frase_de[c] in praticadas[p]]),
                    "nao_praticadas": _celula_de_uar(
                        acertos, frase_de,
                        [c for c in dele if frase_de[c] not in praticadas[p]])})
        por_participante[p] = linha
    uar_alta = {}
    for grupo in sorted({grupos.get(p) for p in pessoas}, key=str):
        do_grupo = [p for p in sorted(pessoas) if grupos.get(p) == grupo]
        uar_alta[str(grupo)] = {}
        for nome in sistemas:
            com = [p for p in do_grupo
                   if por_participante[p]["uar"].get(nome, {}).get("uar") is not None]
            altos = [p for p in com if por_participante[p]["uar"][nome]["uar"]
                     >= UAR_ALTA - TOLERANCIA_DA_UAR_ALTA]
            uar_alta[str(grupo)][nome] = {"com_uar": len(com), "com_uar_de_95_ou_mais":
                                          len(altos), "participantes": altos,
                                          "fora_da_uar": sum(1 for p in do_grupo
                                                             if p in fora[nome])}
    return {"papel": "descrição, sem teste e sem veredito",
            "fonte": "pré-registro, campo 23, item 1",
            "acaso": ACASO,
            "sistemas": sorted(sistemas),
            "sistemas_sem_resultado": motivos,
            "criterio_de_praticada": ("frase com índice (STI) no participante, isto é, frase "
                                      "do bloco de consistência"),
            "por_participante": por_participante,
            "fora_da_uar": {nome: {"quantos": len(fora[nome]), "motivo_por_participante":
                                   dict(sorted(fora[nome].items()))}
                            for nome in sorted(sistemas) if fora[nome]},
            "igualado_menos_generico": igualado_menos_generico_bloco,
            "uar_de_95_ou_mais": {"limiar": UAR_ALTA, "por_grupo": uar_alta}}


def configuracao_padrao_por_grupo(diretorio, grupos):
    """Campo 15: a fração de participantes que recebem a configuração padrão, por grupo, da
    coluna `usa_configuracao_padrao` de `selecao_por_participante.csv`. Participante sem linha
    no arquivo, ou com a coluna vazia, é listado à parte e não entra na fração.
    """
    selecao = _ler_csv_opcional(diretorio, ARQUIVO_DA_SELECAO_POR_PARTICIPANTE)
    if selecao is None:
        return {"executada": False, "motivo": "não calculada: sem {}".format(
            ARQUIVO_DA_SELECAO_POR_PARTICIPANTE), "fonte": "pré-registro, campo 15"}
    marca = {l["pessoa"]: str(l.get("usa_configuracao_padrao") or "").strip()
             for l in selecao}
    por_grupo = {}
    for grupo in sorted(set(grupos.values())):
        dele = sorted(p for p, g in grupos.items() if g == grupo)
        com = [p for p in dele if marca.get(p) in ("0", "1")]
        padrao = [p for p in com if marca[p] == "1"]
        por_grupo[grupo] = {"participantes": len(dele), "com_registro": len(com),
                            "com_a_configuracao_padrao": padrao,
                            "fracao": len(padrao) / len(com) if com else None,
                            "sem_registro": [p for p in dele if p not in com]}
    return {"executada": True, "por_grupo": por_grupo, "papel": "descritivo",
            "fonte": "pré-registro, campo 15"}



ARQUIVO_DO_SISTEMA_DO_APARELHO = "sistema_do_aparelho_por_gravacao.csv"

SISTEMAS_POR_GRAVACAO = ("ios", "android", "indeterminado")

CORES_DO_SISTEMA = {"ios": "C0", "android": "C2", "misto": "C1",
                    "indeterminado": "0.55"}

ORDEM_DOS_SISTEMAS = ("ios", "android", "misto", "indeterminado")

LIMITACOES_DO_SISTEMA = (
    "a classe vem da resposta livre da família à pergunta sobre o aparelho; "
    "quando ela não nomeia sistema nem marca reconhecida, vem da identificação "
    "do navegador, que distingue iOS de Android, mas não o modelo nem a versão "
    "do sistema (o Chrome do Android manda uma versão fixa)",
    "o Safari do iPad se apresenta por padrão como computador Mac: um iPad "
    "assim fica 'indeterminado', não 'ios' (comportamento do navegador, não "
    "medido neste projeto)",
    "sistema e aparelho variam junto com a família, o cômodo e a pessoa: "
    "diferença de ganho entre sistemas não isola o efeito do aparelho")

DISCORDANCIAS_ACEITAS = ("", "sim", "nao")


def ler_sistema_do_aparelho(diretorio):
    """(linhas, motivo): linhas do CSV do sistema do aparelho, conferidas, ou None com o
    motivo.
    """
    linhas = _ler_csv_opcional(diretorio, ARQUIVO_DO_SISTEMA_DO_APARELHO)
    if linhas is None:
        return None, ("{} ausente: o sistema do aparelho não chegou à "
                      "analise".format(ARQUIVO_DO_SISTEMA_DO_APARELHO))
    for i, l in enumerate(linhas, 2):
        if l.get("pessoa") in (None, "") or l.get("sistema") is None:
            return None, ("{} sem as colunas 'pessoa' e 'sistema' (linha {})"
                          .format(ARQUIVO_DO_SISTEMA_DO_APARELHO, i))
        if l["sistema"] not in SISTEMAS_POR_GRAVACAO:
            return None, ("{}, linha {}: sistema {!r} fora de {}".format(
                ARQUIVO_DO_SISTEMA_DO_APARELHO, i, l["sistema"],
                "/".join(SISTEMAS_POR_GRAVACAO)))
        if (l.get("discordancia") or "") not in DISCORDANCIAS_ACEITAS:
            return None, ("{}, linha {}: discordância {!r} fora de {}".format(
                ARQUIVO_DO_SISTEMA_DO_APARELHO, i, l.get("discordancia"),
                "/".join(d for d in DISCORDANCIAS_ACEITAS if d)))
    return linhas, None


def sistema_por_participante(linhas_do_sistema, pessoas):
    """{pessoa: {"sistema", "contagem", "sessoes", "motivos"}}.

    "ios" ou "android" quando todas as gravações classificadas são de um sistema; "misto" quando
    há dos dois (a contagem mostra quantas de cada); "indeterminado" quando nenhuma gravação foi
    classificada, com o motivo. Gravação indeterminada ao lado de gravações classificadas não
    muda a marca, mas fica contada.
    """
    por = defaultdict(list)
    for l in linhas_do_sistema:
        por[l["pessoa"]].append(l)
    saida = {}
    for p in pessoas:
        conta = Counter()
        sessoes = defaultdict(set)
        motivos = Counter()
        fontes = Counter()
        discordantes = []
        for l in por.get(p, []):
            if not (l.get("gravacao") or "").strip():
                # linha sem gravação: a pessoa inteira sem leitura do banco
                motivos[l.get("motivo") or "sem motivo declarado"] += 1
                continue
            conta[l["sistema"]] += 1
            fontes[l.get("fonte") or "não declarada"] += 1
            if l.get("discordancia") == "sim":
                # a família e o navegador nomearam sistemas diferentes: a gravação fica, com a
                # classe da família, e a discordância é contada aqui para não sumir
                discordantes.append({
                    "gravacao": l["gravacao"], "sessao": l.get("sessao"),
                    "pela_familia": l.get("sistema_pela_familia"),
                    "pelo_navegador": l.get("sistema_pelo_navegador")})
            if str(l.get("sessao") or "").strip():
                sessoes[l["sistema"]].add(str(l["sessao"]).strip())
            if l["sistema"] == "indeterminado":
                motivos[l.get("motivo") or "sem motivo declarado"] += 1
        conhecidos = [s for s in ("ios", "android") if conta[s]]
        if len(conhecidos) == 2:
            sistema = "misto"
        elif conhecidos:
            sistema = conhecidos[0]
        else:
            sistema = "indeterminado"
        registro = {"sistema": sistema,
                    "contagem": {s: conta[s] for s in SISTEMAS_POR_GRAVACAO},
                    "sessoes": {s: sorted(v, key=lambda x: (len(x), x))
                                for s, v in sorted(sessoes.items())},
                    "motivos_das_indeterminadas": dict(sorted(motivos.items())),
                    "fontes_da_classe": dict(sorted(fontes.items())),
                    "discordancias_familia_x_navegador": discordantes}
        if sistema == "indeterminado":
            registro["motivo"] = ("; ".join(sorted(motivos)) if motivos else
                                  "nenhuma gravação desta pessoa em {}".format(
                                      ARQUIVO_DO_SISTEMA_DO_APARELHO))
        saida[p] = registro
    return saida


MINIMO_POR_CATEGORIA_DO_ITEM_14 = 3

# A marca de categoria suprimida no item 14: a mesma para todo motivo (menos de três, o grupo
# inteiro ou a supressão complementar), para que a marca não diga qual foi.
MARCA_DO_ITEM_14 = "suprimida"

# As categorias do sistema e do local que o item 14 sempre lista, também sem participante: uma
# categoria com o grupo inteiro, listada sozinha, diria pela própria presença que todos estão nela.
CATEGORIAS_FIXAS_DO_ITEM_14 = {
    "sistema_do_aparelho": ORDEM_DOS_SISTEMAS,
    "local_das_sessoes": LOCAIS_DAS_SESSOES + (LOCAL_QUE_MUDOU,),
}

REGRA_DA_SUPRESSAO_DO_ITEM_14 = (
    "categoria com menos de {0} participantes (também sem participante) ou com o grupo inteiro "
    "sai só com a marca; quando uma categoria com participantes sai só com a marca, a menor das "
    "outras categorias com participantes ainda publicadas da mesma classificação e do mesmo grupo "
    "também sai "
    "(supressão complementar; com empate na menor, saem todas as empatadas); toda categoria do "
    "sistema e do local é "
    "listada, também sem participante".format(MINIMO_POR_CATEGORIA_DO_ITEM_14))


def categorias_suprimidas(contagem):
    """As categorias de uma classificação, num grupo, que saem só com a marca (campo 23, item
    14). `contagem` é {categoria: n}, com as categorias sem participante (n = 0).

    Primárias: n menor que `MINIMO_POR_CATEGORIA_DO_ITEM_14` (também 0) ou n igual ao total do
    grupo na classificação (o grupo inteiro). Complementar: para cada primária com
    participantes, na ordem do nome, a menor das outras categorias com participantes ainda
    publicadas também sai, e, com empate na menor, saem todas as empatadas, para que a primária
    não seja obtida subtraindo do total do grupo as categorias publicadas (suprimir de novo uma
    categoria já suprimida não impediria a conta). Com uma só das empatadas, a escolha pela
    ordem do nome diria a quem conhece a regra qual das duas era a menor, e algumas contagens
    voltariam pela conta. As categorias sem participante só são listadas (uma
    categoria com o grupo inteiro, listada sozinha, diria pela presença que todos estão nela) e
    não puxam a complementar, que senão suprimiria quase sempre o sistema inteiro (misto e
    indeterminado costumam ter 0). A categoria suprimida pela complementar não puxa outra: a
    primária que a puxou já está suprimida.
    """
    total = sum(contagem.values())
    primarias = {c for c, n in contagem.items()
                 if n < MINIMO_POR_CATEGORIA_DO_ITEM_14 or n == total}
    marcadas = set(primarias)
    for c in sorted(primarias):
        # as sem participante já estão suprimidas (primárias)
        publicadas = [k for k in contagem if k not in marcadas]
        if contagem[c] > 0 and publicadas:
            menor = min(contagem[k] for k in publicadas)
            marcadas.update(k for k in publicadas if contagem[k] == menor)
    return marcadas


def _n_por_categoria(categoria_de, pessoas, grupos, universo=()):
    """{grupo: {categoria: resumo}}: só o número de participantes de cada categoria, sem média,
    sem mediana e sem nenhum outro valor de ganho (campo 23, item 14). Com os ganhos individuais
    publicados por código, uma média por categoria permitiria achar quem está nela (por
    diferença entre tabelas ou por soma de subconjunto); o n sozinho não liga código a
    categoria. Em cada grupo entram as categorias de `universo` (também sem participante) e as
    que aparecem; a categoria de `categorias_suprimidas` sai só com a marca, sem n."""
    saida = {}
    for grupo, contagem in _contagem_por_grupo(categoria_de, pessoas, grupos, universo).items():
        suprimidas = categorias_suprimidas(contagem)
        saida[grupo] = {c: ({MARCA_DO_ITEM_14: True} if c in suprimidas
                            else {"n": contagem[c]})
                        for c in sorted(contagem)}
    return saida


def _contagem_por_grupo(categoria_de, pessoas, grupos, universo=()):
    """{grupo: {categoria: n}}: o número de participantes de cada categoria, as mesmas
    categorias de `_n_por_categoria`, também as suprimidas e as sem participante. Fica só no
    resultado interno: a versão pública refaz com ela a regra inteira da supressão e não a
    publica (`src/versao_publica.py`)."""
    membros = defaultdict(lambda: defaultdict(list))
    for p in pessoas:
        if categoria_de.get(p):
            membros[grupos.get(p)][categoria_de[p]].append(p)
    return {grupo: {c: len(membros[grupo].get(c, ()))
                    for c in sorted(set(universo) | set(membros[grupo]))}
            for grupo in sorted(membros, key=str)}


def _total_por_grupo(categoria_de, pessoas, grupos):
    """{grupo: total}: os participantes de cada grupo com categoria na classificação, os mesmos
    que `_n_por_categoria` conta. Fica só no resultado interno: a versão pública o usa para
    conferir a supressão do item 14 e não o publica (`src/versao_publica.py`), porque o total da
    classificação, quando menor que o grupo, ajudaria a recuperar contagens suprimidas."""
    totais = defaultdict(int)
    for p in pessoas:
        if categoria_de.get(p):
            totais[grupos.get(p)] += 1
    return {grupo: totais[grupo] for grupo in sorted(totais, key=str)}


def sistema_do_aparelho_por_participante(diretorio, pessoas):
    """{pessoa: sistema} para a figura do item 13, ou None sem o arquivo do sistema do aparelho.
    Fica fora do JSON: o item 14 publica o sistema só em agregado."""
    linhas, _motivo = ler_sistema_do_aparelho(diretorio)
    if linhas is None:
        return None
    return {p: r["sistema"] for p, r in sistema_por_participante(linhas, sorted(pessoas)).items()}


def servico_plataforma_e_local(diretorio, pessoas, grupos):
    """Campo 23, item 14: só o número de participantes por sistema do aparelho (ios ou android,
    quando todas as gravações classificadas são de um sistema; misto, quando há dos dois;
    indeterminado, quando nenhuma foi classificada), por local das sessões e, se registrada
    antes da análise única, por categoria pseudonimizada do serviço, em cada categoria com três
    ou mais participantes, sem média nem mediana, sem valor por participante, sem estratos e sem
    teste (campo 16: nenhum dado de caracterização ligado a um adolescente). Categoria com menos
    de três participantes ou com o grupo inteiro sai só com a marca, com a supressão
    complementar (`categorias_suprimidas`); o sistema e o local listam sempre as
    `CATEGORIAS_FIXAS_DO_ITEM_14`. Cada bloco com tabela leva o total do grupo na classificação
    (`total_por_grupo`, `_total_por_grupo`) e a contagem de cada categoria
    (`contagem_por_grupo`, `_contagem_por_grupo`), que a versão pública usa para conferir a
    supressão e não publica. Todos os participantes entram nas hipóteses 1 e 2, qualquer que seja o
    aparelho; os vereditos não se estendem a outros serviços (campo 03).
    """
    pessoas = sorted(pessoas)
    linhas_do_sistema, motivo_do_sistema = ler_sistema_do_aparelho(diretorio)
    marcas = (sistema_por_participante(linhas_do_sistema, pessoas)
              if linhas_do_sistema is not None else {})
    servicos, motivo_do_servico = ler_servico_por_participante(diretorio)
    bloco_do_sistema = {"disponivel": linhas_do_sistema is not None,
                        "limitacoes": list(LIMITACOES_DO_SISTEMA)}
    if linhas_do_sistema is None:
        bloco_do_sistema["motivo"] = motivo_do_sistema
    else:
        sistema_de = {p: (marcas.get(p) or {}).get("sistema") for p in pessoas}
        bloco_do_sistema.update(
            por_categoria=_n_por_categoria(
                sistema_de, pessoas, grupos, CATEGORIAS_FIXAS_DO_ITEM_14["sistema_do_aparelho"]),
            total_por_grupo=_total_por_grupo(sistema_de, pessoas, grupos),
            contagem_por_grupo=_contagem_por_grupo(
                sistema_de, pessoas, grupos, CATEGORIAS_FIXAS_DO_ITEM_14["sistema_do_aparelho"]),
            entradas=hashes_das_entradas(diretorio, [ARQUIVO_DO_SISTEMA_DO_APARELHO]))
    locais, motivo_do_local = ler_local_por_participante(diretorio)
    bloco_do_local = (
        {"registrado": False, "motivo": motivo_do_local} if locais is None
        else {"registrado": True,
              "leitura": ("o local do participante é o das sessões dele; quem fez sessões "
                          "nos dois locais fica em {}".format(LOCAL_QUE_MUDOU)),
              "por_categoria": _n_por_categoria(
                  locais, pessoas, grupos, CATEGORIAS_FIXAS_DO_ITEM_14["local_das_sessoes"]),
              "total_por_grupo": _total_por_grupo(locais, pessoas, grupos),
              "contagem_por_grupo": _contagem_por_grupo(
                  locais, pessoas, grupos, CATEGORIAS_FIXAS_DO_ITEM_14["local_das_sessoes"]),
              "entradas": hashes_das_entradas(diretorio, [ARQUIVO_DAS_SESSOES])})
    servicos_de_todos = ({servicos[p] for p in pessoas if servicos.get(p)}
                         if servicos is not None else set())
    bloco_do_servico = ({"registrado": False, "motivo": motivo_do_servico} if servicos is None
                        else {"registrado": True, "por_categoria": _n_por_categoria(
                            servicos, pessoas, grupos, servicos_de_todos),
                              "total_por_grupo": _total_por_grupo(servicos, pessoas, grupos),
                              "contagem_por_grupo": _contagem_por_grupo(
                                  servicos, pessoas, grupos, servicos_de_todos)})
    return {"papel": "só o número de participantes por categoria, sem média nem mediana, sem "
                     "valor por participante, sem estratos e sem teste",
            "fonte": "pré-registro, campo 23, item 14",
            "minimo_por_categoria": MINIMO_POR_CATEGORIA_DO_ITEM_14,
            "supressao": REGRA_DA_SUPRESSAO_DO_ITEM_14,
            "sistema_do_aparelho": bloco_do_sistema,
            "servico": bloco_do_servico,
            "local_das_sessoes": bloco_do_local}


def _pontos_por_sistema(eixo, pares, campo_y, marca, grupo, sistemas):
    """Os pares de um grupo, um scatter por sistema, com a cor fixa do sistema; pessoa sem marca
    entra como 'indeterminado'.
    """
    for s in ORDEM_DOS_SISTEMAS:
        qs = [q for q in pares if (sistemas.get(q["pessoa"]) or "indeterminado") == s]
        if qs:
            eixo.scatter([q["medida"] for q in qs], [q[campo_y] for q in qs],
                         marker=marca, color=CORES_DO_SISTEMA[s],
                         label="{} {} (n = {})".format(grupo, s, len(qs)))
