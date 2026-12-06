"""A versão pública dos resultados: a lista fechada do que sai de `results/` (docs/data_policy.md).

Campo 16: "No characterization data are linked to an adolescent in public reports". Os resultados
por participante saem só por código (campo 24), e por isso, no que é público, nenhuma linha ou
bloco com código de participante traz dado de caracterização: local das sessões, quem acompanha,
aparelho, cômodo, posição, marca, modelo, sistema e navegador, "algo diferente", ajuda além da
frase-modelo por sessão e categoria de serviço. A ajuda sai só somada no grupo. A figura do item 13
sai sem a cor pelo sistema do aparelho. O item 14 do campo 23 sai só com o número de participantes
por categoria, sem média nem outro valor; a supressão dele é conferida contra o total do grupo e
refeita a partir da contagem de cada categoria, que o resultado interno traz e o público não.

Arquivos públicos (os únicos que este módulo grava):
  resultado_da_analise.json          o JSON da análise, sem a ajuda por participante
  medidas_da_pagina.csv              fração regravada e intervalo, por código, sem a ajuda
  sessoes_por_participante.csv       duração, dias, mudanças e orientação, por código e sessão
  fala_cortada_nas_sessoes_3_a_6.csv contagens por código, sessão e frase
  inteligibilidade_sem_cor.png       a figura do item 13 sem cor por sistema
Tudo o mais de `results/` é interno (entre eles `acertos.csv`, `avaliacao.json`,
`sistema_do_aparelho_por_gravacao.csv` e as tabelas por gravação).
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

CODIGO = re.compile(r"\A(?:P|ENG)\d{3}\Z")

# colunas e chaves de caracterização (campo 16) que não ficam ao lado de um código no que é
# público
CARACTERIZACAO = frozenset((
    "local", "acompanhante", "dispositivo", "dispositivo_impressao", "ambiente", "posicao",
    "fabricante", "modelo", "marca", "sistema", "sistema_versao", "navegador",
    "sistema_pela_familia", "sistema_pelo_navegador", "algo_diferente", "servico",
    "sessoes_com_ajuda", "sessoes_sem_ajuda", "sessoes_sem_resposta_da_ajuda",
    "ajuda_alem_do_modelo", "idade", "sexo", "ics_media"))

AJUDA = ("sessoes_com_ajuda", "sessoes_sem_ajuda", "sessoes_sem_resposta_da_ajuda")

COLUNAS_PUBLICAS = {
    "medidas_da_pagina.csv": (
        "pessoa", "posicoes_de_treino", "posicoes_de_treino_regravadas",
        "fracao_de_posicoes_de_treino_regravadas", "posicoes_de_treino_sem_contagem",
        "intervalo_modelo_gravacao_n", "intervalo_modelo_gravacao_sem_medida",
        "intervalo_modelo_gravacao_min_ms", "intervalo_modelo_gravacao_p25_ms",
        "intervalo_modelo_gravacao_mediana_ms", "intervalo_modelo_gravacao_p75_ms",
        "intervalo_modelo_gravacao_max_ms", "motivo"),
    "sessoes_por_participante.csv": (
        "pessoa", "sessao", "gravacoes_guardadas", "dias_com_gravacao",
        "duracao_entre_recebimentos_min", "mudou_aparelho_ou_comodo_desde_a_sessao_1",
        "mudou_local_ou_acompanhante", "orientacao_tecnica_depois_da_sessao", "motivo"),
    "fala_cortada_nas_sessoes_3_a_6.csv": (
        "pessoa", "sessao", "frase", "gravacoes_recebidas", "reprovadas_por_fala_cortada"),
}
JSON_PUBLICO = "resultado_da_analise.json"
FIGURA_PUBLICA = "inteligibilidade_sem_cor.png"
ARQUIVOS_PUBLICOS = (JSON_PUBLICO, *COLUNAS_PUBLICAS, FIGURA_PUBLICA)


class NaoPublicavel(ValueError):
    """Um arquivo fora da lista fechada, ou com caracterização ao lado de um código."""


def _ler_csv(caminho):
    with open(caminho, encoding="utf-8", newline="") as f:
        leitor = csv.DictReader(f)
        return list(leitor.fieldnames or []), list(leitor)


def _csv_publico(origem, destino, colunas):
    _, linhas = _ler_csv(origem)
    with open(destino, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(colunas), extrasaction="ignore")
        w.writeheader()
        w.writerows({c: l.get(c, "") for c in colunas} for l in linhas)


def _sem_ajuda_por_participante(resultado):
    """Tira a ajuda por sessão de cada participante e põe a soma no grupo (campo 16)."""
    medidas = resultado.get("medidas_da_pagina") or {}
    por = medidas.get("por_participante")
    if not isinstance(por, dict):
        return resultado
    soma = {k: 0.0 for k in AJUDA}
    for valores in por.values():
        for k in AJUDA:
            v = valores.pop(k, None)
            if isinstance(v, (int, float)):
                soma[k] += v
    medidas["ajuda_somada_no_grupo"] = soma
    return resultado


# Lista positiva do JSON público (campo 16). Um código de participante só aparece:
#  - como chave de um mapa cujo pai está em `MAPAS_POR_CODIGO` (ganho por participante, fora e
#    por quê, as medidas por participante...), e o bloco de cada código só traz chaves de
#    `CHAVES_DO_BLOCO_DE_PARTICIPANTE` (ou o número de uma sessão);
#  - como valor de `pessoa`, `participante` ou `codigo` numa linha cujas chaves estão todas em
#    `CHAVES_DA_LINHA_DE_PARTICIPANTE`;
#  - numa lista cujo pai está em `LISTAS_DE_CODIGOS`.
# Qualquer outra forma (mapa código → valor sob outra chave, lista de códigos por categoria,
# linha com outra chave) é recusada, e chave de caracterização em qualquer profundidade de um
# bloco de participante também. A lista vem das saídas da análise (testes, conjuntos de ouro,
# ensaio ponta a ponta); uma chave nova da análise que leve código entra aqui por mudança de
# código conferida.
MAPAS_POR_CODIGO = frozenset((
    "celulas_por_pessoa", "diferenca_por_participante", "falhas_por_participante", "fora",
    "fora_da_h2", "fora_e_por_que", "fora_pelo_minimo_de_frases",
    "frases_ausentes_por_participante", "frases_por_participante",
    "ganho_medio_sem_cada_participante", "ganho_por_participante", "ganhos_por_participante",
    "motivo_por_participante", "pares_por_participante", "participantes", "por_participante"))
CHAVES_DO_BLOCO_DE_PARTICIPANTE = frozenset((
    "acaso", "acuracia", "acuracia_do_personalizado", "categoria", "causa_no_csv", "causas",
    "com_empate_no_topo", "completo", "diferenca_entre_as_versoes", "empates",
    "entre_pessoas", "esvaziadas_pelo_detector", "exclusoes", "falhas", "fracao_de_empate",
    "fracao_de_posicoes_de_treino_regravadas", "fracao_sem_resposta_do_generico",
    "frases_fora_da_conta", "frases_praticadas", "ganho", "ganho_contra_o_entre_pessoas_completo",
    "ganho_contra_o_generico", "ganho_contra_o_generico_por_sessao", "generico",
    "generico_falhou_em_todas_as_gravacoes", "gravacoes", "gravacoes_marcadas_ausentes",
    "gravacoes_por_causa", "grupo", "indice", "intervalo_95", "intervalo_modelo_gravacao_max_ms",
    "intervalo_modelo_gravacao_mediana_ms", "intervalo_modelo_gravacao_min_ms",
    "intervalo_modelo_gravacao_n", "intervalo_modelo_gravacao_p25_ms",
    "intervalo_modelo_gravacao_p75_ms", "intervalo_modelo_gravacao_sem_medida", "motivo",
    "n_frases", "origem_da_uar_personalizado", "personalizado", "personalizado_menos_acaso",
    "personalizado_x_entre_pessoas", "personalizado_x_generico", "piora",
    "piso_de_gravacoes_por_frase", "posicoes_de_treino", "posicoes_de_treino_regravadas",
    "posicoes_de_treino_sem_contagem", "saiu_de", "sessoes_divergem_em_sinal",
    "sessoes_feitas", "sinais_opostos_nas_sessoes_5_e_6", "transcricoes_vazias", "uar",
    "uar_personalizado"))
CHAVES_DA_LINHA_DE_PARTICIPANTE = frozenset((
    "pessoa", "frase", "repeticoes", "sistemas", "so_no_primeiro", "so_no_segundo"))
LISTAS_DE_CODIGOS = frozenset((
    "elegiveis", "fora_por_falha_em_tudo", "fora_sem_o_personalizado_refeito", "participantes",
    "participantes_com_ganho_negativo", "participantes_nao_elegiveis_para_a_h1",
    "participantes_sem_igualado", "participantes_usados"))
CHAVES_DE_CODIGO_NA_LINHA = ("pessoa", "participante", "codigo")
SESSAO = re.compile(r"\A\d{1,2}\Z")
# Arquivos internos com caracterização: o JSON público não leva o SHA-256 deles (arquivo pequeno
# e de pouca variedade deixa conferir um palpite); o hash fica no resultado interno.
ARQUIVOS_INTERNOS_DE_CARACTERIZACAO = frozenset((
    "ics.csv", "servico_por_participante.csv", "sessoes_por_participante.csv",
    "sistema_do_aparelho_por_gravacao.csv", "medidas_da_pagina.csv", "datas_das_sessoes.csv",
    "local_e_acompanhante.csv", "orientacao_tecnica.csv"))
HASH = re.compile(r"\A[0-9a-f]{64}\Z")


def _e_codigo(valor):
    return isinstance(valor, str) and bool(CODIGO.match(valor))


def _caracterizacao_abaixo(objeto, caminho):
    """Chaves de caracterização em qualquer profundidade de um bloco de participante."""
    achados = []
    if isinstance(objeto, dict):
        for k, v in objeto.items():
            if k in CARACTERIZACAO:
                achados.append("{}.{}".format(caminho, k))
            achados += _caracterizacao_abaixo(v, "{}.{}".format(caminho, k))
    elif isinstance(objeto, list):
        for i, v in enumerate(objeto):
            achados += _caracterizacao_abaixo(v, "{}[{}]".format(caminho, i))
    return achados


def _tem_hash(objeto):
    if isinstance(objeto, str):
        return bool(HASH.match(objeto))
    if isinstance(objeto, dict):
        return any(_tem_hash(v) for v in objeto.values())
    if isinstance(objeto, list):
        return any(_tem_hash(v) for v in objeto)
    return False


def caracterizacao_ao_lado_de_codigo(objeto, caminho="$", pai=None):
    """Os caminhos, num JSON, do que a lista positiva não permite (campo 16): mapa código →
    valor sob chave fora de `MAPAS_POR_CODIGO`, bloco de participante com chave fora de
    `CHAVES_DO_BLOCO_DE_PARTICIPANTE` ou com caracterização em qualquer profundidade, linha com
    código e chave fora de `CHAVES_DA_LINHA_DE_PARTICIPANTE`, lista com código sob chave fora de
    `LISTAS_DE_CODIGOS`, e SHA-256 de arquivo interno de caracterização."""
    achados = []
    if isinstance(objeto, dict):
        codigos = [k for k in objeto if _e_codigo(str(k))]
        if codigos and pai not in MAPAS_POR_CODIGO:
            achados.append("{} (mapa código → valor sob {!r})".format(caminho, pai))
        for k in codigos:
            v = objeto[k]
            onde = "{}.{}".format(caminho, k)
            if isinstance(v, dict):
                achados += ["{}.{}".format(onde, c) for c in v
                            if c not in CHAVES_DO_BLOCO_DE_PARTICIPANTE
                            and not SESSAO.match(str(c))]
                achados += _caracterizacao_abaixo(v, onde)
        de_linha = [c for c in CHAVES_DE_CODIGO_NA_LINHA if _e_codigo(objeto.get(c))]
        if de_linha:
            achados += ["{}.{}".format(caminho, c) for c in objeto
                        if c not in CHAVES_DA_LINHA_DE_PARTICIPANTE]
            achados += _caracterizacao_abaixo(objeto, caminho)
        for k, v in objeto.items():
            if k in ARQUIVOS_INTERNOS_DE_CARACTERIZACAO and _tem_hash(v):
                achados.append("{}.{} (SHA-256 de arquivo interno)".format(caminho, k))
            filho_pai = pai if _e_codigo(str(k)) else k
            achados += caracterizacao_ao_lado_de_codigo(v, "{}.{}".format(caminho, k),
                                                        filho_pai)
    elif isinstance(objeto, list):
        if any(_e_codigo(v) for v in objeto) and pai not in LISTAS_DE_CODIGOS:
            achados.append("{} (lista de códigos sob {!r})".format(caminho, pai))
        for i, v in enumerate(objeto):
            achados += caracterizacao_ao_lado_de_codigo(v, "{}[{}]".format(caminho, i), pai)
    return sorted(set(achados))


# Campo 23, item 14: em cada categoria, só o n (três ou mais) ou a marca de categoria suprimida,
# sem n. Lista positiva também das chaves do item e de cada bloco, como o público as leva. Uma
# categoria sozinha num grupo sai suprimida (é o grupo inteiro); o sistema e o local listam sempre
# as mesmas categorias, também sem participante (analise/estudo/exploratorias.py). O grupo inteiro
# e a supressão complementar são conferidos antes de gravar, contra o total do grupo na
# classificação (`total_por_grupo`; `supressao_contra_o_total`) e contra a contagem de cada
# categoria (`contagem_por_grupo`; `supressao_contra_a_contagem`, que refaz a regra inteira), os
# dois só no resultado interno; saem do público, porque o total, quando menor que o grupo,
# ajudaria a recuperar contagens suprimidas, e a contagem as traz.
BLOCOS_DO_ITEM_14 = ("sistema_do_aparelho", "servico", "local_das_sessoes")
MINIMO_DO_ITEM_14 = 3
MARCA_DO_ITEM_14 = "suprimida"
CATEGORIAS_FIXAS_DO_ITEM_14 = {
    "sistema_do_aparelho": ("ios", "android", "misto", "indeterminado"),
    "local_das_sessoes": ("casa", "consultorio", "casa_e_consultorio"),
}
CHAVES_DA_CATEGORIA_DO_ITEM_14 = frozenset(("n", MARCA_DO_ITEM_14))
CHAVES_DO_ITEM_14 = frozenset(("papel", "fonte", "minimo_por_categoria", "supressao")
                              + BLOCOS_DO_ITEM_14)
CHAVES_DO_BLOCO_DO_ITEM_14 = frozenset((
    "disponivel", "registrado", "motivo", "limitacoes", "leitura", "entradas", "por_categoria"))


def _resumo_do_item_14(resumo, aqui):
    """Os caminhos do que, numa categoria do item 14, não é o n (inteiro, três ou mais) nem a
    marca `suprimida: true` sozinha."""
    if not isinstance(resumo, dict):
        return [aqui]
    achados = ["{}.{}".format(aqui, k) for k in resumo
               if k not in CHAVES_DA_CATEGORIA_DO_ITEM_14]
    if "n" in resumo and (isinstance(resumo["n"], bool) or not isinstance(resumo["n"], int)
                          or resumo["n"] < MINIMO_DO_ITEM_14 or MARCA_DO_ITEM_14 in resumo):
        achados.append("{}.n".format(aqui))
    if MARCA_DO_ITEM_14 in resumo and resumo[MARCA_DO_ITEM_14] is not True:
        achados.append("{}.{}".format(aqui, MARCA_DO_ITEM_14))
    if not resumo:
        achados.append(aqui)
    return achados


def _supressao_do_grupo(nome, categorias, aqui):
    """Os caminhos de um grupo do item 14 com categoria fixa ausente ou fora da lista (sistema e
    local) ou com uma categoria só, sem a marca."""
    achados = []
    fixas = CATEGORIAS_FIXAS_DO_ITEM_14.get(nome)
    if fixas is not None:
        achados += ["{}.{} (categoria ausente)".format(aqui, c) for c in fixas
                    if c not in categorias]
        achados += ["{}.{} (categoria fora da lista)".format(aqui, c) for c in categorias
                    if c not in fixas]
    suprimidas = [c for c, r in categorias.items()
                  if isinstance(r, dict) and r.get(MARCA_DO_ITEM_14) is True]
    if len(categorias) == 1 and not suprimidas:
        achados.append("{} (uma categoria só, com o grupo inteiro, sem a marca)".format(aqui))
    return achados


CHAVE_DO_TOTAL_DO_ITEM_14 = "total_por_grupo"


def _inteiro(valor):
    return isinstance(valor, int) and not isinstance(valor, bool)


def _supressao_do_grupo_contra_o_total(categorias, total, aqui):
    """Os caminhos de um grupo do item 14 em que a supressão não se cumpre, dado o total do grupo
    na classificação: categoria publicada com o grupo inteiro (ou mais), soma publicada acima do
    total, e categoria com participantes suprimida sem a complementar. Sem a complementar, a
    soma das suprimidas pode ficar de 1 a 3 (primárias com 1 ou 2) ou cair numa categoria só;
    com ela, a primária (1 ou 2) e a complementar (três ou mais) somam ao menos
    `MINIMO_DO_ITEM_14` + 1, em duas categorias ou mais."""
    if not _inteiro(total) or total < 0:
        return ["{} (total do grupo inválido: {!r})".format(aqui, total)]
    publicadas = {c: r["n"] for c, r in categorias.items()
                  if isinstance(r, dict) and _inteiro(r.get("n"))}
    suprimidas = [c for c in categorias if c not in publicadas]
    achados = ["{}.{} (categoria publicada com o grupo inteiro)".format(aqui, c)
               for c, n in sorted(publicadas.items()) if n >= total]
    resto = total - sum(publicadas.values())
    if resto < 0:
        achados.append("{} (soma publicada {} acima do total do grupo {})".format(
            aqui, sum(publicadas.values()), total))
    elif publicadas and resto > 0 and (resto <= MINIMO_DO_ITEM_14 or len(suprimidas) < 2):
        achados.append("{} (supressão complementar ausente: {} participante(s) em {} categoria(s) "
                       "suprimida(s) obtidos subtraindo do total)".format(
                           aqui, resto, len(suprimidas)))
    return achados


def supressao_contra_o_total(resultado):
    """Os caminhos, no resultado interno, em que a supressão do item 14 não se cumpre contra o
    total do grupo por classificação (`total_por_grupo`): bloco com tabela sem o total, grupo
    de um lado e não do outro, e os casos de `_supressao_do_grupo_contra_o_total`."""
    raiz = "$.servico_plataforma_e_local"
    bloco = (resultado or {}).get("servico_plataforma_e_local")
    if not isinstance(bloco, dict):
        return []
    achados = []
    for nome in BLOCOS_DO_ITEM_14:
        sub = bloco.get(nome)
        if not isinstance(sub, dict) or not isinstance(sub.get("por_categoria"), dict):
            continue
        onde = "{}.{}".format(raiz, nome)
        totais = sub.get(CHAVE_DO_TOTAL_DO_ITEM_14)
        if not isinstance(totais, dict):
            achados.append("{}.{} (ausente: sem o total do grupo a supressão não pode ser "
                           "conferida)".format(onde, CHAVE_DO_TOTAL_DO_ITEM_14))
            continue
        por_categoria = sub["por_categoria"]
        for grupo in sorted(set(por_categoria) ^ set(totais), key=str):
            achados.append("{}.{} (grupo só de um lado do total)".format(onde, grupo))
        for grupo in sorted(set(por_categoria) & set(totais), key=str):
            if isinstance(por_categoria[grupo], dict):
                achados += _supressao_do_grupo_contra_o_total(
                    por_categoria[grupo], totais[grupo],
                    "{}.por_categoria.{}".format(onde, grupo))
    return sorted(achados)


CHAVE_DA_CONTAGEM_DO_ITEM_14 = "contagem_por_grupo"


def categorias_suprimidas_do_item_14(contagem):
    """As categorias que a regra do item 14 suprime, dada a contagem {categoria: n} de uma
    classificação num grupo, escrita aqui de novo, sem importar a análise, para que a conferência
    não dependa do código que confere: primárias, as com menos de `MINIMO_DO_ITEM_14` (também 0)
    ou com o grupo inteiro; para cada primária com participantes, na ordem do nome, a menor das
    outras categorias com participantes ainda publicadas, e todas as empatadas com ela."""
    total = sum(contagem.values())
    marcadas = {c for c, n in contagem.items() if n < MINIMO_DO_ITEM_14 or n == total}
    for c in sorted(set(marcadas)):
        restantes = {k: n for k, n in contagem.items() if k not in marcadas}
        if contagem[c] > 0 and restantes:
            menor = min(restantes.values())
            marcadas |= {k for k, n in restantes.items() if n == menor}
    return marcadas


def _supressao_do_grupo_contra_a_contagem(categorias, contagem, total, aqui):
    """Os caminhos de um grupo do item 14 em que a publicação não é a que a regra dá para a
    contagem: categoria de um lado só, contagem que não é inteiro não negativo, soma diferente do
    total, categoria que a regra suprime publicada com n e categoria que a regra publica com outro
    n ou só com a marca."""
    if not isinstance(contagem, dict) or not contagem:
        return ["{} (contagem do grupo inválida: {!r})".format(aqui, contagem)]
    achados = ["{}.{} (categoria só de um lado da contagem)".format(aqui, c)
               for c in sorted(set(categorias) ^ set(contagem), key=str)]
    invalidas = sorted(c for c, n in contagem.items() if not _inteiro(n) or n < 0)
    if invalidas:
        return achados + ["{}.{} (contagem inválida: {!r})".format(aqui, c, contagem[c])
                          for c in invalidas]
    if total is not None and sum(contagem.values()) != total:
        achados.append("{} (a contagem soma {} e o total do grupo é {!r})".format(
            aqui, sum(contagem.values()), total))
    suprimidas = categorias_suprimidas_do_item_14(contagem)
    for c in sorted(set(categorias) & set(contagem), key=str):
        esperado = {MARCA_DO_ITEM_14: True} if c in suprimidas else {"n": contagem[c]}
        if categorias[c] != esperado:
            achados.append("{}.{} ({} pela regra)".format(
                aqui, c, "suprimida" if c in suprimidas else "publicada com n = {}".format(
                    contagem[c])))
    return achados


def supressao_contra_a_contagem(resultado):
    """Os caminhos, no resultado interno, em que a publicação do item 14 não é a que a regra
    inteira dá para a contagem de cada categoria (`contagem_por_grupo`): bloco com tabela sem a
    contagem, grupo de um lado só e os casos de `_supressao_do_grupo_contra_a_contagem`."""
    raiz = "$.servico_plataforma_e_local"
    bloco = (resultado or {}).get("servico_plataforma_e_local")
    if not isinstance(bloco, dict):
        return []
    achados = []
    for nome in BLOCOS_DO_ITEM_14:
        sub = bloco.get(nome)
        if not isinstance(sub, dict) or not isinstance(sub.get("por_categoria"), dict):
            continue
        onde = "{}.{}".format(raiz, nome)
        contagens = sub.get(CHAVE_DA_CONTAGEM_DO_ITEM_14)
        if not isinstance(contagens, dict):
            achados.append("{}.{} (ausente: sem a contagem a regra não pode ser refeita)".format(
                onde, CHAVE_DA_CONTAGEM_DO_ITEM_14))
            continue
        totais = sub.get(CHAVE_DO_TOTAL_DO_ITEM_14)
        totais = totais if isinstance(totais, dict) else {}
        por_categoria = sub["por_categoria"]
        for grupo in sorted(set(por_categoria) ^ set(contagens), key=str):
            achados.append("{}.{} (grupo só de um lado da contagem)".format(onde, grupo))
        for grupo in sorted(set(por_categoria) & set(contagens), key=str):
            if isinstance(por_categoria[grupo], dict):
                achados += _supressao_do_grupo_contra_a_contagem(
                    por_categoria[grupo], contagens[grupo], totais.get(grupo),
                    "{}.por_categoria.{}".format(onde, grupo))
    return sorted(achados)


def _sem_total_do_item_14(resultado):
    """Tira do JSON público o total do grupo e a contagem de cada bloco do item 14."""
    bloco = (resultado or {}).get("servico_plataforma_e_local")
    if isinstance(bloco, dict):
        for nome in BLOCOS_DO_ITEM_14:
            if isinstance(bloco.get(nome), dict):
                bloco[nome].pop(CHAVE_DO_TOTAL_DO_ITEM_14, None)
                bloco[nome].pop(CHAVE_DA_CONTAGEM_DO_ITEM_14, None)
    return resultado


def item_14_alem_do_n(resultado):
    """Os caminhos, no JSON, de qualquer valor do item 14 além do número de participantes por
    categoria (média, mediana, ganho, lista, chave nova), de categoria fixa ausente ou fora da
    lista e de categoria sozinha sem a marca (campo 23, item 14)."""
    raiz = "$.servico_plataforma_e_local"
    bloco = (resultado or {}).get("servico_plataforma_e_local")
    if bloco is None:
        return []
    if not isinstance(bloco, dict):
        return [raiz]
    achados = ["{}.{}".format(raiz, k) for k in bloco if k not in CHAVES_DO_ITEM_14]
    for nome in BLOCOS_DO_ITEM_14:
        sub = bloco.get(nome)
        if sub is None:
            continue
        onde = "{}.{}".format(raiz, nome)
        if not isinstance(sub, dict):
            achados.append(onde)
            continue
        achados += ["{}.{}".format(onde, k) for k in sub if k not in CHAVES_DO_BLOCO_DO_ITEM_14]
        por_categoria = sub.get("por_categoria")
        if por_categoria is None:
            continue
        onde = "{}.por_categoria".format(onde)
        if not isinstance(por_categoria, dict):
            achados.append(onde)
            continue
        for grupo, categorias in por_categoria.items():
            if not isinstance(categorias, dict):
                achados.append("{}.{}".format(onde, grupo))
                continue
            for categoria, resumo in categorias.items():
                achados += _resumo_do_item_14(resumo, "{}.{}.{}".format(onde, grupo, categoria))
            achados += _supressao_do_grupo(nome, categorias, "{}.{}".format(onde, grupo))
    return sorted(achados)


def _sem_hash_da_caracterizacao(objeto):
    """Troca, no JSON público, o SHA-256 dos arquivos internos de caracterização pelo aviso de
    que ele fica no resultado interno."""
    if isinstance(objeto, dict):
        for k, v in list(objeto.items()):
            if k in ARQUIVOS_INTERNOS_DE_CARACTERIZACAO and _tem_hash(v):
                objeto[k] = {"sha256": None,
                             "motivo": "fora da versão pública (caracterização); o hash fica "
                                       "no resultado interno"}
            else:
                _sem_hash_da_caracterizacao(v)
    elif isinstance(objeto, list):
        for v in objeto:
            _sem_hash_da_caracterizacao(v)
    return objeto


MINIMO_DA_MEDIA_DA_ICS = 3


def _ics_so_em_agregado(resultado):
    """Tira do JSON público a média da ICS de um grupo com menos de `MINIMO_DA_MEDIA_DA_ICS`
    respostas: com uma ou duas, a média deixa de ser um agregado (campo 16)."""
    bloco = (resultado or {}).get("escala_de_inteligibilidade_em_contexto")
    grupos = bloco.get("por_grupo") if isinstance(bloco, dict) else None
    for resumo in (grupos or {}).values():
        if (isinstance(resumo, dict) and _inteiro(resumo.get("n"))
                and resumo["n"] < MINIMO_DA_MEDIA_DA_ICS and resumo.get("media") is not None):
            resumo["media"] = None
            resumo["motivo"] = "média fora da versão pública: menos de {} respostas".format(
                MINIMO_DA_MEDIA_DA_ICS)
    return resultado


def conferir_publico(pasta):
    """Recusa (NaoPublicavel) arquivo fora da lista fechada, coluna fora da lista do arquivo,
    coluna de caracterização num CSV, caracterização ao lado de um código no JSON e, no item 14,
    qualquer valor além do n por categoria."""
    pasta = Path(pasta)
    for arquivo in sorted(p for p in pasta.rglob("*") if p.is_file()):
        nome = arquivo.relative_to(pasta).as_posix()
        if nome not in ARQUIVOS_PUBLICOS:
            raise NaoPublicavel("{} não está na lista dos arquivos públicos".format(nome))
        if nome in COLUNAS_PUBLICAS:
            colunas, _ = _ler_csv(arquivo)
            proibidas = sorted(set(colunas) & CARACTERIZACAO)
            fora = sorted(set(colunas) - set(COLUNAS_PUBLICAS[nome]))
            if proibidas or fora:
                raise NaoPublicavel("{}: colunas {} não são públicas".format(
                    nome, proibidas or fora))
        elif nome == JSON_PUBLICO:
            resultado = json.loads(arquivo.read_text(encoding="utf-8"))
            achados = caracterizacao_ao_lado_de_codigo(resultado)
            if achados:
                raise NaoPublicavel("{}: caracterização ao lado de código em {}".format(
                    nome, ", ".join(achados[:5])))
            alem_do_n = item_14_alem_do_n(resultado)
            if alem_do_n:
                raise NaoPublicavel("{}: o item 14 publica só o n por categoria, e há {}".format(
                    nome, ", ".join(alem_do_n[:5])))
    return True


def gravar_versao_publica(pasta_da_avaliacao, resultado_json, destino):
    """Grava em `destino` (pasta nova) a versão pública e a confere. Arquivo de entrada ausente
    fica de fora, e a lista do que foi gravado volta. Antes de criar a pasta, confere a supressão
    do item 14 contra o total do grupo (`supressao_contra_o_total`) e contra a contagem de cada
    categoria (`supressao_contra_a_contagem`, a regra inteira), os dois do resultado interno, e
    recusa se ela não se cumpre; o total e a contagem não vão ao público."""
    pasta_da_avaliacao, resultado_json, destino = (
        Path(pasta_da_avaliacao), Path(resultado_json), Path(destino))
    interno = json.loads(resultado_json.read_text(encoding="utf-8"))
    falhas = supressao_contra_o_total(interno)
    if falhas:
        raise NaoPublicavel("{}: a supressão do item 14 não se cumpre contra o total do grupo em "
                            "{}".format(resultado_json.name, ", ".join(falhas[:5])))
    falhas = supressao_contra_a_contagem(interno)
    if falhas:
        raise NaoPublicavel("{}: a supressão do item 14 não é a que a regra dá para a contagem "
                            "em {}".format(resultado_json.name, ", ".join(falhas[:5])))
    destino.mkdir(parents=True, exist_ok=False)
    gravados = []
    resultado = _ics_so_em_agregado(_sem_total_do_item_14(_sem_hash_da_caracterizacao(
        _sem_ajuda_por_participante(interno))))
    item_13 = resultado.get("inteligibilidade_e_ganho") or {}
    item_13.pop("figura", None)          # a figura interna, com cor por sistema, não sai
    publica = item_13.get("figura_publica")
    if publica and Path(publica).exists():
        shutil.copyfile(publica, destino / FIGURA_PUBLICA)
        item_13["figura_publica"] = FIGURA_PUBLICA
        gravados.append(FIGURA_PUBLICA)
    (destino / JSON_PUBLICO).write_text(
        json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
    gravados.append(JSON_PUBLICO)
    for nome, colunas in COLUNAS_PUBLICAS.items():
        if (pasta_da_avaliacao / nome).exists():
            _csv_publico(pasta_da_avaliacao / nome, destino / nome, colunas)
            gravados.append(nome)
    conferir_publico(destino)
    return gravados
