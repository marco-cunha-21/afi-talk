"""Entradas, saída e modos de execução da análise pré-registrada do estudo AFI-Talk.

    python analise/analise_do_estudo.py <dir_dados> <saida.json> [--modo MODO]
    python analise/analise_do_estudo.py --hashes

Entradas. O programa não lê áudio e não identifica ninguém. Ele lê, em <dir_dados>, o
`acertos.csv` (uma linha por participante, sistema e gravação de teste) e os arquivos que o
acompanham (`entre_pessoas_igualado.csv`, `escolha_forcada.csv`, `treino_por_sessao.csv` e
os demais listados em `arquivos_de_entrada`), gravados pela avaliação oficial
(`scripts/avaliar_estudo.py`). Arquivo opcional ausente faz a análise correspondente sair
"não executada", com o motivo. No modo pré-registrado, os arquivos que a avaliação oficial sempre
grava para a hipótese 1 (`INSUMOS_OBRIGATORIOS`) são exigidos: sem um deles a análise para
(código 3), em vez de deixar uma parte sem veredito.

Saída. Um JSON com cada resultado, as chaves usadas, o modo, o hash de cada entrada, os
hashes do programa e o commit em que rodou.

Modos (`--modo`):
  pre_registrado   o padrão; exige as chaves iguais às de `chaves.json` e um clone com a
                   árvore Git limpa. Enquanto houver peça pendente do congelamento
                   (`pendencias_do_congelamento`), o resultado sai rotulado como incompleto
  em_verificacao   as mesmas chaves, sem exigir a árvore limpa (dados sintéticos, testes)
  exploratorio     aceita chaves diferentes das registradas (`--nome_da_chave valor`); o
                   resultado sai rotulado
"""
import argparse
import json
import os
import platform
import sys
from collections import Counter

import numpy as np

from .chaves import (
    ACASO, ARQUIVO_DAS_CHAVES, CAUSAS, CHAVES, MODOS, ROTULOS_DO_MODO, SEMENTE,
    caminho_do_config, chaves_congeladas, conferir_constantes_da_h1,
    conferir_escolha_forcada_no_config, conferir_grafias_no_config,
    conferir_lista_de_configuracoes_no_config,
    conferir_regras_com_uma_implementacao, marcas_a_preencher, rotulo_do_modo)
from .chaves import CHAVES_SO_NO_ARQUIVO
from .pendencias import chaves_do_programa, pendencias_do_congelamento
from .leitura import (
    ARQUIVO_DA_AVALIACAO, ARQUIVO_DO_TREINO_POR_SESSAO, GRUPO_CONFIRMATORIO, _e_gravacao,
    _ler_csv_opcional,
    _exigir_indice_nas_frases_de_consistencia, _linhas_da_h2, _sha256_do_arquivo,
    causa_disponivel, commit_da_avaliacao, elegiveis, estado_do_git, fluxo_de_participantes,
    gravacoes_de_teste_diferentes, gravacoes_dos_comparadores_diferentes, grupos_por_pessoa,
    hashes_das_entradas, hashes_do_programa, intervalo_entre_sessoes, ler, ler_treino_por_sessao, sessoes_no_mesmo_dia,
    so_o_grupo_confirmatorio, texto_das_gravacoes_diferentes)
from .intervalos import (
    LEGENDA_POR_PARTICIPANTE, PAPEL_DA_ACURACIA, acuracia_secundaria, categorias_individuais,
    por_participante, sinais_opostos_entre_sessoes)
from .h1a import teste_da_h1a, testes_ao_lado_da_1a
from .h1b import ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, h1b_na_analise
from .h1 import (
    ARQUIVO_DA_ESCOLHA_FORCADA, ARQUIVO_DO_LARGE_V3, comparacao_secundaria_large_v3,
    frases_registradas_para_a_1a, h1c_na_analise, rotulos_fora_das_frases_registradas,
    sequencia_confirmatoria_da_h1)
from .sensibilidades_h1 import sensibilidades_da_h1
from .h2 import carregar_entradas_da_h2, h2, participantes_da_h2
from .exploratorias import (
    acerto_absoluto, centragem_por_falante_exploratoria, comparacoes_15_a_18,
    configuracao_padrao_por_grupo,
    curva_de_treino_na_analise, descricao_por_frase, entre_pessoas_completo_exploratorio,
    escala_de_inteligibilidade_em_contexto, figura_inteligibilidade_e_ganho, grupo_tipico_ao_lado,
    ics_e_acerto, igualado_menos_generico, inteligibilidade_e_ganho, matriz_de_confusao,
    resumo_do_empate,
    servico_plataforma_e_local, sistema_do_aparelho_por_participante)


# Arquivos que a avaliação oficial grava sempre que roda como registrado (comparador ligado,
# doadores no grupo com AFI, ordem do campo 22 aplicada). No modo pré-registrado, a falta de um
# deles para a análise (código 3): um arquivo ausente não pode virar "sem veredito" (campo 20 dá
# a lista fechada dos motivos) nem "sem estimativa".
INSUMOS_OBRIGATORIOS = (
    (ARQUIVO_DO_TREINO_POR_SESSAO,
     "sessões de treino feitas, elegibilidade da hipótese 1 (campo 20)"),
    (ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, "Entre-pessoas igualado, hipótese 1b (campos 15 e 18)"),
    (ARQUIVO_DA_ESCOLHA_FORCADA, "escolha forçada, hipótese 1c (campos 15 e 20)"),
    (ARQUIVO_DO_LARGE_V3, "comparação secundária com o large-v3 (campo 03)"),
)


def insumos_obrigatorios_ausentes(diretorio):
    """[(arquivo, papel)] dos `INSUMOS_OBRIGATORIOS` que não estão em `diretorio`."""
    return [(arquivo, papel) for arquivo, papel in INSUMOS_OBRIGATORIOS
            if not os.path.isfile(os.path.join(diretorio, arquivo))]


def insumos_incompletos(diretorio, linhas, treino_por_sessao):
    """O que falta dentro dos `INSUMOS_OBRIGATORIOS` presentes: arquivo sem nenhuma linha de dado,
    e participante com gravações de teste do Personalizado no acertos.csv que não está no
    `treino_por_sessao.csv` (sem ele, a pessoa sairia da hipótese 1 por "sessão de treino não
    feita"). A falta de participante ou de versão da nota nos arquivos dos comparadores é
    conferida em `gravacoes_dos_comparadores_diferentes`."""
    problemas = []
    for arquivo, papel in INSUMOS_OBRIGATORIOS:
        brutas = _ler_csv_opcional(diretorio, arquivo)
        if brutas is not None and not brutas:
            problemas.append("{} sem nenhuma linha ({})".format(arquivo, papel))
    if treino_por_sessao is not None:
        com_teste = sorted({l["pessoa"] for l in linhas if l.get("condicao") == "personalizado"
                            and _e_gravacao(l)})
        faltam = [p for p in com_teste if p not in treino_por_sessao]
        if faltam:
            problemas.append("{} sem os participantes {}, que têm gravações de teste do "
                             "Personalizado".format(ARQUIVO_DO_TREINO_POR_SESSAO, faltam))
    return problemas


def acertos_contra_a_avaliacao(diretorio, linhas):
    """O que não confere entre o `acertos.csv` e o `avaliacao.json` (campos 18 e 22).

    1. O SHA-256 do `acertos.csv` tem de ser o gravado pela avaliação oficial em
       `metadados.acertos_csv.sha256`, como já se faz com o igualado.
    2. O Genérico só falta inteiro para um participante quando a avaliação registrou a pane do
       transcritor dele (`pane_do_transcritor` no registro do participante): é a falha total do
       campo 22, e o exportador omite essas linhas. Sem a pane registrada, a ausência é insumo
       incompleto. Pane registrada com linhas do Genérico presentes também não confere.
    """
    caminho = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    try:
        with open(caminho, encoding="utf-8") as f:
            avaliacao = json.load(f)
    except (OSError, ValueError) as e:
        return ["{} ilegível: {}".format(ARQUIVO_DA_AVALIACAO, e)]
    if not isinstance(avaliacao, dict):
        return ["{} não é um objeto JSON".format(ARQUIVO_DA_AVALIACAO)]
    problemas = []
    declarado = ((avaliacao.get("metadados") or {}).get("acertos_csv") or {}).get("sha256")
    if not declarado:
        problemas.append("{} sem o sha256 do acertos.csv (metadados.acertos_csv.sha256)".format(
            ARQUIVO_DA_AVALIACAO))
    else:
        lido = _sha256_do_arquivo(os.path.join(diretorio, "acertos.csv"))
        if lido != declarado:
            problemas.append("o sha256 do acertos.csv ({}) difere do declarado no {} ({})".format(
                lido[:12], ARQUIVO_DA_AVALIACAO, str(declarado)[:12]))
    pane = {str(r.get("participante")): r.get("pane_do_transcritor") is True
            for r in (avaliacao.get("registros") or []) if isinstance(r, dict)}
    com_personalizado = {l["pessoa"] for l in linhas if l.get("condicao") == "personalizado"}
    com_generico = {l["pessoa"] for l in linhas if l.get("condicao") == "generico"}
    sem_pane = sorted(p for p in com_personalizado - com_generico if not pane.get(p))
    if sem_pane:
        problemas.append("sem nenhuma linha do Genérico para {} e sem a pane do transcritor "
                         "registrada no {} (campo 22: só a falha total registrada tira o "
                         "participante)".format(sem_pane, ARQUIVO_DA_AVALIACAO))
    pane_com_linhas = sorted(p for p in com_generico if pane.get(p))
    if pane_com_linhas:
        problemas.append("pane do transcritor registrada no {} para {}, que têm linhas do "
                         "Genérico no acertos.csv".format(ARQUIVO_DA_AVALIACAO, pane_com_linhas))
    return problemas


def texto_dos_insumos_ausentes(ausentes):
    return ("no modo pré-registrado a análise exige os arquivos que a avaliação oficial "
            "grava para a hipótese 1, e falta(m) em <dir_dados>: {}. Um arquivo ausente não "
            "vira \"sem veredito\" nem \"sem estimativa\" (campos 18 e 20); confira a pasta "
            "gravada pela avaliação oficial (docs/input_files.md)".format(
                "; ".join("{} ({})".format(a, papel) for a, papel in ausentes)))


def arquivos_de_entrada(chaves):
    """Os arquivos que a execução lê em <dir_dados>, para `procedencia.entradas`: o
    `acertos.csv`, os nomeados nas chaves e os das constantes `ARQUIVO*` dos módulos (o
    `avaliacao.json` entre eles)."""
    from . import exploratorias, h1, h1b, h2, leitura, sensibilidades_h1

    def _e_entrada(v):
        return isinstance(v, str) and v.endswith((".csv", ".json")) and os.sep not in v

    nomes = {v for v in chaves.values() if _e_entrada(v)}
    for modulo in (leitura, h1b, h1, sensibilidades_h1, h2, exploratorias):
        nomes |= {v for k, v in vars(modulo).items() if k.startswith("ARQUIVO_") and _e_entrada(v)}
    nomes |= {a for a, _nome in exploratorias.ARQUIVOS_DOS_ITENS_15_A_18.values()}
    return ["acertos.csv"] + sorted(nomes - {"acertos.csv"})


def _ler_chaves_da_linha_de_comando(ap, a, congeladas):
    chaves = {}
    for k, padrao in chaves_do_programa(congeladas).items():
        if k in CHAVES_SO_NO_ARQUIVO:
            valor = getattr(a, k)
            chaves[k] = padrao if valor is None else str(valor)
            continue
        valor = getattr(a, k)
        if isinstance(padrao, bool):
            chaves[k] = str(valor).lower() in ("true", "1", "sim")
        else:
            chaves[k] = type(padrao)(valor)
    return chaves


def _estado_e_nome(estado):
    return {"sustentada": "sustentada", "nao_sustentada": "não sustentada",
            "sem_veredito": "sem veredito", "nao_testada": "sem veredito (não testada, só descrição)"}[estado]


def _argumentos():
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="--hashes, sozinha no lugar dos outros argumentos, imprime o SHA-256 de cada "
               "arquivo do programa e o do conjunto, e sai.")
    ap.add_argument("dados")
    ap.add_argument("saida")
    for chave, padrao in CHAVES.items():
        ap.add_argument("--" + chave, default=padrao,
                        type=str if isinstance(padrao, bool) else type(padrao),
                        help=argparse.SUPPRESS)
    for chave in CHAVES_SO_NO_ARQUIVO:
        # o padrão é o valor do arquivo congelado, lido depois
        ap.add_argument("--" + chave, default=None, type=str, help=argparse.SUPPRESS)
    ap.add_argument("--modo", choices=MODOS, default="pre_registrado",
                    help="pre_registrado (padrão) recusa chave diferente do arquivo "
                         "congelado e árvore Git suja; em_verificacao usa as mesmas chaves "
                         "sem exigir commit; exploratorio aceita chave diferente "
                         "(--nome_da_chave valor, com os nomes de analise/chaves.json). "
                         "Cada modo grava o seu rótulo no JSON.")
    return ap, ap.parse_args()


def _chaves_e_git(ap, a, congeladas):
    """(chaves, chaves fora do arquivo, estado do Git), com as recusas do modo (campo 18)."""
    chaves = _ler_chaves_da_linha_de_comando(ap, a, congeladas)
    fora_do_arquivo = sorted(k for k in chaves if chaves[k] != congeladas[k])
    if fora_do_arquivo and a.modo in ("pre_registrado", "em_verificacao"):
        ap.error(
            "modo {}: {} diferente(s) do arquivo congelado {}. Neste modo a análise só "
            "roda com as chaves registradas; para explorar, use --modo exploratorio.".format(
                a.modo.replace("_", "-"),
                ", ".join("{}={!r} (registrado: {!r})".format(
                    k, chaves[k], congeladas[k]) for k in fora_do_arquivo),
                os.path.basename(ARQUIVO_DAS_CHAVES)))
    if fora_do_arquivo:
        print("Atenção: modo exploratório, chaves fora do registro: {}. Este resultado não "
              "é a análise pré-registrada.".format(", ".join(fora_do_arquivo)))
    git_agora = estado_do_git()
    sem_commit = git_agora.get("motivo") or "{} arquivo(s) alterado(s)".format(
        git_agora.get("arquivos_alterados"))
    if a.modo == "pre_registrado" and git_agora.get("arvore_limpa") is not True:
        ap.error(
            "a análise pré-registrada exige um clone com a árvore Git limpa, e não é o caso "
            "({}). O resultado precisa apontar para um commit; numa cópia sem Git, ou com "
            "arquivos alterados, use --modo em_verificacao (o JSON sai rotulado \"análise "
            "em verificação\").".format(sem_commit))
    if git_agora.get("arvore_limpa") is not True:
        print("Atenção: árvore Git não limpa ou estado desconhecido ({}): este JSON não "
              "aponta para um commit.".format(sem_commit))
    return chaves, fora_do_arquivo, git_agora


def _config_conferido(chaves, modo):
    """(config, bloco da escolha forçada, bloco das grafias). ValueError se o config.yaml
    discorda das chaves num modo que não aceita a discordância."""
    conferir_constantes_da_h1(chaves)
    config = None
    if os.path.exists(caminho_do_config()):
        import yaml
        with open(caminho_do_config(), encoding="utf-8") as f:
            config = yaml.safe_load(f) or {}
    else:
        print("Atenção: config.yaml ausente ao lado do programa; as conferências "
              "contra ele não foram feitas.")
    conferir_lista_de_configuracoes_no_config(config, modo)
    escolha_forcada_no_config = conferir_escolha_forcada_no_config(chaves, config, modo)
    conferir_regras_com_uma_implementacao(chaves)
    grafias_no_config = conferir_grafias_no_config(chaves, config, modo)
    if escolha_forcada_no_config.get("concordam") is False:
        print("Atenção: modo exploratório, condicoes.whisper_forcado.ligado do config.yaml "
              "discorda da chave congelada.")
    if grafias_no_config.get("concordam") is False:
        print("Atenção: modo exploratório, as sequências da escolha forçada no config.yaml "
              "não são as congeladas.")
    return config, escolha_forcada_no_config, grafias_no_config


def _hipotese_1(pp, pp_do_grupo, linhas, chaves, config, a):
    """(h1a, h1b, h1c, decisão) da hipótese 1 (campos 03, 18 e 20).

    As três partes são sempre calculadas; a regra registrada (Holm sobre a 1a e a 1b, depois a
    1c) decide o nível de cada uma e se a 1c vale como veredito ou sai só como descrição. Parte
    sem veredito sai sem t, sem valor p e sem o intervalo de 92 %.
    """
    h1a = teste_da_h1a(pp_do_grupo, chaves)
    pessoas_da_1a = list(h1a["participantes_usados"])
    frases_registradas, fonte_das_frases = frases_registradas_para_a_1a(
        config, linhas, a.modo)
    h1b = h1b_na_analise(pessoas_da_1a, linhas, chaves, a.dados, modo=a.modo)
    h1c = h1c_na_analise(pessoas_da_1a, linhas, chaves, a.dados, frases_registradas,
                         fonte_das_frases, modo=a.modo)
    decisao_da_h1 = sequencia_confirmatoria_da_h1(
        h1a, h1b, h1c, chaves, frases_registradas, pp,
        # sem treino_por_sessao.csv o modo pré-registrado já parou (INSUMOS_OBRIGATORIOS); nos
        # outros modos a elegibilidade segue sem a conferência do treino, com o aviso
        fonte_das_frases=fonte_das_frases)
    partes = decisao_da_h1["partes"]
    veredito_de = {"sustentada": True, "nao_sustentada": False}

    estado_1a = partes["1a"]["estado"]
    h1a.update(estado=estado_1a, rotulo_de_amostra=partes["1a"]["rotulo_de_amostra"],
               nivel_do_teste=partes["1a"]["nivel_do_teste"])
    if estado_1a == "sem_veredito":
        # os motivos de "sem veredito" são conferidos antes do teste (campo 20)
        h1a.update(veredito=None, resultado="sem veredito", status="sem_veredito",
                   motivo=partes["1a"]["motivo"])
        if "teste" in h1a:
            h1a["teste"] = partes["1a"]["teste"]
        h1a["testes_ao_lado"] = {
            "calculado": False,
            "motivo": "a 1a ficou sem veredito: os testes ao lado não são calculados"}
    else:
        # o veredito é o da regra registrada (Holm a 2 % ou 4 %); o `teste` guarda o t a 4 %
        h1a.update(veredito=veredito_de[estado_1a], resultado=_estado_e_nome(estado_1a),
                   status=estado_1a)
        if "teste" in h1a:
            # parte com veredito: o intervalo de 92 %, sem o de 95 % (campo 18)
            h1a["teste"] = partes["1a"]["teste"]
        # os testes ao lado comparam-se ao nível em que a 1a foi testada (2 % ou 4 %)
        h1a["testes_ao_lado"] = testes_ao_lado_da_1a(
            h1a.get("ganho_por_participante") or {}, h1a.get("teste"),
            alfa=partes["1a"]["nivel_do_teste"])
    estado_1b = partes["1b"]["estado"]
    h1b = dict(h1b, papel_na_h1=partes["1b"]["papel_na_h1"], estado=estado_1b,
               nivel_do_teste=partes["1b"]["nivel_do_teste"],
               veredito=veredito_de.get(estado_1b), resultado=_estado_e_nome(estado_1b),
               motivo=partes["1b"]["motivo"] or h1b.get("motivo"),
               motivo_da_estimativa=partes["1b"]["motivo_da_estimativa"])
    if "teste" in h1b:
        h1b["teste"] = partes["1b"]["teste"]
    # o teste bruto da 1c (os três valores p) fica só onde a regra registrada lhe dá veredito
    h1c = dict({k: v for k, v in h1c.items() if k != "teste_da_parte"},
               estado=partes["1c"]["estado"], resultado=_estado_e_nome(partes["1c"]["estado"]),
               veredito=veredito_de.get(partes["1c"]["estado"]),
               nivel_do_teste=partes["1c"]["nivel_do_teste"],
               p_da_parte=partes["1c"]["p_da_parte"], motivo=partes["1c"]["motivo"],
               por_versao=partes["1c"]["por_versao"])
    frases = {"frases": frases_registradas, "fonte": fonte_das_frases}
    return h1a, h1b, h1c, decisao_da_h1, frases


def _procedencia(a, chaves, config, hash_das_chaves, git_agora, do_config):
    escolha_forcada_no_config, grafias_no_config = do_config
    return {
        "semente": SEMENTE,
        "programa": hashes_do_programa(),
        "arquivo_das_chaves": os.path.basename(ARQUIVO_DAS_CHAVES),
        "hash_das_chaves": hash_das_chaves,
        "marcas_a_preencher": marcas_a_preencher(chaves),
        "escolha_forcada_no_config": escolha_forcada_no_config,
        "grafias_da_escolha_forcada_no_config": grafias_no_config,
        "hash_do_config": (_sha256_do_arquivo(caminho_do_config())
                           if config is not None else None),
        "entradas": hashes_das_entradas(a.dados, arquivos_de_entrada(chaves)),
        "git": git_agora,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": __import__("scipy").__version__,
    }


def _exploratorias(a, linhas, chaves, pp, dentro, sem_uma_sessao, grupos, h1a):
    """Campo 23: os dezenove itens exploratórios, sem valor p e sem veredito, com a numeração do
    registro na chave `fonte` de cada bloco. As sensibilidades da hipótese 1 (itens 2 a 7) ficam
    em `sensibilidades_da_h1`.
    """
    pessoas_da_1a = list(h1a["participantes_usados"])
    descritos = dentro + sem_uma_sessao
    confusao = matriz_de_confusao(linhas)
    return {
        "acerto_absoluto": acerto_absoluto(
            linhas, a.dados, descritos, grupos, chaves,
            igualado_menos_generico(pessoas_da_1a, linhas, chaves, a.dados)),
        "entre_pessoas_completo_exploratorio": entre_pessoas_completo_exploratorio(
            pessoas_da_1a, linhas, chaves, a.dados),
        "centragem_por_falante": centragem_por_falante_exploratoria(
            pessoas_da_1a, linhas, chaves, a.dados),
        "grupo_tipico": grupo_tipico_ao_lado({p: pp[p] for p in dentro}, grupos, linhas,
                                             chaves),
        "curva_de_treino": curva_de_treino_na_analise(h1a, linhas, chaves, a.dados),
        "por_frase": descricao_por_frase(confusao),
        "matriz_de_confusao": confusao,
        "servico_plataforma_e_local": servico_plataforma_e_local(a.dados, descritos, grupos),
        "comparacoes_15_a_18": comparacoes_15_a_18(linhas, a.dados, pessoas_da_1a, chaves),
        "sinais_opostos_entre_sessoes": sinais_opostos_entre_sessoes(pp),
        "escala_de_inteligibilidade_em_contexto": escala_de_inteligibilidade_em_contexto(
            a.dados, descritos, grupos),
        "ics_e_acerto": ics_e_acerto(a.dados, pp, h1a),
        "configuracao_padrao_por_grupo": configuracao_padrao_por_grupo(a.dados, grupos),
        "sessoes_no_mesmo_dia": sessoes_no_mesmo_dia(a.dados),
        "intervalo_entre_sessoes": intervalo_entre_sessoes(a.dados),
    }


def _inteligibilidade_com_figura(resultado, a, pp, dentro, grupos):
    """Campo 23, item 13, com duas figuras: a interna, com a cor pelo sistema do aparelho (item
    14), e a pública, sem cor por sistema. Com o ganho publicado por código, a cor ligaria o
    ponto de um adolescente ao aparelho dele (campo 16: nenhum dado de caracterização ligado a
    um adolescente nos relatos públicos; `docs/data_policy.md`).

    Aqui só se calcula: devolve as figuras a gravar, [(caminho, sistemas)], que `_gravar` grava
    depois de todo o cálculo (campo 24: uma parada não deixa resultado gravado)."""
    inteligibilidade = inteligibilidade_e_ganho(a.dados, pp, dentro, grupos)
    resultado["inteligibilidade_e_ganho"] = inteligibilidade
    if not inteligibilidade["disponivel"]:
        return []
    base = os.path.splitext(a.saida)[0]
    inteligibilidade["figura"] = base + "_inteligibilidade.png"
    inteligibilidade["figura_publica"] = base + "_inteligibilidade_sem_cor.png"
    return [(inteligibilidade["figura"], sistema_do_aparelho_por_participante(a.dados, pp)),
            (inteligibilidade["figura_publica"], None)]


def _gravar(resultado, a, hash_das_chaves, figuras=()):
    """Grava as figuras e o JSON, nessa ordem, só depois de todo o cálculo e do resumo na tela.

    Campo 24: a análise só roda de novo antes de qualquer resultado ser gravado. Toda parada
    (`SystemExit` com mensagem, código 3, entre elas `ErroForaDosMotivosRegistrados`) acontece
    antes daqui, e o JSON é montado em texto antes do primeiro arquivo; por isso uma parada não
    deixa figura nem JSON desta execução."""
    texto = json.dumps(resultado, ensure_ascii=False, indent=1,
                       default=lambda o: None if isinstance(o, float) and not np.isfinite(o)
                       else str(o))
    for caminho, sistemas in figuras:
        figura_inteligibilidade_e_ganho(resultado["inteligibilidade_e_ganho"], caminho,
                                        sistemas=sistemas)
    with open(a.saida, "w", encoding="utf-8") as f:
        f.write(texto)
    print("\nJSON: {}  (programa: {}, chaves: {}, modo: {})".format(
        a.saida, resultado["procedencia"]["programa"]["sha256_do_conjunto"][:16],
        hash_das_chaves[:16], a.modo))


def main():
    """A linha de comando. Recusa de conteúdo (`SystemExit` com mensagem, levantada pelas
    leituras) sai com código 3, como as demais recusas; `argparse` continua com o código 2."""
    try:
        return _main()
    except SystemExit as e:
        if isinstance(e.code, str):
            print("Erro: " + e.code, file=sys.stderr)
            return 3
        raise


def _main():
    if sys.argv[1:] == ["--hashes"]:
        programa = hashes_do_programa()
        for arquivo, sha in programa["arquivos"].items():
            print("{}  {}".format(sha, arquivo))
        print("{}  conjunto".format(programa["sha256_do_conjunto"]))
        return 0
    ap, a = _argumentos()
    try:
        congeladas, hash_das_chaves = chaves_congeladas()
    except (OSError, ValueError) as e:
        print("Erro: " + str(e), file=sys.stderr)
        return 3
    chaves, fora_do_arquivo, git_agora = _chaves_e_git(ap, a, congeladas)
    try:
        config, *do_config = _config_conferido(chaves, a.modo)
    except (OSError, ValueError) as e:
        print("Erro: " + str(e), file=sys.stderr)
        return 3
    pendencias = pendencias_do_congelamento(chaves, config)
    rotulo_da_execucao = rotulo_do_modo(fora_do_arquivo, a.modo, pendencias)
    if pendencias:
        print("Atenção: esta versão do programa ainda não é a congelada; falta: {}.".format(
            "; ".join(pendencias.values())))

    try:
        linhas = ler(a.dados)
        treino_por_sessao = ler_treino_por_sessao(a.dados)
    except ValueError as e:
        print("Erro: " + str(e), file=sys.stderr)
        return 3
    fora_das_doze = rotulos_fora_das_frases_registradas(config, linhas, a.modo)
    if fora_das_doze:
        print("Erro: rótulo(s) de frase fora das doze frases registradas (frases_alvo do "
              "config.yaml): {}. O desfecho é sobre as doze frases (campos 03 e 17), e a "
              "análise para.".format(fora_das_doze), file=sys.stderr)
        return 3
    commit_av, motivo_do_commit_av = commit_da_avaliacao(a.dados)
    if not commit_av and a.modo == "pre_registrado":
        print("Erro: {}; no modo pré-registrado a análise exige o commit gravado pela "
              "avaliação oficial, que liga o acertos.csv ao programa que o fez (campo "
              "18).".format(motivo_do_commit_av), file=sys.stderr)
        return 3
    if commit_av and commit_av != git_agora.get("commit"):
        texto = ("o avaliacao.json foi gravado pela avaliação no commit {}, e a análise roda "
                 "no commit {}".format(commit_av, git_agora.get("commit")))
        if a.modo == "pre_registrado":
            print("Erro: {}; no modo pré-registrado a avaliação e a análise vêm do mesmo "
                  "commit.".format(texto), file=sys.stderr)
            return 3
        print("Atenção: {}.".format(texto))
    ausentes = insumos_obrigatorios_ausentes(a.dados)
    if ausentes and a.modo == "pre_registrado":
        print("Erro: " + texto_dos_insumos_ausentes(ausentes) + ".", file=sys.stderr)
        return 3
    incompletos = insumos_incompletos(a.dados, linhas, treino_por_sessao)
    if incompletos and a.modo == "pre_registrado":
        print("Erro: no modo pré-registrado os arquivos que a avaliação oficial grava para a "
              "hipótese 1 têm de estar completos, e não estão: {}. Um arquivo incompleto não "
              "vira \"sem veredito\" nem \"sem estimativa\" (campos 18 e 20).".format(
                  "; ".join(incompletos)), file=sys.stderr)
        return 3
    if a.modo == "pre_registrado":
        sem_conferencia = acertos_contra_a_avaliacao(a.dados, linhas)
        if sem_conferencia:
            print("Erro: no modo pré-registrado o acertos.csv tem de ser o que a avaliação "
                  "oficial gravou, e não confere: {}. A análise para (campos 18, 20 e "
                  "22).".format("; ".join(sem_conferencia)), file=sys.stderr)
            return 3
    grupos = grupos_por_pessoa(linhas)
    dentro, sem_uma_sessao, motivos = elegiveis(linhas, chaves, treino_por_sessao)
    diferentes = gravacoes_de_teste_diferentes(linhas) + gravacoes_dos_comparadores_diferentes(
        a.dados, linhas, ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO, ARQUIVO_DA_ESCOLHA_FORCADA,
        exigidos=so_o_grupo_confirmatorio(dentro, grupos))
    if diferentes and a.modo == "pre_registrado":
        print("Erro: os sistemas não têm as mesmas gravações de teste, e no modo "
              "pré-registrado a análise para (campo 18). {}.".format(
                  texto_das_gravacoes_diferentes(diferentes)), file=sys.stderr)
        return 3
    if diferentes:
        print("Atenção: os sistemas não têm as mesmas gravações de teste ({}); a gravação "
              "que falta num sistema não forma par. No modo pré-registrado a análise "
              "para.".format(texto_das_gravacoes_diferentes(diferentes)))
    fora_da_h2 = _exigir_indice_nas_frases_de_consistencia(linhas, chaves)
    tem_causa = causa_disponivel(linhas)
    if treino_por_sessao is None:
        print("Atenção: sem {}: as sessões de treino feitas (campo 20) não foram "
              "conferidas; no modo pré-registrado a análise para.".format(ARQUIVO_DO_TREINO_POR_SESSAO))

    print(rotulo_da_execucao + ("" if a.modo == "pre_registrado"
                                else " (não é a análise pré-registrada)"))
    print("  {} linha(s), {} participante(s)".format(
        len(linhas), len({l["pessoa"] for l in linhas})))

    entradas_da_h2 = carregar_entradas_da_h2(a.dados, chaves)
    pp = por_participante(linhas, dentro + sem_uma_sessao, chaves)
    # A hipótese 1 e a hipótese 2 leem só o grupo com AFI (campos 03 e 18).
    do_grupo = so_o_grupo_confirmatorio(dentro, grupos)
    pp_do_grupo = {p: pp[p] for p in do_grupo}
    pp_h2, fora_da_h1_na_h2 = participantes_da_h2(linhas, grupos, pp_do_grupo, chaves)
    h1a, h1b, h1c, decisao_da_h1, frases_registradas = _hipotese_1(
        pp, pp_do_grupo, linhas, chaves, config, a)
    pessoas_da_1a = list(h1a["participantes_usados"])

    todos_do_grupo = so_o_grupo_confirmatorio(sorted(grupos), grupos)
    fora_da_h1 = {p: motivos[p] for p in todos_do_grupo if p in motivos}
    fora_da_h1.update(h1a["fora_e_por_que"])
    resultado = {
        "legenda": {"por_participante": dict(LEGENDA_POR_PARTICIPANTE,
                                             acuracia=PAPEL_DA_ACURACIA)},
        "chaves": chaves,
        "modo": {
            "modo": a.modo,
            "chaves_fora_do_arquivo": fora_do_arquivo,
            "rotulo": rotulo_da_execucao,
            "pendencias_do_congelamento": pendencias,
            "e_a_analise_do_estudo": (
                rotulo_da_execucao == ROTULOS_DO_MODO["pre_registrada"]),
        },
        "acaso": ACASO,
        "causa": {
            "coluna_presente": tem_causa,
            "vocabulario": sorted(CAUSAS),
            "contagem": (dict(Counter(l["causa"] for l in linhas)) if tem_causa else None),
        },
        "mesmas_gravacoes_de_teste": {
            "os_sistemas_tem_as_mesmas": not diferentes, "diferentes": diferentes,
            "fonte": "pré-registro, campo 18"},
        "elegibilidade": {
            "regra": chaves["elegibilidade_h1"],
            "elegiveis": pessoas_da_1a,
            "fora": fora_da_h1,
            "sessoes_de_treino_verificadas": treino_por_sessao is not None,
            "fonte": "pré-registro, campo 20",
        },
        "empate": resumo_do_empate(linhas, chaves),
        "grupo_confirmatorio": {
            "grupo": GRUPO_CONFIRMATORIO,
            "participantes": todos_do_grupo,
            "fonte": "pré-registro, campos 03 e 18: as hipóteses 1 e 2 são sobre os "
                     "adolescentes com AFI",
        },
        "frases_registradas": frases_registradas,
        "h1_registrada": decisao_da_h1,
        "h1a": h1a,
        "h1b": h1b,
        "h1c": h1c,
        "comparacao_secundaria_large_v3": comparacao_secundaria_large_v3(
            pessoas_da_1a, linhas, chaves, a.dados, frases_registradas["frases"],
            frases_registradas["fonte"], modo=a.modo),
        "sensibilidades_da_h1": sensibilidades_da_h1(
            linhas, a.dados, pessoas_da_1a, decisao_da_h1["partes"], chaves, a.modo),
        "nivel_individual": categorias_individuais(pp, pessoas_da_1a),
        "acuracia_secundaria": acuracia_secundaria(pp, pessoas_da_1a),
        "por_participante": pp,
        "h2": dict(h2(_linhas_da_h2(linhas, fora_da_h2), pp_h2, chaves,
                      entradas=entradas_da_h2),
                   fora_da_h2=fora_da_h2,
                   participantes_nao_elegiveis_para_a_h1=fora_da_h1_na_h2),
    }
    resultado.update(_exploratorias(a, linhas, chaves, pp, dentro, sem_uma_sessao, grupos, h1a))
    resultado["procedencia"] = _procedencia(
        a, chaves, config, hash_das_chaves, git_agora, do_config)
    resultado["procedencia"]["commit_da_avaliacao"] = {
        "commit": commit_av, "igual_ao_da_analise": (
            None if commit_av is None else commit_av == git_agora.get("commit")),
        "motivo": motivo_do_commit_av}
    resultado["fluxo_de_participantes"] = fluxo_de_participantes(
        a.dados, linhas, grupos, motivos, {
            "h1": h1a["fora_e_por_que"],
            "h2": fora_da_h2,
            "h2_entre_participantes": resultado["h2"]["entre_participantes"]["fora"],
            "grupo_tipico": resultado["grupo_tipico"]["fora"],
        })
    from .leitura import medidas_da_pagina_ao_lado
    resultado["medidas_da_pagina"] = medidas_da_pagina_ao_lado(a.dados, pp)
    figuras = _inteligibilidade_com_figura(resultado, a, pp, dentro, grupos)
    imprimir_resumo(resultado)
    _gravar(resultado, a, hash_das_chaves, figuras)
    return 0


def imprimir_resumo(resultado):
    """O resumo que vai para a tela: elegibilidade, as três partes, a leitura e a hipótese 2."""
    eleg = resultado["elegibilidade"]
    print("  hipótese 1: {} elegível(is); fora: {}".format(
        len(eleg["elegiveis"]), len(eleg["fora"])))
    for p, m in sorted(eleg["fora"].items()):
        print("    {}: {}".format(p, m))
    t = resultado["h1a"].get("teste") or {}
    if resultado["h1a"].get("estado") != "sem_veredito" and t.get("p") is not None:
        print("  1a: ganho médio {:+.4f}, t = {:.3f}, gl = {}, p unilateral = {:.4g}, "
              "IC 92% [{:+.4f}; {:+.4f}]".format(
                  t["ganho"], t["t"], t["gl"], t["p"], *t["intervalo_do_teste"]["limites"]))
    ao_lado = resultado["h1a"]["testes_ao_lado"]
    if ao_lado.get("calculado"):
        print("  1a, ao lado (não decide): permutação de sinais p = {}".format(
            ao_lado["permutacao_de_sinais"].get("p")))
    partes = resultado["h1_registrada"]["partes"]
    for nome in ("1a", "1b", "1c"):
        parte = partes[nome]
        nivel = parte.get("nivel_do_teste")
        print("  hipótese {} [{}{}]: {}{}{}".format(
            nome, "veredito" if parte["papel_na_h1"] == "veredito" else "só descrição",
            ", testada a {:g}%".format(100 * nivel) if nivel else "",
            _estado_e_nome(parte["estado"]),
            " [{}]".format(parte["rotulo_de_amostra"]) if parte.get("rotulo_de_amostra")
            else "", ": " + str(parte["motivo"]) if parte.get("motivo") else ""))
    leitura = resultado["h1_registrada"]["leitura"]
    print("  leitura da hipótese 1: {}{} ({})".format(
        leitura["leitura"], ", " + leitura["rotulo_de_amostra"]
        if leitura.get("rotulo_de_amostra") else "", leitura["texto"]))
    large = resultado["comparacao_secundaria_large_v3"]
    print("  large-v3 (secundária, sem p e sem veredito): {}".format(
        "ganho médio {:+.4f}, IC 95% [{:+.4f}; {:+.4f}]".format(
            large["ganho_medio"], *large["intervalo_95"]["limites"])
        if large.get("disponivel") and large.get("intervalo_95") else large.get("motivo")))
    principal = resultado["h2"]["principal"]
    print("  hipótese 2 (exploratória): {}".format(
        "correlação parcial {:+.4f}, p unilateral {:.4g}".format(
            principal["correlacao_parcial"], principal["p"])
        if principal.get("p") is not None else
        "correlação parcial {}, sem p: {}".format(
            "{:+.4f}".format(principal["correlacao_parcial"])
            if principal.get("correlacao_parcial") is not None else "não calculada",
            principal.get("motivo"))))
    for p, m in sorted((resultado["h2"].get("fora_da_h2") or {}).items()):
        print("    {}: {}".format(p, m))
