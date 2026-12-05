"""Leitura do acertos.csv e dos arquivos ao lado dele, procedência, frase avaliável e
elegibilidade pelas sessões (campos 16, 18, 20 e 22 do pré-registro).
"""
import csv
import hashlib
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import date

import numpy as np

from .chaves import (
    CAUSAS, CAUSAS_QUE_NAO_SAO_GRAVACAO, CAUSA_AUSENTE, N_FRASES, PASTA_DA_ANALISE, RAIZ,
    SEPARADOR_DO_EMPATE)
from .sequencia_h1 import VERSOES_DA_1C


def ler_acerto(bruto, n_frases=N_FRASES):
    """O acerto gravado ("0", "1" ou "1/t") como número.

    "1/t" é o crédito de uma gravação em que a frase-alvo empatou na maior nota com outras t - 1
    frases, com 2 <= t <= `n_frases`. Qualquer outra forma (decimal, fração com numerador
    diferente de 1, t fora da faixa) é recusada com ValueError: a fração é escrita exata para
    poder ser conferida, e um decimal truncado não se distingue de um valor errado. Número já
    lido (0, 1 ou fração) passa pela mesma conferência.
    """
    if isinstance(bruto, (int, float, np.integer, np.floating)) and not isinstance(
            bruto, bool):
        valor = float(bruto)
        if valor in (0.0, 1.0):
            return valor
        t = int(round(1.0 / valor)) if valor > 0 else 0
        if 2 <= t <= n_frases and abs(valor - 1.0 / t) < 1e-12:
            return 1.0 / t
        raise ValueError("acerto {!r}: vale 0, 1 ou 1/t com t entre 2 e {}".format(
            bruto, n_frases))
    texto = str(bruto).strip()
    if texto in ("0", "1"):
        return float(texto)
    if texto.startswith("1/") and texto[2:].isdigit():
        t = int(texto[2:])
        if 2 <= t <= n_frases:
            return 1.0 / t
    raise ValueError("acerto {!r}: vale \"0\", \"1\" ou \"1/t\" com t entre 2 e "
                     "{}".format(bruto, n_frases))


def empatadas_do_predito(predito):
    """As frases empatadas listadas em `predito` ("a|b|c"), ou [] sem empate."""
    texto = str(predito or "")
    if SEPARADOR_DO_EMPATE not in texto:
        return []
    return texto.split(SEPARADOR_DO_EMPATE)


def conferir_acerto_com_o_empate(l, numero_da_linha):
    """Recusa a linha cujo acerto não bate com o empate registrado em `predito`.

    Com t frases em `predito` (empate na maior nota), o acerto é 1/t se a frase-alvo está entre
    elas e 0 se não está. Sem empate, o acerto é 0 ou 1. A conferência vale com ou sem a coluna
    `causa`.
    """
    acerto = ler_acerto(l["acerto"])
    empatadas = empatadas_do_predito(l.get("predito"))
    if empatadas:
        if len(set(empatadas)) != len(empatadas) or len(empatadas) < 2:
            raise ValueError("linha {}: `predito` {!r} não é uma lista de frases "
                             "empatadas distintas".format(numero_da_linha,
                                                          l.get("predito")))
        esperado = 1.0 / len(empatadas) if l["frase"] in empatadas else 0.0
        if abs(acerto - esperado) > 1e-12:
            raise ValueError(
                "linha {}: {} frases empatadas em `predito` ({}) e acerto {!r}; o "
                "acerto teria de ser {}".format(
                    numero_da_linha, len(empatadas), l.get("predito"), l["acerto"],
                    "1/{}".format(len(empatadas)) if esperado else "0"))
    elif acerto not in (0.0, 1.0):
        raise ValueError(
            "linha {}: acerto {!r} fracionário sem as frases empatadas em "
            "`predito`".format(numero_da_linha, l["acerto"]))
    return acerto


def _normalizar_causa(linhas, tem_coluna):
    """Põe `causa` em toda linha: um valor do vocabulário, ou `None`. Devolve True se o
    arquivo traz a causa.

    Três estados: coluna ausente ou inteiramente vazia (todas as causas ficam `None`: o motivo
    de cada erro é desconhecido); coluna preenchida em todas as linhas de reconhecimento
    (cada causa é conferida contra o vocabulário, o acerto e o empate); coluna preenchida só
    em parte das linhas (recusado).
    """
    if not tem_coluna:
        for l in linhas:
            l["causa"] = CAUSA_AUSENTE
        return False

    # A linha de consistência não é tentativa de reconhecimento (não tem `acerto` nem
    # `predito`); `causa` vazia nela é o estado certo.
    def _e_reconhecimento(l):
        return l.get("condicao") in ("personalizado", "entre_pessoas",
                                     "generico")

    vazias, preenchidas = [], 0
    for i, l in enumerate(linhas, 2):
        if not _e_reconhecimento(l):
            l["causa"] = CAUSA_AUSENTE
            continue
        valor = (l.get("causa") or "").strip()
        if not valor:
            vazias.append(i)
        else:
            preenchidas += 1
    if vazias and preenchidas:
        raise SystemExit(
            "O acertos.csv traz a coluna `causa` só em parte das linhas: {} linha(s) "
            "têm causa e {} não têm (a primeira sem causa é a linha {}). Ou todas as "
            "linhas de reconhecimento têm a causa, ou nenhuma tem.".format(
                preenchidas, len(vazias), vazias[0]))
    if vazias or not preenchidas:
        # coluna presente e inteiramente vazia: o mesmo que coluna ausente
        for l in linhas:
            l["causa"] = CAUSA_AUSENTE
        return False

    for i, l in enumerate(linhas, 2):
        if not _e_reconhecimento(l):
            continue
        causa = (l["causa"] or "").strip()
        if causa not in CAUSAS:
            raise SystemExit(
                "Causa desconhecida {!r} na linha {} do acertos.csv, "
                "participante {!r}, frase {!r}, condição {!r}.\n\n"
                "As causas aceitas são: {}.\n"
                "Causa fora do vocabulário não é lida como 'predicao_errada': a "
                "análise para.".format(
                    causa, i, l.get("pessoa"), l.get("frase"),
                    l.get("condicao"), ", ".join(sorted(CAUSAS))))
        l["causa"] = causa
        try:
            valor = ler_acerto(l.get("acerto", ""))
        except ValueError as e:
            raise SystemExit("Linha {} do acertos.csv: {} (participante {!r}, "
                             "frase {!r}, condição {!r}).".format(
                                 i, e, l.get("pessoa"), l.get("frase"),
                                 l.get("condicao")))
        acerto = {0.0: "0", 1.0: "1"}.get(valor, "fracao")
        tem_empate = bool(empatadas_do_predito(l.get("predito")))
        if (causa == "empate_no_topo") != tem_empate:
            raise SystemExit(
                "Linha {} do acertos.csv: causa {!r} e `predito` {!r}, a causa "
                "'empate_no_topo' vai junto com as frases empatadas em `predito`, "
                "e só com ela (participante {!r}, frase {!r}, condição "
                "{!r}).".format(i, causa, l.get("predito"), l.get("pessoa"),
                                l.get("frase"), l.get("condicao")))
        if acerto == "fracao" and causa != "empate_no_topo":
            raise SystemExit(
                "Linha {} do acertos.csv diz `acerto = {}` e causa {!r}: acerto "
                "fracionário só existe no empate ('empate_no_topo').".format(
                    i, l.get("acerto"), causa))
        if acerto == "1" and causa != "acertou":
            raise SystemExit(
                "Linha {} do acertos.csv diz `acerto = 1` e causa {!r} ao "
                "mesmo tempo, participante {!r}, frase {!r}, condição {!r}.\n"
                "Acerto só aceita a causa 'acertou'.".format(
                    i, causa, l.get("pessoa"), l.get("frase"), l.get("condicao")))
        if acerto == "0" and causa == "acertou":
            raise SystemExit(
                "Linha {} do acertos.csv diz `acerto = 0` e causa 'acertou' "
                "ao mesmo tempo, participante {!r}, frase {!r}, condição "
                "{!r}.".format(i, l.get("pessoa"), l.get("frase"),
                               l.get("condicao")))
    return True


def causa_disponivel(linhas):
    """True quando toda linha de reconhecimento traz causa do vocabulário. A decisão é do
    arquivo inteiro, não de cada linha.
    """
    reconhecimento = [l for l in linhas
                      if l.get("condicao") in ("personalizado",
                                               "entre_pessoas", "generico")]
    return bool(reconhecimento) and all(l.get("causa") in CAUSAS
                                        for l in reconhecimento)


def _sha256_do_arquivo(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 16), b""):
            h.update(bloco)
    return h.hexdigest()


def hashes_das_entradas(diretorio, nomes):
    """SHA-256 e tamanho de cada arquivo de entrada. Arquivo ausente aparece com `None` e o
    motivo.
    """
    saida = {}
    for nome in nomes:
        caminho = os.path.join(diretorio, nome)
        if os.path.exists(caminho):
            saida[nome] = {"sha256": _sha256_do_arquivo(caminho),
                           "bytes": os.path.getsize(caminho)}
        else:
            saida[nome] = {"sha256": None, "motivo": "arquivo não encontrado"}
    return saida


def arquivos_do_programa(pasta=PASTA_DA_ANALISE):
    """Os arquivos do programa, relativos à pasta `analise/`: a linha de comando e os
    módulos de `estudo/`, em ordem."""
    modulos = sorted(n for n in os.listdir(os.path.join(pasta, "estudo")) if n.endswith(".py"))
    return ["analise_do_estudo.py"] + ["estudo/" + n for n in modulos]


# Código de fora de `analise/` que a análise importa (`chaves.conferir_grafias_no_config`).
ARQUIVOS_DE_SRC_DO_PROGRAMA = ("src/escolha_forcada.py",)


def _caminho_em_src(relativo, pasta):
    """O arquivo de `src/` ao lado de `pasta`, ou, sem ele, o que o import acharia."""
    ao_lado = os.path.join(pasta, os.pardir, *relativo.split("/"))
    if os.path.exists(ao_lado):
        return ao_lado
    if RAIZ not in sys.path:
        sys.path.insert(0, RAIZ)
    spec = importlib.util.find_spec(relativo[:-len(".py")].replace("/", "."))
    return spec.origin if spec is not None else None


def hashes_do_programa(pasta=PASTA_DA_ANALISE):
    """SHA-256 de cada arquivo do programa e o do conjunto.

    O programa é a linha de comando, os módulos de `estudo/` e o código de `src/` que eles
    importam (`ARQUIVOS_DE_SRC_DO_PROGRAMA`). O hash do conjunto é o SHA-256 do texto com uma
    linha "caminho sha256" por arquivo, em ordem de caminho; é ele que identifica a versão do
    programa no resultado.
    """
    por_arquivo = {"analise/" + a: _sha256_do_arquivo(os.path.join(pasta, *a.split("/")))
                   for a in arquivos_do_programa(pasta)}
    for relativo in ARQUIVOS_DE_SRC_DO_PROGRAMA:
        caminho = _caminho_em_src(relativo, pasta)
        por_arquivo[relativo] = _sha256_do_arquivo(caminho) if caminho else None
    lista = "".join("{} {}\n".format(a, por_arquivo[a]) for a in sorted(por_arquivo))
    return {"arquivos": dict(sorted(por_arquivo.items())),
            "sha256_do_conjunto": hashlib.sha256(lista.encode("utf-8")).hexdigest()}


def estado_do_git(raiz=None):
    """Commit e estado da árvore em que o programa rodou.

    Fora de um repositório Git (ou sem o executável), devolve os campos `None` com o motivo.
    """
    import subprocess
    raiz = raiz or RAIZ

    def _git(*args):
        r = subprocess.run(["git", "-C", raiz] + list(args),
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise OSError((r.stderr.strip().splitlines() or ["git falhou"])[0])
        return r.stdout

    try:
        commit = _git("rev-parse", "HEAD").strip()
        sujos = [l for l in _git("status", "--porcelain",
                                 "--untracked-files=all").splitlines() if l]
    except (OSError, FileNotFoundError) as e:
        return {"commit": None, "arvore_limpa": None,
                "arquivos_alterados": None,
                "motivo": "estado do git indisponível: {}".format(e)}
    return {"commit": commit, "arvore_limpa": not sujos,
            "arquivos_alterados": len(sujos)}


def commit_da_avaliacao(diretorio):
    """(commit, motivo): o `git_commit` que a avaliação oficial gravou em `metadados` do
    avaliacao.json, ou None com o motivo de não haver."""
    caminho = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    if not os.path.exists(caminho):
        return None, "sem {}".format(ARQUIVO_DA_AVALIACAO)
    try:
        with open(caminho, encoding="utf-8") as f:
            documento = json.load(f)
    except (OSError, ValueError) as e:
        return None, "{} ilegível: {}".format(ARQUIVO_DA_AVALIACAO, e)
    metadados = documento.get("metadados") if isinstance(documento, dict) else None
    commit = metadados.get("git_commit") if isinstance(metadados, dict) else None
    if not commit:
        return None, "{} sem metadados.git_commit".format(ARQUIVO_DA_AVALIACAO)
    return str(commit).strip(), ""


def ler(diretorio):
    """As linhas do `acertos.csv`, com `acerto` (0, 1 ou 1/t), `sessao` (inteiro), `sti`
    (número ou None) e `causa` conferidos. Linha inválida interrompe a análise com o motivo.
    """
    caminho = os.path.join(diretorio, "acertos.csv")
    if not os.path.exists(caminho):
        raise SystemExit("Não achei {}.".format(caminho))
    with open(caminho, encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        colunas = list(leitor.fieldnames or [])
        linhas = list(leitor)
    _normalizar_causa(linhas, "causa" in colunas)
    _recusar_gravacao_repetida(linhas)
    for i, l in enumerate(linhas, 2):     # 2 = a primeira linha de dado
        try:
            l["acerto"] = conferir_acerto_com_o_empate(l, i)
        except (TypeError, ValueError) as e:
            raise SystemExit(
                "Linha {} do acertos.csv: 'acerto' inválido: {} (pessoa {!r}, "
                "frase {!r}, condição {!r}).".format(
                    i, e, l.get("pessoa"), l.get("frase"), l.get("condicao")))
        try:
            l["sessao"] = int(l["sessao"])
        except (TypeError, ValueError):
            raise SystemExit(
                "Linha {} do acertos.csv: 'sessao' não é inteiro "
                "(pessoa {!r}, frase {!r}, condição {!r}).".format(
                    i, l.get("pessoa"), l.get("frase"), l.get("condicao")))
        # Índice vazio: frase fora do bloco de consistência ou bloco sem índice. A contagem
        # por participante é conferida em `_exigir_indice_nas_frases_de_consistencia`.
        bruto = l.get("sti")
        if bruto is None or str(bruto).strip() == "":
            l["sti"] = None
            continue
        try:
            l["sti"] = float(bruto)
        except (TypeError, ValueError):
            raise SystemExit(
                "Índice não numérico na linha {} do acertos.csv, participante {!r}, "
                "frase {!r}, valor {!r}. Vazio quer dizer frase sem índice e é "
                "aceito; outro valor tem de ser número.".format(
                    i, l.get("pessoa"), l.get("frase"), bruto))
    _exigir_separacao_entre_o_sti_e_o_acerto(linhas)
    return linhas


def _recusar_gravacao_repetida(linhas):
    """Uma linha por pessoa, condição e gravação (campo 20: a frase avaliável conta gravações,
    não linhas). A repetição interrompe a análise com as duas linhas."""
    vistas = {}
    for i, l in enumerate(linhas, 2):
        gravacao = (l.get("gravacao") or "").strip()
        if not gravacao:
            continue
        chave = (l.get("pessoa"), l.get("condicao"), gravacao)
        if chave in vistas:
            raise SystemExit(
                "Linhas {} e {} do acertos.csv repetem a gravação {!r} do participante {!r} "
                "na condição {!r}; cada gravação tem uma linha por condição.".format(
                    vistas[chave], i, gravacao, l.get("pessoa"), l.get("condicao")))
        vistas[chave] = i


def _exigir_indice_nas_frases_de_consistencia(linhas, chaves):
    """Confere, por participante, o número de frases com índice contra as oito do bloco de
    consistência (campo 07). Devolve `{pessoa: motivo}` de quem sai só da hipótese 2, por ter
    menos frases com índice que o mínimo (campo 22). Índice em mais de oito frases interrompe
    a análise.
    """
    esperado = chaves.get("frases_de_consistencia")
    if not esperado:
        return {}
    minimo = chaves["h2_minimo_de_frases_com_indice"]
    com_indice = defaultdict(set)
    todas = defaultdict(set)
    for l in linhas:
        todas[l["pessoa"]].add(l["frase"])
        if l.get("sti") is not None:
            com_indice[l["pessoa"]].add(l["frase"])
    fora_da_h2 = {}
    for pessoa in sorted(todas):
        n = len(com_indice.get(pessoa, ()))
        if minimo <= n <= esperado:
            continue
        if n < minimo:
            fora_da_h2[pessoa] = (
                "fora só da H2: índice em {} de {} frase(s) do bloco de "
                "consistência, abaixo do mínimo de {} (pré-registro, campo 22). "
                "{} Continua na H1, que não usa o índice.".format(
                    n, esperado, minimo,
                    "Sem índice nenhum: sessões de consistência (3 e 4) "
                    "ausentes ou sem bloco válido." if n == 0 else
                    "Índice faltou onde deveria haver (STI "
                    "incalculável ou bloco inválido)."))
            continue
        raise SystemExit(
            "O participante {!r} tem índice em {} frase(s), e o bloco de "
            "consistência tem {}.\n\n"
            "Índice a mais quer dizer que ele foi calculado sobre gravação "
            "que não é de consistência (campo 07), e a correlação da hipótese 2 "
            "subiria por circularidade.".format(
                pessoa, n, esperado))
    return fora_da_h2


def _linhas_da_h2(linhas, fora_da_h2):
    """As linhas que a hipótese 2 recebe: as de quem saiu dela vão sem índice, e as células
    contam como "sem índice" na cobertura. As linhas originais seguem para a hipótese 1.
    """
    if not fora_da_h2:
        return linhas
    return [dict(l, sti=None) if l["pessoa"] in fora_da_h2 else l
            for l in linhas]

SESSOES_DE_CONSISTENCIA = (3, 4)

SESSOES_DE_TESTE = (5, 6)


def _exigir_separacao_entre_o_sti_e_o_acerto(linhas):
    """Recusa um `acertos.csv` com acerto de sessão que não é de teste: o índice da hipótese
    2 vem das sessões 3 e 4 e o acerto, das sessões 5 e 6 (campo 07).
    """
    presentes = sorted({int(l["sessao"]) for l in linhas})
    if not presentes:
        return
    fora = [s for s in presentes if s not in SESSOES_DE_TESTE]
    if fora:
        raise SystemExit(
            "O acertos.csv traz sessões que não são de teste: {}. O acerto vem só das "
            "sessões de teste {} e o índice, das sessões de consistência {} (campo "
            "07). Com as duas medidas nas mesmas gravações, a correlação da hipótese 2 "
            "subiria por circularidade.".format(
                fora, list(SESSOES_DE_TESTE), list(SESSOES_DE_CONSISTENCIA)))
    sobreposicao = set(presentes) & set(SESSOES_DE_CONSISTENCIA)
    if sobreposicao:
        raise SystemExit(
            "As sessões do acerto e as do índice se sobrepõem em {}.".format(
                sorted(sobreposicao)))


# Os sistemas do acertos.csv que a parada do campo 18 confere: os da hipótese 1. O
# Entre-pessoas completo (`entre_pessoas`) é exploratório (campo 23, item 8) e fica fora.
SISTEMAS = ("personalizado", "generico")


def gravacoes_de_teste_diferentes(linhas):
    """[{pessoa, sistemas, so_no_primeiro, so_no_segundo}] dos pares de sistemas que não têm
    as mesmas gravações de teste de um participante. Lista vazia quando todos têm.

    Campo 18: no modo pré-registrado a análise para se os três sistemas não usam as mesmas
    gravações de teste. No acertos.csv, conferem-se o Personalizado e o Genérico; o
    Entre-pessoas completo é exploratório e não para a análise (o igualado e a escolha forçada
    ficam em `gravacoes_dos_comparadores_diferentes`). A comparação é pela coluna `gravacao`;
    num arquivo sem ela, pelo número
    de linhas em cada frase e sessão. Um sistema sem nenhuma linha para o participante não
    entra aqui: é o sistema indisponível do campo 22 (o participante sai da hipótese 1, com o
    motivo). A linha marcada `gravacao_ausente` conta como linha, porque a gravação excluída
    sai dos três sistemas de uma vez.
    """
    por = defaultdict(lambda: defaultdict(Counter))
    for l in linhas:
        if l.get("condicao") in SISTEMAS:
            chave = (l["frase"], l["sessao"], l.get("gravacao") or "")
            por[l["pessoa"]][l["condicao"]][chave] += 1
    diferentes = []
    for pessoa in sorted(por):
        presentes = [s for s in SISTEMAS if por[pessoa][s]]
        for i, primeiro in enumerate(presentes):
            for segundo in presentes[i + 1:]:
                a, b = por[pessoa][primeiro], por[pessoa][segundo]
                if a != b:
                    diferentes.append({
                        "pessoa": pessoa, "sistemas": [primeiro, segundo],
                        "so_no_primeiro": sum((a - b).values()),
                        "so_no_segundo": sum((b - a).values())})
    return diferentes


def gravacoes_dos_comparadores_diferentes(diretorio, linhas, igualado, escolha_forcada,
                                          exigidos=()):
    """Como `gravacoes_de_teste_diferentes`, para os comparadores que ficam fora do
    acertos.csv: o Entre-pessoas igualado (`igualado`, rodada principal, cada sorteio) e a
    escolha forçada (`escolha_forcada`, cada uma das três versões da nota que decidem a 1c),
    contra as gravações do Personalizado. Arquivo ausente não entra: é o sistema indisponível do campo 22. Com o
    arquivo presente, cada participante de `exigidos` (os elegíveis do grupo com AFI) tem de
    estar nele; a falha total do programa fica no arquivo como linhas com `falha = 1`.
    Gravação marcada `gravacao_ausente` no acertos.csv não conta em nenhum lado.
    """
    ausentes = gravacoes_ausentes(linhas) if causa_disponivel(linhas) else set()
    ref = defaultdict(Counter)
    for l in linhas:
        if l.get("condicao") == "personalizado" and _e_gravacao(l):
            if (l["pessoa"], l.get("gravacao")) not in ausentes:
                ref[l["pessoa"]][l["gravacao"]] += 1
    diferentes = []

    def _comparar(rotulo, grupos):
        presentes = {pessoa for (pessoa, *_r) in grupos}
        for pessoa in sorted(set(exigidos) - presentes):
            if ref.get(pessoa):
                diferentes.append({
                    "pessoa": pessoa, "sistemas": ["personalizado", rotulo],
                    "so_no_primeiro": sum(ref[pessoa].values()), "so_no_segundo": 0})
        for (pessoa, *resto), contagem in sorted(grupos.items()):
            a = ref.get(pessoa, Counter())
            if a != contagem:
                nome = rotulo + (" (sorteio {})".format(resto[0]) if resto else "")
                diferentes.append({
                    "pessoa": pessoa, "sistemas": ["personalizado", nome],
                    "so_no_primeiro": sum((a - contagem).values()),
                    "so_no_segundo": sum((contagem - a).values())})

    brutas = _ler_csv_opcional(diretorio, igualado)
    if brutas is not None:
        grupos = defaultdict(Counter)
        for l in brutas:
            if (str(l.get("versao", "")).strip() == "igualado"
                    and not str(l.get("sem") or "").strip()
                    and (l.get("pessoa"), l.get("gravacao")) not in ausentes):
                grupos[(l.get("pessoa"), str(l.get("sorteio", "")).strip())][
                    l.get("gravacao")] += 1
        _comparar("entre_pessoas_igualado", grupos)
    brutas = _ler_csv_opcional(diretorio, escolha_forcada)
    if brutas is not None:
        grupos = defaultdict(lambda: defaultdict(Counter))
        for l in brutas:
            versao = str(l.get("versao") or "media_por_token").strip()
            if (versao in VERSOES_DA_1C
                    and (l.get("pessoa"), l.get("gravacao")) not in ausentes):
                grupos[versao][(l.get("pessoa"),)][l.get("gravacao")] += 1
        # cada versão da nota decide a 1c: uma versão sem nenhuma linha falta para todos
        for versao in VERSOES_DA_1C:
            _comparar("escolha_forcada ({})".format(versao), grupos[versao])
    return diferentes


def texto_das_gravacoes_diferentes(diferentes):
    """Uma frase por par de sistemas com gravações de teste diferentes."""
    return "; ".join(
        "{}: {} tem {} gravação(ões) que {} não tem, e {} tem {} que {} não tem".format(
            d["pessoa"], d["sistemas"][0], d["so_no_primeiro"], d["sistemas"][1],
            d["sistemas"][1], d["so_no_segundo"], d["sistemas"][0]) for d in diferentes)


def gravacoes_ausentes(linhas):
    """{(pessoa, gravação)} marcadas `gravacao_ausente`. Como as três condições usam a
    mesma gravação, a ausente sai das três.
    """
    return {(l["pessoa"], l["gravacao"]) for l in linhas
            if l.get("causa") == "gravacao_ausente" and l.get("gravacao")}


def _e_gravacao(l):
    """Diz se a linha é uma tentativa de reconhecimento; a marcada `gravacao_ausente` não é."""
    return l.get("causa") not in CAUSAS_QUE_NAO_SAO_GRAVACAO

ARQUIVO_DAS_DATAS = "datas_das_sessoes.csv"


def _datas_por_participante(diretorio):
    """{pessoa: {sessão: (dia da primeira gravação, dia da última)}} de
    `datas_das_sessoes.csv`, ou None se o arquivo não existe. O dia são os dez primeiros
    caracteres do carimbo ISO local da gravação; "" quando a sessão não tem data."""
    caminho = os.path.join(diretorio, ARQUIVO_DAS_DATAS)
    if not os.path.exists(caminho):
        return None
    por = defaultdict(dict)
    with open(caminho, encoding="utf-8", newline="") as f:
        for l in csv.DictReader(f):
            if l.get("banco_ilegivel"):
                continue          # sem sessão; o fluxo de participantes o lista
            por[l["pessoa"]][int(l["sessao"])] = ((l["primeira_gravacao_em"] or "")[:10],
                                                 (l["ultima_gravacao_em"] or "")[:10])
    return por


def sessoes_no_mesmo_dia(diretorio):
    """Quantas sessões abriram no mesmo dia em que a anterior terminou. Descritivo.

    A página recusa abrir sessão no mesmo dia da anterior; o envio direto é aceito e só
    aparece aqui, pela data que o banco guardou (`datas_das_sessoes.csv`, gravado por
    `src/exportar_acertos.py`). Não exclui ninguém nem muda veredito. Arquivo ausente:
    `disponivel: False`, com o motivo.
    """
    por = _datas_por_participante(diretorio)
    if por is None:
        return {"disponivel": False,
                "motivo": "{} ausente: a contagem não é feita (não se supõe zero)".format(
                    ARQUIVO_DAS_DATAS)}
    no_mesmo_dia, sem_data = {}, 0
    for pessoa, sessoes in sorted(por.items()):
        ordem = sorted(sessoes)
        for anterior, atual in zip(ordem, ordem[1:]):
            fim_anterior, inicio = sessoes[anterior][1], sessoes[atual][0]
            if not fim_anterior or not inicio:
                sem_data += 1
            elif inicio == fim_anterior:
                no_mesmo_dia.setdefault(pessoa, []).append(atual)
    return {"disponivel": True,
            "total": sum(len(v) for v in no_mesmo_dia.values()),
            "por_participante": no_mesmo_dia,
            "pares_de_sessoes_sem_data": sem_data,
            "papel": ("descritivo: sessão aberta no mesmo dia em que a anterior terminou "
                      "(a página recusa, o receptor não). Não exclui nem muda veredito.")}


def intervalo_entre_sessoes(diretorio):
    """O intervalo, em dias, entre sessões consecutivas de cada participante (campo 22).

    Para cada sessão feita depois da primeira: dias entre o dia da última gravação da sessão
    anterior feita e o dia da primeira gravação desta, lidos de `datas_das_sessoes.csv`. Sai
    por participante e sessão, com o resumo de todos os intervalos (mínimo, mediana, máximo).
    Par de sessões sem data é contado e fica sem intervalo. Arquivo ausente: `disponivel:
    False`, com o motivo. Descritivo: não entra em teste nenhum.
    """
    por = _datas_por_participante(diretorio)
    if por is None:
        return {"disponivel": False,
                "motivo": "{} ausente: o intervalo entre sessões não é calculado".format(
                    ARQUIVO_DAS_DATAS)}
    por_participante, todos, sem_data = {}, [], 0
    for pessoa, sessoes in sorted(por.items()):
        dele = {}
        ordem = sorted(sessoes)
        for anterior, atual in zip(ordem, ordem[1:]):
            fim_anterior, inicio = sessoes[anterior][1], sessoes[atual][0]
            try:
                dias = (date.fromisoformat(inicio) - date.fromisoformat(fim_anterior)).days
            except ValueError:
                sem_data += 1
                dele[str(atual)] = None
                continue
            dele[str(atual)] = {"sessao_anterior": anterior, "dias": dias}
            todos.append(dias)
        por_participante[pessoa] = dele
    return {"disponivel": True,
            "definicao": ("dias entre o dia da última gravação da sessão anterior feita e o "
                          "dia da primeira gravação da sessão"),
            "por_participante": por_participante,
            "resumo": ({"n": len(todos), "minimo": int(min(todos)),
                        "mediana": float(np.median(todos)), "maximo": int(max(todos))}
                       if todos else None),
            "pares_de_sessoes_sem_data": sem_data,
            "papel": "descritivo (campos 22 e 24): não exclui nem muda veredito",
            "fonte": "pré-registro, campo 22"}

SESSOES_DO_PARTICIPANTE_COMPLETO = {"h1": (1, 2, 5, 6), "h2": (1, 2, 3, 4, 5, 6)}


def fluxo_de_participantes(diretorio, linhas, grupos, motivos_da_elegibilidade,
                           saidas):
    """Uma entrada por participante: sessões feitas, se é completo em cada hipótese e de onde saiu,
    com o motivo. Descritivo: não exclui ninguém nem muda veredito.

    Quem está no banco e não foi avaliado no teste (doador fora da lista, participante sem
    gravação de teste válida, participante do grupo típico fora da lista) vem de `nao_avaliados`
    do `avaliacao.json`, com o grupo e o motivo que o lote gravou (campo 22).
    """
    caminho = os.path.join(diretorio, ARQUIVO_DAS_DATAS)
    sessoes = defaultdict(set)
    # banco que o exportador não conseguiu ler: a pessoa aparece, sem sessões
    ilegivel = {}
    if os.path.exists(caminho):
        with open(caminho, encoding="utf-8", newline="") as f:
            for l in csv.DictReader(f):
                if l.get("banco_ilegivel"):
                    ilegivel[l["pessoa"]] = l["banco_ilegivel"]
                    continue
                sessoes[l["pessoa"]].add(int(l["sessao"]))
        motivo_sem_sessoes = None
    else:
        motivo_sem_sessoes = ("{} ausente: sessões feitas e completude não "
                              "conferidas".format(ARQUIVO_DAS_DATAS))
    com_linha = {l["pessoa"] for l in linhas}
    nao_avaliados = _nao_avaliados_do_lote(diretorio)
    exclusoes = exclusoes_do_lote(diretorio)
    participantes = {}
    for pessoa in sorted(com_linha | set(sessoes) | set(ilegivel) | set(nao_avaliados)):
        feitas = sorted(sessoes.get(pessoa, ()))
        sem_sessoes = motivo_sem_sessoes or ilegivel.get(pessoa)
        if sem_sessoes:
            completo = {h: None for h in SESSOES_DO_PARTICIPANTE_COMPLETO}
        else:
            completo = {h: set(exigidas) <= set(feitas)
                        for h, exigidas in SESSOES_DO_PARTICIPANTE_COMPLETO.items()}
        saiu = {}
        if pessoa in ilegivel and pessoa not in com_linha:
            saiu["todas"] = ilegivel[pessoa] + ": não entra em nenhuma análise"
        elif pessoa in nao_avaliados and pessoa not in com_linha:
            saiu["avaliacao_no_teste"] = nao_avaliados[pessoa]["motivo"]
        elif pessoa not in com_linha:
            saiu["todas"] = ("gravou, mas não tem linha no acertos.csv: não entra "
                             "em nenhuma análise")
        if pessoa in motivos_da_elegibilidade:
            saiu["analise_principal"] = motivos_da_elegibilidade[pessoa]
        for nome, por_pessoa in sorted(saidas.items()):
            if pessoa in (por_pessoa or {}):
                saiu[nome] = por_pessoa[pessoa]
        participantes[pessoa] = {
            "grupo": grupos.get(pessoa, (nao_avaliados.get(pessoa) or {}).get("grupo")),
            "sessoes_feitas": None if sem_sessoes else feitas,
            "completo": completo,
            "saiu_de": saiu,
            "exclusoes": exclusoes.get(pessoa),
        }
    return {
        "sessoes_disponiveis": motivo_sem_sessoes is None,
        "motivo": motivo_sem_sessoes,
        "definicao_de_completo": {h: list(v) for h, v in
                                  SESSOES_DO_PARTICIPANTE_COMPLETO.items()},
        "participantes": participantes,
        "papel": ("descritivo: quem fez quais sessões e de onde saiu, com o motivo. "
                  "Não exclui nem muda veredito."),
        "exclusoes_fonte": (
            "pré-registro, campo 21: exclusões por classe (classe 1 na ingestão e na leitura, "
            "classe 2 na escuta) e o número de exclusões por voz de outra pessoa, por "
            "participante, somados do fluxo de gravações do {}; sem o arquivo, "
            "nulas".format(ARQUIVO_DA_AVALIACAO)),
    }


def exclusoes_do_lote(diretorio):
    """{pessoa: {classe_1_na_ingestao, classe_1_na_leitura, classe_2,
    por_voz_de_outra_pessoa, classe_3_acima_do_limite_de_duracao}} do `avaliacao.json`
    (registros e `nao_avaliados`), somados do `fluxo_de_gravacoes` de cada participante, e o
    número de gravações acima de 10 s, que ficam e são contadas (campo 21). Contagem que o
    arquivo não traz
    (resultado de outra versão do programa) sai nula; sem o arquivo, vazio.
    """
    caminho = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    if not os.path.exists(caminho):
        return {}
    with open(caminho, encoding="utf-8") as f:
        lote = json.load(f)
    registros = [(r.get("participante"), r) for r in lote.get("registros") or []]
    registros += list((lote.get("nao_avaliados") or {}).items())

    def _soma(fluxo, chave):
        if not fluxo or any(chave not in c for c in fluxo):
            return None
        return sum(int(c[chave]) for c in fluxo)

    saida = {}
    for pessoa, r in registros:
        fluxo = (r or {}).get("fluxo_de_gravacoes")
        saida[str(pessoa)] = {
            "classe_1_na_ingestao": _soma(fluxo, "excluidas_na_ingestao"),
            "classe_1_na_leitura": _soma(fluxo, "excluidas_na_leitura_classe_1"),
            "classe_2": _soma(fluxo, "excluidas_na_leitura_classe_2"),
            "por_voz_de_outra_pessoa": (r or {}).get("exclusoes_por_voz_de_outra_pessoa"),
            "classe_3_acima_do_limite_de_duracao": (
                len(r["gravacoes_com_duracao_acima_do_limite"])
                if "gravacoes_com_duracao_acima_do_limite" in (r or {}) else None),
        }
    return saida


def _nao_avaliados_do_lote(diretorio):
    """{pessoa: {grupo, motivo}} de `nao_avaliados` no `avaliacao.json`; vazio sem o arquivo ou
    sem a chave (resultado de outra versão do programa)."""
    caminho = os.path.join(diretorio, ARQUIVO_DA_AVALIACAO)
    if not os.path.exists(caminho):
        return {}
    with open(caminho, encoding="utf-8") as f:
        bloco = json.load(f).get("nao_avaliados") or {}
    return {str(p): {"grupo": (r or {}).get("grupo"),
                     "motivo": str((r or {}).get("motivo") or "sem motivo gravado")}
            for p, r in bloco.items()}


def frases_avaliaveis(linhas, chaves):
    """{pessoa: set(frases)} com pelo menos `n_min_por_frase` gravações de teste válidas.

    Campo 20: a frase é avaliável com três gravações de teste válidas, qualquer que seja o
    treino dela. A frase sai das três condições ou de nenhuma.
    """
    contagem = defaultdict(Counter)
    for l in linhas:
        if l["condicao"] == "personalizado" and _e_gravacao(l):
            contagem[l["pessoa"]][l["frase"]] += 1
    minimo = chaves["n_min_por_frase"]
    return {p: {f for f, n in c.items() if n >= minimo} for p, c in contagem.items()}

ARQUIVO_DO_TREINO_POR_SESSAO = "treino_por_sessao.csv"

MINIMO_PARA_SESSAO_DE_TREINO_FEITA = 2


def ler_treino_por_sessao(diretorio):
    """{pessoa: {sessão: maior número de gravações de treino válidas de uma frase}}.

    Lê `treino_por_sessao.csv` (pessoa, frase, sessao, validas), gravado pelo exportador.
    Devolve None se o arquivo não existe; a regra da sessão de treino feita fica então sem
    conferência, e o resultado diz isso.
    """
    brutas = _ler_csv_opcional(diretorio, ARQUIVO_DO_TREINO_POR_SESSAO)
    if brutas is None:
        return None
    saida = defaultdict(lambda: defaultdict(int))
    for i, l in enumerate(brutas, 2):
        try:
            sessao, n = int(l["sessao"]), int(l["validas"])
        except (KeyError, ValueError):
            raise ValueError("linha {} de {}: sessão e válidas têm de ser inteiros".format(
                i, ARQUIVO_DO_TREINO_POR_SESSAO))
        saida[l["pessoa"]][sessao] = max(saida[l["pessoa"]][sessao], n)
    return {p: dict(v) for p, v in saida.items()}


def sessoes_de_treino_feitas(treino_de_uma_pessoa):
    """Diz se as sessões 1 e 2 foram feitas: em cada uma, alguma frase com pelo menos duas
    gravações válidas (campo 20).
    """
    t = treino_de_uma_pessoa or {}
    return {s: t.get(s, 0) >= MINIMO_PARA_SESSAO_DE_TREINO_FEITA for s in (1, 2)}


def elegiveis(linhas, chaves, treino_por_sessao=None):
    """(dentro, sem_uma_sessao_de_teste, motivos): a parte da elegibilidade do campo 20 que se lê
    das sessões.

    Entra quem tem gravação de teste válida em cada uma das sessões 5 e 6 e as duas sessões de
    treino feitas. As outras duas condições do campo 20, o resultado do Genérico e as quatro
    frases avaliáveis, são conferidas em `teste_da_h1a`. Sem `treino_por_sessao` (arquivo
    ausente) as sessões de treino não são conferidas.
    """
    avaliaveis = frases_avaliaveis(linhas, chaves)
    sessoes = defaultdict(set)
    for l in linhas:
        if _e_gravacao(l):
            sessoes[l["pessoa"]].add(l["sessao"])
    dentro, sem_uma_sessao, motivos = [], [], {}
    for pessoa in sorted({l["pessoa"] for l in linhas}):
        if pessoa not in avaliaveis:
            motivos[pessoa] = "sem linhas de gravação do Personalizado no acertos.csv"
            continue
        if not avaliaveis[pessoa]:
            motivos[pessoa] = "nenhuma frase avaliável"
            continue
        faltam_teste = [s for s in (5, 6) if s not in sessoes[pessoa]]
        if faltam_teste:
            motivos[pessoa] = ("sem gravação de teste válida na(s) sessão(ões) {}: fora da "
                               "hipótese 1 (campo 20)".format(faltam_teste))
            sem_uma_sessao.append(pessoa)
            continue
        if treino_por_sessao is not None:
            feitas = sessoes_de_treino_feitas(treino_por_sessao.get(pessoa))
            nao_feitas = [s for s, ok in sorted(feitas.items()) if not ok]
            if nao_feitas:
                motivos[pessoa] = (
                    "sessão(ões) de treino {} não feita(s) (nenhuma frase com {} gravações "
                    "válidas): fora da hipótese 1 (campo 20)".format(
                        nao_feitas, MINIMO_PARA_SESSAO_DE_TREINO_FEITA))
                continue
        dentro.append(pessoa)
    return dentro, sem_uma_sessao, motivos

GRUPO_CONFIRMATORIO = "afi"

GRUPOS_VALIDOS = ("afi", "tipico")


def grupos_por_pessoa(linhas):
    """{pessoa: grupo}. Rótulo ausente, fora do vocabulário ou diferente entre linhas do
    mesmo participante interrompe a análise, com a linha.
    """
    grupos = {}
    for i, l in enumerate(linhas, 2):
        g = (l.get("grupo") or "").strip()
        if g not in GRUPOS_VALIDOS:
            raise SystemExit(
                "grupo inválido na linha {} do acertos.csv, participante "
                "{!r}, valor {!r}. Os valores aceitos são {}. As hipóteses 1 e 2 "
                "leem só o grupo com AFI.".format(
                    i, l.get("pessoa"), l.get("grupo"), GRUPOS_VALIDOS))
        anterior = grupos.setdefault(l["pessoa"], g)
        if anterior != g:
            raise SystemExit(
                "O participante {!r} aparece em dois grupos ({!r} e {!r}; "
                "linha {}). Um participante tem um grupo só.".format(
                    l["pessoa"], anterior, g, i))
    return grupos


def so_o_grupo_confirmatorio(pessoas, grupos):
    """As pessoas de `pessoas` que pertencem ao grupo AFI, na mesma ordem."""
    return [p for p in pessoas if grupos[p] == GRUPO_CONFIRMATORIO]


def acerto_do_completo_no_acertos_csv(linhas, pessoas):
    """{(pessoa, gravação): (frase, acerto)} do Entre-pessoas completo no acertos.csv."""
    saida = {}
    for l in linhas:
        if (l["pessoa"] in pessoas and l["condicao"] == "entre_pessoas"
                and _e_gravacao(l)):
            saida[(l["pessoa"], l.get("gravacao"))] = (l["frase"], float(l["acerto"]))
    return saida


def acerto_do_generico_no_acertos_csv(linhas, pessoas):
    """{(pessoa, gravação): (frase, acerto)} do Genérico no acertos.csv."""
    return {(l["pessoa"], l.get("gravacao")): (l["frase"], float(l["acerto"]))
            for l in linhas
            if l["pessoa"] in pessoas and l["condicao"] == "generico" and _e_gravacao(l)}


def linhas_do_personalizado_da_1a(linhas, pessoas, chaves):
    """As gravações do Personalizado que entram na 1a, pelos mesmos filtros de
    `por_participante`: frases avaliáveis, só gravações, sem as marcadas ausentes.
    """
    avaliaveis = frases_avaliaveis(linhas, chaves)
    ausentes = gravacoes_ausentes(linhas) if causa_disponivel(linhas) else set()
    return [l for l in linhas
            if l["pessoa"] in pessoas and l["condicao"] == "personalizado"
            and l["frase"] in avaliaveis.get(l["pessoa"], ())
            and _e_gravacao(l)
            and (l["pessoa"], l.get("gravacao")) not in ausentes]


def _ler_csv_opcional(diretorio, nome):
    caminho = os.path.join(diretorio, nome)
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

ARQUIVO_DA_AVALIACAO = "avaliacao.json"


# Campo 16: medidas da página por participante, ao lado do ganho (`src/medidas_da_pagina.py`).
ARQUIVO_DAS_MEDIDAS_DA_PAGINA = "medidas_da_pagina.csv"
COLUNAS_NUMERICAS_DAS_MEDIDAS_DA_PAGINA = (
    "posicoes_de_treino", "posicoes_de_treino_regravadas",
    "fracao_de_posicoes_de_treino_regravadas", "posicoes_de_treino_sem_contagem",
    "intervalo_modelo_gravacao_n", "intervalo_modelo_gravacao_sem_medida",
    "intervalo_modelo_gravacao_min_ms", "intervalo_modelo_gravacao_p25_ms",
    "intervalo_modelo_gravacao_mediana_ms", "intervalo_modelo_gravacao_p75_ms",
    "intervalo_modelo_gravacao_max_ms",
    "sessoes_com_ajuda", "sessoes_sem_ajuda", "sessoes_sem_resposta_da_ajuda")


def medidas_da_pagina_ao_lado(diretorio, por_participante):
    """Campo 16: a fração das posições de treino gravadas de novo, a distribuição do intervalo
    entre o fim da frase-modelo e o começo da gravação e, por sessão, a ajuda além da
    frase-modelo, por participante e ao lado do ganho contra o Genérico. Descrição, sem teste.

    Arquivo ausente: não relatado, com o motivo. Arquivo malformado (coluna faltando, valor não
    numérico, participante repetido): não relatado, com a linha e o motivo; o resto da análise
    segue.
    """
    fonte = "pré-registro, campo 16"
    linhas = _ler_csv_opcional(diretorio, ARQUIVO_DAS_MEDIDAS_DA_PAGINA)
    if linhas is None:
        return {"disponivel": False, "fonte": fonte,
                "motivo": "{} ausente".format(ARQUIVO_DAS_MEDIDAS_DA_PAGINA)}
    saida = {}
    for i, linha in enumerate(linhas, 2):
        pessoa = (linha.get("pessoa") or "").strip()
        faltam = [c for c in ("pessoa",) + COLUNAS_NUMERICAS_DAS_MEDIDAS_DA_PAGINA
                  if c not in linha]
        if not pessoa or faltam or pessoa in saida:
            motivo = ("sem as colunas {}".format(faltam) if faltam else
                      "participante repetido" if pessoa else "sem participante")
            return {"disponivel": False, "fonte": fonte,
                    "motivo": "{}: linha {} {}".format(ARQUIVO_DAS_MEDIDAS_DA_PAGINA, i, motivo)}
        valores = {}
        for coluna in COLUNAS_NUMERICAS_DAS_MEDIDAS_DA_PAGINA:
            texto = (linha.get(coluna) or "").strip()
            try:
                valores[coluna] = float(texto) if texto else None
            except ValueError:
                return {"disponivel": False, "fonte": fonte,
                        "motivo": "{}: linha {}, coluna {} não numérica".format(
                            ARQUIVO_DAS_MEDIDAS_DA_PAGINA, i, coluna)}
        valores["ganho_contra_o_generico"] = (
            (por_participante.get(pessoa) or {}).get("ganho_contra_o_generico"))
        valores["motivo"] = (linha.get("motivo") or "").strip()
        saida[pessoa] = valores
    return {"disponivel": True, "fonte": fonte, "por_participante": saida}
