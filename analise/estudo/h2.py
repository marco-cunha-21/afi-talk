"""Hipótese 2, exploratória: permutação de Freedman e Lane dentro da pessoa e as
sensibilidades registradas (campos 17, 18, 19 e 20 do pré-registro).
"""
import csv
import os
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from .chaves import METODOS_DA_H2, MINIMO_DE_PARTICIPANTES, SEMENTE
from .leitura import (
    GRUPO_CONFIRMATORIO, _e_gravacao, causa_disponivel, frases_avaliaveis, gravacoes_ausentes)
from .intervalos import por_participante


def participantes_da_h2(linhas, grupos, por_part_dos_elegiveis, chaves):
    """A tabela por participante que a hipótese 2 recebe (pré-registro, campo 18).

    Entram os participantes do grupo com AFI, elegíveis ou não para a hipótese 1: quem perdeu
    uma sessão de teste ou ficou sem resultado do Genérico continua na H2 se tiver o mínimo de
    células com índice, que `h2` confere. Devolve `(tabela, incluidos_fora_da_h1)`; a tabela dos
    elegíveis é reaproveitada, e a dos demais é calculada aqui com a mesma função
    (`por_participante`).
    """
    do_grupo = sorted(p for p, g in grupos.items() if g == GRUPO_CONFIRMATORIO)
    tabela = {p: por_part_dos_elegiveis[p] for p in do_grupo if p in por_part_dos_elegiveis}
    fora_da_h1 = [p for p in do_grupo if p not in tabela]
    if fora_da_h1:
        tabela.update(por_participante(linhas, fora_da_h1, chaves))
    return tabela, fora_da_h1


def _residuo_efeitos_aditivos(valores, linha_de, coluna_de, n_linhas, n_colunas,
                              extra=None):
    """Resíduo de `valores` após o ajuste de mínimos quadrados de linha + coluna.

    Ajuste por regressão, e não por dupla centralização: com células faltando o desenho fica
    desbalanceado, e subtrair médias de linha e de coluna uma vez só não remove os dois efeitos.
    A dupla centralização só é exata com a tabela completa; com `lstsq` sobre a matriz de
    indicadoras ela é o caso particular, e o mesmo código serve aos dois.
    """
    n = len(valores)
    X = np.zeros((n, n_linhas + n_colunas))
    X[np.arange(n), linha_de] = 1.0
    X[np.arange(n), n_linhas + coluna_de] = 1.0
    if extra is not None:
        X = np.column_stack([X, np.asarray(extra, dtype=float)])
    beta, *_ = np.linalg.lstsq(X, valores, rcond=None)
    ajustado = X @ beta
    return valores - ajustado, ajustado


def _correlacao_de_residuos(a, b):
    den = float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else float("nan")


def _permuta_dentro(valores, grupos, rng):
    """Embaralha `valores` só dentro de cada grupo (participante)."""
    saida = valores.copy()
    for g in grupos:
        if g.size > 1:
            saida[g] = valores[g[rng.permutation(g.size)]]
    return saida


def h2_dentro_da_pessoa(celulas, chaves, semente=None, com_covariavel=False):
    """`celulas`: lista de dicts {pessoa, frase, sti, acertos, gravacoes}, uma por célula
    participante x frase das frases com índice.
    """
    metodo = chaves.get("metodo_da_h2")
    if metodo is None:
        return {"p": None,
                "motivo": ("metodo_da_h2 não escolhido: o método exato da H2 e "
                           "a escala do acerto na célula têm de ser escolhidos "
                           "nesta chave (pré-registro, campos 18 e 19). Opções: {}.".format(
                               ", ".join(METODOS_DA_H2)))}
    if metodo not in METODOS_DA_H2:
        raise ValueError("metodo_da_h2 = {!r} não existe. Opções: {}".format(
            metodo, ", ".join(METODOS_DA_H2)))

    celulas = [c for c in celulas if c["gravacoes"] > 0
               and c["sti"] is not None and np.isfinite(c["sti"])]
    if com_covariavel and any(c.get("covariavel") is None
                              or not np.isfinite(c["covariavel"])
                              for c in celulas):
        raise ValueError(
            "célula sem covariável chegou ao modelo da sensibilidade; ela devia "
            "ter sido excluída, com motivo, em `h2_sensibilidades`, e não "
            "imputada")
    pessoas = sorted({c["pessoa"] for c in celulas})
    frases = sorted({c["frase"] for c in celulas})
    por_pessoa = Counter(c["pessoa"] for c in celulas)
    uteis = [p for p in pessoas if por_pessoa[p] >= 2]
    base = {"metodo": metodo, "unidade": "célula participante x frase",
            "direcao": "negativa (mais inconsistência, menor acerto)",
            "celulas": len(celulas), "participantes": len(pessoas),
            "participantes_com_2_ou_mais_celulas": len(uteis),
            "frases": len(frases)}
    if com_covariavel:
        base["covariavel_no_modelo_reduzido"] = True
    # Graus de liberdade do resíduo: células - (pessoas + frases - 1). Sem sobra, o resíduo é
    # identicamente zero e a estatística não existe. A covariável da sensibilidade gasta mais
    # um.
    gl = len(celulas) - (len(pessoas) + len(frases) - 1) - int(com_covariavel)
    if len(uteis) < 2 or gl < 2:
        return dict(base, p=None, gl_do_residuo=gl,
                    motivo=("células insuficientes: {} participante(s) com 2+ "
                            "células e {} grau(s) de liberdade no resíduo; o "
                            "teste não é calculável".format(len(uteis), gl)))

    li = {p: i for i, p in enumerate(pessoas)}
    co = {f: j for j, f in enumerate(frases)}
    linha_de = np.array([li[c["pessoa"]] for c in celulas])
    coluna_de = np.array([co[c["frase"]] for c in celulas])
    k = np.array([c["acertos"] for c in celulas], dtype=float)
    n = np.array([c["gravacoes"] for c in celulas], dtype=float)
    y = k / n
    sti = np.array([c["sti"] for c in celulas], dtype=float)
    extra = (np.array([c["covariavel"] for c in celulas], dtype=float)
             if com_covariavel else None)

    ajuste = lambda v: _residuo_efeitos_aditivos(
        v, linha_de, coluna_de, len(pessoas), len(frases), extra)
    r_sti, _ = ajuste(sti)
    r_y, ajustado_y = ajuste(y)
    obs = _correlacao_de_residuos(r_sti, r_y)
    if not np.isfinite(obs):
        return dict(base, p=None, gl_do_residuo=gl,
                    motivo=("o STI ou o acerto não varia depois de remover os "
                            "efeitos de participante e de frase; a correlação "
                            "não existe"))
    # Abaixo de 8 participantes a correlação parcial sai sem valor p (campo 20). Conta quem
    # contribui com célula, não quem foi recrutado: participante sem célula válida não pesa na
    # estatística e não pode completar o mínimo.
    if len(pessoas) < MINIMO_DE_PARTICIPANTES:
        return dict(base, p=None, gl_do_residuo=gl,
                    correlacao_parcial=obs, papel="descritivo",
                    motivo=("{} participante(s) com célula, abaixo do mínimo de {}: a "
                            "correlação parcial sai sem valor p".format(
                                len(pessoas), MINIMO_DE_PARTICIPANTES)))

    B = int(chaves.get("replicas_permutacao_h2", 20000))
    rng = np.random.default_rng(semente if semente is not None else SEMENTE)
    grupos = [np.flatnonzero(linha_de == i) for i in range(len(pessoas))]
    extremos = 0
    for _ in range(B):
        r_perm, _ = ajuste(ajustado_y + _permuta_dentro(r_y, grupos, rng))
        est = _correlacao_de_residuos(r_sti, r_perm)
        if np.isfinite(est) and est <= obs + 1e-12:
            extremos += 1
    p = (1 + extremos) / (1 + B)
    ep = float(np.sqrt(max(p * (1 - p), 1e-12) / B))
    # A hipótese 2 é exploratória: o valor p unilateral sai sem ajuste, como descrição, sem
    # veredito (campo 20).
    return dict(base, gl_do_residuo=gl, estatistica="correlação parcial",
                correlacao_parcial=obs, p=float(p), unicaudal=True, sorteios=B,
                semente=semente if semente is not None else SEMENTE,
                erro_padrao_do_p=ep,
                nota=("p = (1 + extremos) / (1 + sorteios), extremos = "
                      "estatística permutada <= observada; sem ajuste, como descrição "
                      "(pré-registro, campo 20)"))

SENSIBILIDADES_DA_H2 = {
    "sessao_do_bloco": {
        "chave": "sensibilidade_h2_sessao_do_bloco",
        "definicao": ("3 ou 4, a sessão do dia em que o bloco válido foi gravado "
                      "(o bloco da sessão 3 refeito no começo da sessão 4 vale 4)"),
        "dominio": "3 ou 4",
        "aceita": lambda v: v in (3.0, 4.0),
        "aviso": ("a sessão do bloco pode influir ao mesmo tempo no índice e no "
                  "acerto (campo 18)"),
    },
}

LEITURA_DAS_SENSIBILIDADES_DA_H2 = (
    "exploratória (campos 03 e 20): nenhuma sensibilidade decide nada; o "
    "resultado é lido como correlação, sem leitura causal")


def ler_covariavel_por_celula(diretorio, nome_do_arquivo, aceita=None,
                              dominio=None):
    """{(pessoa, frase): valor ou None}, de `<diretorio>/<nome_do_arquivo>`.

    Formato: CSV com as colunas `pessoa,frase,valor`, uma linha por célula, o valor já resumido
    por quem produz o arquivo (o resumo por célula é parte da definição operacional, que não é
    deste script).
    """
    caminho = os.path.join(diretorio, nome_do_arquivo)
    if not os.path.exists(caminho):
        raise SystemExit(
            "A chave da sensibilidade da H2 nomeia {!r}, e o arquivo não "
            "existe em {}. A sensibilidade não roda sem ele.".format(
                nome_do_arquivo, diretorio))
    with open(caminho, encoding="utf-8") as f:
        leitor = csv.DictReader(f)
        faltam = {"pessoa", "frase", "valor"} - set(leitor.fieldnames or [])
        if faltam:
            raise SystemExit(
                "{}: faltam as colunas {}; o formato é pessoa,frase,valor, "
                "uma linha por célula.".format(caminho, sorted(faltam)))
        valores = {}
        for i, l in enumerate(leitor, 2):
            celula = (l["pessoa"], l["frase"])
            if celula in valores:
                raise SystemExit(
                    "{} linha {}: a célula {} aparece de novo. O resumo por "
                    "célula é de quem produz o arquivo; o script não escolhe "
                    "entre dois valores.".format(caminho, i, celula))
            bruto = (l["valor"] or "").strip()
            if bruto == "":
                valores[celula] = None
                continue
            try:
                v = float(bruto)
            except ValueError:
                v = float("nan")
            if not np.isfinite(v):
                raise SystemExit(
                    "{} linha {}: valor {!r} da célula {} não é número "
                    "finito. Vazio quer dizer 'sem covariável'; um valor que "
                    "existe e não é número é arquivo corrompido.".format(
                        caminho, i, l["valor"], celula))
            if aceita is not None and not aceita(v):
                raise SystemExit(
                    "{} linha {}: valor {!r} da célula {} fora do domínio "
                    "({}). O script não transforma nem corta a covariável; "
                    "o arquivo está errado.".format(
                        caminho, i, l["valor"], celula, dominio or "registrado"))
            valores[celula] = v
    return valores


def ler_arquivo_por_celula(diretorio, nome_do_arquivo, aceita=None, dominio=None):
    """(valores, motivo): o mesmo leitor, mas arquivo ausente não para.

    Campo 18: uma análise exploratória que não pode rodar sai "não executada", com o motivo, sem
    substituta. Arquivo ausente (ou chave nula) devolve `(None, motivo)`; arquivo presente e
    malformado continua parando.
    """
    if not nome_do_arquivo:
        return None, "a chave que nomeia o arquivo por célula está nula"
    if not os.path.exists(os.path.join(diretorio, nome_do_arquivo)):
        return None, ("o arquivo {!r} não existe no diretório de dados; quem o "
                      "produz ainda não o gravou".format(nome_do_arquivo))
    return ler_covariavel_por_celula(diretorio, nome_do_arquivo, aceita,
                                     dominio), None


def carregar_entradas_da_h2(diretorio, chaves):
    """Os arquivos por célula das sensibilidades da H2, com o motivo de cada ausente.

    Devolve `{"covariaveis": {nome: valores}, "ausentes": {nome: motivo}, "repeticoes_do_bloco":
    (valores, motivo), "indices_alternativos": {criterio: (valores, motivo)}}`.
    """
    covariaveis, ausentes = {}, {}
    for nome, d in SENSIBILIDADES_DA_H2.items():
        valores, motivo = ler_arquivo_por_celula(
            diretorio, chaves.get(d["chave"]), d["aceita"], d["dominio"])
        if valores is None:
            ausentes[nome] = motivo
        else:
            covariaveis[nome] = valores
    repeticoes = ler_arquivo_por_celula(
        diretorio, chaves.get("h2_repeticoes_do_bloco"),
        lambda v: float(v).is_integer() and MINIMO_DE_REPETICOES_DO_BLOCO_DA_H2
        <= v <= REPETICOES_PREVISTAS_DO_BLOCO_DA_H2,
        "inteiro de {} a {}".format(MINIMO_DE_REPETICOES_DO_BLOCO_DA_H2,
                                    REPETICOES_PREVISTAS_DO_BLOCO_DA_H2))
    alternativos = {
        criterio: ler_arquivo_por_celula(diretorio, chaves.get(d["chave"]))
        for criterio, d in INDICES_ALTERNATIVOS_DA_H2.items()}
    return {"covariaveis": covariaveis, "ausentes": ausentes,
            "repeticoes_do_bloco": repeticoes,
            "indices_alternativos": alternativos}


def _correlacao_parcial_nas_celulas(celulas, metodo):
    """Serve para comparar a sensibilidade com a principal nas mesmas células: se a sensibilidade
    perdeu células sem covariável, a comparação com a `principal` misturaria o efeito do ajuste
    com o efeito da amostra menor.
    """
    pessoas = sorted({c["pessoa"] for c in celulas})
    frases = sorted({c["frase"] for c in celulas})
    if not celulas:
        return None
    li = {p: i for i, p in enumerate(pessoas)}
    co = {f: j for j, f in enumerate(frases)}
    linha_de = np.array([li[c["pessoa"]] for c in celulas])
    coluna_de = np.array([co[c["frase"]] for c in celulas])
    k = np.array([c["acertos"] for c in celulas], dtype=float)
    n = np.array([c["gravacoes"] for c in celulas], dtype=float)
    y = k / n
    sti = np.array([c["sti"] for c in celulas], dtype=float)
    r_sti, _ = _residuo_efeitos_aditivos(sti, linha_de, coluna_de,
                                         len(pessoas), len(frases))
    r_y, _ = _residuo_efeitos_aditivos(y, linha_de, coluna_de,
                                       len(pessoas), len(frases))
    obs = _correlacao_de_residuos(r_sti, r_y)
    return obs if np.isfinite(obs) else None

PAPEL_DAS_SENSIBILIDADES_DA_H2 = (
    "sensibilidade da hipótese 2, exploratória; não decide nada (campos 03 e 20)")

PAPEL_DA_PRINCIPAL_DA_H2 = (
    "exploratória (campo 03): análise principal da H2, dentro da pessoa; não "
    "entra nos testes da hipótese 1. O valor p unilateral sai sem ajuste, como "
    "descrição, e o resultado é lido como correlação, sem leitura causal e sem "
    "veredito (campo 20)")


def h2_sensibilidades(celulas, chaves, covariaveis=None, semente=None,
                      ausentes=None):
    """A covariável de célula da H2 (campo 18): a sessão do bloco.

    `celulas`: as mesmas da principal ({pessoa, frase, sti, acertos, gravacoes}). `covariaveis`:
    {nome: {(pessoa, frase): valor ou None}}, com `nome` em `SENSIBILIDADES_DA_H2`; normalmente
    de `carregar_entradas_da_h2`. `ausentes`: {nome: motivo} das covariáveis cujo arquivo não
    existe.
    """
    covariaveis = covariaveis or {}
    ausentes = ausentes or {}
    metodo = chaves.get("metodo_da_h2")
    uteis = [c for c in celulas if c["gravacoes"] > 0
             and c["sti"] is not None and np.isfinite(c["sti"])]
    saida = {}
    for nome, definicao in SENSIBILIDADES_DA_H2.items():
        chave = definicao["chave"]
        bloco = {"executada": False, "chave": chave,
                 "papel": PAPEL_DAS_SENSIBILIDADES_DA_H2,
                 "arquivo": chaves.get(chave),
                 "definicao": definicao["definicao"],
                 "aviso": definicao["aviso"],
                 "leitura": LEITURA_DAS_SENSIBILIDADES_DA_H2}
        saida[nome] = bloco
        if not chaves.get(chave):
            bloco["motivo"] = ("não executada: a chave `{}` está nula; o "
                               "arquivo com a covariável por célula não foi "
                               "nomeado".format(chave))
            continue
        if metodo is None:
            bloco["motivo"] = (
                "não executada: `metodo_da_h2` não escolhido, e a sensibilidade "
                "usa o mesmo método e a mesma escala da análise principal, que "
                "também não roda sem ele")
            continue
        valores = covariaveis.get(nome)
        if valores is None:
            bloco["motivo"] = "não executada: {}".format(
                ausentes.get(nome) or "a chave `{}` nomeia {!r}, mas nenhuma "
                "covariável foi carregada para esta análise".format(
                    chave, chaves.get(chave)))
            continue
        com, sem = [], []
        for c in uteis:
            v = valores.get((c["pessoa"], c["frase"]))
            if v is None:
                sem.append({"pessoa": c["pessoa"], "frase": c["frase"],
                            "motivo": ("célula ausente do arquivo"
                                       if (c["pessoa"], c["frase"]) not in valores
                                       else "valor vazio no arquivo")
                            + "; sai desta sensibilidade, sem imputação"})
            else:
                com.append(dict(c, covariavel=float(v)))
        # campo 18: só entra quem tem pelo menos quatro células; reaplicado depois de tirar
        # as células sem covariável, como nas outras sensibilidades
        com, fora = _celulas_com_minimo_de_frases(
            com, chaves["h2_minimo_de_frases_com_indice"])
        analisadas = {(c["pessoa"], c["frase"]) for c in uteis}
        resultado = h2_dentro_da_pessoa(com, chaves, semente=semente,
                                        com_covariavel=True)
        bloco.update({
            "executada": True,
            "celulas_com_covariavel": len(com),
            "celulas_sem_covariavel": sem,
            "fora": fora,
            "celulas_do_arquivo_fora_da_analise": len(set(valores) - analisadas),
            "resultado": resultado,
            "correlacao_parcial_principal_nas_mesmas_celulas":
                _correlacao_parcial_nas_celulas(com, metodo),
        })
    return saida

# Bloco de consistência (campo 17): doze repetições previstas; válido com seis ou mais
# repetições válidas. Os mesmos valores de `inconsistencia/blocos.py`.
REPETICOES_PREVISTAS_DO_BLOCO_DA_H2 = 12

MINIMO_DE_REPETICOES_DO_BLOCO_DA_H2 = 6

INDICES_ALTERNATIVOS_DA_H2 = {
    "marco_de_voz": {
        "chave": "h2_indice_marco_de_voz",
        "definicao": "corta no primeiro trecho com voz periódica"},
}


def h2_sensibilidade_so_blocos_completos(celulas, chaves, repeticoes,
                                         motivo_ausente=None, semente=None):
    """A H2 refeita só com as células cujo bloco teve as doze repetições válidas.

    `celulas`: as da H2 antes do mínimo de frases. `repeticoes`: {(pessoa, frase): número de
    repetições válidas do bloco} ou None. O mínimo de quatro frases é reaplicado depois do corte
    (campo 18).
    """
    base = {"papel": PAPEL_DAS_SENSIBILIDADES_DA_H2,
            "regra": ("só células cujo índice usou as {} repetições previstas "
                      "do bloco (campos 17 e 20)").format(
                          REPETICOES_PREVISTAS_DO_BLOCO_DA_H2)}
    if chaves.get("metodo_da_h2") is None:
        return dict(base, executada=False, motivo=(
            "não executada: `metodo_da_h2` não escolhido"))
    if repeticoes is None:
        return dict(base, executada=False, motivo="não executada: {}".format(
            motivo_ausente or "sem o número de repetições do bloco por célula"))
    mantidas, incompletas, sem_registro = [], [], []
    for c in celulas:
        n = repeticoes.get((c["pessoa"], c["frase"]))
        if n is None:
            sem_registro.append({"pessoa": c["pessoa"], "frase": c["frase"],
                                 "motivo": "sem número de repetições no arquivo; "
                                           "sai, sem imputação"})
        elif int(n) == REPETICOES_PREVISTAS_DO_BLOCO_DA_H2:
            mantidas.append(c)
        else:
            incompletas.append({"pessoa": c["pessoa"], "frase": c["frase"],
                                "repeticoes": int(n)})
    cel, fora = _celulas_com_minimo_de_frases(
        mantidas, chaves["h2_minimo_de_frases_com_indice"])
    return dict(base, executada=True, celulas_incompletas=incompletas,
                celulas_sem_registro=sem_registro, fora=fora,
                resultado=h2_dentro_da_pessoa(cel, chaves, semente=semente))


def h2_sensibilidades_de_inicio_da_fala(celulas, chaves, indices, semente=None):
    """A H2 refeita com o índice do critério do marco de voz para o começo da fala (campos 17
    e 20).

    `indices`: {criterio: (valores ou None, motivo)}. Cada célula recebe o índice do critério;
    célula sem índice nele sai, com motivo, e o mínimo de quatro frases é reaplicado.
    """
    saida = {}
    for criterio, d in INDICES_ALTERNATIVOS_DA_H2.items():
        valores, motivo = (indices or {}).get(criterio, (None, None))
        bloco = {"papel": PAPEL_DAS_SENSIBILIDADES_DA_H2,
                 "criterio": d["definicao"], "arquivo": chaves.get(d["chave"])}
        saida[criterio] = bloco
        if chaves.get("metodo_da_h2") is None:
            bloco.update(executada=False, motivo=(
                "não executada: `metodo_da_h2` não escolhido"))
            continue
        if valores is None:
            bloco.update(executada=False, motivo=("não executada: {}; os "
                         "parâmetros do critério são fixados no programa do "
                         "índice (campo 17)").format(
                             motivo or "o índice por este critério não foi "
                             "carregado"))
            continue
        com, sem = [], []
        for c in celulas:
            v = valores.get((c["pessoa"], c["frase"]))
            if v is None:
                sem.append({"pessoa": c["pessoa"], "frase": c["frase"],
                            "motivo": "sem índice neste critério; sai, sem "
                                      "imputacao"})
            else:
                com.append(dict(c, sti=float(v)))
        cel, fora = _celulas_com_minimo_de_frases(
            com, chaves["h2_minimo_de_frases_com_indice"])
        bloco.update(executada=True, celulas_sem_indice=sem, fora=fora,
                     resultado=h2_dentro_da_pessoa(cel, chaves, semente=semente))
    return saida

ORDEM_DA_TABELA_DA_H2 = (
    ("sessao_do_bloco", "covariável: sessão do bloco (3 ou 4)"),
    ("so_blocos_completos", "só blocos completos"),
    ("marco_de_voz", "começo da fala: critério do marco de voz"),
)


def tabela_das_sensibilidades_da_h2(covariaveis, completos, inicio):
    """As três sensibilidades do campo 20, uma linha cada, na ordem do registro, com coeficiente
    e valor p."""
    fontes = {"so_blocos_completos": completos}
    fontes.update(covariaveis or {})
    fontes.update(inicio or {})
    linhas = []
    for chave, rotulo in ORDEM_DA_TABELA_DA_H2:
        b = fontes.get(chave)
        if not isinstance(b, dict):
            b = {"executada": False, "motivo": "não executada"}
        executada = b.get("executada", False)
        r = b.get("resultado") or {}
        linhas.append({
            "sensibilidade": rotulo,
            "executada": bool(executada) and bool(r),
            "correlacao_parcial": r.get("correlacao_parcial"),
            "p": r.get("p"),
            "motivo": (b.get("motivo") if not executada else r.get("motivo")),
        })
    return {"papel": PAPEL_DAS_SENSIBILIDADES_DA_H2, "ordem": "a do campo 20",
            "linhas": linhas}


def _celulas_da_h2(linhas, pessoas, sti_da_celula, chaves):
    """As células da H2: acerto do personalizado nas gravações de teste.

    As mesmas gravações que entram na UAR do participante: frase avaliável, linha que é
    gravação, gravação não marcada ausente.
    """
    avaliaveis = frases_avaliaveis(linhas, chaves)
    ausentes = gravacoes_ausentes(linhas) if causa_disponivel(linhas) else set()
    conta = defaultdict(lambda: [0.0, 0])
    for l in linhas:
        if (l["pessoa"] in pessoas and l["condicao"] == "personalizado"
                and l["frase"] in avaliaveis.get(l["pessoa"], set())
                and _e_gravacao(l)
                and (l["pessoa"], l.get("gravacao")) not in ausentes):
            c = conta[(l["pessoa"], l["frase"])]
            # soma de créditos: o empate entra com 1/t, sem truncar
            c[0] += float(l["acerto"])
            c[1] += 1
    return [{"pessoa": p, "frase": f, "sti": sti_da_celula[(p, f)],
             "acertos": kk, "gravacoes": nn}
            for (p, f), (kk, nn) in sorted(conta.items())
            if (p, f) in sti_da_celula]


def _celulas_com_minimo_de_frases(celulas, minimo):
    """(células de quem tem pelo menos `minimo` células, {pessoa: motivo} de quem sai).

    Conta as células que chegam ao modelo: frase com índice e com gravações de teste acima do
    piso. Quem fica abaixo sai inteiro desta análise, com o motivo; ninguém entra com menos
    frases do que o mínimo declarado.
    """
    por_pessoa = Counter(c["pessoa"] for c in celulas)
    fora = {p: ("{} frase(s) com índice e gravações de teste suficientes; "
                "mínimo {} (pré-registro, campo 22)".format(n, minimo))
            for p, n in sorted(por_pessoa.items()) if n < minimo}
    return [c for c in celulas if c["pessoa"] not in fora], fora

def h2(linhas, por_part, chaves, covariaveis=None, entradas=None):
    """Hipótese 2, exploratória (campos 17, 18 e 20).

    `principal` é o teste dentro da pessoa (`h2_dentro_da_pessoa`); as três sensibilidades do
    campo 20 saem em blocos próprios e juntas em `tabela_das_sensibilidades`. A relação entre
    participantes (um índice por participante contra a UAR do Personalizado) é só descrição: os
    pares e o coeficiente de Spearman, sem valor p.
    """
    por_frase = defaultdict(list)
    celulas_sem_indice = set()
    for l in linhas:
        if l.get("sti") is not None and np.isfinite(l["sti"]):
            por_frase[(l["pessoa"], l["frase"])].append(float(l["sti"]))
        else:
            celulas_sem_indice.add((l["pessoa"], l["frase"]))
    celulas_sem_indice -= set(por_frase)
    frases_com_indice = sorted({f for (_p, f) in por_frase})
    # Índice do participante (campo 17): mediana dos índices das frases com bloco válido.
    sti = indice_por_participante(linhas)
    n_frases_com_indice = Counter(p for (p, _f) in por_frase)
    fora_por_uar = {
        p: "UAR do Personalizado indisponível (nenhum par formado)"
        for p in por_part if p in sti
        and not np.isfinite(por_part[p]["uar"]["personalizado"])}
    pessoas = [p for p in por_part if p in sti and p not in fora_por_uar]
    cobertura = {
        "regra": "a hipótese 2 usa só as frases do bloco de consistência (as que têm "
                 "índice); as demais entram só na hipótese 1",
        "fonte": "pré-registro, campos 03 e 17",
        "frases_com_indice": len(frases_com_indice),
        "celulas_usadas": len(por_frase),
        "celulas_sem_indice": len(celulas_sem_indice),
        "celulas_por_pessoa": {p: n for p, n in sorted(n_frases_com_indice.items())},
    }
    sti_da_celula = {c: float(np.median(v)) for c, v in por_frase.items()}
    com_metodo = chaves.get("metodo_da_h2") is not None
    todas_as_celulas = (_celulas_da_h2(linhas, set(por_part), sti_da_celula, chaves)
                        if com_metodo else [])
    celulas_da_h2, fora_pelo_minimo = (
        _celulas_com_minimo_de_frases(todas_as_celulas,
                                      chaves["h2_minimo_de_frases_com_indice"])
        if com_metodo else ([], {}))
    principal = h2_dentro_da_pessoa(celulas_da_h2, chaves)
    principal["papel"] = PAPEL_DA_PRINCIPAL_DA_H2
    if com_metodo:
        principal.update(piso_de_gravacoes_por_frase=chaves["n_min_por_frase"],
                         minimo_de_frases_com_indice=chaves["h2_minimo_de_frases_com_indice"],
                         fora_pelo_minimo_de_frases=fora_pelo_minimo)
    entradas = entradas or {}
    if covariaveis is None:
        covariaveis = entradas.get("covariaveis")
    sensibilidades = h2_sensibilidades(celulas_da_h2, chaves, covariaveis,
                                       ausentes=entradas.get("ausentes"))
    rep_val, rep_motivo = entradas.get("repeticoes_do_bloco") or (
        None, "o número de repetições do bloco por célula não foi carregado")
    completos = h2_sensibilidade_so_blocos_completos(
        todas_as_celulas, chaves, rep_val, rep_motivo)
    inicio = h2_sensibilidades_de_inicio_da_fala(
        todas_as_celulas, chaves, entradas.get("indices_alternativos"))
    tabela = tabela_das_sensibilidades_da_h2(sensibilidades, completos, inicio)
    entre = {"papel": ("descrição, sem teste (campo 18): um índice por participante contra "
                       "a UAR do Personalizado"),
             "pares_por_participante": {
                 p: {"indice": sti[p],
                     "uar_personalizado": por_part[p]["uar"]["personalizado"]}
                 for p in pessoas},
             "n": len(pessoas), "fora": fora_por_uar}
    if len(pessoas) < 2:
        entre.update(rho=None, motivo="{} participante(s) com índice e UAR: a correlação "
                                      "não existe com menos de dois".format(len(pessoas)))
    else:
        x = np.array([sti[p] for p in pessoas])
        y = np.array([por_part[p]["uar"]["personalizado"] for p in pessoas])
        entre["rho"] = float(stats.spearmanr(x, y).statistic)
    return {"papel": "exploratória; não entra nos testes da hipótese 1 (campo 03)",
            "principal": principal,
            "sensibilidades_da_principal": sensibilidades,
            "so_blocos_completos": completos, "inicio_da_fala": inicio,
            "tabela_das_sensibilidades": tabela,
            "entre_participantes": entre,
            "cobertura_da_h2": cobertura}


def indice_por_participante(linhas):
    """{pessoa: índice}: a mediana dos índices das frases com índice (campo 17).

    O índice de cada frase é a mediana dos valores gravados nas linhas dela, para que o
    resultado não dependa da ordem nem do número de linhas do arquivo.
    """
    por_frase = defaultdict(list)
    for l in linhas:
        if l.get("sti") is not None and np.isfinite(l["sti"]):
            por_frase[(l["pessoa"], l["frase"])].append(float(l["sti"]))
    por_pessoa = defaultdict(list)
    for (pessoa, _frase), valores in por_frase.items():
        por_pessoa[pessoa].append(float(np.median(valores)))
    return {p: float(np.median(v)) for p, v in por_pessoa.items() if v}
