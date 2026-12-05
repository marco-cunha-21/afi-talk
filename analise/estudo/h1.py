"""Hipótese 1c, comparação secundária com o large-v3 e composição das três partes pela
regra registrada (campos 03, 18, 20 e 22 do pré-registro).

A regra de decisão (Holm sobre a 1a e a 1b, depois a 1c) fica em `sequencia_h1.py`; este
módulo calcula os testes e monta o bloco `h1_registrada` do resultado.
"""
from collections import Counter, defaultdict

import numpy as np

from .sequencia_h1 import REGRA, VERSOES_DA_1C, ErroForaDosMotivosRegistrados, decidir_a_h1
from .chaves import ACASO, ALFA_DA_H1, N_MINIMO_DA_H1, TOLERANCIA_DEGENERADO
from .leitura import (
    ARQUIVO_DO_TREINO_POR_SESSAO, _ler_csv_opcional, ler_acerto, linhas_do_personalizado_da_1a)
from .h1a import _decidir_pelas_frases_fixas, _intervalo_de_95
from .h1b import _descricao_dos_ganhos, ganhos_da_tabela


ARQUIVO_DA_ESCOLHA_FORCADA = "escolha_forcada.csv"

COLUNAS_DA_ESCOLHA_FORCADA = ("pessoa", "frase", "sessao", "gravacao", "versao",
                              "acerto", "empate")

ARQUIVO_DO_LARGE_V3 = "generico_large_v3.csv"

# Valor padrão de `frases_registradas`: a regra das doze frases não é aplicada.
TODAS = object()

ESTADOS_DA_VERIFICACAO = ("pendente", "aprovada", "reprovada")

CAMPOS_DE_P = ("p", "t", "intervalo_do_teste")


def estado_da_verificacao_dos_dois_metodos(chaves):
    """(estado, motivo) da verificação registrada da regra dos dois métodos.

    A chave congelada `h1b_verificacao_dos_dois_metodos` vale "pendente", "aprovada" ou
    "reprovada: <motivo>". Reprovada (repetição da verificação antes do congelamento, campo 18),
    a 1b fica sem veredito, com o motivo, e a 1a é testada sozinha a 4 % (campo 20). Pendente
    não existe na versão congelada (a verificação é condição do congelamento); se o programa
    rodar assim, a 1b fica sem veredito, com o motivo: nenhuma regra é suposta aprovada.
    """
    bruto = str(chaves.get("h1b_verificacao_dos_dois_metodos") or "").strip()
    estado, _, motivo = bruto.partition(":")
    estado = estado.strip()
    if estado not in ESTADOS_DA_VERIFICACAO:
        raise ValueError("h1b_verificacao_dos_dois_metodos = {!r}; vale um de {}".format(
            bruto, ESTADOS_DA_VERIFICACAO))
    if estado == "reprovada" and not motivo.strip():
        raise ValueError("verificação reprovada sem o motivo registrado")
    return estado, motivo.strip()


def so_descricao(teste):
    """Cópia de um bloco de teste sem valor p, sem t e sem o intervalo de 92 %.

    Fica a estimativa (ganho médio, erro-padrão usado) e o intervalo de 95 %. É o que o campo 18
    manda relatar quando a parte não recebe veredito.
    """
    if not isinstance(teste, dict):
        return teste
    saida = {}
    for k, v in teste.items():
        if k in CAMPOS_DE_P or k.startswith("rejeita") or k == "passou":
            continue
        if k == "status" and v in ("passou", "negativo"):
            continue
        if k in ("nadeau_bengio", "jackknife") and isinstance(v, dict):
            saida[k] = {kk: vv for kk, vv in v.items()
                        if kk not in CAMPOS_DE_P and not kk.startswith("rejeita")}
            continue
        saida[k] = v
    saida["sem_valor_p"] = True
    return saida


def sem_o_intervalo_de_95(teste):
    """Cópia de um bloco de teste de parte com veredito, sem o intervalo de 95 %.

    Campo 18: uma parte com veredito sai com o intervalo de 92 %; o de 95 % é o das partes sem
    veredito e das descrições (um intervalo por resultado).
    """
    if not isinstance(teste, dict):
        return teste
    saida = {k: v for k, v in teste.items() if k != "intervalo_95"}
    if isinstance(saida.get("nadeau_bengio"), dict):
        saida["nadeau_bengio"] = {k: v for k, v in saida["nadeau_bengio"].items()
                                  if k != "intervalo_95"}
    return saida


def sem_rotulo_de_veredito(bloco):
    """Cópia de um bloco de parte sem veredito: sem p (`so_descricao` no teste) e sem os campos que
    diriam sustentada ou não sustentada (campo 18).
    """
    saida = {k: v for k, v in bloco.items() if k not in ("veredito", "resultado", "status")}
    saida["teste"] = so_descricao(bloco.get("teste"))
    saida["papel"] = "descrição: estimativa e intervalo de 95 %, sem valor p e sem veredito"
    return saida


def com_veredito(estado):
    """A parte foi testada e saiu sustentada ou não sustentada."""
    return estado in ("sustentada", "nao_sustentada")


def motivo_das_doze_frases(frases_no_grupo, frases_registradas, fonte=None):
    """Motivo de 'sem veredito' pela regra das doze frases (campos 20 e 22), ou "".

    `frases_no_grupo` são as frases avaliáveis para algum participante da comparação. Com a
    lista registrada indisponível, a regra não pode ser conferida, e o motivo diz por quê.
    """
    if frases_registradas is None:
        return "{}: a regra das doze frases não pode ser conferida".format(
            fonte or "a lista das doze frases registradas está indisponível")
    sem = sorted(set(frases_registradas) - set(frases_no_grupo or []))
    if sem:
        return ("frase(s) {} sem nenhum participante elegível com ela avaliável: a pergunta "
                "é sobre as doze frases (campo 22)".format(sem))
    return ""


def sem_estimativa_se_faltar(est, n, motivo_das_frases=""):
    """A 1c e a comparação secundária ficam sem estimativa pelos motivos de 'sem veredito' (campo
    20): menos de três participantes, ganhos sem variação ou frase avaliável para nenhum deles.
    """
    if n < N_MINIMO_DA_H1:
        motivo = "{} participante(s), menos que {}: sem estimativa".format(n, N_MINIMO_DA_H1)
    elif est.get("erro_padrao") == 0.0:
        motivo = "ganhos sem variação entre participantes: sem estimativa"
    elif motivo_das_frases:
        motivo = motivo_das_frases + ": sem estimativa"
    else:
        return est
    return dict(est, ganho_medio=None, erro_padrao=None, intervalo_95=None, motivo=motivo)


def estimativa_com_95(ganhos):
    """Ganho médio, erro-padrão (s/√N), gl N − 1 e intervalo de 95 %, sem valor p.

    É a saída das comparações sem veredito (large-v3, 1c sem veredito e itens 15 a 18 do
    campo 23). Com menos de 2 ganhos ou desvio de até 10⁻⁹ não há intervalo, com o motivo.
    """
    v = np.array([float(x) for x in ganhos.values()], dtype=float)
    n = int(v.size)
    base = {"n": n, "ganho_medio": float(v.mean()) if n else None,
            "ganho_por_participante": {p: float(g) for p, g in sorted(ganhos.items())},
            "sem_valor_p": True}
    if n < 2:
        return dict(base, erro_padrao=None, intervalo_95=None,
                    motivo="menos de 2 participantes com ganho")
    dp = float(v.std(ddof=1))
    if dp <= TOLERANCIA_DEGENERADO:
        return dict(base, erro_padrao=0.0, intervalo_95=None,
                    motivo="os ganhos não variam entre participantes")
    ep = dp / np.sqrt(n)
    return dict(base, erro_padrao=float(ep), gl=n - 1,
                intervalo_95=_intervalo_de_95(float(v.mean()), ep, n - 1), motivo="")


def ler_sistema_por_gravacao(diretorio, nome, versoes=None):
    """Linhas de um sistema comparado ao Personalizado, por gravação de teste.

    Contrato: `pessoa, frase, sessão, gravação, acerto` (+ `versao` quando o arquivo traz mais
    de uma versão, + `falha` opcional "0"/"1", + `empate` opcional "0"/"1"). `acerto` segue
    `ler_acerto` (0, 1 ou 1/k). Falha do programa conta como erro (acerto 0) e é contada; acerto
    diferente de 0 numa falha é recusado. Com a coluna `empate`, o acerto tem de bater com ela
    (empate vale 1/k ou 0, sem empate vale 0 ou 1, falha não é empate); sem a coluna, `empate`
    sai None. Devolve None se o arquivo não existe.
    """
    brutas = _ler_csv_opcional(diretorio, nome)
    if brutas is None:
        return None
    if not brutas:
        raise ValueError("{} está vazio".format(nome))
    faltam = [c for c in ("pessoa", "frase", "sessao", "gravacao", "acerto")
              if c not in brutas[0]]
    if faltam:
        raise ValueError("{} sem as colunas {}".format(nome, faltam))
    saida = []
    for i, l in enumerate(brutas, 2):
        falha = str(l.get("falha", "0") or "0").strip()
        if falha not in ("0", "1"):
            raise ValueError("linha {} de {}: falha {!r} tem de ser 0 ou 1".format(
                i, nome, l.get("falha")))
        try:
            acerto = ler_acerto(l["acerto"])
        except ValueError as e:
            raise ValueError("linha {} de {}: {}".format(i, nome, e))
        if falha == "1" and acerto != 0.0:
            raise ValueError("linha {} de {}: falha do programa com acerto {}; falha "
                             "conta como erro (campo 22)".format(i, nome, l["acerto"]))
        versao = str(l.get("versao", "") or "").strip()
        if versoes is not None and versao not in versoes:
            raise ValueError("linha {} de {}: versão {!r} fora de {}".format(
                i, nome, versao, versoes))
        saida.append({"pessoa": l["pessoa"], "frase": l["frase"], "sessao": l["sessao"],
                      "gravacao": l["gravacao"], "acerto": acerto, "falha": falha == "1",
                      "versao": versao, "empate": _ler_empate(l, i, nome, acerto, falha)})
    return saida


def _ler_empate(l, i, nome, acerto, falha):
    """A coluna `empate` ("0"/"1") conferida contra o acerto, ou None sem a coluna."""
    if "empate" not in l:
        return None
    bruto = str(l.get("empate") or "").strip()
    if bruto not in ("0", "1"):
        raise ValueError("linha {} de {}: empate {!r} tem de ser 0 ou 1".format(
            i, nome, l.get("empate")))
    empate = bruto == "1"
    if empate and (acerto == 1.0 or falha == "1"):
        raise ValueError("linha {} de {}: empate no topo com acerto {} e falha {}; no "
                         "empate a gravação vale 1/k ou 0, e a falha não é empate "
                         "(campo 20)".format(i, nome, l["acerto"], falha))
    if not empate and acerto not in (0.0, 1.0):
        raise ValueError("linha {} de {}: acerto {} fracionário sem empate".format(
            i, nome, l["acerto"]))
    return empate


def tabela_contra_o_personalizado(linhas_p, linhas_sist, pessoas, rotulo, versao=""):
    """(usados, frases, D, fora) do Personalizado menos um sistema, por frase.

    Pares por (pessoa, gravação), nas gravações da 1a. Participante com falha do programa em
    todas as suas gravações de teste sai, com o motivo (campo 22: falha total indica defeito na
    entrada, não desempenho).
    """
    do_sist = {}
    for l in linhas_sist:
        if l["versao"] != versao:
            continue
        chave = (l["pessoa"], l["gravacao"])
        if chave in do_sist:
            raise ValueError("gravação {} de {} repetida em {} ({})".format(
                l["gravacao"], l["pessoa"], rotulo, versao or "única"))
        do_sist[chave] = l
    pares = defaultdict(lambda: ([], []))
    falhas, total = Counter(), Counter()
    faltando = []
    for l in linhas_p:
        if l["pessoa"] not in pessoas:
            continue
        par = do_sist.get((l["pessoa"], l["gravacao"]))
        if par is None:
            faltando.append((l["pessoa"], l["gravacao"]))
            continue
        if par["frase"] != l["frase"]:
            raise ValueError("a gravação {} de {} é {!r} no Personalizado e {!r} em "
                             "{}".format(l["gravacao"], l["pessoa"], l["frase"],
                                         par["frase"], rotulo))
        total[l["pessoa"]] += 1
        falhas[l["pessoa"]] += int(par["falha"])
        a, b = pares[(l["pessoa"], l["frase"])]
        a.append(ler_acerto(l["acerto"]))
        b.append(par["acerto"])
    if faltando:
        raise ValueError("{} gravação(ões) da 1a sem linha em {} ({}; a primeira: {} {})"
                         .format(len(faltando), rotulo, versao or "versão única",
                                 *faltando[0]))
    fora = {p: ("falha do programa em todas as {} gravações de teste ({}): defeito na "
                "entrada, não desempenho; sai desta comparação".format(total[p], rotulo))
            for p in total if total[p] and falhas[p] == total[p]}
    usados = sorted(p for p in pessoas if total[p] and p not in fora)
    frases = sorted({f for (p, f) in pares if p in usados})
    D = np.full((len(usados), len(frases)), np.nan)
    for i, p in enumerate(usados):
        for j, f in enumerate(frases):
            if (p, f) in pares:
                a, b = pares[(p, f)]
                D[i, j] = float(np.mean(a) - np.mean(b))
    return usados, frases, D, fora


def uar_e_empates_por_participante(linhas_p, linhas_sist, pessoas, versao=""):
    """A UAR de um sistema e os empates no topo, por participante, nas gravações da 1a.

    Mesmas gravações e frases avaliáveis do Personalizado (`linhas_p`), pareadas por gravação;
    UAR é a média, entre as frases, da proporção de acerto de cada frase (campo 17). Ao lado,
    o número e a fração de gravações com empate na maior nota (campo 16). Sem a coluna `empate`
    no arquivo, a contagem sai None e `motivo_sem_empates` diz por quê.
    """
    do_sist = {(l["pessoa"], l["gravacao"]): l for l in linhas_sist if l["versao"] == versao}
    acertos = defaultdict(lambda: defaultdict(list))
    empates = defaultdict(list)
    for l in linhas_p:
        par = do_sist.get((l["pessoa"], l["gravacao"]))
        if l["pessoa"] not in pessoas or par is None:
            continue
        acertos[l["pessoa"]][l["frase"]].append(par["acerto"])
        empates[l["pessoa"]].append(par.get("empate"))
    por_participante = {}
    sem_coluna = False
    for p in sorted(acertos):
        e = empates[p]
        k = None if any(x is None for x in e) else sum(1 for x in e if x)
        sem_coluna = sem_coluna or k is None
        por_participante[p] = {
            "uar": float(np.mean([np.mean(v) for v in acertos[p].values()])),
            "gravacoes": len(e), "com_empate_no_topo": k,
            "fracao_de_empate": None if k is None else k / len(e)}
    return {"por_participante": por_participante,
            "motivo_sem_empates": ("o arquivo não traz a coluna empate: a contagem do campo "
                                   "16 não pode ser feita" if sem_coluna else "")}


def _contagem_de_falhas(linhas_sist, versao=""):
    c = Counter(l["pessoa"] for l in linhas_sist if l["versao"] == versao and l["falha"])
    return dict(sorted(c.items()))


def h1c_na_analise(pessoas, linhas, chaves, diretorio, frases_registradas=TODAS,
                   fonte_das_frases=None, modo=None):
    """A 1c: Personalizado contra a escolha forçada, nas três versões da nota (campos 03, 15, 20
    e 22).

    Cada versão tem o teste da 1a (t de uma amostra, unilateral, gl N − 1, mínimo de 3), sobre os
    elegíveis e as gravações da 1a, restritos a quem tem resultado nas três versões (falha total
    numa versão tira o participante da 1c, com o motivo; campo 22). O valor p da 1c é o maior
    dos três (campo 20); quem decide se ele vale como veredito é `decidir_a_h1`. A regra das
    doze frases é aplicada a esses participantes (`frases_registradas` omitido não a aplica).
    Devolve {"teste_da_parte": {veredito, p_por_versao, motivo, n}, "por_versao": {versão:
    teste e descrição}, ...}.
    """
    pessoas = list(pessoas)
    saida = {"comparador": "escolha_forcada", "versoes_da_nota": list(VERSOES_DA_1C),
             "regra": "o valor p da 1c é o maior dos três valores p unilaterais",
             "fonte": "pré-registro, campos 03, 15, 18, 20 e 22"}
    try:
        brutas = ler_sistema_por_gravacao(diretorio, ARQUIVO_DA_ESCOLHA_FORCADA,
                                          versoes=VERSOES_DA_1C)
        if brutas is None:
            raise ValueError("sem o arquivo {}: a escolha forçada não rodou".format(
                ARQUIVO_DA_ESCOLHA_FORCADA))
        linhas_p = linhas_do_personalizado_da_1a(linhas, pessoas, chaves)
        fora = {}
        com_resultado = set(pessoas)
        for v in VERSOES_DA_1C:
            usados_v, _f, _D, fora_v = tabela_contra_o_personalizado(
                linhas_p, brutas, set(pessoas), ARQUIVO_DA_ESCOLHA_FORCADA, v)
            com_resultado &= set(usados_v)
            for p, m in fora_v.items():
                fora.setdefault(p, []).append("{}: {}".format(v, m))
        usados = sorted(com_resultado)
        tabelas = {v: tabela_contra_o_personalizado(
            linhas_p, brutas, set(usados), ARQUIVO_DA_ESCOLHA_FORCADA, v)
            for v in VERSOES_DA_1C}
    except ValueError as erro:
        # um arquivo que não passa nas conferências não é "escolha forçada sem resultado"
        # (campos 20 e 22): no modo pré-registrado a análise para
        if modo == "pre_registrado":
            raise ErroForaDosMotivosRegistrados("1c", erro) from erro
        saida.update(teste_da_parte={"veredito": None, "n": 0, "p_por_versao": {},
                                     "motivo": "escolha forçada sem resultado: {}".format(erro),
                                     "fora_dos_motivos_registrados": True},
                     por_versao={})
        return saida
    frases = tabelas[VERSOES_DA_1C[0]][1] if usados else []
    das_frases = ("" if frases_registradas is TODAS else
                  motivo_das_doze_frases(frases, frases_registradas, fonte_das_frases))
    por_versao, motivo = {}, ""
    if not usados:
        motivo = ("nenhum participante com resultado nas três versões da nota: a comparação "
                  "fica sem estimativa")
    for v in VERSOES_DA_1C:
        _u, _f, D, _fv = tabelas[v]
        r, decisao = _decidir_pelas_frases_fixas(D, n_minimo=N_MINIMO_DA_H1, alfa=ALFA_DA_H1)
        if decisao["veredito"] is None and not motivo:
            motivo = "{}: {}".format(v, decisao.get("motivo") or "sem veredito")
        if das_frases and decisao["veredito"] is not None:
            # motivo conferido antes do teste (campo 20): sem t, sem valor p e sem veredito
            decisao = dict(decisao, veredito=None, resultado="sem veredito",
                           status="sem_veredito", motivo=das_frases,
                           teste=so_descricao(decisao.get("teste")))
        ganhos = dict(zip(usados, r["ganhos_por_participante"]))
        est = estimativa_com_95(ganhos)
        est95 = sem_estimativa_se_faltar(est, len(usados), das_frases)
        por_versao[v] = dict(decisao, ganho_por_participante=ganhos,
                             falhas_por_participante=_contagem_de_falhas(brutas, v),
                             uar_e_empates=uar_e_empates_por_participante(
                                 linhas_p, brutas, set(usados), v),
                             estimativa_95=est95,
                             **ganhos_negativos_e_menor(ganhos),
                             **_descricao_dos_ganhos(ganhos))
        if est95 is not est:
            # sem estimativa pelos motivos do campo 20: nem ganho do grupo, nem intervalo, nem
            # teste
            for k in ("teste", "ganho_observado"):
                por_versao[v].pop(k, None)
            por_versao[v].update(ganho_medio=None, ganho_mediano=None)
    motivo = das_frases or motivo
    saida.update(participantes_usados=usados, frases_no_grupo=frases,
                 fora_e_por_que={p: "; ".join(m) for p, m in sorted(fora.items())},
                 por_versao=por_versao)
    if motivo:
        saida["teste_da_parte"] = {"veredito": None, "n": len(usados), "p_por_versao": {},
                                   "motivo": motivo}
    else:
        saida["teste_da_parte"] = {
            "n": len(usados), "motivo": "",
            "p_por_versao": {v: por_versao[v]["teste"]["p"] for v in VERSOES_DA_1C}}
    return saida


def comparacao_secundaria_large_v3(pessoas, linhas, chaves, diretorio,
                                   frases_registradas=TODAS, fonte_das_frases=None, modo=None):
    """Comparação secundária com o Whisper large-v3 (campos 03, 18 e 20).

    Ganho médio, erro-padrão e intervalo de 95 %, sem valor p e sem veredito, e sem dizer se o
    intervalo exclui zero. Mesmos elegíveis e gravações da 1a; falha total do large-v3 num
    participante tira-o desta comparação. Fica sem estimativa pelos motivos de 'sem veredito'
    do campo 20, a regra das doze frases entre eles (`frases_registradas` omitido não a
    aplica).
    """
    base = {"comparador": "whisper_large_v3_transcricao_livre",
            "papel": "comparação secundária, sem valor p e sem veredito",
            "fonte": "pré-registro, campos 03, 15, 18 e 20"}
    try:
        brutas = ler_sistema_por_gravacao(diretorio, ARQUIVO_DO_LARGE_V3, versoes=("",))
        if brutas is None:
            raise ValueError("sem o arquivo {}: o large-v3 não rodou".format(
                ARQUIVO_DO_LARGE_V3))
        linhas_p = linhas_do_personalizado_da_1a(linhas, list(pessoas), chaves)
        usados, frases, D, fora = tabela_contra_o_personalizado(
            linhas_p, brutas, set(pessoas), ARQUIVO_DO_LARGE_V3)
    except ValueError as erro:
        if modo == "pre_registrado":
            raise ErroForaDosMotivosRegistrados("1a, comparação secundária", erro) from erro
        return dict(base, disponivel=False, motivo=str(erro), fora_dos_motivos_registrados=True)
    g = ganhos_da_tabela(usados, D)
    das_frases = ("" if frases_registradas is TODAS else
                  motivo_das_doze_frases(frases, frases_registradas, fonte_das_frases))
    est = sem_estimativa_se_faltar(estimativa_com_95(g), len(usados), das_frases)
    return dict(base, disponivel=True, fora_e_por_que=fora, frases_no_grupo=frases,
                falhas_por_participante=_contagem_de_falhas(brutas),
                uar_e_empates=uar_e_empates_por_participante(linhas_p, brutas, set(usados)),
                **est)


def frases_registradas_para_a_1a(config, linhas, modo):
    """(frases, fonte) das doze frases registradas, para a regra das doze (campo 22).

    Vêm de `frases_alvo` do config.yaml. Se nenhum rótulo do acertos.csv estiver entre elas
    (dado sintético com outros rótulos), fora do modo pré-registrado valem os rótulos do
    próprio arquivo, com a fonte declarada; no modo pré-registrado, a lista fica indisponível
    e a 1a, sem veredito. Com a lista indisponível, a fonte diz se o config.yaml não trouxe
    `frases_alvo` ou se os rótulos do acertos.csv não são os dele.
    """
    do_config = sorted((config or {}).get("frases_alvo") or {}) if config else []
    nos_dados = sorted({l["frase"] for l in linhas if l.get("frase")})
    if do_config and set(do_config) & set(nos_dados):
        return do_config, "config.yaml, frases_alvo"
    if modo != "pre_registrado" and nos_dados:
        return nos_dados, ("rótulos do acertos.csv: nenhum rótulo do config.yaml presente "
                           "(dado sintético com outros rótulos); fora do modo "
                           "pré-registrado")
    if not do_config:
        return None, "o config.yaml não foi lido ou não tem frases_alvo"
    return None, ("nenhum rótulo de frase do acertos.csv está entre as frases_alvo do "
                  "config.yaml")


def rotulos_fora_das_frases_registradas(config, linhas, modo):
    """Os rótulos de frase do acertos.csv fora das doze registradas (`frases_alvo` do
    config.yaml), que a análise recusa (campos 03 e 17).

    Com a lista em uso (algum rótulo do arquivo está nela), todo rótulo fora dela é recusado,
    em qualquer modo; no modo pré-registrado, também quando nenhum rótulo está nela. Fora desse
    modo, um arquivo sem nenhum rótulo da lista é dado sintético e segue com os próprios
    rótulos (`frases_registradas_para_a_1a`). Sem a lista no config.yaml, não há o que
    conferir.
    """
    do_config = set((config or {}).get("frases_alvo") or {}) if config else set()
    nos_dados = {l["frase"] for l in linhas if l.get("frase")}
    if not do_config or (not nos_dados & do_config and modo != "pre_registrado"):
        return []
    return sorted(nos_dados - do_config)


def motivo_comum_a_1a_e_1b(fixas, frases_registradas, elegibilidade_verificada=True,
                           fonte_das_frases=None):
    """Motivo de 'sem veredito' que vale para a 1a e a 1b juntas, ou "" (campo 20).

    A 1b usa os elegíveis e as frases da 1a: elegibilidade não verificada e a regra das doze
    frases tiram o veredito das duas. Com o Holm, a 1b é testada mesmo sem a 1a, e por isso o
    motivo é conferido nas duas.
    """
    if not elegibilidade_verificada:
        return ("elegibilidade não verificada: sem {} não se sabe se as sessões de treino "
                "foram feitas (campo 20)".format(ARQUIVO_DO_TREINO_POR_SESSAO))
    return motivo_das_doze_frases(fixas.get("frases_no_grupo"), frases_registradas,
                                  fonte_das_frases)


def _teste_da_1a(fixas, frases_registradas, elegibilidade_verificada=True,
                 fonte_das_frases=None):
    """O teste da 1a com os motivos de 'sem veredito' verificados antes (campo 20)."""
    n = int(fixas.get("n_participantes") or 0)
    comum = motivo_comum_a_1a_e_1b(fixas, frases_registradas, elegibilidade_verificada,
                                   fonte_das_frases)
    if comum:
        return {"veredito": None, "n": n, "motivo": comum}
    veredito = fixas.get("veredito")
    return {"veredito": veredito, "n": n, "motivo": fixas.get("motivo") or "",
            "p": (fixas.get("teste") or {}).get("p") if veredito is not None else None}


def _teste_da_1b(h1b, pessoas, estado_da_verificacao):
    """O teste da 1b a partir de `h1b_na_analise`, com os motivos registrados (campos 18 e 20)."""
    if estado_da_verificacao[0] == "pendente":
        return {"veredito": None, "n": len(h1b.get("participantes_usados") or []),
                "motivo": "a verificação da regra dos dois métodos ainda não foi feita: "
                          "sem ela a 1b não recebe veredito (campo 18)"}
    if estado_da_verificacao[0] == "reprovada":
        return {"veredito": None, "n": len(h1b.get("participantes_usados") or []),
                "motivo": "a repetição da verificação da regra dos dois métodos reprovou a "
                          "regra ({}): a 1b fica sem veredito (campos 18 e 20)".format(
                              estado_da_verificacao[1])}
    teste = h1b.get("teste") or {}
    usados = h1b.get("participantes_usados") or []
    n = len(usados)
    if usados and sorted(usados) != sorted(pessoas):
        return {"veredito": None, "n": n,
                "motivo": "sem o igualado para {}: sorteio sem classificador".format(
                    sorted(set(pessoas) - set(usados)))}
    if teste.get("status") != "calculado":
        return {"veredito": None, "n": n,
                "motivo": h1b.get("motivo") or teste.get("motivo") or "teste da 1b sem resultado"}
    return {"veredito": bool(teste.get("passou")), "n": n, "p": teste.get("p"),
            "motivo": h1b.get("motivo") or ""}


def _motivo_sem_estimativa_da_1b(h1b, t1b):
    """Por que a 1b não tem estimativa nem intervalo de 95 % (o motivo de `h1b_na_analise`), ou
    None quando tem."""
    teste = h1b.get("teste")
    if isinstance(teste, dict) and teste.get("intervalo_95") is not None:
        return None
    return (h1b.get("motivo") or (teste or {}).get("motivo") or t1b.get("motivo")
            or "teste da 1b sem resultado")


def _motivo_sem_estimativa_da_1c(h1c, t1c):
    """Por que a 1c não tem estimativa nem intervalo de 95 % em alguma versão da nota, ou None
    quando as três têm."""
    por_versao = h1c.get("por_versao") or {}
    if not por_versao:
        return t1c.get("motivo") or "escolha forçada sem resultado"
    for v in VERSOES_DA_1C:
        est = (por_versao.get(v) or {}).get("estimativa_95") or {}
        if est.get("intervalo_95") is None:
            return "{}: {}".format(v, est.get("motivo") or t1c.get("motivo")
                                   or "sem estimativa")
    return None


def ganhos_negativos_e_menor(ganhos):
    """Nº de participantes com ganho negativo e o menor ganho individual (campo 20)."""
    v = [float(g) for g in (ganhos or {}).values()]
    return {"participantes_com_ganho_negativo": sum(1 for g in v if g < 0),
            "menor_ganho_individual": min(v) if v else None}


def acerto_absoluto_da_1a(por_part, pessoas):
    """UAR do Personalizado e do Genérico de cada elegível e a média, com o acaso.

    Só descrição, sem teste (campo 20): a 1a é lida ao lado disto.
    """
    linhas = {}
    for p in pessoas:
        u = (por_part.get(p) or {}).get("uar") or {}
        linhas[p] = {"personalizado": u.get("personalizado"), "generico": u.get("generico"),
                     "personalizado_menos_acaso": (None if u.get("personalizado") is None
                                                   else float(u["personalizado"]) - ACASO)}
    def _media(c):
        v = [x[c] for x in linhas.values() if x[c] is not None and np.isfinite(x[c])]
        return float(np.mean(v)) if v else None
    return {"acaso": ACASO, "por_participante": linhas,
            "media": {c: _media(c) for c in ("personalizado", "generico",
                                             "personalizado_menos_acaso")},
            "papel": ("descrição, sem teste e sem mudar veredito: a 1a afirma vantagem "
                      "sobre o Genérico, sem afirmar que o Personalizado identifica as "
                      "frases acima do acaso")}


def sequencia_confirmatoria_da_h1(fixas, h1b, h1c, chaves, frases_registradas, por_part,
                                  elegibilidade_verificada=True, fonte_das_frases=None):
    """Compõe a 1a, a 1b e a 1c pela regra registrada e ajusta o que sai.

    `fixas` é o teste da 1a (`h1a_frases_fixas`), `h1b` a saída de `h1b_na_analise` e `h1c` a
    de `h1c_na_analise`; as três são sempre calculadas, e `decidir_a_h1` decide o nível de cada
    uma e se a 1c vale como veredito. Parte que não sai sustentada nem não sustentada leva só a
    estimativa e o intervalo de 95 %, sem t, sem valor p e sem o intervalo de 92 % (campos 18 e
    20). Devolve o bloco `h1_registrada` do resultado.
    """
    verificacao = estado_da_verificacao_dos_dois_metodos(chaves)
    pessoas = list(fixas.get("participantes_usados") or [])
    t1a = _teste_da_1a(fixas, frases_registradas, elegibilidade_verificada, fonte_das_frases)
    t1b = _teste_da_1b(h1b, pessoas, verificacao)
    comum = motivo_comum_a_1a_e_1b(fixas, frases_registradas, elegibilidade_verificada,
                                   fonte_das_frases)
    if comum and t1b.get("veredito") is not None:
        t1b = {"veredito": None, "n": t1b.get("n"), "motivo": comum}
    t1b = dict(t1b, sem_estimativa=_motivo_sem_estimativa_da_1b(h1b, t1b))
    t1c = dict(h1c["teste_da_parte"],
               sem_estimativa=_motivo_sem_estimativa_da_1c(h1c, h1c["teste_da_parte"]))
    decisao = decidir_a_h1(t1a, t1b, t1c)
    teste_1a, teste_1b = fixas.get("teste"), h1b.get("teste")
    teste_1a = (sem_o_intervalo_de_95(teste_1a) if com_veredito(decisao["1a"]["estado"])
                else so_descricao(teste_1a))
    teste_1b = (sem_o_intervalo_de_95(teste_1b) if com_veredito(decisao["1b"]["estado"])
                else so_descricao(teste_1b))
    por_versao = h1c.get("por_versao") or {}
    if com_veredito(decisao["1c"]["estado"]):
        por_versao = {v: dict({k: x for k, x in b.items() if k != "estimativa_95"},
                              teste=sem_o_intervalo_de_95(b.get("teste")))
                      for v, b in por_versao.items()}
    else:
        por_versao = {v: sem_rotulo_de_veredito(b) for v, b in por_versao.items()}
    partes = {
        "1a": dict(decisao["1a"], teste=teste_1a,
                   ganho_por_participante=fixas.get("ganho_por_participante"),
                   **ganhos_negativos_e_menor(fixas.get("ganho_por_participante")),
                   acerto_absoluto=acerto_absoluto_da_1a(por_part, pessoas)),
        "1b": dict(decisao["1b"], teste=teste_1b,
                   ganho_por_participante=h1b.get("ganho_por_participante"),
                   **ganhos_negativos_e_menor(h1b.get("ganho_por_participante"))),
        "1c": dict(decisao["1c"], por_versao=por_versao),
    }
    return {"regra": REGRA,
            "verificacao_dos_dois_metodos": {"estado": verificacao[0],
                                             "motivo": verificacao[1]},
            "partes": partes, "leitura": decisao["leitura"],
            "fonte": "pré-registro, campos 03, 18, 20 e 22"}
