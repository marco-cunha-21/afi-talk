"""O que o pré-registro promete relatar por participante e sessão sobre a coleta (campos 11 e
16; Protocolo detalhado, seção 10) e que não estava em nenhuma saída.

Duas saídas da avaliação oficial:

`sessoes_por_participante.csv`, uma linha por (pessoa, sessão):
  - duração da sessão (campo 11: "the duration of each session is reported"): soma, por dia de
    gravação da sessão, do intervalo entre o primeiro e o último recebimento guardado no banco,
    em minutos. Leitura declarada, limite inferior: não conta o tempo antes do primeiro envio,
    nem gravações recusadas no envio ou reprovadas na entrada do banco;
  - aparelho, cômodo e posição da sessão, em categorias (`io_store.condicoes_sem_texto_livre`),
    e se mudaram em relação à sessão 1 (campo 11: "A change midway through the study is logged
    and reported per participant"); a resposta "Em que aparelho?" é comparada pela impressão do
    texto que a família escreveu (`io_store.impressao_do_aparelho`, com sal local), para que
    "celular da mãe" e "celular do pai" não virem o mesmo aparelho; gravação sem impressão é
    comparada pelos termos que ficam no banco (sistema, marca, modelo); sem gravação guardada da
    sessão 1, a coluna fica vazia;
  - "algo diferente hoje?" (campo 16, contexto da sessão): `sim` se alguma gravação da sessão
    traz `sim`, `nao` se todas as respostas são `nao`, `sem resposta` se nenhuma gravação traz
    resposta;
  - local das sessões (casa ou consultório) e quem acompanha (familiar ou fonoaudióloga),
    declarados antes da primeira sessão (campo 16), e mudança de local no meio do estudo, lidos
    do arquivo da pesquisadora `local_e_acompanhante.csv`;
  - orientação técnica dada depois da sessão (campo 11; seção 10), lida do arquivo da
    pesquisadora `orientacao_tecnica.csv`.

`fala_cortada_nas_sessoes_3_a_6.csv`, uma linha por (pessoa, sessão, frase) das sessões 3 a 6
com gravação recebida: quantas foram reprovadas na entrada do banco por fala cortada (campo
11: "the number of such recordings is reported per participant, session and phrase"). Fonte:
o registro da ingestão do Drive, última linha de cada arquivo.

Os dois arquivos da pesquisadora ficam em `<store>/registro_da_pesquisadora/`, fora do
repositório, com código de participante e valores de lista fechada:
  local_e_acompanhante.csv  pessoa, a_partir_da_sessao, local, acompanhante
      local: casa | consultorio; acompanhante: familiar | fonoaudiologa. A linha da sessão 1 é
      a declaração antes da primeira sessão; uma linha com sessão maior registra uma mudança.
  orientacao_tecnica.csv    pessoa, depois_da_sessao, data, itens
      itens: um ou mais de distancia_20_30_cm, menos_ruido_no_mesmo_comodo, mesmo_navegador,
      fechar_outros_aplicativos, separados por "|" (a lista do campo 11).
Valor fora da lista não é copiado: a linha sai com o motivo. Nenhum texto livre é lido nem
escrito.
"""
import csv
import json
from datetime import datetime
from pathlib import Path

ARQUIVO_DAS_SESSOES = "sessoes_por_participante.csv"
ARQUIVO_DA_FALA_CORTADA = "fala_cortada_nas_sessoes_3_a_6.csv"
PASTA_DA_PESQUISADORA = "registro_da_pesquisadora"
ARQUIVO_DO_LOCAL = "local_e_acompanhante.csv"
ARQUIVO_DA_ORIENTACAO = "orientacao_tecnica.csv"
LOCAIS = ("casa", "consultorio")
ACOMPANHANTES = ("familiar", "fonoaudiologa")
ITENS_DA_ORIENTACAO = ("distancia_20_30_cm", "menos_ruido_no_mesmo_comodo",
                       "mesmo_navegador", "fechar_outros_aplicativos")
SESSOES_DA_FALA_CORTADA = (3, 4, 5, 6)
MARCA_DA_FALA_CORTADA = "Classe 1 (fala cortada)"
COLUNAS_DAS_SESSOES = (
    "pessoa", "sessao", "gravacoes_guardadas", "dias_com_gravacao",
    "duracao_entre_recebimentos_min", "dispositivo", "ambiente", "posicao",
    "mudou_aparelho_ou_comodo_desde_a_sessao_1", "algo_diferente", "local", "acompanhante",
    "mudou_local_ou_acompanhante", "orientacao_tecnica_depois_da_sessao", "motivo")
COLUNAS_DA_FALA_CORTADA = ("pessoa", "sessao", "frase", "gravacoes_recebidas",
                           "reprovadas_por_fala_cortada")


def pasta_da_pesquisadora(config):
    return Path(config["caminhos"]["store"]) / PASTA_DA_PESQUISADORA


def _ler_csv(caminho):
    if not caminho.exists():
        return None
    with open(caminho, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _inteiro(texto):
    try:
        n = int(str(texto).strip())
    except (TypeError, ValueError):
        return None
    return n if n >= 1 else None


def ler_local_e_acompanhante(config):
    """({pessoa: [(a_partir_da_sessao, local, acompanhante)]}, [motivos]) ou (None, motivo)."""
    linhas = _ler_csv(pasta_da_pesquisadora(config) / ARQUIVO_DO_LOCAL)
    if linhas is None:
        return None, "{} ausente".format(ARQUIVO_DO_LOCAL)
    saida, motivos = {}, []
    for i, l in enumerate(linhas, 2):
        pessoa, sessao = (l.get("pessoa") or "").strip(), _inteiro(l.get("a_partir_da_sessao"))
        local = (l.get("local") or "").strip()
        acompanhante = (l.get("acompanhante") or "").strip()
        if not pessoa or sessao is None or local not in LOCAIS or acompanhante not in ACOMPANHANTES:
            motivos.append("{}: linha {} fora da forma".format(ARQUIVO_DO_LOCAL, i))
            continue
        saida.setdefault(pessoa, []).append((sessao, local, acompanhante))
    return saida, motivos


def ler_orientacao_tecnica(config):
    """({(pessoa, sessão): [itens]}, [motivos]) ou (None, motivo)."""
    linhas = _ler_csv(pasta_da_pesquisadora(config) / ARQUIVO_DA_ORIENTACAO)
    if linhas is None:
        return None, "{} ausente".format(ARQUIVO_DA_ORIENTACAO)
    saida, motivos = {}, []
    for i, l in enumerate(linhas, 2):
        pessoa, sessao = (l.get("pessoa") or "").strip(), _inteiro(l.get("depois_da_sessao"))
        itens = [x.strip() for x in (l.get("itens") or "").split("|") if x.strip()]
        if not pessoa or sessao is None or not itens or any(
                x not in ITENS_DA_ORIENTACAO for x in itens):
            motivos.append("{}: linha {} fora da forma".format(ARQUIVO_DA_ORIENTACAO, i))
            continue
        saida.setdefault((pessoa, sessao), []).extend(itens)
    return saida, motivos


def _local_na_sessao(declaracoes, sessao):
    validas = sorted(d for d in declaracoes if d[0] <= sessao)
    return validas[-1][1:] if validas else None


def _mais_comum(valores):
    contagem = {}
    for v in valores:
        if v:
            contagem[v] = contagem.get(v, 0) + 1
    return max(sorted(contagem), key=contagem.get) if contagem else ""


def _algo_diferente(condicoes):
    respostas = {str(c.get("algo_diferente") or "").strip() for c in condicoes} - {""}
    if "sim" in respostas:
        return "sim"
    return "nao" if respostas == {"nao"} else "sem resposta"


def sessoes_por_participante(config, pessoas):
    from src import io_store

    locais, motivo_local = ler_local_e_acompanhante(config)
    orientacoes, motivo_orientacao = ler_orientacao_tecnica(config)
    gerais = []
    for m in (motivo_local, motivo_orientacao):
        gerais.extend([m] if isinstance(m, str) else m)
    saida = []
    for pessoa in pessoas:
        try:
            exemplos = io_store.listar_exemplos(config, pessoa)
        except (OSError, ValueError) as erro:
            saida.append(dict({c: "" for c in COLUNAS_DAS_SESSOES}, pessoa=pessoa,
                              motivo="banco não lido ({})".format(type(erro).__name__)))
            continue
        por_sessao = {}
        for x in exemplos:
            if x.get("sessao") is not None:
                por_sessao.setdefault(int(x["sessao"]), []).append(x)
        canal_da_1 = None
        local_anterior = None
        for s in sorted(por_sessao):
            grav = por_sessao[s]
            por_dia = {}
            for x in grav:
                c = x.get("gravado_em") or x.get("sessao_inicio")
                if c:
                    momento = datetime.fromisoformat(str(c))
                    por_dia.setdefault(momento.date(), []).append(momento)
            minutos = sum((max(v) - min(v)).total_seconds() for v in por_dia.values()) / 60
            cond = [x.get("condicoes") or {} for x in grav]
            canal = tuple(_mais_comum(c.get(k) for c in cond)
                          for k in ("dispositivo", "ambiente", "posicao"))
            # o aparelho da comparação: a impressão do texto original, ou a categoria
            aparelho = _mais_comum(c.get(io_store.CAMPO_DA_IMPRESSAO_DO_APARELHO)
                                   or c.get("dispositivo") for c in cond)
            comparado = (aparelho, canal[1])
            if s == 1:
                canal_da_1 = comparado
            linha = {"pessoa": pessoa, "sessao": s, "gravacoes_guardadas": len(grav),
                     "dias_com_gravacao": len(por_dia),
                     "duracao_entre_recebimentos_min": "{:.1f}".format(minutos)
                     if por_dia else "",
                     "dispositivo": canal[0], "ambiente": canal[1], "posicao": canal[2],
                     "mudou_aparelho_ou_comodo_desde_a_sessao_1": (
                         "" if canal_da_1 is None
                         else "sim" if comparado != canal_da_1 else "nao"),
                     "algo_diferente": _algo_diferente(cond),
                     "motivo": "; ".join(gerais)}
            if locais is not None:
                atual = _local_na_sessao(locais.get(pessoa, []), s)
                linha.update(local=atual[0] if atual else "",
                             acompanhante=atual[1] if atual else "",
                             mudou_local_ou_acompanhante=(
                                 "" if atual is None or local_anterior is None
                                 else "sim" if atual != local_anterior else "nao"))
                local_anterior = atual or local_anterior
            if orientacoes is not None:
                linha["orientacao_tecnica_depois_da_sessao"] = "|".join(
                    orientacoes.get((pessoa, s), [])) or "nenhuma"
            saida.append(dict({c: "" for c in COLUNAS_DAS_SESSOES}, **linha))
    return saida


def fala_cortada_nas_sessoes_3_a_6(config, pessoas):
    """Pelo registro da ingestão do Drive (última linha de cada arquivo de gravação)."""
    from src.registro_de_integridade import pasta_do_registro

    caminho = pasta_do_registro(config) / "ingestao_do_drive.jsonl"
    ultima = {}
    if caminho.exists():
        with open(caminho, encoding="utf-8") as f:
            for texto in f:
                if not texto.strip():
                    continue
                linha = json.loads(texto)
                if linha.get("tipo") or not linha.get("arquivo"):
                    continue          # registros de tomada e relatos não são gravação
                ultima[Path(str(linha["arquivo"]).replace("\\", "/")).name] = linha
    contagem = {}
    for linha in ultima.values():
        try:
            sessao = int(linha.get("sessao"))
        except (TypeError, ValueError):
            continue
        pessoa, frase = str(linha.get("pessoa") or ""), str(linha.get("rotulo") or "")
        if pessoa not in pessoas or sessao not in SESSOES_DA_FALA_CORTADA:
            continue
        chave = (pessoa, sessao, frase)
        recebidas, cortadas = contagem.get(chave, (0, 0))
        cortada = (linha.get("destino") == "reprovada" and linha.get("classe") == 1
                   and MARCA_DA_FALA_CORTADA in str(linha.get("motivo") or ""))
        contagem[chave] = (recebidas + 1, cortadas + int(cortada))
    return [{"pessoa": p, "sessao": s, "frase": f, "gravacoes_recebidas": r,
             "reprovadas_por_fala_cortada": c}
            for (p, s, f), (r, c) in sorted(contagem.items())]


def gravar_csvs(config, pessoas, diretorio):
    from src.exportar_acertos import _gravar_csv

    a = _gravar_csv(sessoes_por_participante(config, pessoas), COLUNAS_DAS_SESSOES,
                    diretorio, ARQUIVO_DAS_SESSOES)
    b = _gravar_csv(fala_cortada_nas_sessoes_3_a_6(config, pessoas), COLUNAS_DA_FALA_CORTADA,
                    diretorio, ARQUIVO_DA_FALA_CORTADA)
    return a, b
