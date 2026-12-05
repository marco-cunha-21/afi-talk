"""As saídas dos sistemas do Whisper na ordem do campo 22 (pré-registro).

Ordem registrada (campos 15 e 22):

  1. em todas as gravações de teste: a transcrição livre nas duas versões do detector de
     voz (sem o detector, a da comparação principal; com o detector, a sensibilidade do item 2
     do campo 23), a escolha forçada (as 24 sequências, mais o silêncio de 30 s uma vez por
     sequência), o large-v3 sem o detector, como o médio da principal, e o Genérico com as doze
     frases como texto inicial (item 15 do campo 23); as saídas ficam
     guardadas sem calcular acerto, com o indicador de falha de cada gravação;
  2. a verificação de defeito de instalação (`src/defeito_de_instalacao.py`), antes
     de qualquer acerto: um sistema que falhou em todas as gravações de todos os
     participantes interrompe a execução sem gravar resultado.

O Genérico da comparação principal roda sem o detector de voz, fixado no registro (campo 15);
não há regra que dependa dos dados.

Só depois a avaliação calcula acertos, do que ficou guardado (`TranscritorGravado`,
`PontuadorGravado`). Falha do programa numa gravação: exceção ou mais de 600 s sem resposta,
depois de uma nova tentativa (campo 22; `evaluate.FALHAS_DO_TRANSCRITOR`). Ficam aqui também
os itens 15, 16 e 18 do campo 23, que usam as mesmas saídas.

Nada daqui vai para `results/`: as saídas têm texto transcrito, que é dado
pessoal. A avaliação leva adiante só acertos, contagens e indicadores de falha.
"""
from __future__ import annotations

import hashlib

import numpy as np

from src import evaluate
from src.defeito_de_instalacao import DefeitoDeInstalacao, verificar_defeito_de_instalacao

COM_DETECTOR = "com_detector"
SEM_DETECTOR = "sem_detector"

# Campo 15: a comparação principal (e o large-v3) usa o Genérico sem o detector de voz; com o
# detector é a sensibilidade do item 2 do campo 23.
VERSAO_DA_PRINCIPAL = SEM_DETECTOR
OUTRA_VERSAO = COM_DETECTOR
MOTIVO_DA_VERSAO = (
    "fixada no registro (campo 15): a comparação principal e o large-v3 usam o Genérico sem "
    "o detector de voz; com o detector é a sensibilidade do item 2 do campo 23")


def contagens_por_participante(respostas):
    """Esvaziadas pelo detector, transcrições vazias e falhas, por participante.

    `respostas` = lista de dicts com `pessoa`, `texto` (str ou None na falha) e `trechos` (int
    ou None). Esvaziada: 0 trechos; vazia: trechos > 0 e texto sem nenhum caractere depois da
    normalização; falha: sem resposta.
    """
    from src.transcritor import normalizar_texto

    saida = {}
    for r in respostas:
        c = saida.setdefault(r["pessoa"], {"esvaziadas_pelo_detector": 0,
                                           "transcricoes_vazias": 0, "falhas": 0,
                                           "gravacoes": 0})
        c["gravacoes"] += 1
        if r.get("texto") is None:
            c["falhas"] += 1
        elif r.get("trechos") == 0:
            c["esvaziadas_pelo_detector"] += 1
        elif not normalizar_texto(r["texto"]):
            c["transcricoes_vazias"] += 1
    return dict(sorted(saida.items()))


# Campo 23, item 15: o Genérico refeito com as doze frases como texto inicial do decodificador,
# sem o detector de voz, como o Genérico da comparação principal.
FRASES_COMO_CONTEXTO = "frases_como_contexto"
MOTIVO_SEM_O_ITEM_15 = ("item 15 do campo 23 não calculado: as saídas guardadas não têm o "
                        "Genérico com as frases como texto inicial")
MOTIVO_SEM_MODO_LIVRE = ("item 18 do campo 23 não executado: o executor da escolha "
                         "forçada não tem o modo de transcrição livre (transcrever_livre)")


def chave_do_sinal(sinal):
    """Identidade de um sinal: SHA-256 das amostras em float32 e o tamanho."""
    s = np.ascontiguousarray(np.asarray(sinal, dtype=np.float32))
    return hashlib.sha256(s.tobytes()).hexdigest(), int(s.shape[0])


def _com_nova_tentativa(chamar):
    """(True, valor, []) no sucesso; (False, None, [(tipo, mensagem)...]) depois das tentativas do
    campo 22 (a original e uma nova).
    """
    motivos = []
    for _ in range(evaluate.TENTATIVAS_DO_TRANSCRITOR):
        try:
            return True, chamar(), []
        except evaluate.FALHAS_DO_TRANSCRITOR as erro:
            motivos.append((type(erro).__name__, str(erro)))
    return False, None, motivos


def _falha(motivos):
    tipos = sorted({t for t, _ in motivos})
    return {"texto": None, "trechos": None, "falha": True,
            "tipo": "ValueError" if tipos == ["ValueError"] else "RuntimeError",
            "tentativas": len(motivos), "detalhe_protegido": [m for _, m in motivos]}


def transcrever_uma(transcritor, sinal, taxa, sem_detector=False, initial_prompt=None):
    """A saída de uma gravação na transcrição livre do WhisperX, na versão dada.

    {"texto", "trechos", "falha", ...}. A ponte precisa devolver o número de trechos do detector
    (campo 23, item 2: é o que separa a esvaziada da transcrição vazia); sem ele, é defeito de
    instalação. `initial_prompt` só no item 15 do campo 23 (texto inicial do decodificador).
    """
    extra = {} if initial_prompt is None else {"initial_prompt": initial_prompt}
    ok, r, motivos = _com_nova_tentativa(
        lambda: transcritor.transcrever_detalhado(sinal, taxa, sem_detector=sem_detector,
                                                  **extra))
    if not ok:
        return _falha(motivos)
    if not isinstance(r.get("texto"), str):
        raise DefeitoDeInstalacao("a ponte devolveu resposta sem texto: {!r}".format(
            type(r.get("texto")).__name__))
    trechos = r.get("trechos")
    if not isinstance(trechos, int) or isinstance(trechos, bool) or trechos < 0:
        raise DefeitoDeInstalacao(
            "a ponte não devolveu o número de trechos do detector ({!r}): a gravação "
            "esvaziada não se separa da transcrição vazia (campo 23, item 2); confira a "
            "versão da ponte".format(trechos))
    return {"texto": r["texto"], "trechos": trechos, "falha": False}


def transcrever_livre_uma(pontuador, sinal, taxa):
    """Item 26: a transcrição livre no executor da escolha forçada, sem detector."""
    ok, r, motivos = _com_nova_tentativa(lambda: pontuador.transcrever_livre(sinal, taxa))
    if not ok:
        return _falha(motivos)
    texto = r.get("texto") if isinstance(r, dict) else r
    if not isinstance(texto, str):
        raise DefeitoDeInstalacao("o modo livre do executor da escolha forçada devolveu "
                                  "{!r}".format(type(texto).__name__))
    return {"texto": texto, "trechos": None, "falha": False,
            "cortado_em_30s": bool(isinstance(r, dict) and r.get("cortado_em_30s"))}


def pontuar_uma(pontuador, sinal, taxa, textos):
    """As pontuações de uma gravação nas sequências dadas, na ordem de `textos`."""
    ok, pontuacoes, motivos = _com_nova_tentativa(
        lambda: pontuador.pontuar(sinal, taxa, list(textos)))
    if not ok:
        saida = _falha(motivos)
        saida["pontuacoes"] = None
        return saida
    if not isinstance(pontuacoes, list) or len(pontuacoes) != len(textos):
        raise DefeitoDeInstalacao("a escolha forçada devolveu {} pontuações para {} "
                                  "sequências".format(
                                      len(pontuacoes) if isinstance(pontuacoes, list)
                                      else pontuacoes, len(textos)))
    cortado = bool((getattr(pontuador, "ultima_resposta", None) or {}).get(
        "cortado_em_30s"))
    return {"pontuacoes": [dict(p) for p in pontuacoes], "falha": False,
            "cortado_em_30s": cortado}


def executar_saidas_brutas(config, participantes, banco, metas, configs_usados, sistemas):
    """Os passos 1 e 2 do campo 22 para o lote. Devolve as saídas guardadas.

    `banco` = {pessoa: dados de `io_store.carregar_banco_de_sinais`}; `metas` = {pessoa: meta do
    modelo final}; `configs_usados` = {pessoa: config da varredura}; `sistemas` = {"generico",
    "large_v3", "escolha_forcada"} (os executores já abertos).
    """
    from src.escolha_forcada import opcoes_da_escolha_forcada, textos_a_pontuar
    from src.escolha_forcada_calibrada import silencio_de_30_s
    from src.ponte_whisperx import texto_inicial_das_frases
    from src.transcritor import frases_alvo_para

    faltam = [s for s in ("generico", "large_v3", "escolha_forcada")
              if (sistemas or {}).get(s) is None]
    if faltam:
        raise DefeitoDeInstalacao(
            "a ordem do campo 22 executa a transcrição livre nas duas versões do "
            "detector, a escolha forçada e o large-v3 antes de qualquer acerto; faltam "
            "os executores {}".format(faltam))
    generico, large_v3, pontuador = (sistemas["generico"], sistemas["large_v3"],
                                     sistemas["escolha_forcada"])
    taxa = int(config["audio"]["taxa_amostragem"])
    detector = {"versao": VERSAO_DA_PRINCIPAL, "outra_versao": OUTRA_VERSAO,
                "motivo": MOTIVO_DA_VERSAO, "fonte": "pré-registro, campos 15 e 23"}

    # 1. saídas de todas as gravações de teste, sem calcular acerto
    opcoes = opcoes_da_escolha_forcada(config)
    por_pessoa, textos_de_todos = {}, []
    for pessoa in participantes:
        dados, meta = banco[pessoa], metas[pessoa]
        classes = sorted(str(c) for c in meta["classes"])
        frases = frases_alvo_para(configs_usados[pessoa], classes, grupo=dados.get("grupo"))
        textos = [t for _r, _g, t in textos_a_pontuar(
            {str(r): f for r, f in frases.items()}, opcoes["grafias"])]
        textos_de_todos.extend(t for t in textos if t not in textos_de_todos)
        teste = [int(i) for i in meta["divisao"]["teste"]]
        treino = [int(i) for i in meta["divisao"]["treino"]]
        texto_inicial = texto_inicial_das_frases(frases.values())
        saida = {"indices_teste": teste, "indices_treino": treino, "textos": textos,
                 "com_detector": [], "sem_detector": [], "large_v3": [],
                 FRASES_COMO_CONTEXTO: [], "texto_inicial_do_item_15": texto_inicial,
                 "escolha_forcada": [], "escolha_forcada_no_treino": [], "livre": None}
        tem_livre = callable(getattr(pontuador, "transcrever_livre", None))
        if tem_livre:
            saida["livre"] = []
        for i in teste:
            s = dados["sinais"][i]
            saida["com_detector"].append(transcrever_uma(generico, s, taxa, False))
            saida["sem_detector"].append(transcrever_uma(generico, s, taxa, True))
            saida["large_v3"].append(transcrever_uma(large_v3, s, taxa, True))
            saida[FRASES_COMO_CONTEXTO].append(
                transcrever_uma(generico, s, taxa, True, initial_prompt=texto_inicial))
            saida["escolha_forcada"].append(pontuar_uma(pontuador, s, taxa, textos))
            if tem_livre:
                saida["livre"].append(transcrever_livre_uma(pontuador, s, taxa))
        # item 16: as notas da escolha forçada no treino do próprio participante
        for i in treino:
            saida["escolha_forcada_no_treino"].append(
                pontuar_uma(pontuador, dados["sinais"][i], taxa, textos))
        por_pessoa[pessoa] = saida
    silencio = pontuar_uma(pontuador, silencio_de_30_s(taxa), taxa, textos_de_todos)
    silencio["textos"] = list(textos_de_todos)
    if silencio["falha"]:
        # o silêncio é um pedido só, para o lote inteiro: sem ele, a nota calibrada falharia em
        # todas as gravações de todos os participantes (campo 22)
        raise DefeitoDeInstalacao(
            "a escolha forçada não pontuou o silêncio de 30 s depois de uma nova "
            "tentativa: a nota calibrada falharia em todas as gravações de todos os "
            "participantes (defeito de instalação)")

    # 2. defeito de instalação, antes de qualquer acerto
    def _falhas(chave):
        return [r["falha"] for p in participantes for r in por_pessoa[p][chave]]
    resumo = verificar_defeito_de_instalacao({
        "generico_com_detector": _falhas("com_detector"),
        "generico_sem_detector": _falhas("sem_detector"),
        "escolha_forcada": _falhas("escolha_forcada"),
        "large_v3": _falhas("large_v3"),
    }, acertos_ja_calculados=False)
    return {"detector_de_voz": detector, "versao_da_principal": VERSAO_DA_PRINCIPAL,
            "outra_versao": OUTRA_VERSAO,
            "por_pessoa": por_pessoa, "silencio": silencio,
            "verificacao_de_instalacao": resumo}


def declaracao_da_fase(fase, participantes, procedencias=None):
    """O que vai ao lote (e ao `avaliacao.json`) sobre a fase: sem texto nenhum."""
    def _contagens(chave):
        respostas = [dict(r, pessoa=p) for p in participantes
                     for r in fase["por_pessoa"][p][chave] or []]
        return contagens_por_participante(respostas)

    cortadas = {p: sum(1 for r in fase["por_pessoa"][p]["escolha_forcada"]
                       if r.get("cortado_em_30s"))
                for p in participantes}
    livre = all(fase["por_pessoa"][p]["livre"] is not None for p in participantes)
    return {
        "aplicada": True,
        "ordem": ["transcrição livre nas duas versões do detector, escolha forçada e "
                  "large-v3 em todas as gravações de teste, sem acerto",
                  "verificação de defeito de instalação", "acertos"],
        "detector_de_voz": dict(fase["detector_de_voz"]),
        "versao_da_principal": fase["versao_da_principal"],
        "outra_versao": fase["outra_versao"],
        "contagens_por_participante": {
            COM_DETECTOR: _contagens("com_detector"),
            SEM_DETECTOR: _contagens("sem_detector"),
            "large_v3_na_versao_da_principal": _contagens("large_v3"),
        },
        "verificacao_de_instalacao": fase["verificacao_de_instalacao"],
        "escolha_forcada": {
            "gravacoes_pontuadas_so_nos_primeiros_30s_por_participante": cortadas,
            "silencio_de_30s": ("pontuado uma vez por sequência" if not
                                fase["silencio"]["falha"] else
                                "falhou: a calibrada fica em falha em todas as gravações"),
            "treino_pontuado_para_o_item_16": True,
        },
        "item_15": {"executado": True,
                    "texto_inicial": sorted({fase["por_pessoa"][p]["texto_inicial_do_item_15"]
                                             for p in participantes}),
                    "contagens_por_participante": _contagens(FRASES_COMO_CONTEXTO)},
        "item_18": ({"executado": True} if livre else
                    {"executado": False, "motivo": MOTIVO_SEM_MODO_LIVRE}),
        "procedencia": procedencias or {},
        "fonte": "pré-registro, campos 15 e 22; anexo, seção 6",
    }


class SaidaNaoGuardada(Exception):
    """A avaliação pediu a saída de um sinal que a fase do campo 22 não guardou.

    Não é falha do programa numa gravação, e por isso não herda das exceções que o Genérico e a
    escolha forçada contam como erro: as gravações lidas na avaliação mudaram desde a fase, e o
    lote para sem resultado.
    """


class TranscritorGravado:
    """Devolve, para cada sinal, o texto já guardado pela fase; não transcreve.

    A falha guardada (depois das duas tentativas) volta como exceção do mesmo tipo, para que
    `evaluate.avaliar_transcricao` a conte como falha do transcritor, do jeito de sempre. Sinal
    sem saída guardada é recusado: a avaliação não pode pedir uma transcrição que a ordem do
    campo 22 não fez.
    """

    def __init__(self, sinais, respostas, procedencia=None, nome="transcritor_gravado"):
        if len(sinais) != len(respostas):
            raise ValueError("{} sinais e {} saídas guardadas".format(len(sinais),
                                                                      len(respostas)))
        self._mapa = {}
        for s, r in zip(sinais, respostas):
            chave = chave_do_sinal(s)
            if chave in self._mapa and self._mapa[chave] != r:
                raise ValueError("o mesmo áudio tem duas saídas guardadas diferentes")
            self._mapa[chave] = r
        self.procedencia = procedencia if procedencia is not None else (
            "NAO_INFORMADO: saídas guardadas sem procedência")
        self.nome = nome

    def transcrever(self, sinal, taxa):
        r = self._mapa.get(chave_do_sinal(sinal))
        if r is None:
            raise SaidaNaoGuardada("gravação sem saída guardada na fase do campo 22")
        if r["falha"]:
            erro = ValueError if r.get("tipo") == "ValueError" else RuntimeError
            raise erro("falha do programa nesta gravação, depois de uma nova tentativa "
                       "(guardada na fase do campo 22)")
        return r["texto"]


class PontuadorGravado:
    """Devolve as pontuações guardadas pela fase; não pontua.

    O silêncio de 30 s (zeros) é respondido pelas notas de silêncio guardadas, uma por
    sequência. Falha guardada volta como ValueError, que a escolha forçada conta como falha
    daquela gravação (`avaliar_escolha_forcada`).
    """

    def __init__(self, sinais, respostas, textos, silencio, procedencia=None):
        if len(sinais) != len(respostas):
            raise ValueError("{} sinais e {} saídas guardadas".format(len(sinais),
                                                                      len(respostas)))
        self.textos = list(textos)
        self._mapa = {}
        for s, r in zip(sinais, respostas):
            self._mapa[chave_do_sinal(s)] = r
        self._silencio = silencio
        self.procedencia = procedencia if procedencia is not None else (
            "NAO_INFORMADO: saídas guardadas sem procedência")

    def pontuar(self, sinal, taxa, textos):
        r = self._mapa.get(chave_do_sinal(sinal))
        if r is None:
            if np.asarray(sinal).any():
                raise SaidaNaoGuardada("gravação sem pontuação guardada na fase do campo 22")
            if self._silencio["falha"]:
                raise ValueError("o silêncio de 30 s falhou na fase do campo 22")
            por_texto = dict(zip(self._silencio["textos"], self._silencio["pontuacoes"]))
        else:
            if r["falha"]:
                raise ValueError("falha do programa nesta gravação, depois de uma nova "
                                 "tentativa (guardada na fase do campo 22)")
            por_texto = dict(zip(self.textos, r["pontuacoes"]))
        faltam = [t for t in textos if t not in por_texto]
        if faltam:
            raise SaidaNaoGuardada("sequências {} sem pontuação guardada".format(faltam))
        return [dict(por_texto[t]) for t in textos]


def sistema_de_transcricao_gravada(sinais, verdadeiros, frases, respostas, taxa,
                                   procedencia=None):
    """Acertos de um sistema de transcrição livre a partir das saídas guardadas.

    A mesma associação do Genérico (`evaluate.avaliar_transcricao`: normalização,
    SequenceMatcher, sem limiar, transcrição vazia e falha valem erro, empate 1/k). Falha em
    todas as gravações não tira as linhas: o bloco sai com todas marcadas (a análise tira o
    participante só daquela comparação, campo 22). Devolve só acertos, empates, predições,
    falhas e esvaziadas, sem texto.
    """
    transcritor = TranscritorGravado(sinais, respostas, procedencia)
    esvaziadas = [i for i, r in enumerate(respostas)
                  if not r["falha"] and r.get("trechos") == 0]
    try:
        r = evaluate.avaliar_transcricao(sinais, verdadeiros, frases, transcritor, taxa)
    except evaluate.PaneDoTranscritor as erro:
        n = len(verdadeiros)
        from src.transcritor import FALHA_DO_TRANSCRITOR
        return {"verdadeiros": [str(v) for v in verdadeiros], "acertos": [0.0] * n,
                "empatadas_no_topo": [[] for _ in range(n)],
                "predicoes": [FALHA_DO_TRANSCRITOR] * n, "falhas": list(range(n)),
                "esvaziadas": [], "uar": None,
                "falha_em_todas": "falha do programa em todas as gravações de teste: "
                                  "{}".format(type(erro).__name__)}
    from src.transcritor import FALHA_DO_TRANSCRITOR
    return {"verdadeiros": list(r["verdadeiros"]), "acertos": list(r["acertos"]),
            "empatadas_no_topo": [list(e or []) for e in r["empatadas_no_topo"]],
            "predicoes": list(r["predicoes"]),
            "falhas": [i for i, p in enumerate(r["predicoes"]) if p == FALHA_DO_TRANSCRITOR],
            "esvaziadas": esvaziadas, "uar": r.get("uar"),
            "sem_correspondencia": r.get("sem_correspondencia")}


def notas_de_media_por_token(textos, itens, respostas):
    """{rótulo: nota} de média por token de cada gravação (None na falha)."""
    from src.escolha_forcada import notas_por_frase

    if [t for _r, _g, t in itens] != list(textos):
        raise ValueError("as sequências guardadas não são as da escolha forçada")
    saida = []
    for r in respostas:
        if r["falha"]:
            saida.append(None)
            continue
        notas, _grafia = notas_por_frase(itens, r["pontuacoes"])
        saida.append(dict(notas["media_por_token"]))
    return saida
