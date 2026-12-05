"""Treino do Personalizado de um participante e reconhecimento de uma gravação.

    áudio → padronização (`src/preprocess.py`) → representação (`src/embeddings.py`)
          → classificador do participante → frase e probabilidade de cada frase

  selecionar_configuracoes(config, sinais_por_pessoa, alvo)
      a seleção da configuração do participante (campo 15): avalia as configurações da
      lista (`condicoes.grade_fixa`) nas rodadas entre as sessões de treino 1 e 2, escolhe
      pela regra de `src/selecao.py` e grava `results/<carimbo>_varredura/` com o
      `config_usado.yaml` e o `varredura.json`.

  treinar_para_pessoa(config, pessoa, escolha=None)
      treina o classificador com as gravações de treino do participante e o guarda
      (`io_store`). `escolha` é a configuração (checkpoint, camada, classificador); sem
      ela, vale a selecionada (`selecionar_configuracoes`), e a pasta da seleção fica nos
      metadados do modelo.

  Reconhecedor(config, pessoa)
      carrega o modelo e os metadados uma vez e reconhece arquivos
      (`reconhecer_arquivo`) ou sinais em memória (`reconhecer_sinal`), pela mesma
      padronização.

A probabilidade devolvida é a do classificador para aquela gravação; não é medida de
desempenho. A nota da configuração escolhida também não é relatada como desempenho (campo 15):
o desempenho é o das gravações de teste (`src/avaliacao_estudo.py`). `ExtratorComCache`
guarda em disco as representações já extraídas.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from src import io_store, selecao
from src.classifier import (aplicar_semente_global, criar_classificadores,
                            registrar_convergencia, resumo_da_convergencia)
from src.conditions import CondicaoIndisponivel, criar_condicoes
from src.embeddings import criar_extrator, resolver_camadas
from src.evaluate import avaliar_preparo, criar_pasta_resultados, gravar_config_usado
from src.preprocess import preprocessar_arquivo, preprocessar_sinal
from src.splits import montar_divisao
from src.transcritor import AVISO_FALA_TIPICA, criar_transcritor


# ----------------------------------------------------------------------------
# cache transparente de embeddings
# ----------------------------------------------------------------------------
class ExtratorComCache:
    """Envelopa um ExtratorEmbeddings com o cache de disco do io_store.

    A chave é o conteúdo do sinal + checkpoint + pooling, mudou o áudio, muda a chave; a forma
    (L, H) do cache é validada contra o extrator carregado (cache de outro modelo não é
    reaproveitado).
    """

    def __init__(self, config, extrator, nome_pooling):
        self.config = config
        self.extrator = extrator
        self.nome_pooling = nome_pooling

    @property
    def checkpoint(self):
        return self.extrator.checkpoint

    @property
    def n_estados(self):
        return self.extrator.n_estados

    @property
    def dim(self):
        return self.extrator.dim

    def extrair(self, sinal, taxa, pooling, camadas="all"):
        if camadas != "all" or getattr(pooling, "nome", None) != self.nome_pooling:
            return self.extrator.extrair(sinal, taxa, pooling, camadas)

        chave = io_store.chave_de_embedding(sinal)
        cacheado = io_store.carregar_embedding_do_cache(
            self.config, self.checkpoint, self.nome_pooling, chave
        )
        if cacheado is not None and cacheado.shape == (self.n_estados, self.dim):
            return cacheado

        estados = self.extrator.extrair(sinal, taxa, pooling, camadas="all")
        io_store.gravar_embedding_no_cache(
            self.config, self.checkpoint, self.nome_pooling, chave, estados
        )
        return estados


def _com_cache(config, fabrica):
    """Transforma uma fábrica (config, checkpoint) → (extrator, pooling) na versão com cache de
    disco, a assinatura continua a que a seleção espera.
    """

    def fabrica_cacheada(config_, checkpoint):
        extrator, pooling = fabrica(config_, checkpoint)
        return ExtratorComCache(config_, extrator, pooling.nome), pooling

    return fabrica_cacheada


# ----------------------------------------------------------------------------
# seleção da configuração do participante (campo 15)
# ----------------------------------------------------------------------------
# Cada combinação da lista vira uma linha:
#   - combinação que não se aplica (por exemplo, camada que o checkpoint não expõe) vira linha
#     "nao_aplicavel", com o motivo;
#   - condição indisponível (Entre-pessoas sem doador) vira linha "indisponivel";
#   - checkpoint que não carrega vira linha "checkpoint_indisponivel".
def _com_metadados(dados, substituidas, **novas):
    """Monta o dicionário de um participante preservando todo metadado dele.

    A seleção remonta o dicionário de cada participante em quatro lugares (banco de sinais da
    transcrição, banco de estados, banco da camada e o preparo de cada condição).
    """
    base = {chave: valor for chave, valor in dados.items() if chave not in substituidas}
    base.update(novas)
    return base


# Chaves que cada remontagem substitui (e que por isso não são copiadas). Todo o resto, grupo,
# sessao, condicoes de gravação, e o que vier depois, viaja automaticamente via _com_metadados.
_SUBSTITUIDAS_NO_BANCO_DE_SINAIS = frozenset({"sinais", "rotulos", "conjuntos", "divisao"})
_SUBSTITUIDAS_NOS_ESTADOS = frozenset({"sinais", "rotulos", "conjuntos", "divisao"})
_SUBSTITUIDAS_NA_CAMADA = frozenset({"estados", "rotulos", "divisao"})


def _camadas_do_config(config):
    """Lê embeddings.camadas rejeitando lista vazia, antes de pagar a extração."""
    espec = config["embeddings"]["camadas"]
    if isinstance(espec, (list, tuple)) and not espec:
        raise ValueError(
            "embeddings.camadas está vazio, liste ao menos um índice ou use 'all'."
        )
    return espec


def _checkpoint_da_selecao(config):
    """O checkpoint único de `embeddings.checkpoints` (campo 15: um modelo acústico)."""
    checkpoints = config["embeddings"]["checkpoints"]
    if len(checkpoints) != 1:
        raise ValueError(
            "embeddings.checkpoints precisa ter um checkpoint só (campo 15); há {}: "
            "{}.".format(len(checkpoints), list(checkpoints)))
    return checkpoints[0]


def avaliar_a_grade(config, banco_estados, alvo, checkpoint):
    """Avalia cada condição de representação em cada configuração da lista registrada.

    `banco_estados` = {pessoa: {"estados": (n_gravacoes, L, H),
                                "rotulos": [...], "divisao": {...}}}.
    Devolve uma linha por combinação (status ok, nao_aplicavel ou indisponivel).
    """
    if not banco_estados:
        raise ValueError("O banco de estados está vazio, nenhum participante para avaliar.")
    for pessoa, dados in banco_estados.items():
        if not np.isfinite(dados["estados"]).all():
            raise ValueError(
                "Os estados de {!r} contêm NaN/Inf, embedding corrompido não é "
                "'combinação inaplicável': corrija a extração antes de selecionar."
                .format(pessoa)
            )

    n_estados = next(iter(banco_estados.values()))["estados"].shape[1]
    espec_camadas = _camadas_do_config(config)
    linhas = []
    try:
        camadas = resolver_camadas(espec_camadas, n_estados)
    except ValueError as erro_config:
        if isinstance(espec_camadas, str):
            raise  # ex.: camadas: "24", erro de config, continua barulhento
        try:
            # Lista explícita com índice fora do range deste checkpoint: as camadas válidas
            # seguem avaliadas e as inválidas viram linhas "nao_aplicavel".
            pedidas = [int(c) for c in espec_camadas]
        except (TypeError, ValueError):
            # spec não-lista (ex.: camadas: 24) ou item não numérico: erro de config, a mensagem
            # PT-BR de resolver_camadas explica o formato
            raise erro_config
        camadas = [c for c in pedidas if 0 <= c < n_estados]
        for camada in (c for c in pedidas if not (0 <= c < n_estados)):
            linhas.append(
                {
                    "status": "nao_aplicavel",
                    "alvo": alvo,
                    "checkpoint": checkpoint,
                    "camada": camada,
                    "motivo": "Camada {} não existe neste checkpoint (há {} estados: "
                    "0 a {}).".format(camada, n_estados, n_estados - 1),
                }
            )

    classificadores = criar_classificadores(config)

    grade = selecao.grade_do_config(config)
    combinacoes = selecao.combinacoes_da_grade(grade, checkpoint)
    pedidas_pela_grade = {camada for camada, _ in combinacoes}
    for camada in sorted(pedidas_pela_grade - set(camadas)):
        linhas.append(
            {
                "status": "nao_aplicavel",
                "alvo": alvo,
                "checkpoint": checkpoint,
                "camada": camada,
                "motivo": "A grade fixa (condicoes.grade_fixa) pede a camada "
                "{}, que este checkpoint não expõe ou que embeddings.camadas "
                "não extrai.".format(camada),
            }
        )
    camadas = [c for c in camadas if c in pedidas_pela_grade]

    # só as condições de embeddings entram na iteração camada × classificador; as de transcrição
    # têm via própria (`_linhas_das_condicoes_de_transcricao`)
    condicoes_de_embeddings = [c for c in criar_condicoes(config) if c.via == "embeddings"]
    for condicao in condicoes_de_embeddings:
        for camada in camadas:
            # Este é o dicionário que `condicao.montar` recebe; o filtro por grupo do entre-
            # pessoas lê o campo `grupo` daqui, por isso os metadados precisam chegar intactos.
            banco_da_camada = {
                pessoa: _com_metadados(
                    dados,
                    _SUBSTITUIDAS_NA_CAMADA,
                    embeddings=dados["estados"][:, camada, :],
                    rotulos=dados["rotulos"],
                    divisao=dados["divisao"],
                )
                for pessoa, dados in banco_estados.items()
            }
            try:
                preparo = condicao.montar(banco_da_camada, alvo)
            except CondicaoIndisponivel as motivo:
                linhas.append(
                    {
                        "status": "indisponivel",
                        "condicao": condicao.nome,
                        "alvo": alvo,
                        "checkpoint": checkpoint,
                        "motivo": str(motivo),
                    }
                )
                break  # o motivo é o mesmo para toda camada, uma linha basta

            for nome_clf, classificador in classificadores.items():
                if (camada, nome_clf) not in combinacoes:
                    continue  # combinação fora da lista registrada
                base = {
                    "condicao": condicao.nome,
                    "alvo": alvo,
                    "checkpoint": checkpoint,
                    "camada": camada,
                    "classificador": nome_clf,
                }
                try:
                    resultado = avaliar_preparo(preparo, classificador)
                    linhas.append(
                        {
                            **base,
                            "status": "ok",
                            "esquema": resultado["esquema"],
                            "uar": resultado["uar"],
                            "acuracia": resultado["acuracia"],
                            "top3": resultado["top3"],
                            "taxa_de_empate": resultado["taxa_de_empate"],
                            "n": resultado["n"],
                            "resultado": resultado,
                        }
                    )
                except ValueError as erro:
                    # ex.: kNN com k maior que o treino, registra e segue
                    linhas.append({**base, "status": "nao_aplicavel", "motivo": str(erro)})

    return linhas


def _divisoes_conferidas(sinais_por_pessoa):
    """{pessoa: divisão} dos conjuntos de cada participante, com o banco conferido antes da
    extração: gravações, rótulos e conjuntos no mesmo número, e pelo menos uma gravação de
    treino por participante."""
    divisoes = {}
    for pessoa, dados in sinais_por_pessoa.items():
        if not dados["sinais"]:
            raise ValueError(
                "Participante {!r} não tem nenhuma gravação, grave ou importe "
                "exemplos antes de rodar a seleção.".format(pessoa)
            )
        if len(dados["sinais"]) != len(dados["rotulos"]):
            raise ValueError(
                "Participante {!r}: {} sinais para {} rótulos.".format(
                    pessoa, len(dados["sinais"]), len(dados["rotulos"])
                )
            )
        if "conjuntos" not in dados or len(dados["conjuntos"]) != len(dados["sinais"]):
            raise ValueError(
                "Participante {!r}: cada gravação precisa do seu conjunto "
                "(treino/teste/consistencia), há {} sinais para {} conjuntos.".format(
                    pessoa, len(dados["sinais"]), len(dados.get("conjuntos", []))
                )
            )
        try:
            divisoes[pessoa] = montar_divisao(dados["conjuntos"])
        except ValueError as erro:
            raise ValueError("Participante {!r}: {}".format(pessoa, erro)) from erro
        if not divisoes[pessoa]["treino"]:
            raise ValueError(
                "Nenhuma gravação de {!r} está marcada 'treino', o conjunto de "
                "cada gravação é o do sidecar; grave exemplos de treino ou deixe essa "
                "pessoa fora desta seleção.".format(pessoa)
            )
    return divisoes


def _linhas_das_condicoes_de_transcricao(config, sinais_por_pessoa, divisoes, alvo,
                                         transcritor):
    """As linhas das condições de transcrição (o Genérico): uma avaliação por execução, sem
    camada nem classificador."""
    if transcritor is None and "generico" in config["condicoes"]["ativas"]:
        transcritor = criar_transcritor(config)
    condicoes = [c for c in criar_condicoes(config, transcritor=transcritor)
                 if c.via == "transcricao"]
    if not condicoes:
        return []
    banco_de_sinais = {
        pessoa: _com_metadados(
            dados, _SUBSTITUIDAS_NO_BANCO_DE_SINAIS, sinais=dados["sinais"],
            rotulos=list(dados["rotulos"]), divisao=divisoes[pessoa])
        for pessoa, dados in sinais_por_pessoa.items()
    }
    nome_transcritor = (getattr(transcritor, "nome", type(transcritor).__name__)
                        if transcritor is not None else None)
    linhas = []
    for condicao in condicoes:
        base = {"condicao": condicao.nome, "alvo": alvo, "checkpoint": "-", "camada": -1,
                "classificador": "casamento_de_texto", "transcritor": nome_transcritor}
        try:
            preparo = condicao.montar(banco_de_sinais, alvo)
            resultado = avaliar_preparo(preparo)
        except CondicaoIndisponivel as motivo:
            linhas.append({"status": "indisponivel", "condicao": condicao.nome, "alvo": alvo,
                           "checkpoint": "-", "motivo": str(motivo)})
            continue
        except ValueError as erro:
            # avaliação que não se aplica (o transcritor recusou o áudio, frases inválidas)
            linhas.append({**base, "status": "nao_aplicavel", "motivo": str(erro)})
            continue
        linhas.append({
            **base,
            "status": "ok",
            "esquema": resultado["esquema"],
            "uar": resultado["uar"],
            "acuracia": resultado["acuracia"],
            "top3": resultado["top3"],
            "taxa_de_empate": resultado["taxa_de_empate"],
            "n": resultado["n"],
            "sem_correspondencia": resultado.get("sem_correspondencia"),
            "frases_alvo": preparo["frases_alvo"],
            "frases_por_fallback": preparo.get("frases_por_fallback", []),
            "aviso": AVISO_FALA_TIPICA,
            "resultado": resultado,
        })
    return linhas


def _linhas_do_checkpoint(config, sinais_por_pessoa, divisoes, alvo, fabrica):
    """As linhas das condições de representação no checkpoint registrado. Checkpoint que não
    carrega vira uma linha com o motivo."""
    taxa = config["audio"]["taxa_amostragem"]
    checkpoint = _checkpoint_da_selecao(config)
    try:
        extrator, pooling = fabrica(config, checkpoint)
    except Exception as erro:
        return [{
            "status": "checkpoint_indisponivel", "alvo": alvo, "checkpoint": checkpoint,
            "motivo": "Falha ao carregar o checkpoint: {}: {}".format(
                type(erro).__name__, erro)}]
    banco_estados = {}
    for pessoa, dados in sinais_por_pessoa.items():
        # uma passada pelo extrator por gravação, com todas as camadas
        estados = np.stack(
            [extrator.extrair(sinal, taxa, pooling, camadas="all") for sinal in dados["sinais"]]
        )
        banco_estados[pessoa] = _com_metadados(
            dados, _SUBSTITUIDAS_NOS_ESTADOS, estados=estados,
            rotulos=list(dados["rotulos"]), divisao=divisoes[pessoa])
    return avaliar_a_grade(config, banco_estados, alvo, checkpoint=checkpoint)


def selecionar_configuracoes(
    config, sinais_por_pessoa, alvo, metadados=None, fabrica_extrator=None, transcritor=None
):
    """Avalia cada condição em cada configuração da lista, escolhe a de cada condição para o
    participante `alvo` e grava a pasta da seleção. Recebe sinais já padronizados
    (`src/preprocess.py`). Devolve {"melhores", "linhas", "pasta"}."""
    if not sinais_por_pessoa:
        raise ValueError(
            "Não há participantes no banco, grave ou importe gravações antes "
            "de rodar a seleção."
        )
    # config inválido é recusado antes da extração
    _camadas_do_config(config)
    _checkpoint_da_selecao(config)
    grade = selecao.grade_do_config(config)
    divisoes = _divisoes_conferidas(sinais_por_pessoa)
    fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
    # campo 15: o aviso de não convergência de cada ajuste da seleção vai ao varredura.json
    with registrar_convergencia() as eventos:
        todas_as_linhas = _linhas_das_condicoes_de_transcricao(
            config, sinais_por_pessoa, divisoes, alvo, transcritor)
        todas_as_linhas += _linhas_do_checkpoint(config, sinais_por_pessoa, divisoes, alvo,
                                                 fabrica)
        melhores = selecao.escolher_melhores(todas_as_linhas, grade)
        metadados = dict(metadados or {})
        metadados["selecao_do_personalizado"] = (
            selecao.aplicar_a_configuracao_padrao_do_personalizado(
                config, sinais_por_pessoa, divisoes, alvo, todas_as_linhas, melhores))
        padrao_do_entre = selecao.aplicar_a_configuracao_padrao_do_entre_pessoas(
            config, sinais_por_pessoa, alvo, melhores)
    metadados["convergencia_da_regressao_logistica"] = resumo_da_convergencia(eventos)
    if padrao_do_entre is not None:
        metadados["selecao_do_entre_pessoas"] = padrao_do_entre
    if not melhores:
        raise RuntimeError(
            "Nenhuma combinação da seleção pôde ser avaliada, veja os motivos "
            "nas linhas: {}".format(
                [linha.get("motivo", "?") for linha in todas_as_linhas[:5]]
            )
        )

    # o varredura.json registra o grupo e as sessões do participante avaliado
    dados_do_alvo = sinais_por_pessoa.get(alvo, {})
    sessoes_do_alvo = sorted(set(dados_do_alvo.get("sessoes") or []))
    perfil_do_alvo = {
        "alvo": alvo,
        "grupo": dados_do_alvo.get("grupo"),
        "sessoes": sessoes_do_alvo,
        "n_sessoes": len(sessoes_do_alvo),
        "aviso": (
            "Grupo 'engenharia' = gravação de engenharia ou áudio sintético: validação de "
            "engenharia, nenhum número desta pasta diz algo sobre AFI."
            if dados_do_alvo.get("grupo") == "engenharia"
            else None
        ),
    }
    pasta = gravar_selecao(
        config, todas_as_linhas, melhores, metadados, perfil_do_alvo=perfil_do_alvo
    )
    return {"melhores": melhores, "linhas": todas_as_linhas, "pasta": pasta}


def _linha_para_json(linha):
    """Versão enxuta da linha para o varredura.json (sem as previsões fold a fold).

    A sentinela camada=-1 (via de transcrição) vira null no JSON: -1 parece um índice real para
    qualquer leitor (pandas etc.), null é o valor certo.
    """
    enxuta = {chave: valor for chave, valor in linha.items() if chave != "resultado"}
    if isinstance(enxuta.get("camada"), int) and enxuta["camada"] < 0:
        enxuta["camada"] = None
    return enxuta


def gravar_selecao(config, linhas, melhores, metadados=None, perfil_do_alvo=None):
    """Grava `results/<carimbo>_varredura/` com o `config_usado.yaml` e o `varredura.json`
    (metadados, perfil do alvo, vencedoras e todas as linhas), e a auditoria das transcrições
    do Genérico em `store/transcricoes/`. Devolve a pasta.

    `perfil_do_alvo` carrega grupo e sessões do participante-alvo: sem isso, um número de
    engenharia é indistinguível de um número de participante ao reabrir a pasta.
    """
    pasta = criar_pasta_resultados(config, "varredura")
    gravar_config_usado(config, pasta)

    with open(pasta / "varredura.json", "w", encoding="utf-8") as arquivo:
        json.dump(
            {
                "metadados": metadados or {},
                "perfil_do_alvo": perfil_do_alvo or {},
                "melhores": {nome: _linha_para_json(linha) for nome, linha in melhores.items()},
                "linhas": [_linha_para_json(linha) for linha in linhas],
            },
            arquivo,
            ensure_ascii=False,
            indent=2,
        )

    # auditoria das condições de transcrição: o texto que o transcritor gerou por gravação,
    # antes do casamento, com o ranking completo, a evidência de por que o genérico casou onde
    # casou.
    for linha in linhas:
        if linha.get("esquema") != "transcricao" or linha.get("status") != "ok":
            continue
        resultado = linha["resultado"]
        auditoria = {
            "condicao": linha["condicao"],
            "alvo": linha.get("alvo"),
            "transcritor": linha.get("transcritor"),
            "aviso": linha.get("aviso"),
            "frases_alvo": linha.get("frases_alvo"),
            "pasta_de_resultados": str(pasta),
            "gravacoes": [
                {
                    "indice": indice,
                    "rotulo_verdadeiro": verdadeiro,
                    "transcricao": transcricao,
                    "frase_casada": predicao,
                    "similaridade": similaridade,
                    "ranking": ranking,
                }
                for indice, (verdadeiro, transcricao, predicao, similaridade, ranking) in enumerate(
                    zip(
                        resultado["verdadeiros"],
                        resultado["transcricoes"],
                        resultado["predicoes"],
                        resultado["similaridades"],
                        resultado["rankings"],
                    )
                )
            ],
        }
        destino = io_store.pasta_store(config) / "transcricoes"
        destino.mkdir(parents=True, exist_ok=True)
        with open(
            destino / "{}_{}.json".format(pasta.name, linha["condicao"]), "w",
            encoding="utf-8",
        ) as arquivo:
            json.dump(auditoria, arquivo, ensure_ascii=False, indent=2)

    return pasta


# ----------------------------------------------------------------------------
# treino do classificador pessoal
# ----------------------------------------------------------------------------
def treinar_para_pessoa(
    config, pessoa, escolha=None, metadados=None, fabrica_extrator=None,
    usar_cache=True, transcritor=None, participantes=None,
):
    """Treina o classificador pessoal no conjunto de treino e o persiste."""
    aplicar_semente_global(config)
    fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
    if usar_cache:
        fabrica = _com_cache(config, fabrica)

    # None → só [pessoa].
    pessoas_a_carregar = [pessoa] if participantes is None else list(participantes)
    # A população entregue à seleção faz parte dela.
    metadados_da_execucao = copy.deepcopy(metadados or {})
    metadados_da_execucao["participantes_da_varredura"] = sorted(pessoas_a_carregar)
    banco = io_store.carregar_banco_de_sinais(config, pessoas_a_carregar)
    if pessoa not in banco:
        raise ValueError(
            "O participante-alvo {!r} não está entre os carregados ({}), a "
            "seleção precisa dos dados dele para o personalizado.".format(
                pessoa, sorted(banco)
            )
        )
    dados = banco[pessoa]
    rotulos = [str(r) for r in dados["rotulos"]]

    varredura = None
    convergencia_da_selecao = None
    if escolha is None:
        saida = selecionar_configuracoes(
            config, banco, pessoa, metadados=metadados_da_execucao, fabrica_extrator=fabrica,
            transcritor=transcritor,
        )
        if "personalizado" not in saida["melhores"]:
            raise RuntimeError(
                "A seleção terminou sem vencedora para a condição "
                "'personalizado', veja os motivos em {}.".format(saida["pasta"])
            )
        escolha = saida["melhores"]["personalizado"]
        varredura = saida["pasta"]
        with open(Path(varredura) / "varredura.json", encoding="utf-8") as arquivo:
            convergencia_da_selecao = (json.load(arquivo).get("metadados") or {}).get(
                "convergencia_da_regressao_logistica")

    faltando = [c for c in ("checkpoint", "camada", "classificador") if c not in escolha]
    if faltando:
        raise ValueError(
            "escolha sem as chaves {}, passe a linha vencedora da seleção "
            "ou um dict com checkpoint/camada/classificador.".format(faltando)
        )
    checkpoint = escolha["checkpoint"]
    camada = int(escolha["camada"])
    nome_classificador = escolha["classificador"]

    classificadores = criar_classificadores(config)
    if nome_classificador not in classificadores:
        raise ValueError(
            "Classificador {!r} não está ativo no config.yaml (ativos: {}).".format(
                nome_classificador, sorted(classificadores)
            )
        )

    extrator, pooling = fabrica(config, checkpoint)
    taxa = config["audio"]["taxa_amostragem"]
    estados = np.stack(
        [extrator.extrair(sinal, taxa, pooling, camadas="all") for sinal in dados["sinais"]]
    )
    if not np.isfinite(estados).all():
        raise ValueError(
            "Os embeddings de {!r} contêm NaN/Inf, extração corrompida; "
            "não dá para treinar com isso.".format(pessoa)
        )
    if not 0 <= camada < estados.shape[1]:
        raise ValueError(
            "A camada {} não existe neste checkpoint (há {} estados: 0 a {}).".format(
                camada, estados.shape[1], estados.shape[1] - 1
            )
        )

    # anti-circularidade: o modelo de uso diário treina só no conjunto de treino, e a divisão
    # vem dos conjuntos explícitos dos sidecars (só leitura): teste e consistência continuam
    # intocados para o estudo.
    divisao = montar_divisao(dados["conjuntos"])
    indices_treino = divisao["treino"]
    if not indices_treino:
        raise ValueError(
            "Nenhuma gravação de {!r} está marcada 'treino', o conjunto de "
            "cada gravação é o rótulo explícito decidido na entrada do banco; "
            "marque/grave exemplos de treino antes de treinar.".format(pessoa)
        )
    X = estados[indices_treino, camada, :]
    y = [rotulos[i] for i in indices_treino]

    # Campo 21: a frase sem gravação de treino válida continua no conjunto de respostas. O
    # classificador treina com as frases que têm exemplo e não a prediz; o teste dela conta
    # como erro. `classes` é o conjunto de respostas, o mesmo nas três condições.
    do_treino = sorted(set(y))
    classes = selecao.conjunto_de_respostas(config, rotulos)
    frases_sem_treino = sorted(set(classes) - set(do_treino))
    if len(do_treino) < 2:
        raise ValueError(
            "O conjunto de treino de {!r} tem só a frase {!r}, grave "
            "exemplos de pelo menos 2 frases diferentes.".format(
                pessoa, do_treino[0] if do_treino else None
            )
        )
    estimador = classificadores[nome_classificador].steps[-1][1]
    k = getattr(estimador, "n_neighbors", None)
    if k is not None and len(y) < k:
        raise ValueError(
            "kNN com k={} precisa de ao menos {} gravações de treino; {!r} tem "
            "{}. Grave mais exemplos ou use um k menor.".format(k, k, pessoa, len(y))
        )

    modelo = classificadores[nome_classificador]  # instância nova, da fábrica
    with registrar_convergencia() as eventos:
        modelo.fit(X, np.asarray(y, dtype=object))

    metadados_do_modelo = {
        "checkpoint": checkpoint,
        "camada": camada,
        "classificador": nome_classificador,
        "pooling": pooling.nome,
        "classes": classes,
        "frases_sem_treino_valido": frases_sem_treino,
        # as políticas de padronização de áudio definem o sinal que o extrator congelado vê: o
        # Reconhecedor recusa reconhecer se elas mudarem depois do treino
        "audio": copy.deepcopy(config["audio"]),
        "conjunto_de_treino": "treino",
        "indices_treino": [int(i) for i in indices_treino],
        # a divisão completa usada neste treino, para auditoria do estudo (vinda dos conjuntos
        # explícitos dos sidecars, a fonte de verdade)
        "divisao": {c: [int(i) for i in divisao[c]] for c in ("treino", "teste", "consistencia")},
        # As posições da divisão pulam as gravações excluídas (classe 1).
        "gravacoes_excluidas": sorted(
            e["arquivo"] for e in dados.get("gravacoes_excluidas", [])
        ),
        "n_treino": len(y),
        "varredura": str(varredura) if varredura is not None else None,
        # `metadados` contém só as anotações do chamador. A população da seleção é metadado
        # estrutural próprio.
        "metadados": metadados or {},
        "participantes_da_varredura": sorted(pessoas_a_carregar),
        # campo 15: o aviso de não convergência do ajuste final e dos ajustes da seleção feita
        # neste treino (sem seleção aqui, o registro fica no varredura.json da escolha)
        "convergencia_da_regressao_logistica": {
            "treino_final": resumo_da_convergencia(eventos),
            "selecao": convergencia_da_selecao,
        },
    }
    pasta_modelo = io_store.salvar_classificador(config, pessoa, modelo, metadados_do_modelo)
    return {
        "modelo": modelo,
        "metadados": metadados_do_modelo,
        "pasta_modelo": pasta_modelo,
        "varredura": varredura,
    }


# ----------------------------------------------------------------------------
# reconhecimento (a ponta final do fio)
# ----------------------------------------------------------------------------
class Reconhecedor:
    """Carrega o modelo pessoal uma vez e reconhece quantos áudios vierem.

    A extração no reconhecimento é a do treino: mesmo checkpoint, mesma
    camada, mesmo pooling, tudo vem dos metadados persistidos junto com o modelo.
    """

    def __init__(self, config, pessoa, fabrica_extrator=None):
        self.config = config
        self.pessoa = pessoa
        self.modelo, self.metadados = io_store.carregar_classificador(config, pessoa)

        if self.metadados["audio"] != config["audio"]:
            raise ValueError(
                "As políticas de áudio (padronização) mudaram desde o treino do "
                "modelo de {!r}: treinado com {}, config atual {}. Re-treine o "
                "modelo ou restaure a seção áudio do config.".format(
                    pessoa, self.metadados["audio"], config["audio"]
                )
            )

        pooling_do_config = config["embeddings"]["pooling"]
        if self.metadados["pooling"] != pooling_do_config:
            raise ValueError(
                "O modelo de {!r} foi treinado com pooling {!r}, mas o config "
                "atual pede {!r}, re-treine o modelo ou ajuste "
                "embeddings.pooling.".format(
                    pessoa, self.metadados["pooling"], pooling_do_config
                )
            )

        fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
        self.extrator, self.pooling = fabrica(config, self.metadados["checkpoint"])
        self.camada = int(self.metadados["camada"])
        if not 0 <= self.camada < self.extrator.n_estados:
            raise ValueError(
                "O modelo de {!r} usa a camada {}, mas o checkpoint carregado "
                "({}) tem {} estados (0 a {}), o extrator não corresponde ao "
                "do treino.".format(
                    pessoa,
                    self.camada,
                    self.metadados["checkpoint"],
                    self.extrator.n_estados,
                    self.extrator.n_estados - 1,
                )
            )

    def reconhecer_arquivo(self, caminho):
        """Arquivo de áudio → resultado; passa pela padronização de áudio como tudo no sistema."""
        return self._reconhecer(preprocessar_arquivo(caminho, self.config))

    def reconhecer_sinal(self, sinal, taxa_origem):
        """Sinal em memória → resultado; mesma padronização."""
        return self._reconhecer(preprocessar_sinal(sinal, taxa_origem, self.config))

    def _reconhecer(self, sinal_padronizado):
        taxa = self.config["audio"]["taxa_amostragem"]
        vetor = self.extrator.extrair(
            sinal_padronizado, taxa, self.pooling, camadas=[self.camada]
        )[0]
        probabilidades = self.modelo.predict_proba(vetor.reshape(1, -1))[0]
        classes = [str(c) for c in self.modelo.classes_]

        # Desempate determinístico e visível: maior probabilidade; empate → ordem alfabética. A
        # frase devolvida é a de maior probabilidade entre as mostradas.
        ordenadas = sorted(zip(classes, probabilidades), key=lambda par: (-par[1], par[0]))
        frase, confianca = ordenadas[0]
        return {
            "frase": frase,
            "confianca": float(confianca),
            "probabilidades": {classe: float(p) for classe, p in ordenadas},
            "pessoa": self.pessoa,
            "checkpoint": self.metadados["checkpoint"],
            "camada": self.camada,
            "classificador": self.metadados["classificador"],
        }


def reconhecer_arquivo(config, pessoa, caminho, fabrica_extrator=None):
    """Conveniência de uso pontual: carrega tudo a cada chamada."""
    return Reconhecedor(config, pessoa, fabrica_extrator).reconhecer_arquivo(caminho)


def reconhecer_sinal(config, pessoa, sinal, taxa_origem, fabrica_extrator=None):
    """Conveniência de uso pontual (ver reconhecer_arquivo)."""
    return Reconhecedor(config, pessoa, fabrica_extrator).reconhecer_sinal(sinal, taxa_origem)
