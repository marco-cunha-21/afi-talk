"""Avaliação oficial dos sistemas nas gravações de teste (campos 15 a 18 do registro).

Para cada participante, carrega o modelo personalizado gravado e a divisão que veio
com ele, refaz a extração das gravações de treino e de teste com o extrator do treino
e calcula o Personalizado, o Genérico, o Entre-pessoas, o Entre-pessoas igualado, a
escolha forçada, o large-v3 e as comparações descritivas do campo 23 (itens 2 e 16 a 18),
executados na ordem do campo 22, todos nas mesmas gravações de teste. `avaliar_estudo_em_lote` percorre os participantes e `gravar_avaliacao_oficial`
grava a pasta de resultados e os arquivos que `src/exportar_acertos.py` lê.

As gravações de teste não entram em nenhuma escolha: checkpoint, camada e
classificador vêm da validação cruzada nas gravações de treino. O módulo confere que
os índices de treino e de teste são disjuntos e acrescenta uma linha ao registro de
consultas (`store/integridade/`) antes de ler o teste. No quadro, a nota da seleção e
a nota do teste saem em colunas separadas, cada uma com o seu papel.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from json import JSONDecodeError
from pathlib import Path

import numpy as np
import yaml

from src import evaluate, exportar_acertos, io_store
from src.classifier import (aplicar_semente_global, criar_classificadores,
                            registrar_convergencia, resumo_da_convergencia)
from src.embeddings import criar_extrator
from src.splits import montar_divisao
from src.transcritor import criar_transcritor, frases_alvo_para


# ----------------------------------------------------------------------------
# fiação central: achar teste → reextrair com o extrator do meta → avaliar
# ----------------------------------------------------------------------------
def _anotar_porta(config, participantes, porta):
    """Toda porta que lê o teste reservado deixa uma linha na trilha antes."""
    from src import avaliacoes_do_teste

    return avaliacoes_do_teste.anotar(
        config, participantes, _identidades_da_populacao(config, participantes),
        porta=porta)


def _conferir_modelo_para_o_teste(config, pessoa, meta):
    """Travas do modelo final que não leem o teste: divisão gravada, teste e treino não vazios, sem
    sobreposição, política de áudio e pooling iguais aos do config. Rodam antes de anotar a
    trilha em todas as portas. Devolve (indices_treino, indices_teste).
    """
    divisao = meta.get("divisao")
    if not isinstance(divisao, dict) or "teste" not in divisao or "treino" not in divisao:
        raise ValueError(
            "O modelo de {!r} não guarda a divisão treino/teste nos metadados "
            "(modelo gravado por outra versão do programa); treine de novo com `scripts/treinar_participantes.py` "
            "para gravar a divisão.".format(pessoa)
        )
    indices_treino = [int(i) for i in divisao["treino"]]
    indices_teste = [int(i) for i in divisao["teste"]]

    if not indices_teste:
        raise ValueError(
            "O modelo de {!r} não tem gravação de teste válida na divisão gravada no treino "
            "(nenhuma gravação de teste no banco, ou todas excluídas nas classes 1 e 2); "
            "não há o que avaliar. No lote oficial, essa pessoa sai da avaliação com o "
            "motivo (campos 20 e 22); se o banco mudou depois do treino, treine de "
            "novo.".format(pessoa)
        )
    if not indices_treino:
        raise ValueError(
            "O modelo de {!r} não tem índices de treino nos metadados, "
            "{}.".format(pessoa, "treine de novo com `scripts/treinar_participantes.py`")
        )
    sobreposicao = sorted(set(indices_treino) & set(indices_teste))
    if sobreposicao:
        raise ValueError(
            "Vazamento na divisão de {!r}: os índices {} aparecem em treino E em "
            "teste, a avaliação seria circular. Re-treine (a divisão vem dos "
            "conjuntos explícitos dos sidecars).".format(pessoa, sobreposicao)
        )

    # mesmo extrator do treino: checkpoint do meta + travas do Reconhecedor (pooling e política
    # de áudio do treino == config atual). Sem isso, um refit sob outra política avaliaria um
    # modelo diferente do persistido.
    if meta["audio"] != config["audio"]:
        raise ValueError(
            "As políticas de áudio (padronização) mudaram desde o treino de {!r}: "
            "treinado com {}, config atual {}. Re-treine o modelo ou restaure a "
            "seção áudio do config antes de avaliar no teste.".format(
                pessoa, meta["audio"], config["audio"]
            )
        )
    # trava de fidelidade do pooling antes de montar o extrator (fail-fast, mesma do
    # Reconhecedor): a fábrica de produção deriva o pooling do config, então config == meta
    # garante que o embedding do teste reproduz o do treino.
    pooling_do_config = config["embeddings"]["pooling"]
    if meta["pooling"] != pooling_do_config:
        raise ValueError(
            "O modelo de {!r} foi treinado com pooling {!r}, mas o config atual "
            "pede {!r}, re-treine o modelo ou ajuste embeddings.pooling antes de "
            "avaliar no teste.".format(pessoa, meta["pooling"], pooling_do_config)
        )
    return indices_treino, indices_teste


def _conferir_banco_pelos_sidecars(config, pessoa, meta):
    """O que os sidecars já dizem, conferido antes de anotar, sem abrir o áudio.

    Descontadas as gravações que o treino excluiu (meta["gravacoes_excluidas"]), a ordem de
    listar_exemplos reconstrói as posições da divisão: banco que encolheu ou deslizou é recusado
    aqui. Recusar aqui, e não depois de anotar, evita que o teste conste como olhado e o
    retreino que corrige passe a ser recusado. Frase sem gravação de teste não é recusada: o
    lote avalia as gravações que existem, e a análise decide o que é avaliável (campos 17, 20 e
    22).
    """
    excluidas_no_treino = set(meta.get("gravacoes_excluidas") or [])
    validos = [e for e in io_store.listar_exemplos(config, pessoa)
               if e["caminho"].name not in excluidas_no_treino]
    _conferir_posicoes_da_divisao(
        pessoa, meta["divisao"], [e["conjunto"] for e in validos])


def _conferir_antes_de_anotar(config, pessoa, participantes=None, transcritor=None,
                              com_varredura=True, doadores=None):
    """Tudo o que pode recusar a avaliação sem ler o teste roda antes de `anotar`."""
    _, meta = io_store.carregar_classificador(config, pessoa)
    _conferir_modelo_para_o_teste(config, pessoa, meta)
    if com_varredura:
        _conferir_varredura(config, pessoa, meta, participantes=participantes,
                            transcritor=transcritor, doadores=doadores)
        _reprovadas_na_ingestao(config, pessoa)
    _conferir_banco_pelos_sidecars(config, pessoa, meta)


def avaliar_modelo_no_teste(config, pessoa, fabrica_extrator=None,
                            devolver_matrizes=False, ja_anotado=False):
    """Avalia o modelo final de `pessoa` no conjunto de teste reservado.

    Carrega (modelo, meta) do store, lê a divisão persistida no meta, reextrai os embeddings de
    treino e de teste com o mesmo extrator do treino (checkpoint/camada/pooling/política de
    áudio vindos do meta, travas iguais às do Reconhecedor, para avaliar o modelo persistido e
    não um refit sob outra política) e chama evaluate.avaliar_treino_teste. Devolve o dicionário
    de métricas (esquema "treino_teste"), acrescido de n_treino/n_teste.
    """
    # sem modelo → FileNotFoundError que já orienta ("treine primeiro")
    modelo, meta = io_store.carregar_classificador(config, pessoa)

    indices_treino, indices_teste = _conferir_modelo_para_o_teste(config, pessoa, meta)
    divisao = meta["divisao"]

    fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
    extrator, pooling = fabrica(config, meta["checkpoint"])
    camada = int(meta["camada"])
    if not 0 <= camada < extrator.n_estados:
        raise ValueError(
            "O modelo de {!r} usa a camada {}, mas o checkpoint carregado ({}) "
            "tem {} estados (0 a {}), o extrator não corresponde ao do "
            "treino.".format(
                pessoa, camada, meta["checkpoint"], extrator.n_estados,
                extrator.n_estados - 1,
            )
        )

    # sinais/rótulos da pessoa, na mesma ordem em que a divisão foi montada (listar_exemplos
    # ordena por nome de arquivo; montar_divisao indexa nessa ordem). Só a pessoa-alvo é
    # carregada, avaliação within-person.
    if not ja_anotado:
        _conferir_banco_pelos_sidecars(config, pessoa, meta)
        _anotar_porta(config, [pessoa], "motor")
    dados = io_store.carregar_banco_de_sinais(config, [pessoa])[pessoa]
    _conferir_exclusoes_do_treino(meta, dados, pessoa)
    sinais = dados["sinais"]
    rotulos = [str(r) for r in dados["rotulos"]]
    conjuntos_agora = dados["conjuntos"]
    _conferir_posicoes_da_divisao(pessoa, divisao, conjuntos_agora)

    taxa = config["audio"]["taxa_amostragem"]
    X_treino, y_treino = _extrair(extrator, pooling, sinais, rotulos, indices_treino, camada, taxa)
    X_teste, y_teste = _extrair(extrator, pooling, sinais, rotulos, indices_teste, camada, taxa)

    # avaliar_treino_teste clona o classificador e o refita no treino, passar o modelo carregado
    # como template reaproveita os hiperparâmetros do treino; com os mesmos
    # embeddings de treino, o refit reproduz o modelo persistido (fidelidade provada por teste).
    # o universo é o conjunto de respostas do modelo: a frase sem treino válido fica nele e
    # conta como erro (campo 21)
    resultado = evaluate.avaliar_treino_teste(modelo, X_treino, y_treino, X_teste, y_teste,
                                              classes=meta.get("classes"))
    resultado["condicao"] = "personalizado"
    resultado["alvo"] = pessoa
    resultado["n_treino"] = len(y_treino)
    resultado["n_teste"] = len(y_teste)
    if devolver_matrizes:
        # Para o Personalizado reduzido do igualado (campo 22). Sai sob chave privada e é
        # descartado antes de qualquer serialização: matriz de embeddings não entra em artefato
        # oficial.
        resultado["_matrizes"] = (X_treino, y_treino, X_teste, y_teste)
        # identidade dos pesos que produziram estes embeddings; sai sob chave privada e vai para
        # `procedencia_do_extrator`.
        resultado["_procedencia_do_extrator"] = _procedencia_do_extrator(extrator)
    return resultado


def _conferir_posicoes_da_divisao(pessoa, divisao, conjuntos_agora):
    """Banco que encolheu ou cujas posições deslizaram desde o treino.

    `conjuntos_agora` é o conjunto de cada posição do banco como ele seria carregado hoje. Roda
    também antes de anotar, a partir dos sidecars.
    """
    n = len(conjuntos_agora)
    # Confere a identidade de cada posição, além do intervalo. meta["divisao"] guarda posições
    # na ordem de listar_exemplos, não nomes de arquivo; conferir só o intervalo deixaria passar
    # o deslize quando a última posição é de consistência (fora de treino e teste).
    posicoes_meta = [
        (int(i), conjunto)
        for conjunto in ("treino", "teste", "consistencia")
        for i in divisao.get(conjunto, [])
    ]
    fora = sorted({i for i, _ in posicoes_meta if not 0 <= i < n})
    if fora:
        raise ValueError(
            "A divisão do modelo de {!r} aponta para os índices {}, mas o banco "
            "tem {} gravação(ões) agora, o banco encolheu desde o treino. "
            "Para casar a divisão com o banco atual, {}.".format(
                pessoa, fora, n, "treine de novo com `scripts/treinar_participantes.py`"
            )
        )
    deslizadas = [
        (i, esperado, conjuntos_agora[i])
        for i, esperado in posicoes_meta
        if conjuntos_agora[i] != esperado
    ]
    if deslizadas:
        i, esperado, atual = deslizadas[0]
        raise ValueError(
            "O banco de {!r} mudou desde o treino: a gravação na posição {} era do "
            "conjunto {!r}, mas agora é {!r} (uma remoção/edição fez as posições "
            "deslizarem). Para casar a divisão com o banco atual, "
            "{}.".format(
                pessoa, i, esperado, atual, "treine de novo com `scripts/treinar_participantes.py`"
            )
        )


def _extrair(extrator, pooling, sinais, rotulos, indices, camada, taxa):
    """Embeddings (na `camada`) + rótulos das gravações em `indices`.

    Extrai só a camada do treino (camadas=[camada]), o mesmo vetor que
    `pipeline.treinar_para_pessoa` obtém com camadas='all' e fatia depois (extrair_estados
    computa todos os estados; o pooling da camada é idêntico). Barreira de NaN/Inf igual à do
    treino: extração corrompida não vira número.
    """
    vetores = [extrator.extrair(sinais[i], taxa, pooling, camadas=[camada])[0] for i in indices]
    X = np.stack(vetores)
    if not np.isfinite(X).all():
        raise ValueError(
            "Os embeddings do teste/treino contêm NaN/Inf, extração corrompida; "
            "não dá para avaliar com isso."
        )
    y = [rotulos[i] for i in indices]
    return X, y


# ----------------------------------------------------------------------------
# régua comum das três condições no mesmo teste reservado
# ----------------------------------------------------------------------------
def _artefatos_da_varredura(meta):
    """Lê a seleção já feita no treino e o config exato daquela execução.

    As gravações de teste não escolhem checkpoint, camada nem classificador. Se o modelo não referencia uma
    varredura completa, a comparação comum fica indisponível; não se fabrica uma escolha olhando
    o conjunto de teste.
    """
    pasta = meta.get("varredura")
    if not pasta:
        raise ValueError(
            "O modelo foi treinado com uma escolha fornecida diretamente e não "
            "referência uma varredura. Refaça a seleção no conjunto de treino "
            "antes de comparar as três condições no teste."
        )
    pasta = Path(pasta)
    try:
        bytes_varredura = (pasta / "varredura.json").read_bytes()
        bytes_config = (pasta / "config_usado.yaml").read_bytes()
        varredura = json.loads(bytes_varredura.decode("utf-8"))
        config_usado = yaml.safe_load(bytes_config.decode("utf-8"))
    except (
        FileNotFoundError,
        OSError,
        UnicodeDecodeError,
        JSONDecodeError,
        yaml.YAMLError,
    ) as erro:
        raise ValueError(
            "A varredura referenciada pelo modelo está ausente ou ilegível "
            "({}): {}. Não se escolhe configuração de novo no teste.".format(
                pasta, erro
            )
        ) from erro
    if not isinstance(varredura.get("melhores"), dict) or not isinstance(config_usado, dict):
        raise ValueError(
            "A varredura referenciada não traz `melhores` e `config_usado.yaml` "
            "válidos. Refaça a seleção no treino."
        )
    identidade = {
        "pasta": str(pasta),
        "sha256_varredura_json": hashlib.sha256(bytes_varredura).hexdigest(),
        "sha256_config_usado": hashlib.sha256(bytes_config).hexdigest(),
    }
    return varredura, config_usado, identidade


def _conferir_exclusoes_do_treino(meta, dados, pessoa):
    """Recusa avaliar se as gravações excluídas mudaram desde o treino.

    As posições de meta["divisao"] contam só as gravações que ficaram no banco. Meta sem a chave
    `gravacoes_excluidas` é lida como lista registrada vazia: nenhuma gravação excluída do
    treino.
    """
    no_treino = sorted(meta.get("gravacoes_excluidas") or [])
    agora = sorted(e["arquivo"] for e in dados.get("gravacoes_excluidas", []))
    if no_treino != agora:
        raise ValueError(
            "As gravações excluídas de {!r} (classe 1, falha técnica) mudaram "
            "desde o treino: no treino {}, agora {}. As posições da divisão "
            "deslizariam, re-treine para recasar a divisão com o banco atual."
            .format(pessoa, no_treino, agora)
        )


# Nome que o Apps Script dá à gravação (# "<pessoa>_s<sessao>_<rotulo>_r<NN>.wav"); fora dele, o
# nome não vai para o resultado (pode ter sido posto na pasta à mão, com nome de gente).
_NOME_NO_DRIVE = re.compile(
    r"^(?:P|ENG)\d{3}_s[1-9]\d*_([a-z0-9_]{1,40})_r\d+\.wav\Z")
_NOME_DO_REGISTRO_DE_INGESTAO = "ingestao_do_drive.jsonl"


def _reprovadas_na_ingestao(config, pessoa, classes=()):
    """Gravações de `pessoa` que a ingestão do Drive não pôs no banco.

    A ingestão reprova na padronização de áudio (classe 1) ou recusa pela trava do receptor, e o
    motivo fica só em `store/integridade/ingestao_do_drive.jsonl`. Sem isto,
    `gravacoes_excluidas` sairia vazio no caminho em uso e o pré-registro, campo 21
    ("registrados no resultado"), ficaria falso. Vale a última linha de cada arquivo: reingerir
    e entrar tira a gravação da lista. Arquivo sem sidecar não tem pessoa conhecida e não
    aparece aqui; fica no registro da ingestão.
    """
    from src.registro_de_integridade import pasta_do_registro

    frases_validas = None
    if not io_store._e_engenharia(pessoa):
        frases_validas = {str(r) for r in (config.get("frases_alvo") or {})}
        frases_validas |= {str(c) for c in classes}

    caminho = pasta_do_registro(config) / _NOME_DO_REGISTRO_DE_INGESTAO
    if not caminho.exists():
        return []
    ultima = {}
    chave_do_arquivo = {}
    with open(caminho, encoding="utf-8") as arquivo:
        for numero, texto in enumerate(arquivo, 1):
            if not texto.strip():
                continue
            try:
                linha = json.loads(texto)
            except JSONDecodeError:
                raise ValueError(
                    "A linha {} do registro da ingestão do Drive ({}) está "
                    "ilegível; o resultado não pode dizer o que foi reprovado."
                    .format(numero, caminho))
            if not isinstance(linha, dict):
                # JSON válido que não é objeto é tão ilegível quanto o truncado: recusa, antes
                # de anotar
                raise ValueError(
                    "A linha {} do registro da ingestão do Drive ({}) não é um "
                    "objeto JSON; o resultado não pode dizer o que foi reprovado."
                    .format(numero, caminho))
            if linha.get("pessoa") == pessoa:
                # a mesma gravação lida a partir de outra raiz tem outro caminho relativo; o
                # sha256 do áudio e o nome-base (o mesmo em qualquer raiz) a identificam. O
                # mesmo arquivo continua valendo pela última linha.
                origem = linha.get("arquivo")
                sha = linha.get("sha256_audio")
                nome_base = io_store.nome_sem_pastas(origem)
                if not origem:
                    ultima[("", "linha {:09d}".format(numero))] = linha
                    continue
                chave = ((sha, nome_base) if sha and nome_base
                         else chave_do_arquivo.get(origem, ("", str(origem))))
                anterior = chave_do_arquivo.get(origem)
                if anterior is not None and anterior != chave:
                    ultima.pop(anterior, None)
                chave_do_arquivo[origem] = chave
                ultima[chave] = linha
    saida = []
    for chave in sorted(ultima, key=str):
        linha = ultima[chave]
        if linha.get("destino") not in ("reprovada", "recusada"):
            continue
        nome = io_store.nome_sem_pastas(linha.get("arquivo"))
        casou = _NOME_NO_DRIVE.match(nome)
        if not casou or (frases_validas is not None and casou.group(1) not in frases_validas):
            nome = "[nome fora do padrão]"
        saida.append({
            "arquivo": nome,
            # sessão, rótulo e conjunto vêm crus do sidecar reprovado, que pode trazer texto
            # livre (um nome de gente); ao resultado vai só o que tem a forma do protocolo
            **_posicao_no_padrao(linha, frases_validas),
            "destino": linha["destino"],
            "classe": linha.get("classe"),
            # o `motivo` do registro leva nome de arquivo, caminho da pasta baixada e texto
            # livre; ao resultado vão só os nomes das travas (rótulos fixos da ingestão). O
            # motivo completo fica no registro, fora de `results/`.
            "motivo": _travas_do_registro(linha),
        })
    return saida


_FORA_DO_PADRAO = "[fora do padrão]"
_ROTULO_NO_PADRAO = re.compile(r"^[a-z0-9_]{1,40}\Z")


def _posicao_no_padrao(linha, frases_validas=None):
    """Sessão inteira positiva, conjunto conhecido e rótulo em forma de chave (minúsculas, dígitos
    e "_"); o resto vira "[fora do padrão]". Com `frases_validas`, o rótulo também tem de ser uma
    delas.
    """
    sessao = linha.get("sessao")
    # isdigit aceita "²", e int("²") quebra
    if (isinstance(sessao, str) and sessao.strip().isascii()
            and sessao.strip().isdigit()):
        sessao = int(sessao.strip())
    if isinstance(sessao, bool) or not isinstance(sessao, int) or sessao < 1:
        sessao = _FORA_DO_PADRAO
    conjunto = linha.get("conjunto")
    if conjunto not in ("treino", "teste", "consistencia"):
        conjunto = _FORA_DO_PADRAO
    return {"sessao": sessao, "rotulo": _rotulo_no_padrao(linha.get("rotulo"), frases_validas),
            "conjunto": conjunto}


def _rotulo_no_padrao(rotulo, frases_validas=None):
    """O rótulo em forma de chave e, com `frases_validas`, uma delas; o resto vira "[fora do padrão]".
    Usado também por `exportar_acertos`.
    """
    if (not isinstance(rotulo, str) or not _ROTULO_NO_PADRAO.match(rotulo)
            or (frases_validas is not None and rotulo not in frases_validas)):
        return _FORA_DO_PADRAO
    return rotulo


def _frases_validas_por_pessoa(config, publico):
    """`pessoa -> frases conhecidas` (`frases_alvo` ∪ `classes` do registro dela); `None` para
    ENG###, que fica só com a forma.
    """
    alvo = {str(r) for r in (config.get("frases_alvo") or {})}
    classes = {r.get("participante"): {str(c) for c in r.get("classes") or []}
               for r in publico.get("registros") or []}

    def _frases_validas(pessoa):
        if io_store._e_engenharia(pessoa):
            return None
        return alvo | classes.get(pessoa, set())
    return _frases_validas


def _frases_mascaradas(linhas, frases_validas):
    """Cópia das linhas `{pessoa, frase, ...}` de uma saída pública com a `frase` fora das
    frases da pessoa em "[fora do padrão]". As linhas originais não mudam.
    """
    return [{**l, "frase": _rotulo_no_padrao(l.get("frase"), frases_validas(l.get("pessoa")))}
            for l in linhas]


def _rotulos_livres_mascarados(config, publico):
    """Mascara rótulos livres de P### na cópia pública do resultado."""
    _frases_validas = _frases_validas_por_pessoa(config, publico)
    for pessoa, itens in (publico.get("entradas") or {}).items():
        for item in itens:
            item["rotulo"] = _rotulo_no_padrao(item.get("rotulo"), _frases_validas(pessoa))
    for registro in publico.get("registros") or []:
        frases_validas = _frases_validas(registro.get("participante"))
        for item in registro.get("gravacoes_excluidas") or []:
            item["rotulo"] = _rotulo_no_padrao(item.get("rotulo"), frases_validas)
        for item in registro.get("fluxo_de_gravacoes") or []:
            item["rotulo"] = _rotulo_no_padrao(item.get("rotulo"), frases_validas)
    for pessoa, registro in (publico.get("nao_avaliados") or {}).items():
        frases_validas = _frases_validas(pessoa)
        for chave in ("gravacoes_excluidas", "fluxo_de_gravacoes"):
            for item in registro.get(chave) or []:
                item["rotulo"] = _rotulo_no_padrao(item.get("rotulo"), frases_validas)
    _pastas_mascaradas(publico)
    return publico


def _pastas_mascaradas(publico):
    """Mascara nomes de pasta fora do padrão na cópia pública do resultado.

    Na cópia pública, o que não é P### vira "[fora do padrão]" em `no_banco` (a lista conserva a
    contagem) e "[fora do padrão] (k)" nas chaves de `fora_do_lote` (numeradas para não se
    fundirem). Só mascara, como `_rotulos_livres_mascarados`.
    """
    populacao = publico.get("populacao_do_banco")
    if not isinstance(populacao, dict):
        return

    def _no_padrao(p):
        return isinstance(p, str) and bool(io_store.CODIGO_DE_PARTICIPANTE.match(p))

    populacao["no_banco"] = [p if _no_padrao(p) else _FORA_DO_PADRAO
                             for p in populacao.get("no_banco") or []]
    fora, k = {}, 0
    for p, motivo in (populacao.get("fora_do_lote") or {}).items():
        if not _no_padrao(p):
            k += 1
            p = "{} ({})".format(_FORA_DO_PADRAO, k)
        fora[p] = motivo
    populacao["fora_do_lote"] = fora


_TRAVAS_DA_INGESTAO = frozenset({
    "áudio da classe 1", "sidecar legível", "pessoa declarada", "grupo declarado", "sha256",
    "carimbo de tempo", "sha256 divergente do que o banco já tem",
    "recusada pelo receptor", "mesmo áudio em outra posição",
    "posição já tem gravação com outro áudio",
})


def _travas_do_registro(linha):
    travas = linha.get("travas")
    if not isinstance(travas, list) or not travas:
        return "[motivo só no registro da ingestão]"
    return "; ".join(t if t in _TRAVAS_DA_INGESTAO else "[trava desconhecida]"
                     for t in map(str, travas))


def _identidades_do_teste(config, pessoa, indices_teste, arquivos_do_banco=None):
    """Identidade verificável dos arquivos entregues às três condições.

    `arquivos_do_banco` é o nome do arquivo de cada posição do banco carregado (as posições
    pulam as gravações excluídas). Sem ele, vale a ordem de listar_exemplos, que coincide quando
    nada foi excluído.
    """
    exemplos = io_store.listar_exemplos(config, pessoa)
    if arquivos_do_banco is not None:
        por_nome = {e["caminho"].name: e for e in exemplos}
        exemplos = [por_nome[nome] for nome in arquivos_do_banco]
    return [
        {
            "indice": int(i),
            "arquivo": exemplos[i]["caminho"].name,
            "sha256": io_store.sha256_do_arquivo(exemplos[i]["caminho"]),
            "rotulo": exemplos[i]["rotulo"],
            # a análise pareia por (frase, sessão, gravação) e recusa sessão fora de 5/6, o
            # exportador do `acertos.csv` precisa dela.
            "sessao": exemplos[i]["sessao"],
        }
        for i in indices_teste
    ]


def _validar_resultado_comum(resultado, verdadeiros, classes, condicao):
    """Pina arquivos/rótulos, denominador e universo de classes da régua comum.

    Frase do universo sem gravação de teste não é recusada: as três condições avaliam as
    mesmas gravações, e a análise tira a frase não avaliável das três (campos 17 e 20).
    """
    if resultado["verdadeiros"] != list(verdadeiros):
        raise ValueError(
            "A condição {!r} não avaliou a mesma sequência de gravações/rótulos "
            "do teste reservado.".format(condicao)
        )
    if resultado["n"] != len(verdadeiros):
        raise ValueError(
            "A condição {!r} usou denominador {} e o teste comum tem {}.".format(
                condicao, resultado["n"], len(verdadeiros)
            )
        )
    if resultado["classes"] != list(classes):
        raise ValueError(
            "A condição {!r} produziu as classes {}, mas a régua comum exige {}. "
            "Não se comparam matrizes com universos diferentes.".format(
                condicao, resultado["classes"], list(classes)
            )
        )


def _contrastes_uar(resultados):
    """Diferenças de UAR entre o Personalizado e cada sistema de comparação presente em
    `resultados`.
    """
    contrastes = {}
    if "personalizado" in resultados and "generico" in resultados:
        contrastes["principal_personalizado_menos_generico"] = float(
            resultados["personalizado"]["uar"] - resultados["generico"]["uar"]
        )
    if "personalizado" in resultados and "entre_pessoas" in resultados:
        contrastes["interpretavel_personalizado_menos_entre_pessoas"] = float(
            resultados["personalizado"]["uar"]
            - resultados["entre_pessoas"]["uar"]
        )
    return contrastes


def _abstencao_ligada(config):
    """A curva de abstenção é reporte opcional e sai desligada.

    Ligar não muda `uar`, `acuracia` nem `top3`: acrescenta a curva ao lado. A curva sobre
    frases-alvo mostra o custo de se calar, não o ganho: o ganho exige gravações de fala não-
    alvo.
    """
    return bool((config.get("abstencao") or {}).get("reportar_curva", False))


def _procedencia_do_extrator(extrator):
    """Revisão pedida e hash dos pesos do wav2vec para o JSON de resultado.

    Extrator sem o atributo (modelo minúsculo injetado nos testes) deixa a lacuna escrita, e não
    some.
    """
    procedencia = getattr(extrator, "procedencia", None)
    if not isinstance(procedencia, dict):
        return (
            "NAO_INFORMADO: o extrator {} não declara procedência".format(
                type(extrator).__name__
            )
        )
    return json.loads(json.dumps(procedencia, ensure_ascii=False, default=str))


def _procedencia_do_transcritor(transcritor):
    """Versões e decodificação do Genérico para o JSON de resultado.

    Só metadados: modelo, idioma, versões e parâmetros declarados pela ponte. Nenhuma
    transcrição entra aqui (transcrição é dado pessoal). Transcritor sem o atributo (mock de
    engenharia, implementação antiga) deixa a lacuna escrita.
    """
    procedencia = getattr(transcritor, "procedencia", None)
    if not isinstance(procedencia, dict):
        return (
            "NAO_INFORMADO: o transcritor {} não declara procedência".format(
                type(transcritor).__name__
            )
        )
    return json.loads(json.dumps(procedencia, ensure_ascii=False, default=str))


def _conferir_varredura(config, pessoa, meta, participantes=None, transcritor=None,
                        doadores=None):
    """Conferências da régua comum que não leem o teste.

    Chamada antes de anotar a trilha (lote e régua comum) e de novo no fluxo normal: um defeito
    recuperável (varredura ilegível, população divergente, política de áudio ou pooling
    trocados) recusa sem marcar o teste como olhado, para que o retreino que o corrige não passe
    a ser recusado. Devolve (varredura, config_usado, artefato_selecao, pessoas), com `pessoas`
    a população da seleção: os avaliados e os doadores com AFI (campos 15 e 18).
    `doadores` é `io_store.doadores_do_grupo_com_afi`, calculado uma vez pelo lote.
    """
    varredura, config_usado, artefato_selecao = _artefatos_da_varredura(meta)

    if config_usado.get("audio") != meta.get("audio"):
        raise ValueError(
            "O config da varredura e o modelo final registram políticas de áudio "
            "diferentes; não há uma régua reproduzível para o teste."
        )
    if (config_usado.get("embeddings") or {}).get("pooling") != meta.get("pooling"):
        raise ValueError(
            "O config da varredura e o modelo final registram poolings diferentes; "
            "não há uma régua reproduzível para o teste."
        )
    # A seleção só vale para o teste se foi feita com a mesma lista de configurações que o
    # config atual declara (pré-registro, campo 15); uma varredura antiga, feita com outra
    # lista, seria reportada como se seguisse a registrada.
    atual = (config.get("condicoes") or {}).get("grade_fixa")
    da_selecao = (config_usado.get("condicoes") or {}).get("grade_fixa")
    if atual != da_selecao:
        raise ValueError(
            "A varredura selecionou com condicoes.grade_fixa = {!r}, e o config "
            "atual declara {!r}. A lista de configurações precisa ser a mesma "
            "na seleção e no teste; refaça a varredura com o config "
            "atual.".format(da_selecao, atual)
        )
    generico_atual = ((config.get("condicoes") or {}).get("generico") or {})
    generico_da_selecao = (
        (config_usado.get("condicoes") or {}).get("generico") or {}
    )
    if transcritor is not None and generico_atual != generico_da_selecao:
        raise ValueError(
            "O transcritor injetado foi criado para a configuração atual do "
            "Genérico, mas a varredura selecionou com outra configuração. "
            "Não se mistura modelo/idioma/venv entre seleção e reporte; restaure "
            "o config usado ou avalie sem injetar um transcritor externo."
        )

    pessoas_da_selecao = (varredura.get("metadados") or {}).get(
        "participantes_da_varredura"
    )
    if not isinstance(pessoas_da_selecao, list) or pessoa not in pessoas_da_selecao:
        raise ValueError(
            "A varredura não registra a lista de participantes usada na seleção. "
            "Refaça a varredura no treino; adivinhar a população agora mudaria "
            "a condição Entre-pessoas."
        )
    pessoas_do_modelo = meta.get("participantes_da_varredura")
    if (
        not isinstance(pessoas_do_modelo, list)
        or sorted(pessoas_do_modelo) != sorted(pessoas_da_selecao)
    ):
        raise ValueError(
            "O modelo final e a varredura referenciada registram populações "
            "diferentes (modelo: {}; seleção: {}). Refaça seleção e treino na "
            "mesma execução antes de avaliar.".format(
                pessoas_do_modelo, pessoas_da_selecao
            )
        )

    escolha_p = varredura["melhores"].get("personalizado")
    if not isinstance(escolha_p, dict):
        raise ValueError(
            "A varredura referenciada não traz vencedora para o Personalizado; "
            "não há como provar de onde veio o modelo final."
        )
    esperado_p = {
        "checkpoint": meta.get("checkpoint"),
        "camada": int(meta["camada"]),
        "classificador": meta.get("classificador"),
    }
    observado_p = {
        "checkpoint": escolha_p.get("checkpoint"),
        "camada": int(escolha_p["camada"]) if "camada" in escolha_p else None,
        "classificador": escolha_p.get("classificador"),
    }
    if observado_p != esperado_p:
        raise ValueError(
            "O modelo final ({}) não corresponde à vencedora Personalizado da "
            "varredura referenciada ({}). O teste não pode combinar seleções de "
            "execuções diferentes.".format(esperado_p, observado_p)
        )
    # a população da seleção são os avaliados e todo participante com AFI com treino válido no
    # banco, elegível ou não, inclusive quem parou antes do teste (campos 15 e 18)
    if participantes is not None:
        esperada = io_store.populacao_da_varredura(config, participantes, doadores)
        if sorted(pessoas_da_selecao) != esperada:
            raise ValueError(
                "A avaliação recebeu os participantes {}; com os doadores do grupo com "
                "AFI no banco (todo participante com AFI com gravação de treino válida, "
                "inclusive quem parou antes do teste), a seleção tem de ter sido feita "
                "com {}, e a varredura selecionou as configurações com {}. Refaça a "
                "seleção no treino com essa população.".format(
                    sorted(participantes), esperada, sorted(pessoas_da_selecao)))
    return varredura, config_usado, artefato_selecao, list(pessoas_da_selecao)


def _saidas_gravadas_do_whisper(saidas_do_whisper, sinais_teste, indices_teste, pessoa):
    """O transcritor e o pontuador que leem as saídas guardadas pela ordem do campo 22, ou None
    sem elas. Recusa saídas que não são das mesmas gravações de teste."""
    if saidas_do_whisper is None:
        return None
    from src import saidas_do_whisper as SW
    if [int(i) for i in saidas_do_whisper["indices_teste"]] != indices_teste:
        raise RuntimeError(
            "As saídas guardadas do Whisper de {!r} não são das mesmas gravações de "
            "teste que esta avaliação lê; nenhum resultado foi gravado.".format(pessoa))
    procedencias = saidas_do_whisper.get("procedencia") or {}
    versao_principal = saidas_do_whisper["versao_da_principal"]
    return {
        "generico": SW.TranscritorGravado(
            sinais_teste, saidas_do_whisper[versao_principal],
            procedencia=procedencias.get("generico")),
        "escolha_forcada": SW.PontuadorGravado(
            sinais_teste, saidas_do_whisper["escolha_forcada"],
            saidas_do_whisper["textos"], saidas_do_whisper["silencio"],
            procedencia=procedencias.get("escolha_forcada")),
    }


def _generico_no_teste(config_usado, pessoa, melhores, transcritor_do_teste, dados_alvo,
                       sinais_teste, verdadeiros, classes, taxa):
    """(resultado ou None, motivo da ausência, pane total?, procedência) do Genérico nas
    gravações de teste.

    Falha do transcritor em todas as gravações do participante deixa o Genérico indisponível
    para ele (campo 22), e o lote segue.
    """
    procedencia = ("NAO_APLICAVEL: o Genérico não rodou neste teste; o motivo está em "
                   "indisponiveis['generico']")
    if "generico" not in melhores:
        return None, ("A varredura do treino não produziu uma avaliação válida do Genérico; "
                      "não se ativa a condição olhando o teste."), False, procedencia
    try:
        transcritor_do_teste = transcritor_do_teste or criar_transcritor(config_usado)
        frases = frases_alvo_para(config_usado, classes, grupo=dados_alvo.get("grupo"))
        resultado = evaluate.avaliar_transcricao(
            sinais_teste, verdadeiros, frases, transcritor_do_teste, taxa)
        resultado["condicao"] = "generico"
        resultado["alvo"] = pessoa
        _validar_resultado_comum(resultado, verdadeiros, classes, "generico")
        # lida depois das transcrições: a ponte só declara ao subir
        return resultado, None, False, _procedencia_do_transcritor(transcritor_do_teste)
    except (ValueError, RuntimeError, OSError) as erro:
        return None, str(erro), isinstance(erro, evaluate.PaneDoTranscritor), procedencia


IGUALADO_SEM_O_COMPLETO = {"indisponivel": (
    "o Entre-pessoas completo não rodou para esta pessoa; sem ele não há configuração nem "
    "doadoras para o igualado")}


def _entre_pessoas_no_teste(config, config_usado, pessoa, banco, dados_alvo, meta, escolha,
                            indices_teste, verdadeiros, classes, taxa, fabrica_extrator,
                            personalizado_para_reduzir, avaliados=None, intervalos=None):
    """O Entre-pessoas completo e o igualado do participante nas gravações de teste.

    Devolve {resultado, igualado, procedencia_do_extrator, indisponivel}. O
    classificador é treinado com as gravações de treino dos outros participantes do mesmo
    grupo, na configuração escolhida sem as gravações do participante (campo 15).
    `personalizado_para_reduzir()` devolve o Personalizado que o igualado reduz (campo 22).
    Doam todos os outros do grupo em `banco`; só os `avaliados` têm rodada própria do
    jackknife (campo 18: quem não é avaliado doa em todas as rodadas). Só a falta de doador
    (`SemDoadorNaRodada`) deixa o Entre-pessoas e o igualado indisponíveis; outro erro propaga.
    """
    from src import entre_pessoas_igualado as EI

    saida = {"resultado": None, "igualado": dict(IGUALADO_SEM_O_COMPLETO),
             "procedencia_do_extrator": None, "indisponivel": None}
    if escolha is None:
        saida["indisponivel"] = ("A varredura do treino não produziu vencedora para "
                                 "Entre-pessoas; não se escolhe uma configuração olhando o "
                                 "teste.")
        return saida
    try:
        grupo = dados_alvo.get("grupo")
        if grupo in (None, "engenharia"):
            raise ValueError(
                "Entre-pessoas exige alvo de um grupo do estudo e outras "
                "pessoas do mesmo grupo; voz de engenharia não produz este número."
            )
        outros = [p for p in sorted(banco)
                  if p != pessoa and banco[p].get("grupo") == grupo
                  and banco[p].get("grupo") != "engenharia"]
        if not outros:
            raise EI.SemDoadorNaRodada("Não há outra pessoa do grupo {!r} para treinar a "
                                       "condição Entre-pessoas.".format(grupo))
        camada = int(escolha["camada"])
        nome_classificador = escolha["classificador"]
        classificadores = criar_classificadores(config_usado)
        if nome_classificador not in classificadores:
            raise ValueError("O classificador selecionado {!r} não existe no config exato "
                             "da varredura.".format(nome_classificador))
        fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
        extrator, pooling = fabrica(config_usado, escolha["checkpoint"])
        saida["procedencia_do_extrator"] = _procedencia_do_extrator(extrator)
        if not 0 <= camada < extrator.n_estados:
            raise ValueError("A camada selecionada {} não existe no checkpoint carregado "
                             "(0 a {}).".format(camada, extrator.n_estados - 1))
        blocos_X, y_treino = [], []
        for outra in outros:
            dados = banco[outra]
            indices = montar_divisao(dados["conjuntos"])["treino"]
            X, y = _extrair(extrator, pooling, dados["sinais"], dados["rotulos"],
                            indices, camada, taxa)
            blocos_X.append(X)
            y_treino.extend(y)
        X_teste, _ = _extrair(extrator, pooling, dados_alvo["sinais"], dados_alvo["rotulos"],
                              indices_teste, camada, taxa)
        X_treino = np.vstack(blocos_X)
        resultado = evaluate.avaliar_treino_teste(
            classificadores[nome_classificador], X_treino, y_treino, X_teste, verdadeiros,
            reportar_abstencao=_abstencao_ligada(config), classes=classes,
        )
        resultado["condicao"] = "entre_pessoas"
        resultado["alvo"] = pessoa
        _validar_resultado_comum(resultado, verdadeiros, classes, "entre_pessoas")
        saida["resultado"] = resultado
        # o igualado da 1b: mesma quantidade de treino por frase e sessão que o Personalizado
        # do participante, vinte sorteios e as rodadas do jackknife
        saida["igualado"] = _entre_pessoas_igualado_no_teste(
            config_usado, pessoa, banco, outros, dados_alvo, meta,
            indices_teste, verdadeiros, classes, escolha, extrator, pooling,
            taxa, personalizado=personalizado_para_reduzir(), avaliados=avaliados,
            intervalos=intervalos)
    except EI.SemDoadorNaRodada as erro:
        # sem doador é o motivo registrado (campo 15); outro erro do Entre-pessoas tiraria o
        # participante da 1b sem motivo registrado e por isso para a avaliação (campo 20)
        saida["indisponivel"] = str(erro)
        saida["igualado"] = {"indisponivel": str(erro),
                             "motivo_registrado": EI.MOTIVO_REGISTRADO_SEM_DOADOR}
    return saida


def avaliar_condicoes_no_teste(config, pessoa, *args, **kwargs):
    """Avalia Personalizado, Genérico e Entre-pessoas nas gravações de teste do participante.

    Argumentos e saída: `_avaliar_condicoes_no_teste`. Acrescenta à saída o registro do campo
    15 sobre a convergência da regressão logística: o do treino do Personalizado (gravado no
    `modelo.json`) e o de cada ajuste feito nesta avaliação (Entre-pessoas, igualado, reduzido,
    configuração padrão, sessão 1, item 16).
    """
    with registrar_convergencia() as eventos:
        saida = _avaliar_condicoes_no_teste(config, pessoa, *args, **kwargs)
    saida["convergencia_da_regressao_logistica"] = {
        "treino_do_personalizado": saida.pop("_convergencia_no_treino"),
        "ajustes_desta_avaliacao": resumo_da_convergencia(eventos),
    }
    return saida


def _avaliar_condicoes_no_teste(
    config,
    pessoa,
    fabrica_extrator=None,
    transcritor=None,
    participantes=None,
    ja_anotado=False,
    pontuador_forcado=None,
    saidas_do_whisper=None,
    doadores=None,
    avaliados=None,
):
    """Avalia Personalizado, Genérico e Entre-pessoas nas gravações de teste do participante.

    `saidas_do_whisper` são as saídas guardadas pela ordem do campo 22
    (`src/saidas_do_whisper.py`, montadas por `avaliar_estudo_em_lote`). Com elas, o Genérico
    usa a transcrição sem o detector de voz (campo 15), a escolha forçada sai das pontuações
    guardadas, e saem também, por gravação de teste, o Genérico com o detector padrão (campo
    23, item 2), o large-v3 e os itens 16, 17 e 18 do campo 23. Nenhuma transcrição nova é
    pedida aqui. `participantes` é a lista do lote (população da seleção); `avaliados`, os que
    têm rodada própria do jackknife (o padrão é a lista).
    """
    if not ja_anotado:
        # a avaliação só é registrada se nada recuperável recusar antes
        _conferir_antes_de_anotar(config, pessoa, participantes=participantes,
                                  transcritor=transcritor, doadores=doadores)
        _anotar_porta(config, [pessoa], "regua_comum")
    resultado_p = avaliar_modelo_no_teste(
        config, pessoa, fabrica_extrator=fabrica_extrator, devolver_matrizes=True,
        ja_anotado=True,
    )
    matrizes_p = resultado_p.pop("_matrizes")
    procedencia_do_extrator = {
        "personalizado": resultado_p.pop("_procedencia_do_extrator"),
        "entre_pessoas": "NAO_APLICAVEL: o Entre-pessoas não foi avaliado no teste",
    }
    modelo_p, meta = io_store.carregar_classificador(config, pessoa)
    varredura, config_usado, artefato_selecao, pessoas = _conferir_varredura(
        config, pessoa, meta, participantes=participantes, transcritor=transcritor,
        doadores=doadores)
    # o banco é o da população da seleção: avaliados e doadores (campos 15 e 18)
    banco = io_store.carregar_banco_de_sinais(config, pessoas)
    dados_alvo = banco[pessoa]
    _conferir_exclusoes_do_treino(meta, dados_alvo, pessoa)
    indices_teste = [int(i) for i in meta["divisao"]["teste"]]
    sinais_teste = [dados_alvo["sinais"][i] for i in indices_teste]
    verdadeiros = [str(dados_alvo["rotulos"][i]) for i in indices_teste]
    # as frases são as do modelo do participante, as mesmas para as três condições
    classes = sorted(str(c) for c in meta["classes"])

    resultados = {"personalizado": resultado_p}
    indisponiveis = {}
    _validar_resultado_comum(resultado_p, verdadeiros, classes, "personalizado")
    melhores = varredura["melhores"]
    taxa = config["audio"]["taxa_amostragem"]
    gravado = _saidas_gravadas_do_whisper(saidas_do_whisper, sinais_teste, indices_teste,
                                          pessoa)

    resultado_g, motivo_g, pane_do_transcritor, procedencia_do_generico = _generico_no_teste(
        config_usado, pessoa, melhores,
        gravado["generico"] if gravado is not None else transcritor,
        dados_alvo, sinais_teste, verdadeiros, classes, taxa)
    if resultado_g is not None:
        resultados["generico"] = resultado_g
    else:
        indisponiveis["generico"] = motivo_g

    escolha_forcada = _escolha_forcada_no_teste(
        config, config_usado, sinais_teste, verdadeiros, classes,
        dados_alvo.get("grupo"), taxa,
        gravado["escolha_forcada"] if gravado is not None else pontuador_forcado)
    extras_por_gravacao = {}
    if gravado is not None:
        extras_por_gravacao = _sistemas_por_gravacao_das_saidas_guardadas(
            config, config_usado, saidas_do_whisper, dados_alvo, meta, sinais_teste,
            indices_teste, verdadeiros, classes, taxa)

    escolha_e = melhores.get("entre_pessoas")
    # campo 23, item 7: o intervalo entre a frase-modelo e o começo de cada gravação do banco
    try:
        intervalos, erro_dos_intervalos = intervalos_do_banco(config, list(banco)), None
    except (OSError, ValueError, KeyError, TypeError) as erro:
        intervalos, erro_dos_intervalos = None, type(erro).__name__
    entre = _entre_pessoas_no_teste(
        config, config_usado, pessoa, banco, dados_alvo, meta, escolha_e, indices_teste,
        verdadeiros, classes, taxa, fabrica_extrator,
        lambda: _personalizado_para_reduzir(modelo_p, meta, dados_alvo, matrizes_p),
        avaliados=(list(avaliados) if avaliados is not None
                   else list(participantes) if participantes is not None else None),
        intervalos=intervalos)
    if entre["procedencia_do_extrator"] is not None:
        procedencia_do_extrator["entre_pessoas"] = entre["procedencia_do_extrator"]
    if entre["resultado"] is not None:
        resultados["entre_pessoas"] = entre["resultado"]
    if entre["indisponivel"] is not None:
        indisponiveis["entre_pessoas"] = entre["indisponivel"]

    saida = {
        "resultados": resultados,
        # campo 23, itens 4 e 11: ficam fora de `resultados` e vão para arquivos próprios
        "configuracao_padrao_para_todos": _personalizado_com_a_padrao(
            config_usado, meta, dados_alvo, indices_teste, verdadeiros, resultado_p,
            fabrica_extrator, taxa),
        "personalizado_so_sessao_1": _personalizado_so_com_a_sessao_1(
            config_usado, meta, dados_alvo, indices_teste, verdadeiros,
            fabrica_extrator, taxa),
        # campo 23, item 7: sai no `comeco_das_gravacoes.csv` e no
        # `personalizado_sem_comeco_antecipado.csv`
        "sem_comeco_antecipado": _sem_comeco_antecipado(
            config_usado, pessoa, meta, dados_alvo, indices_teste, verdadeiros,
            fabrica_extrator, taxa, intervalos, erro_dos_intervalos),
        "selecao_do_personalizado": (varredura.get("metadados") or {}).get(
            "selecao_do_personalizado"),
        "classificador_por_condicao": {
            "personalizado": meta.get("classificador"),
            "entre_pessoas": (escolha_e or {}).get("classificador"),
            "generico": None,
        },
        "contrastes_uar": _contrastes_uar(resultados),
        "indisponiveis": indisponiveis,
        "pane_do_transcritor": pane_do_transcritor,
        "procedencia_do_generico": procedencia_do_generico,
        "procedencia_do_extrator": procedencia_do_extrator,
        "indices_teste": indices_teste,
        "arquivos_teste": _identidades_do_teste(
            config, pessoa, indices_teste, dados_alvo.get("arquivos")),
        # campo 21: cada gravação excluída, com a classe e o motivo
        "gravacoes_excluidas": list(dados_alvo.get("gravacoes_excluidas", [])),
        "gravacoes_com_duracao_acima_do_limite": list(
            dados_alvo.get("gravacoes_com_duracao_acima_do_limite", [])),
        "criterios_da_classe_1": dados_alvo.get("criterios_da_classe_1"),
        "escuta": dados_alvo.get("escuta"),
        "gravacoes_reprovadas_na_ingestao": _reprovadas_na_ingestao(
            config, pessoa, classes),
        "artefato_selecao": artefato_selecao,
        "classes": classes,
        "n": len(verdadeiros),
        "_convergencia_no_treino": meta.get("convergencia_da_regressao_logistica"),
    }
    if escolha_forcada is not None:
        saida["escolha_forcada"] = escolha_forcada
    saida["entre_pessoas_igualado"] = entre["igualado"]
    # campo 15: a configuração escolhida e a UAR dela nas duas rodadas do treino
    saida["selecao_da_configuracao_do_personalizado"] = _selecao_da_configuracao(
        varredura, meta)
    saida.update(extras_por_gravacao)
    return saida


# Os blocos por gravação de teste que saem das saídas guardadas na ordem do campo 22: a outra
# versão do detector (campo 23, item 2), o large-v3 (campos 03, 15 e 20) e os itens 15 a 18 do
# campo 23. O exportador grava cada um no arquivo que a análise lê.
BLOCOS_DOS_SISTEMAS_POR_GRAVACAO = (
    "generico_outra_versao_do_vad", "generico_large_v3", "generico_com_frases_como_contexto",
    "escolha_forcada_calibrada_no_participante", "molde_dtw",
    "transcricao_livre_no_executor_da_escolha_forcada",
)


def _selecao_da_configuracao(varredura, meta):
    """A configuração do Personalizado e a UAR dela na seleção (campo 15).

    A UAR é a que a varredura guardou para a vencedora do Personalizado (as previsões juntadas
    das rodadas entre as sessões de treino, no esquema da varredura). Sem ela, o motivo; nenhum
    número é refeito aqui.
    """
    escolha = (varredura.get("melhores") or {}).get("personalizado") or {}
    selecao = (varredura.get("metadados") or {}).get("selecao_do_personalizado") or {}
    uar = escolha.get("uar")
    base = {"configuracao": "{}:{}".format(meta.get("camada"), meta.get("classificador")),
            "esquema": escolha.get("esquema"),
            "usa_configuracao_padrao": selecao.get("usa_configuracao_padrao")}
    if uar is None:
        return dict(base, uar_da_escolha=None,
                    motivo="a varredura não guardou a UAR da vencedora do Personalizado")
    return dict(base, uar_da_escolha=float(uar))


def _sistemas_por_gravacao_das_saidas_guardadas(config, config_usado, saidas, dados_alvo, meta,
                                 sinais_teste, indices_teste, verdadeiros, classes, taxa):
    """A outra versão do detector, o large-v3 e os itens 15 a 18, por gravação de teste, a partir
    das saídas guardadas. Cada bloco falha sozinho, com o motivo: um exploratório não derruba a
    avaliação oficial.
    """
    from src import saidas_do_whisper as SW

    procedencias = saidas.get("procedencia") or {}
    blocos = {}
    try:
        frases = frases_alvo_para(config_usado, classes, grupo=dados_alvo.get("grupo"))
    except (KeyError, ValueError) as erro:
        motivo = "frases-alvo indisponíveis: {}".format(erro)
        return {b: {"indisponivel": motivo} for b in BLOCOS_DOS_SISTEMAS_POR_GRAVACAO}
    transcricoes = {
        "generico_outra_versao_do_vad": (saidas[saidas["outra_versao"]],
                                         procedencias.get("generico")),
        "generico_large_v3": (saidas["large_v3"], procedencias.get("large_v3")),
        "generico_com_frases_como_contexto": (
            saidas.get(SW.FRASES_COMO_CONTEXTO), procedencias.get("generico")),
        "transcricao_livre_no_executor_da_escolha_forcada": (
            saidas["livre"], procedencias.get("escolha_forcada")),
    }
    for nome, (respostas, procedencia) in transcricoes.items():
        if respostas is None:
            blocos[nome] = {"indisponivel": (SW.MOTIVO_SEM_O_ITEM_15
                                             if nome == "generico_com_frases_como_contexto"
                                             else SW.MOTIVO_SEM_MODO_LIVRE)}
            continue
        try:
            blocos[nome] = SW.sistema_de_transcricao_gravada(
                sinais_teste, verdadeiros, frases, respostas, taxa, procedencia)
        except (KeyError, ValueError, RuntimeError) as erro:
            blocos[nome] = {"indisponivel": "{} não calculado: {}: {}".format(
                nome, type(erro).__name__, erro)}
    blocos["escolha_forcada_calibrada_no_participante"] = _escolha_forcada_no_participante(
        config, config_usado, saidas, dados_alvo, meta, verdadeiros, frases)
    blocos["molde_dtw"] = _molde_dtw_no_teste(dados_alvo, meta, indices_teste, verdadeiros,
                                              classes, taxa)
    return blocos


def _escolha_forcada_no_participante(config, config_usado, saidas, dados_alvo, meta,
                                     verdadeiros, frases):
    """Item 24 do campo 23: RL do Personalizado sobre as doze notas de média por token, treinada no
    treino do próprio participante (`src/escolha_forcada_no_participante.py`).

    Gravação de treino sem nota (falha do programa) fica fora do treino, contada; gravação de
    teste sem nota conta como erro, com `falha`.
    """
    from src import saidas_do_whisper as SW
    from src.escolha_forcada import opcoes_da_escolha_forcada, textos_a_pontuar
    from src.escolha_forcada_no_participante import avaliar_no_participante

    try:
        opcoes = opcoes_da_escolha_forcada(config)
        rotulos = sorted(str(r) for r in frases)
        itens = textos_a_pontuar({str(r): f for r, f in frases.items()}, opcoes["grafias"])
        treino = [int(i) for i in saidas["indices_treino"]]
        if treino != [int(i) for i in meta["divisao"]["treino"]]:
            raise ValueError("as notas do treino não são das gravações de treino do modelo")
        notas_tr = SW.notas_de_media_por_token(saidas["textos"], itens,
                                               saidas["escolha_forcada_no_treino"])
        y_tr = [str(dados_alvo["rotulos"][i]) for i in treino]
        notas_te = SW.notas_de_media_por_token(saidas["textos"], itens,
                                               saidas["escolha_forcada"])
        com_nota_tr = [k for k, n in enumerate(notas_tr) if n is not None]
        com_nota_te = [k for k, n in enumerate(notas_te) if n is not None]
        n = len(verdadeiros)
        acertos, empatadas = [0.0] * n, [[] for _ in range(n)]
        if com_nota_te:
            r = avaliar_no_participante(
                config_usado, [notas_tr[k] for k in com_nota_tr], [y_tr[k] for k in com_nota_tr],
                [notas_te[k] for k in com_nota_te], [verdadeiros[k] for k in com_nota_te],
                rotulos)
            for k, a, e in zip(com_nota_te, r["acertos"], r["empatadas_no_topo"]):
                acertos[k], empatadas[k] = float(a), list(e or [])
        falhas = [k for k in range(n) if notas_te[k] is None]
        saida = {"verdadeiros": [str(v) for v in verdadeiros], "acertos": acertos,
                 "empatadas_no_topo": empatadas, "falhas": falhas,
                 "treino_sem_nota": len(notas_tr) - len(com_nota_tr),
                 "classificador": "regressao_logistica (parâmetros do Personalizado)"}
        if not com_nota_te:
            saida["falha_em_todas"] = "nenhuma gravação de teste com nota de média por token"
        return saida
    except (KeyError, ValueError, RuntimeError) as erro:
        return {"indisponivel": "item 16 não calculado: {}: {}".format(
            type(erro).__name__, erro)}


def _molde_dtw_no_teste(dados_alvo, meta, indices_teste, verdadeiros, classes, taxa):
    """Item 25 do campo 23: molde por DTW sobre MFCC (`src/molde_dtw.py`), com as gravações de
    treino do modelo final do participante. Gravação de treino sem características fica fora
    (contada); gravação de teste sem elas conta como erro, com `falha`.
    """
    from src import molde_dtw

    try:
        treino = [int(i) for i in meta["divisao"]["treino"]]
        c_tr, y_tr, fora_do_treino = [], [], 0
        for i in treino:
            try:
                c_tr.append(molde_dtw.caracteristicas(dados_alvo["sinais"][i], taxa))
                y_tr.append(str(dados_alvo["rotulos"][i]))
            except ValueError:
                fora_do_treino += 1
        if not c_tr:
            raise ValueError("nenhuma gravação de treino com características")
        classes = [str(c) for c in classes]
        n = len(verdadeiros)
        acertos, empatadas, falhas = [0.0] * n, [[] for _ in range(n)], []
        for k, i in enumerate(indices_teste):
            try:
                c_te = molde_dtw.caracteristicas(dados_alvo["sinais"][i], taxa)
            except ValueError:
                falhas.append(k)
                continue
            linha = molde_dtw.classificar(c_tr, y_tr, [c_te], classes)[0]
            acertos[k] = float(molde_dtw.acertos([linha], [verdadeiros[k]], classes)[0])
            topo = [classes[j] for j in np.flatnonzero(linha == linha.max())]
            empatadas[k] = topo if len(topo) > 1 else []
        saida = {"verdadeiros": [str(v) for v in verdadeiros], "acertos": acertos,
                 "empatadas_no_topo": empatadas, "falhas": falhas,
                 "treino_sem_caracteristicas": fora_do_treino,
                 "parametros": {"n_mfcc": molde_dtw.N_MFCC, "n_fft": molde_dtw.N_FFT,
                                "passo": molde_dtw.PASSO, "n_mels": molde_dtw.N_MELS,
                                "largura_do_delta": molde_dtw.LARGURA_DO_DELTA}}
        if len(falhas) == n:
            saida["falha_em_todas"] = "nenhuma gravação de teste com características"
        return saida
    except (ImportError, KeyError, ValueError, RuntimeError) as erro:
        return {"indisponivel": "item 17 não calculado: {}: {}".format(
            type(erro).__name__, erro)}


def _personalizado_com_a_padrao(config_usado, meta, dados_alvo, indices_teste,
                                verdadeiros, resultado_p, fabrica_extrator, taxa):
    """O Personalizado do alvo na configuração padrão (a primeira da lista).

    Mesmo treino (as gravações de treino do modelo final), mesmo teste, mesmo extrator; só a
    camada e o classificador são os da primeira linha da lista. Quando o participante já usa a
    padrão, o resultado é o do próprio Personalizado. Falha aqui não derruba o lote: sai o
    motivo.
    """
    from src import selecao
    try:
        grade = selecao.grade_do_config(config_usado)
        padrao = grade[0]
        rotulo = "{}:{}".format(padrao["camada"], padrao["classificador"])
        igual = (int(meta["camada"]) == padrao["camada"]
                 and meta.get("classificador") == padrao["classificador"]
                 and padrao["checkpoint"] in (None, meta.get("checkpoint")))
        if igual:
            resultado = resultado_p
        else:
            checkpoint = padrao["checkpoint"] or meta["checkpoint"]
            classificadores = criar_classificadores(config_usado)
            fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
            extrator, pooling = fabrica(config_usado, checkpoint)
            if not 0 <= padrao["camada"] < extrator.n_estados:
                raise ValueError("a camada {} da configuração padrão não existe no "
                                 "checkpoint carregado".format(padrao["camada"]))
            rotulos = [str(r) for r in dados_alvo["rotulos"]]
            X_tr, y_tr = _extrair(extrator, pooling, dados_alvo["sinais"], rotulos,
                                  [int(i) for i in meta["divisao"]["treino"]],
                                  padrao["camada"], taxa)
            X_te, _ = _extrair(extrator, pooling, dados_alvo["sinais"], rotulos,
                               indices_teste, padrao["camada"], taxa)
            resultado = evaluate.avaliar_treino_teste(
                classificadores[padrao["classificador"]], X_tr, y_tr, X_te, verdadeiros)
        return {"configuracao": rotulo, "igual_a_selecionada": igual,
                "acertos": list(resultado["acertos"]),
                "empatadas_no_topo": list(resultado["empatadas_no_topo"]),
                "verdadeiros": list(resultado["verdadeiros"]),
                "uar": resultado.get("uar"), "n": resultado.get("n")}
    except (KeyError, ValueError, RuntimeError, OSError) as erro:
        return {"indisponivel": "configuração padrão não calculada: {}: {}".format(
            type(erro).__name__, erro)}


def _personalizado_so_com_a_sessao_1(config_usado, meta, dados_alvo, indices_teste,
                                     verdadeiros, fabrica_extrator, taxa):
    """O Personalizado do alvo treinado só com a sessão 1 (curva de treino).

    Pré-registro, campo 23, item 11: "o Personalizado treinado só com a sessão 1 contra o
    treinado com as sessões 1 e 2, nas mesmas gravações de teste". Mesma configuração do
    Personalizado (camada e classificador), mesmo extrator, mesmo teste; o treino são as
    gravações de treino da sessão 1 que o Personalizado usou. Sem a sessão 1 ou com uma frase só
    nela, sai o motivo. Falha aqui não derruba o lote.
    """
    try:
        sessoes = dados_alvo.get("sessoes")
        if not sessoes:
            raise ValueError("o banco do alvo não traz a sessão de cada gravação")
        treino = [int(i) for i in meta["divisao"]["treino"]]
        so_1 = [i for i in treino if int(sessoes[i]) == 1]
        rotulos = [str(r) for r in dados_alvo["rotulos"]]
        if len({rotulos[i] for i in so_1}) < 2:
            return {"indisponivel": "menos de duas frases com treino na sessão 1: o "
                                    "classificador não treina"}
        classificadores = criar_classificadores(config_usado)
        fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
        extrator, pooling = fabrica(config_usado, meta["checkpoint"])
        camada = int(meta["camada"])
        X_tr, y_tr = _extrair(extrator, pooling, dados_alvo["sinais"], rotulos, so_1,
                              camada, taxa)
        X_te, _ = _extrair(extrator, pooling, dados_alvo["sinais"], rotulos,
                           indices_teste, camada, taxa)
        resultado = evaluate.avaliar_treino_teste(
            classificadores[meta["classificador"]], X_tr, y_tr, X_te, verdadeiros)
        return {"configuracao": "{}:{}".format(camada, meta["classificador"]),
                "gravacoes_de_treino": len(so_1),
                "acertos": list(resultado["acertos"]),
                "empatadas_no_topo": list(resultado["empatadas_no_topo"]),
                "verdadeiros": list(resultado["verdadeiros"]),
                "uar": resultado.get("uar"), "n": resultado.get("n")}
    except (KeyError, ValueError, RuntimeError, OSError) as erro:
        return {"indisponivel": "Personalizado só com a sessão 1 não calculado: {}: {}"
                                .format(type(erro).__name__, erro)}


# Campo 23, item 7: a gravação cujo começo real ficou a menos de 300 ms do fim da frase-modelo
# sai do treino e do teste nessa sensibilidade. O intervalo vem da página
# (`medidas_da_pagina.intervalo_modelo_gravacao_ms` do sidecar). Leitura declarada: gravação sem
# a medida fica, e é contada à parte.
LIMIAR_DO_COMECO_ANTECIPADO_MS = 300.0


def comeco_antecipado(intervalo_ms):
    """True se o começo real ficou a menos de 300 ms do fim da frase-modelo (campo 23, item
    7); False com a medida em 300 ms ou mais, e também sem a medida."""
    return intervalo_ms is not None and float(intervalo_ms) < LIMIAR_DO_COMECO_ANTECIPADO_MS


def intervalos_do_banco(config, pessoas):
    """{pessoa: {arquivo: intervalo em ms, ou None sem a medida}}, lido do sidecar de cada
    gravação guardada (campo 23, item 7)."""
    from src import medidas_da_pagina

    return {pessoa: {x["caminho"].name: medidas_da_pagina._intervalo(
                         medidas_da_pagina._sidecar(x))
                     for x in io_store.listar_exemplos(config, pessoa)}
            for pessoa in pessoas}


def _arquivos_do_banco(dados):
    return dados.get("arquivos") or [str(i) for i in range(len(dados["rotulos"]))]


def comeco_das_gravacoes_do_alvo(dados_alvo, meta, indices_teste, intervalos_alvo):
    """Uma linha por gravação de treino e de teste do alvo: arquivo, conjunto, sessão, o
    intervalo medido pela página (None sem a medida) e se o começo foi antecipado."""
    arquivos = _arquivos_do_banco(dados_alvo)
    sessoes = dados_alvo.get("sessoes") or [None] * len(arquivos)
    saida = []
    for conjunto, indices in (("treino", meta["divisao"]["treino"]), ("teste", indices_teste)):
        for i in indices:
            v = (intervalos_alvo or {}).get(arquivos[int(i)])
            saida.append({"arquivo": arquivos[int(i)], "conjunto": conjunto,
                          "sessao": sessoes[int(i)], "intervalo_ms": v,
                          "antecipada": comeco_antecipado(v)})
    return saida


def _personalizado_sem_comeco_antecipado(config_usado, meta, dados_alvo, indices_teste,
                                         verdadeiros, fabrica_extrator, taxa,
                                         intervalos_alvo):
    """O Personalizado do alvo retreinado sem as gravações de treino com começo antecipado
    (campo 23, item 7).

    Mesma camada e classificador já selecionados (sem nova seleção; leitura declarada), mesmo
    extrator, avaliado em todas as gravações de teste (a análise tira as de teste antecipadas).
    Com menos de duas frases no treino que fica, sai o motivo. Falha aqui não derruba o lote.
    """
    try:
        arquivos = _arquivos_do_banco(dados_alvo)
        treino = [int(i) for i in meta["divisao"]["treino"]]
        fica = [i for i in treino
                if not comeco_antecipado((intervalos_alvo or {}).get(arquivos[i]))]
        rotulos = [str(r) for r in dados_alvo["rotulos"]]
        if len({rotulos[i] for i in fica}) < 2:
            return {"indisponivel": "menos de duas frases no treino sem as gravações de "
                                    "começo antecipado: o classificador não treina"}
        classificadores = criar_classificadores(config_usado)
        fabrica = fabrica_extrator if fabrica_extrator is not None else criar_extrator
        extrator, pooling = fabrica(config_usado, meta["checkpoint"])
        camada = int(meta["camada"])
        X_tr, y_tr = _extrair(extrator, pooling, dados_alvo["sinais"], rotulos, fica,
                              camada, taxa)
        X_te, _ = _extrair(extrator, pooling, dados_alvo["sinais"], rotulos,
                           indices_teste, camada, taxa)
        resultado = evaluate.avaliar_treino_teste(
            classificadores[meta["classificador"]], X_tr, y_tr, X_te, verdadeiros)
        return {"configuracao": "{}:{}".format(camada, meta["classificador"]),
                "gravacoes_de_treino": len(fica),
                "gravacoes_de_treino_tiradas": len(treino) - len(fica),
                "treino_usado": [arquivos[i] for i in fica],
                "acertos": list(resultado["acertos"]),
                "empatadas_no_topo": list(resultado["empatadas_no_topo"]),
                "verdadeiros": list(resultado["verdadeiros"]),
                "uar": resultado.get("uar"), "n": resultado.get("n")}
    except (KeyError, ValueError, RuntimeError, OSError) as erro:
        return {"indisponivel": "Personalizado sem as gravações de começo antecipado não "
                                "calculado: {}: {}".format(type(erro).__name__, erro)}


def _sem_comeco_antecipado(config_usado, pessoa, meta, dados_alvo, indices_teste,
                           verdadeiros, fabrica_extrator, taxa, intervalos,
                           erro_dos_intervalos):
    """O bloco do item 7 do campo 23 no registro do alvo: o limiar, o começo de cada gravação
    de treino e de teste e o Personalizado refeito sem as de treino antecipadas."""
    if intervalos is None:
        return {"indisponivel": "o intervalo de cada gravação não foi lido ({})".format(
            erro_dos_intervalos)}
    intervalos_alvo = intervalos.get(pessoa) or {}
    return {"limiar_ms": LIMIAR_DO_COMECO_ANTECIPADO_MS,
            "gravacoes": comeco_das_gravacoes_do_alvo(dados_alvo, meta, indices_teste,
                                                      intervalos_alvo),
            "personalizado": _personalizado_sem_comeco_antecipado(
                config_usado, meta, dados_alvo, indices_teste, verdadeiros,
                fabrica_extrator, taxa, intervalos_alvo)}


def _igualado_sem_comeco_antecipado(config_usado, pessoa, pool, X_pool, X_teste,
                                    verdadeiros, dados_alvo, treino_alvo, checkpoint, padrao,
                                    param, outros, personalizado, configuracao_do_completo,
                                    intervalos, rodadas_principais):
    """O igualado e o Personalizado reduzido refeitos sem as gravações de começo antecipado
    (campo 23, item 7), pela regra registrada: a contagem do alvo é recalculada sobre o treino
    que fica, o pool dos doadores perde as antecipadas deles, a configuração de cada rodada é
    escolhida de novo deixando um doador de fora, com K sorteios, as rodadas do jackknife e a
    semente registrada. Sem gravação antecipada no treino do alvo nem no pool, as entradas
    são as da rodada principal e as rodadas são as mesmas. Com falha, devolve
    {"indisponivel": motivo}; não derruba o igualado principal.
    """
    from src import entre_pessoas_igualado as EI

    if intervalos is None:
        return {"indisponivel": "o intervalo de cada gravação não foi lido"}
    try:
        def _antecipada(p, arquivo):
            return comeco_antecipado((intervalos.get(p) or {}).get(arquivo))

        arquivos_alvo = _arquivos_do_banco(dados_alvo)
        fica_pool = [j for j, g in enumerate(pool)
                     if not _antecipada(g["pessoa"], g["arquivo"])]
        treino = [i for i in treino_alvo if not _antecipada(pessoa, arquivos_alvo[i])]
        tiradas = {"treino_do_alvo": len(treino_alvo) - len(treino),
                   "pool_dos_doadores": len(pool) - len(fica_pool)}
        if not any(tiradas.values()):
            rodadas = [dict(r, completo=None) for r in rodadas_principais]
        else:
            pool2 = [pool[j] for j in fica_pool]
            X_pool2 = {c: X[fica_pool] for c, X in X_pool.items()}
            sessoes = dados_alvo["sessoes"]
            contagem = EI.contagem_do_alvo([str(dados_alvo["rotulos"][i]) for i in treino],
                                           [sessoes[i] for i in treino])
            personalizado2 = None
            if personalizado is not None:
                fica_p = [k for k, a in enumerate(personalizado["arquivos"])
                          if not _antecipada(pessoa, a)]
                personalizado2 = dict(
                    personalizado,
                    X_treino=np.asarray(personalizado["X_treino"])[fica_p],
                    y_treino=[personalizado["y_treino"][k] for k in fica_p],
                    arquivos=[personalizado["arquivos"][k] for k in fica_p],
                    celulas=[personalizado["celulas"][k] for k in fica_p])
            rodadas = EI.rodadas_do_alvo(
                config_usado, pessoa, contagem, pool2, X_pool2, X_teste, list(verdadeiros),
                configuracao_do_completo, checkpoint, padrao, param["K"], param["semente"],
                outros, personalizado=personalizado2, com_completo=False)
        return {"K": param["K"], "limiar_ms": LIMIAR_DO_COMECO_ANTECIPADO_MS,
                "gravacoes_tiradas": tiradas,
                "configuracao_do_personalizado": (
                    {"camada": personalizado["camada"],
                     "classificador": personalizado["classificador"]}
                    if personalizado else None),
                "rodadas": rodadas}
    except (KeyError, ValueError, RuntimeError, OSError) as erro:
        return {"indisponivel": "igualado sem as gravações de começo antecipado não "
                                "calculado: {}: {}".format(type(erro).__name__, erro)}


def _extrair_camadas(extrator, pooling, sinais, indices, camadas, taxa):
    """{camada: X} das gravações em `indices`, com uma extração por gravação."""
    camadas = [int(c) for c in camadas]
    por_camada = {c: [] for c in camadas}
    for i in indices:
        linhas = extrator.extrair(sinais[i], taxa, pooling, camadas=camadas)
        for c, v in zip(camadas, linhas):
            por_camada[c].append(v)
    saida = {}
    for c, vetores in por_camada.items():
        X = np.stack(vetores)
        if not np.isfinite(X).all():
            raise ValueError("Os embeddings do igualado contêm NaN/Inf, extração "
                             "corrompida; não dá para avaliar com isso.")
        saida[c] = X
    return saida


def _personalizado_para_reduzir(modelo, meta, dados_alvo, matrizes_p):
    """O molde do classificador do Personalizado (é clonado e retreinado), as linhas da matriz de
    treino dele (na ordem de `meta["divisao"]["treino"]`), a frase e a sessão de cada uma, os
    nomes dos arquivos e a matriz de teste na camada dele. Nada disso entra em artefato oficial:
    o resultado leva só os acertos e os nomes das gravações usadas.
    """
    X_treino, y_treino, X_teste, _y = matrizes_p
    treino = [int(i) for i in meta["divisao"]["treino"]]
    sessoes = dados_alvo.get("sessoes")
    if not sessoes:
        raise ValueError("o banco do alvo não traz a sessão de cada gravação")
    if len(treino) != len(y_treino) or any(
            str(dados_alvo["rotulos"][i]) != str(y) for i, y in zip(treino, y_treino)):
        raise ValueError("a matriz de treino do Personalizado não segue a divisão do meta")
    arquivos = dados_alvo.get("arquivos") or [str(i) for i in range(len(dados_alvo["rotulos"]))]
    return {"modelo": modelo, "X_treino": X_treino, "y_treino": [str(y) for y in y_treino],
            "X_teste": X_teste, "arquivos": [str(arquivos[i]) for i in treino],
            "celulas": [(str(dados_alvo["rotulos"][i]), int(sessoes[i])) for i in treino],
            "camada": int(meta.get("camada", -1)),
            "classificador": str(meta.get("classificador"))}


def _igualado_na_configuracao_padrao(config_usado, pessoa, contagem, pool, X_pool,
                                     X_teste, verdadeiros, dados_alvo, treino_alvo,
                                     extrator, pooling, taxa, grade, checkpoint, padrao,
                                     param, outros, personalizado):
    """O igualado e o Personalizado reduzido na configuração padrão (campo 23, item 4).

    Com falha, devolve {"indisponivel": motivo}; não derruba o igualado principal.
    """
    from src import entre_pessoas_igualado as EI
    from src.classifier import criar_classificadores as _criar

    try:
        camada = int(padrao[0])
        personalizado_padrao = None
        if personalizado is not None:
            X_tr = _extrair_camadas(extrator, pooling, dados_alvo["sinais"], treino_alvo,
                                    [camada], taxa)[camada]
            personalizado_padrao = dict(
                personalizado, modelo=_criar(config_usado)[str(padrao[1])],
                X_treino=X_tr, X_teste=X_teste[camada], camada=camada,
                classificador=str(padrao[1]))
        rodadas = EI.rodadas_do_alvo(
            config_usado, pessoa, contagem, pool, X_pool, X_teste, list(verdadeiros),
            (camada, str(padrao[1])), checkpoint, padrao, param["K"], param["semente"],
            outros, personalizado=personalizado_padrao,
            com_completo=False, configuracao_fixa=(camada, str(padrao[1])))
        return {"K": param["K"], "configuracao": {"camada": camada,
                                                  "classificador": str(padrao[1])},
                "configuracao_do_personalizado": {"camada": camada,
                                                  "classificador": str(padrao[1])},
                "rodadas": rodadas}
    except (KeyError, ValueError, RuntimeError, OSError) as erro:
        return {"indisponivel": "igualado na configuração padrão não calculado: {}: {}"
                                .format(type(erro).__name__, erro)}


def centrar_por_falante(X_pool, pool, X_teste, X_treino_alvo):
    """Centragem por falante (pré-registro, campo 23, item 9).

    Cada representação de cada falante perde a média de todas as gravações de treino válidas
    desse falante, sem uso dos rótulos: nos doadores, a média das linhas dele no pool (que só
    tem gravações de treino); no participante avaliado, a média das gravações de treino dele
    (`X_treino_alvo`), aplicada às gravações de teste. A média do avaliado não usa as gravações de teste.
    Por camada. Devolve (X_pool_centrado, X_teste_centrado).
    """
    pessoas = np.asarray([str(g["pessoa"]) for g in pool], dtype=object)
    X_pool_c, X_teste_c = {}, {}
    for camada, X in X_pool.items():
        X = np.asarray(X, dtype=float)
        if X.shape[0] != len(pool):
            raise ValueError("o pool da camada {} tem {} linhas e {} gravações".format(
                camada, X.shape[0], len(pool)))
        Xc = X.copy()
        for p in sorted(set(pessoas)):
            dele = pessoas == p
            Xc[dele] = X[dele] - X[dele].mean(axis=0)
        X_pool_c[camada] = Xc
        if camada not in X_teste or camada not in X_treino_alvo:
            raise ValueError("a camada {} falta no teste ou no treino do avaliado".format(
                camada))
        T = np.asarray(X_treino_alvo[camada], dtype=float)
        if T.shape[0] == 0:
            raise ValueError("o avaliado não tem gravação de treino para a média")
        X_teste_c[camada] = np.asarray(X_teste[camada], dtype=float) - T.mean(axis=0)
    return X_pool_c, X_teste_c


def _igualado_com_centragem_por_falante(config_usado, pessoa, contagem, pool, X_pool,
                                        X_teste, verdadeiros, dados_alvo, treino_alvo,
                                        extrator, pooling, taxa, configuracao_do_completo,
                                        checkpoint, padrao, param, outros,
                                        personalizado):
    """O igualado refeito com as representações centradas por falante (campo 23, item 9)."""
    from src import entre_pessoas_igualado as EI

    try:
        camadas = sorted(X_pool)
        X_tr = _extrair_camadas(extrator, pooling, dados_alvo["sinais"], treino_alvo,
                                camadas, taxa)
        X_pool_c, X_teste_c = centrar_por_falante(X_pool, pool, X_teste, X_tr)
        rodadas = EI.rodadas_do_alvo(
            config_usado, pessoa, contagem, pool, X_pool_c, X_teste_c, list(verdadeiros),
            configuracao_do_completo, checkpoint, padrao, param["K"], param["semente"],
            outros, personalizado=personalizado, com_completo=False)
        return {"K": param["K"],
                "centragem": ("média das gravações de treino válidas de cada falante, "
                              "sem rótulos; doadores e avaliado; o Personalizado "
                              "reduzido não é centrado"),
                "escolha_da_configuracao": ("refeita em cada rodada com as "
                                            "representações centradas"),
                "configuracao_do_personalizado": (
                    {"camada": personalizado["camada"],
                     "classificador": personalizado["classificador"]}
                    if personalizado else None),
                "rodadas": rodadas}
    except (KeyError, ValueError, RuntimeError, OSError) as erro:
        return {"indisponivel": "igualado com centragem por falante não calculado: "
                                "{}: {}".format(type(erro).__name__, erro)}


def _entre_pessoas_igualado_no_teste(config_usado, pessoa, banco, outros, dados_alvo,
                                     meta, indices_teste, verdadeiros, classes,
                                     escolha_e, extrator, pooling, taxa,
                                     personalizado=None, avaliados=None, intervalos=None):
    """O Entre-pessoas igualado do alvo e as rodadas do jackknife (H1b).

    A contagem é a das gravações de treino que o Personalizado do alvo usou
    (`meta["divisao"]["treino"]`), por frase e por sessão; o pool são as gravações de treino dos
    outros participantes do grupo. K, a semente e o mínimo por célula vêm das chaves congeladas.
    As rodadas do jackknife são uma por outro participante avaliado (`avaliados`; sem a lista,
    todos os outros); o doador que não foi avaliado doa em todas (campo 18).
    Devolve o bloco do registro, ou {"indisponivel": motivo, "motivo_registrado": ...} quando
    alguma rodada fica sem doador (o motivo registrado); outro erro propaga.
    """
    from src import entre_pessoas_igualado as EI
    from src import selecao

    try:
        param = EI.parametros_congelados()
        treino_alvo = [int(i) for i in meta["divisao"]["treino"]]
        sessoes_alvo = dados_alvo.get("sessoes")
        if not sessoes_alvo:
            raise ValueError("o banco do alvo não traz a sessão de cada gravação")
        contagem = EI.contagem_do_alvo(
            [str(dados_alvo["rotulos"][i]) for i in treino_alvo],
            [sessoes_alvo[i] for i in treino_alvo])
        checkpoint = escolha_e["checkpoint"]
        grade = selecao.grade_do_config(config_usado)
        combinacoes = sorted(selecao.combinacoes_da_grade(grade, checkpoint))
        camadas = sorted({c for c, _n in combinacoes})
        padrao = (int(grade[0]["camada"]), str(grade[0]["classificador"]))
        camadas = sorted(set(int(c) for c in camadas) | {int(escolha_e["camada"])})
        pool, blocos = [], {c: [] for c in camadas}
        for outra in outros:
            dados = banco[outra]
            indices = montar_divisao(dados["conjuntos"])["treino"]
            sessoes = dados.get("sessoes")
            if not sessoes:
                raise ValueError("o banco de {!r} não traz a sessão de cada "
                                 "gravação".format(outra))
            X = _extrair_camadas(extrator, pooling, dados["sinais"], indices, camadas, taxa)
            for c in camadas:
                blocos[c].append(X[c])
            arquivos = dados.get("arquivos") or [str(i) for i in range(len(dados["rotulos"]))]
            pool.extend({"pessoa": outra, "arquivo": str(arquivos[i]),
                         "frase": str(dados["rotulos"][i]), "sessao": int(sessoes[i])}
                        for i in indices)
        X_pool = {c: np.vstack(blocos[c]) for c in camadas}
        X_teste = _extrair_camadas(extrator, pooling, dados_alvo["sinais"], indices_teste,
                                   camadas, taxa)
        sem_cada = [o for o in outros if avaliados is None or o in avaliados]
        rodadas = EI.rodadas_do_alvo(
            config_usado, pessoa, contagem, pool, X_pool, X_teste, list(verdadeiros),
            (int(escolha_e["camada"]), str(escolha_e["classificador"])), checkpoint,
            padrao, param["K"], param["semente"], sem_cada, personalizado=personalizado)
        configuracao_padrao = _igualado_na_configuracao_padrao(
            config_usado, pessoa, contagem, pool, X_pool, X_teste, verdadeiros,
            dados_alvo, treino_alvo, extrator, pooling, taxa, grade, checkpoint,
            padrao, param, sem_cada, personalizado)
        centragem = _igualado_com_centragem_por_falante(
            config_usado, pessoa, contagem, pool, X_pool, X_teste, verdadeiros,
            dados_alvo, treino_alvo, extrator, pooling, taxa,
            (int(escolha_e["camada"]), str(escolha_e["classificador"])), checkpoint,
            padrao, param, sem_cada, personalizado)
        sem_antecipadas = _igualado_sem_comeco_antecipado(
            config_usado, pessoa, pool, X_pool, X_teste, verdadeiros, dados_alvo,
            treino_alvo, checkpoint, padrao, param, sem_cada, personalizado,
            (int(escolha_e["camada"]), str(escolha_e["classificador"])), intervalos,
            rodadas)
        for rodada in (rodadas + list((configuracao_padrao or {}).get("rodadas") or [])
                       + list((centragem or {}).get("rodadas") or [])
                       + list((sem_antecipadas or {}).get("rodadas") or [])):
            reduzido = (rodada.get("personalizado_reduzido") or {}).get("sorteios") or []
            for r in (rodada["sorteios"] + reduzido
                      + ([rodada["completo"]] if rodada["completo"] else [])):
                if r["verdadeiros"] != list(verdadeiros) or r["n"] != len(verdadeiros):
                    raise ValueError("o igualado não avaliou as mesmas gravações de teste")
                if set(r["classes"]) - set(classes):
                    raise ValueError("o igualado produziu classes fora da régua comum: "
                                     "{}".format(sorted(set(r["classes"]) - set(classes))))
        return {"K": param["K"], "semente_base": param["semente"],
                "contagem": param["contagem"], "faltante": param["faltante"],
                "minimo_por_celula": param["minimo_por_celula"],
                "configuracao_do_igualado": param["configuracao"],
                "configuracao_do_personalizado": (
                    {"camada": personalizado["camada"],
                     "classificador": personalizado["classificador"]}
                    if personalizado else None),
                "contagem_do_alvo": [{"frase": f, "sessao": s, "n": n}
                                     for (f, s), n in sorted(contagem.items())],
                "doadores_possiveis": list(outros),
                "rodadas": rodadas,
                # sensibilidade do campo 23, item 4: o igualado e o Personalizado reduzido na
                # configuração padrão, com os mesmos sorteios
                "configuracao_padrao": configuracao_padrao,
                # exploratória do campo 23, item 9: o igualado com as representações centradas
                # por falante, com os mesmos sorteios
                "centragem_por_falante": centragem,
                # sensibilidade do campo 23, item 7: sem as gravações de começo antecipado
                "sem_comeco_antecipado": sem_antecipadas}
    except EI.SemDoadorNaRodada as erro:
        # só o motivo registrado (campos 15, 20 e 22) deixa o igualado indisponível; qualquer
        # outro erro (programa, integridade, leitura) para a avaliação
        return {"indisponivel": "Entre-pessoas igualado não calculado para esta pessoa: "
                                "{}".format(erro),
                "motivo_registrado": EI.MOTIVO_REGISTRADO_SEM_DOADOR}


def _whisper_forcado_ligado(config):
    """`condicoes.whisper_forcado.ligado`, sem exigir as outras opções."""
    return bool((((config or {}).get("condicoes") or {}).get("whisper_forcado") or {})
                .get("ligado", False))


def _escolha_forcada_no_teste(config, config_usado, sinais_teste, verdadeiros, classes,
                              grupo_do_alvo, taxa, pontuador=None):
    """Desligado no config: devolve `None` e nada roda. Ligado: as três versões (soma, média por
    token, calibrada com silêncio) de `src.escolha_forcada_calibrada.avaliar_tres_versoes`, com
    as frases-alvo das mesmas classes do Personalizado e as grafias do config. O Whisper é o do
    Genérico do config da varredura (`criar_pontuador(config_usado)`), quando quem chama não
    passa um pontuador já aberto.
    """
    if not _whisper_forcado_ligado(config):
        return None
    from src.escolha_forcada import (
        FalhaDaEscolhaForcada, criar_pontuador_pytorch, opcoes_da_escolha_forcada,
    )
    from src.escolha_forcada_calibrada import (
        REFERENCIA_DE_SILENCIO, VERSOES, avaliar_tres_versoes, versao_toda_em_falha,
    )

    aberto_aqui = None
    try:
        opcoes = opcoes_da_escolha_forcada(config)
        frases = frases_alvo_para(config_usado, classes, grupo=grupo_do_alvo)
        if pontuador is None:
            pontuador = aberto_aqui = criar_pontuador_pytorch(config_usado)
        try:
            saida = avaliar_tres_versoes(sinais_teste, verdadeiros, frases, pontuador,
                                         taxa, grafias=opcoes["grafias"])
        except FalhaDaEscolhaForcada as erro:
            rotulos = [str(r) for r in verdadeiros]
            saida = {"versoes": {v: versao_toda_em_falha(rotulos, erro) for v in VERSOES},
                     "ordem_das_versoes": list(VERSOES), "verdadeiros": rotulos,
                     "grafias": list(opcoes["grafias"]),
                     "referencia_de_silencio": REFERENCIA_DE_SILENCIO,
                     "falha_em_todas": ("falha do programa em todas as gravações de "
                                        "teste: {}".format(erro))}
        # lida depois de pontuar: a ponte só declara ao subir
        saida["procedencia_do_pontuador"] = _procedencia_do_transcritor(pontuador)
        return saida
    except (KeyError, ValueError, RuntimeError, OSError) as erro:
        return {"indisponivel": "escolha forçada não calculada para esta pessoa: "
                                "{}: {}".format(type(erro).__name__, erro)}
    finally:
        fechar = getattr(aberto_aqui, "fechar", None)
        if fechar is not None:
            fechar()


# ----------------------------------------------------------------------------
CONDICOES_OFICIAIS = ("generico", "entre_pessoas", "personalizado")


def _identidades_da_populacao(config, participantes):
    """Foto verificável de toda entrada usada pelo lote, sem texto transcrito."""
    identidades = {}
    for pessoa in participantes:
        identidades[pessoa] = [
            {
                "arquivo": exemplo["caminho"].name,
                "sha256_audio": io_store.sha256_do_arquivo(exemplo["caminho"]),
                "sha256_sidecar": io_store.sha256_do_arquivo(
                    exemplo["caminho"].with_suffix(".json")
                ),
                "rotulo": exemplo["rotulo"],
                "conjunto": exemplo["conjunto"],
                "grupo": exemplo["grupo"],
                # a sessão entra porque o treino mínimo da frase é contado em cada sessão de
                # treino (`exportar_acertos`)
                "sessao": exemplo["sessao"],
            }
            for exemplo in io_store.listar_exemplos(config, pessoa)
        ]
    return identidades


def conferir_conjuntos_pelo_protocolo(config, entradas):
    """Cada gravação do lote oficial tem o conjunto que o protocolo dá à sessão dela.

    Pré-registro, campo 07: sessões 1 e 2 de treino, 3 e 4 de consistência, 5 e 6 de teste,
    lidas de `config["coleta"]["sessoes"]` (nenhuma tabela aqui). O divisor posicional
    `tres_vias` não entra no caminho oficial. A linha de comando oficial
    (`scripts/avaliar_estudo.py`) chama esta trava antes do lote; `avaliar_estudo_em_lote`
    sozinho continua aceitando bancos de engenharia, que os testes usam.
    """
    sessoes = ((config.get("coleta") or {}).get("sessoes") or [])
    protocolo = {int(s["numero"]): str(s["conjunto"]) for s in sessoes}
    if not protocolo:
        raise ValueError(
            "config['coleta']['sessoes'] está vazio: sem o conjunto de cada sessão "
            "(campo 07), o lote oficial não confere a divisão e não roda.")
    erradas = []
    for pessoa, itens in entradas.items():
        for item in itens:
            sessao = item.get("sessao")
            esperado = protocolo.get(int(sessao)) if sessao is not None else None
            if esperado is None or item.get("conjunto") != esperado:
                erradas.append((pessoa, item.get("arquivo"), sessao,
                                item.get("conjunto"), esperado))
    if erradas:
        raise ValueError(
            "{} gravação(ões) com conjunto fora do protocolo (campo 07: sessões 1 e 2 "
            "treino, 3 e 4 consistência, 5 e 6 teste); a primeira: {} {}, sessão {}, "
            "conjunto {!r}, esperado {!r}. O lote oficial não roda com uma divisão que "
            "não é a registrada.".format(len(erradas), *erradas[0]))


def _grupo_do_participante(pessoa, itens):
    """O grupo único de `pessoa`, com as mesmas recusas da iteração do lote."""
    grupos = {item["grupo"] for item in itens}
    if len(grupos) != 1:
        raise ValueError(
            "O participante {!r} não tem um grupo único nos sidecars: {}."
            .format(pessoa, sorted(grupos))
        )
    grupo = next(iter(grupos))
    if grupo == "engenharia":
        raise ValueError(
            "{!r} é voz de engenharia. O exportador oficial do estudo aceita "
            "somente os participantes do estudo."
            .format(pessoa)
        )
    return grupo


def recusar_audio_repetido(entradas):
    """Recusa o mesmo áudio (mesmo `sha256_audio`) em dois conjuntos ou em dois participantes.

    Vale para treino, teste e consistência, com motivo em PT-BR. O split é explícito e sem
    sobreposição: um arquivo copiado do treino para o teste daria ao Personalizado um acerto por
    memória, e um arquivo de uma pessoa no banco de outra contaminaria o Entre-pessoas.
    Repetição dentro do mesmo conjunto da mesma pessoa não é tratada aqui.
    """
    vistos = {}
    for pessoa in sorted(entradas):
        for item in entradas[pessoa]:
            chave = item["sha256_audio"]
            lugar = (pessoa, item["conjunto"], item["arquivo"])
            anterior = vistos.setdefault(chave, lugar)
            if anterior[:2] == lugar[:2]:
                continue
            if anterior[0] != pessoa:
                onde = "em dois participantes ({!r} e {!r})".format(
                    anterior[0], pessoa)
            else:
                onde = "em dois conjuntos de {!r} ({} e {})".format(
                    pessoa, anterior[1], item["conjunto"])
            raise ValueError(
                "O mesmo áudio (sha256 {}…) aparece {}: {} e {}. O split entre "
                "treino, teste e consistência não pode ter sobreposição, nem o "
                "banco de uma pessoa pode conter gravação de outra. Corrija o "
                "banco; nenhum resultado foi gerado.".format(
                    chave[:12], onde, anterior[2], item["arquivo"]))


def _arquivos_da_divisao(config, pessoa):
    """Nomes dos arquivos nas posições da divisão do modelo final, ou None sem modelo. As posições
    pulam as excluídas no treino, como em `_conferir_banco_pelos_sidecars`.
    """
    try:
        _, meta = io_store.carregar_classificador(config, pessoa)
    except (FileNotFoundError, ValueError):
        return None
    divisao = meta.get("divisao")
    if not isinstance(divisao, dict):
        return None
    excluidas_no_treino = set(meta.get("gravacoes_excluidas") or [])
    validos = [e["caminho"].name for e in io_store.listar_exemplos(config, pessoa)
               if e["caminho"].name not in excluidas_no_treino]
    return {validos[int(i)] for conjunto in ("treino", "teste", "consistencia")
            for i in divisao.get(conjunto, []) if 0 <= int(i) < len(validos)}


def _fluxo_de_gravacoes(config, pessoa, registro, usadas=None):
    """Recebidas → excluídas → analisadas, por sessão, conjunto e frase (pré-registro, campo 21).

    `usadas` troca a divisão do modelo pelos arquivos que o lote usou de quem não foi avaliado
    (o treino válido de um doador).
    """
    classe_na_leitura = {e["arquivo"]: e.get("classe")
                         for e in registro.get("gravacoes_excluidas", [])}
    na_divisao = _arquivos_da_divisao(config, pessoa) if usadas is None else set(usadas)
    celulas = {}

    def _celula(sessao, conjunto, rotulo):
        chave = (str(sessao), str(conjunto), str(rotulo))
        return celulas.setdefault(chave, {
            "sessao": sessao, "conjunto": conjunto, "rotulo": rotulo,
            "recebidas": 0, "excluidas_na_ingestao": 0,
            "excluidas_na_leitura": 0, "excluidas_na_leitura_classe_1": 0,
            "excluidas_na_leitura_classe_2": 0, "fora_da_divisao": 0, "analisadas": 0,
            "divisao_conhecida": na_divisao is not None})

    for exemplo in io_store.listar_exemplos(config, pessoa):
        c = _celula(exemplo["sessao"], exemplo["conjunto"], exemplo["rotulo"])
        c["recebidas"] += 1
        if exemplo["caminho"].name in classe_na_leitura:
            c["excluidas_na_leitura"] += 1
            # campo 21: o fluxo separa as classes; a reprovada na ingestão é da classe 1
            classe = classe_na_leitura[exemplo["caminho"].name]
            c["excluidas_na_leitura_classe_{}".format(2 if classe == 2 else 1)] += 1
        elif na_divisao is not None and exemplo["caminho"].name not in na_divisao:
            c["fora_da_divisao"] += 1
        else:
            c["analisadas"] += 1
    for item in registro.get("gravacoes_reprovadas_na_ingestao", []):
        c = _celula(item["sessao"], item["conjunto"], item["rotulo"])
        c["recebidas"] += 1
        c["excluidas_na_ingestao"] += 1
    return [celulas[k] for k in sorted(celulas)]


def _exclusoes_por_voz_de_outra_pessoa(registro):
    """Campo 21: o número de exclusões por voz de outra pessoa, relatado por participante."""
    from src.conferencia_humana import MOTIVO_DA_OUTRA_VOZ

    return sum(1 for e in registro.get("gravacoes_excluidas", [])
               if e.get("motivo") == MOTIVO_DA_OUTRA_VOZ)


def _conferir_condicoes_do_lote(config, pessoa, participantes, entradas,
                                transcritor=None, doadores=()):
    """Confere antes de anotar o que deixaria alguma condição indisponível.

    O lote exige as três condições no grupo com AFI (no típico, só o Personalizado e o Genérico,
    campo 23, item 10), então o que a régua comum só descobriria como "indisponível"
    depois de anotar (e o lote abortaria como parcial) é conferido antes: vencedora do Genérico
    e do Entre-pessoas na varredura, classificador da seleção no config da varredura, colega do
    mesmo grupo no lote, venv do WhisperX e texto de cada frase. Nada disso lê o teste.
    Assim uma varredura executada sem `.venv-whisperx` não anota a lista inteira, o que faria o
    retreino que corrige ser recusado. `doadores` são os participantes com AFI fora da lista que
    doam ao Entre-pessoas (campos 15 e 18); `entradas` traz os sidecars deles também.
    """
    _, meta = io_store.carregar_classificador(config, pessoa)
    varredura, config_usado, _ = _artefatos_da_varredura(meta)
    melhores = varredura.get("melhores") or {}
    grupo_do_alvo = next(iter({item["grupo"] for item in entradas[pessoa]}))
    classes_do_alvo = {str(c) for c in meta["classes"]}
    motivos = []
    if "generico" not in melhores:
        motivos.append("a varredura do treino não produziu uma avaliação válida "
                       "do Genérico (rodou sem o WhisperX?)")
    else:
        try:
            if transcritor is None:
                # só confere o venv; o modelo sobe na primeira transcrição
                criar_transcritor(config_usado)
            frases = frases_alvo_para(
                config_usado, sorted(str(c) for c in meta["classes"]),
                grupo=grupo_do_alvo)
        except (ValueError, RuntimeError, OSError) as erro:
            motivos.append("Genérico: {}".format(" ".join(str(erro).split())))
        else:
            # o Genérico casa contra todas as frases do config da varredura, e o resultado dele
            # sai com essas classes; frase a mais (ou que a pessoa não tem) seria
            # recusada por _validar_resultado_comum só depois de anotar.
            if set(frases) != classes_do_alvo:
                motivos.append(
                    "o config da varredura tem as frases {} e o modelo tem {}; "
                    "a régua comum exige o mesmo universo nas três "
                    "condições".format(sorted(frases), sorted(classes_do_alvo)))
    escolha_e = melhores.get("entre_pessoas")
    if grupo_do_alvo != "afi":
        pass  # campo 23, item 10: no grupo típico o lote exige só o Personalizado e o Genérico
    elif escolha_e is None:
        motivos.append("a varredura do treino não produziu vencedora para o "
                       "Entre-pessoas")
    else:
        try:
            nome = escolha_e["classificador"]
            if nome not in criar_classificadores(config_usado):
                motivos.append("o classificador selecionado {!r} do Entre-pessoas "
                               "não existe no config da varredura".format(nome))
        except (KeyError, ValueError) as erro:
            motivos.append("Entre-pessoas: {}".format(erro))
        populacao = list(participantes) + [d for d in doadores if d not in participantes]
        colegas = [p for p in populacao if p != pessoa
                   and {item["grupo"] for item in entradas[p]} == {grupo_do_alvo}]
        if not colegas:
            motivos.append("não há outra pessoa do grupo {!r} no lote nem entre os "
                           "doadores para treinar o Entre-pessoas".format(grupo_do_alvo))
        # o Entre-pessoas sai com as classes do treino dos colegas ∪ teste; frase de colega
        # que o alvo não tem também só seria recusada depois de anotar. Pelos sidecars (sem
        # abrir áudio), descontadas as excluídas do meta do colega.
        for colega in colegas:
            try:
                _, meta_colega = io_store.carregar_classificador(config, colega)
            except (FileNotFoundError, ValueError):
                if colega in participantes:
                    continue  # quem é avaliado e não tem modelo já foi recusado antes
                meta_colega = {}  # doador sem modelo: os sidecars, sem descontar nada
            excluidas = set(meta_colega.get("gravacoes_excluidas") or [])
            a_mais = sorted({str(item["rotulo"]) for item in entradas[colega]
                             if item["conjunto"] == "treino"
                             and item["arquivo"] not in excluidas}
                            - classes_do_alvo)
            if a_mais:
                motivos.append(
                    "o treino de {!r} tem as frases {}, que o modelo de {!r} "
                    "não tem; o Entre-pessoas sairia com outro universo de "
                    "classes".format(colega, a_mais, pessoa))
    if motivos:
        raise ValueError(
            "O lote oficial não foi avaliado nem anotado na trilha do teste: "
            "para {!r}, {}.".format(pessoa, "; ".join(motivos)))


def _conferir_modelos_do_lote(config, participantes, transcritor=None,
                              entradas=None, doadores=None, lista=None):
    """Confere o modelo de cada participante antes de anotar a trilha.

    O lote anota a lista inteira de uma vez, então o modelo de cada participante é conferido
    antes (como fazem as outras portas). Sem isso, um nome a mais na lista (pessoa ainda sem
    modelo) marcaria o teste dela como olhado e o primeiro treino dela passaria a ser recusado.
    `participantes` são os avaliados no teste; `lista` é a lista pedida (com quem saiu sem teste
    válido), que define a população da seleção.
    """
    lista = list(participantes) if lista is None else list(lista)
    sem_modelo = {}
    for pessoa in participantes:
        try:
            io_store.carregar_classificador(config, pessoa)
        except (FileNotFoundError, ValueError) as erro:
            sem_modelo[pessoa] = str(erro)
    if sem_modelo:
        raise ValueError(
            "O lote oficial não foi avaliado nem anotado na trilha do teste: {} "
            "sem modelo utilizável. Motivos: {}".format(sorted(sem_modelo), sem_modelo)
        )
    # as travas que não leem o teste, de cada participante, também antes de anotar (varredura,
    # população, lista, divisão, áudio/pooling, registro da ingestão)
    if doadores is None:
        doadores = io_store.doadores_do_grupo_com_afi(config)
    for pessoa in participantes:
        _conferir_antes_de_anotar(config, pessoa, participantes=lista,
                                  transcritor=transcritor, doadores=doadores)
    # o que faria a condição sair indisponível, também antes de anotar
    if entradas is None:
        entradas = _identidades_da_populacao(config, lista)
    fora_da_lista = [d for d in doadores if d not in lista]
    faltam = [p for p in list(lista) + fora_da_lista if p not in entradas]
    if faltam:
        entradas = {**entradas, **_identidades_da_populacao(config, faltam)}
    for pessoa in participantes:
        _conferir_condicoes_do_lote(config, pessoa, lista, entradas,
                                    transcritor, doadores=doadores)


MOTIVO_DO_DOADOR = "doou ao Entre-pessoas (campos 15 e 18)"
MOTIVO_SEM_TREINO_VALIDO = (
    "nenhuma gravação de treino válida: as sessões de treino não contam como feitas e não há "
    "modelo a avaliar (campo 20)")
MOTIVO_SEM_DECLARACAO = (
    "está no banco e não foi listado para esta avaliação; pelos campos 20 e 21 a exclusão "
    "só acontece na triagem, e a saída precisa de motivo declarado")


def _motivo_sem_teste_valido(config, pessoa):
    """Por que `pessoa` não tem gravação de teste válida, ou None se tem.

    Campo 20: entra no teste do grupo quem tem ao menos uma gravação de teste válida em cada
    uma das sessões 5 e 6. Lê os sidecars e a leitura das classes 1 e 2
    (`carregar_banco_de_sinais`); nenhum sistema classifica nada aqui.
    """
    from src.preprocess import AudioInvalido

    if not any(e["conjunto"] == "teste" for e in io_store.listar_exemplos(config, pessoa)):
        # a ingestão não põe no banco a gravação reprovada na classe 1 (nem a recusada pela
        # trava do receptor); o registro dela diz se houve teste gravado
        if any(item["conjunto"] == "teste"
               for item in _reprovadas_na_ingestao(config, pessoa)):
            return ("nenhuma gravação de teste válida: todas as gravações de teste recebidas "
                    "foram reprovadas na classe 1 na ingestão (campos 20 e 21)")
        return ("parou antes das sessões de teste: nenhuma gravação de teste no banco "
                "(campo 20)")
    try:
        conjuntos = io_store.carregar_banco_de_sinais(config, [pessoa])[pessoa]["conjuntos"]
    except AudioInvalido:
        conjuntos = []
    if "teste" not in conjuntos:
        return ("nenhuma gravação de teste válida: todas as gravações de teste foram "
                "excluídas nas classes 1 e 2 (campos 20 e 21)")
    return None


def _com_afi_fora_da_lista(config, lista, doadores):
    """Participantes com AFI com treino e teste válidos no banco que não estão na lista.

    Campos 20 e 21: entra no teste do grupo quem cumpre a elegibilidade, e só a triagem exclui.
    A execução é única, então a lista que deixa de fora um deles é erro de quem roda: o lote
    recusa antes de anotar. Quem parou antes do teste, ou perdeu todo o teste nas classes 1 e
    2, fica fora da lista e doa (`_motivo_sem_teste_valido`). `doadores` já são os `P###` com
    AFI com treino válido; sem treino válido as sessões de treino não contam como feitas e não
    há modelo a avaliar.
    """
    return [p for p in doadores
            if p not in lista and _motivo_sem_teste_valido(config, p) is None]


def _sem_teste_valido_na_lista(config, pessoa):
    """O motivo de um participante da lista sair da avaliação sem teste válido, ou None.

    Só sai quem tem modelo gravado sem nenhuma gravação de teste e o banco confirma o motivo;
    sem modelo, ou com o banco divergente do modelo, as travas de sempre recusam o lote.
    """
    try:
        _, meta = io_store.carregar_classificador(config, pessoa)
    except (FileNotFoundError, ValueError):
        return None
    divisao = meta.get("divisao")
    if not isinstance(divisao, dict) or divisao.get("teste"):
        return None
    return _motivo_sem_teste_valido(config, pessoa)


def _nao_avaliados(config, pessoas, motivos, doadores, entradas):
    """Relato de quem está no banco e não foi avaliado no teste.

    Campo 21: o fluxo de gravações (recebidas, excluídas por classe e analisadas) sai por
    participante, sessão e frase; campo 22: quem sai de uma análise é descrito com o motivo.
    Para essas pessoas, `analisadas` conta as gravações de treino válidas que doaram ao
    Entre-pessoas; as outras válidas contam em `fora_da_divisao`. Quem
    não entrou em parte nenhuma do lote (do grupo típico fora da lista, por exemplo) tem o grupo
    lido dos sidecars.
    """
    from src.preprocess import AudioInvalido

    saida = {}
    for pessoa in pessoas:
        if pessoa in entradas:
            grupos = {item["grupo"] for item in entradas[pessoa]}
        else:
            try:
                grupos = {io_store.grupo_do_participante(config, pessoa)}
            except (OSError, ValueError, KeyError):
                grupos = set()
        try:
            dados = io_store.carregar_banco_de_sinais(config, [pessoa])[pessoa]
        except AudioInvalido:
            dados = {"arquivos": [], "conjuntos": [], "gravacoes_excluidas": []}
        doou = pessoa in doadores
        usadas = {a for a, c in zip(dados["arquivos"], dados["conjuntos"])
                  if doou and c == "treino"}
        registro = {
            "grupo": next(iter(grupos)) if len(grupos) == 1 else None,
            "motivo": motivos[pessoa],
            "doou_ao_entre_pessoas": doou,
            "gravacoes_excluidas": list(dados["gravacoes_excluidas"]),
            "gravacoes_reprovadas_na_ingestao": _reprovadas_na_ingestao(config, pessoa),
        }
        registro["fluxo_de_gravacoes"] = _fluxo_de_gravacoes(config, pessoa, registro,
                                                             usadas=usadas)
        registro["exclusoes_por_voz_de_outra_pessoa"] = _exclusoes_por_voz_de_outra_pessoa(
            registro)
        saida[pessoa] = registro
    return saida


def avaliar_estudo_em_lote(
    config,
    participantes,
    fabrica_extrator=None,
    transcritor=None,
    pontuador_forcado=None,
    sistemas_do_whisper=None,
):
    """Avalia uma população explícita no teste comum sem escrever no disco.

    A lista não pode ser implícita, duplicada nem conter voz de engenharia. As três condições
    precisam existir para cada participante do grupo com AFI avaliado; a falta de uma interrompe
    o lote, e resultado parcial não recebe aparência de resultado oficial. Exceções com motivo:
    o Genérico em pane total do transcritor (campo 22), o Entre-pessoas no grupo típico (campo
    23, item 10, pede só o Personalizado e o Genérico) e o participante da lista sem nenhuma
    gravação de teste válida, que sai da avaliação com o motivo (campos 20 e 22) e segue como
    doador se tiver treino válido. Os doadores do Entre-pessoas e a população da regra do
    detector são a lista e todo participante com AFI com treino válido no banco
    (`io_store.doadores_do_grupo_com_afi`, campos 15 e 18); a frase sem treino ou sem teste não
    interrompe o lote (campos 17, 20, 21 e 22). A lista que deixa de fora um participante com AFI
    com treino e teste válidos é recusada antes de anotar (`_com_afi_fora_da_lista`).
    """
    lista = [str(p) for p in participantes]
    if not lista:
        raise ValueError(
            "Informe explicitamente ao menos um participante para o lote oficial."
        )
    if len(set(lista)) != len(lista):
        raise ValueError("A lista do lote oficial contém participante repetido.")
    aplicar_semente_global(config)

    entradas_da_lista = _identidades_da_populacao(config, lista)
    # o áudio repetido é recusado antes de avaliar qualquer condição, mas depois das travas de
    # grupo, que dizem o motivo mais básico (voz de engenharia, grupo ambíguo) primeiro.
    for pessoa in lista:
        _grupo_do_participante(pessoa, entradas_da_lista[pessoa])
    # campos 20 e 22: quem da lista não tem gravação de teste válida sai da avaliação com o
    # motivo, sem interromper o lote
    sem_teste = {}
    for pessoa in lista:
        motivo = _sem_teste_valido_na_lista(config, pessoa)
        if motivo is not None:
            sem_teste[pessoa] = motivo
    participantes = [p for p in lista if p not in sem_teste]
    if not participantes:
        raise ValueError(
            "Nenhum participante da lista tem gravação de teste válida; não há o que avaliar. "
            "Motivos: {}".format(sem_teste))
    entradas = {p: entradas_da_lista[p] for p in participantes}
    # campos 15 e 18: doam ao Entre-pessoas todos os
    # participantes com AFI com treino válido, inclusive quem não é avaliado (quem parou
    # antes do teste, por exemplo). Os sidecars deles entram nas travas de áudio repetido e de
    # banco congelado, e na identidade anotada na trilha.
    doadores = io_store.doadores_do_grupo_com_afi(config)
    omitidos = _com_afi_fora_da_lista(config, lista, doadores)
    if omitidos:
        raise ValueError(
            "A lista do lote oficial deixa de fora {} participante(s) do grupo com AFI com "
            "gravações de treino e de teste válidas no banco: {}. Pelos campos 20 e 21, só a "
            "triagem exclui; quem cumpre a elegibilidade entra na avaliação. Nada foi avaliado "
            "nem anotado na trilha do teste; inclua-os na lista e execute de novo."
            .format(len(omitidos), omitidos))
    fora_da_lista = sorted(set(d for d in doadores if d not in participantes) | set(sem_teste))
    entradas_dos_doadores = {
        p: (entradas_da_lista[p] if p in entradas_da_lista
            else _identidades_da_populacao(config, [p])[p])
        for p in fora_da_lista}
    recusar_audio_repetido({**entradas, **entradas_dos_doadores})
    registros = []

    from src import avaliacoes_do_teste

    _conferir_modelos_do_lote(config, participantes, transcritor,
                              {**entradas, **entradas_dos_doadores}, doadores, lista=lista)
    # a população do banco e o relato de quem não é avaliado são lidos antes de anotar: lidos só
    # no fim, uma pasta ilegível abortaria o lote depois de a vez de todos já estar na trilha, e
    # a execução seguinte contaria como segunda olhada.
    populacao_do_banco = _populacao_do_banco(config, participantes, sem_teste, doadores)
    nao_avaliados = _nao_avaliados(
        config, sorted(populacao_do_banco["fora_do_lote"]), populacao_do_banco["fora_do_lote"],
        doadores, entradas_dos_doadores)
    from src.preprocess import exigir_criterios_da_classe_1
    exigir_criterios_da_classe_1(config, "o lote oficial")
    anotacao = avaliacoes_do_teste.anotar(config, participantes,
                                          {**entradas, **entradas_dos_doadores},
                                          porta="lote")

    # Ordem do campo 22: as saídas do Whisper e a verificação de defeito de instalação vêm antes
    # de qualquer acerto. Defeito interrompe aqui, sem resultado (a consulta ao teste já está
    # anotada, como manda a trilha).
    fase, ordem_do_campo_22 = None, {"aplicada": False, "motivo": MOTIVO_SEM_A_ORDEM}
    if sistemas_do_whisper is not None:
        fase, ordem_do_campo_22 = _ordem_do_campo_22(config, participantes,
                                                     sistemas_do_whisper)

    for pessoa in participantes:
        grupo = next(iter({item["grupo"] for item in entradas[pessoa]}))
        comum = avaliar_condicoes_no_teste(
            config,
            pessoa,
            fabrica_extrator=fabrica_extrator,
            transcritor=transcritor,
            participantes=lista,
            ja_anotado=True,
            pontuador_forcado=pontuador_forcado,
            saidas_do_whisper=(None if fase is None else dict(
                fase["por_pessoa"][pessoa], silencio=fase["silencio"],
                versao_da_principal=fase["versao_da_principal"],
                outra_versao=fase["outra_versao"],
                procedencia=fase["procedencia"])),
            doadores=doadores,
            avaliados=participantes,
        )
        faltantes = [c for c in CONDICOES_OFICIAIS if c not in comum["resultados"]]
        # Ausências aceitas, com o motivo em `indisponiveis`: o Genérico de quem teve pane total
        # do transcritor (campo 22) e o Entre-pessoas fora do grupo com AFI (campo 23, item 10).
        aceitas = set()
        if comum.get("pane_do_transcritor"):
            aceitas.add("generico")
        if grupo != "afi":
            aceitas.add("entre_pessoas")
        if set(faltantes) - aceitas:
            motivos = {
                c: comum["indisponiveis"].get(c, "condição ausente sem motivo")
                for c in faltantes
            }
            raise ValueError(
                "O lote oficial não pode ser parcial: para {!r} faltam {}. "
                "Motivos: {}".format(pessoa, faltantes, motivos)
            )
        registro = {"participante": pessoa, "grupo": grupo, **comum}
        registro["fluxo_de_gravacoes"] = _fluxo_de_gravacoes(config, pessoa, registro)
        registro["exclusoes_por_voz_de_outra_pessoa"] = _exclusoes_por_voz_de_outra_pessoa(
            registro)
        registros.append(registro)

    if registros and all(r.get("pane_do_transcritor") for r in registros):
        raise RuntimeError(
            "O transcritor falhou em todas as gravações de teste de todos os "
            "participantes do lote. Isso aponta para defeito da instalação, não para "
            "a fala de alguém: nenhum resultado foi gravado. Corrija a instalação do "
            "transcritor e rode a avaliação de novo, registrando a correção. "
            "Motivo do primeiro: {}".format(
                registros[0]["indisponiveis"].get("generico", "")))
    entradas_ao_final = _identidades_da_populacao(config, participantes)
    doadores_ao_final = (_identidades_da_populacao(config, fora_da_lista)
                         if fora_da_lista else {})
    if entradas_ao_final != entradas or doadores_ao_final != entradas_dos_doadores:
        raise RuntimeError(
            "Os arquivos de entrada mudaram durante a avaliação oficial. "
            "Nenhum resultado foi gravado; congele o banco e execute novamente."
        )

    return {
        "esquema": "avaliacao_oficial",
        "participantes": participantes,
        "condicoes": list(CONDICOES_OFICIAIS),
        "entradas": entradas,
        "registros": registros,
        # a vez desta avaliação para cada participante, e o elo da trilha em
        # `store/integridade/avaliacoes_do_teste.jsonl`.
        "trilha_do_teste": {
            "vez_por_participante": anotacao["vez_por_participante"],
            "elo": anotacao["elo"],
        },
        "populacao_do_banco": populacao_do_banco,
        # campos 15 e 18: quem doou ao Entre-pessoas sem ser avaliado
        "doadores_fora_da_lista": sorted(d for d in fora_da_lista if d in doadores),
        # campos 21 e 22: quem está no banco e não foi avaliado no teste (doador, da lista sem
        # teste válido, fora da lista sem doar), com grupo, motivo, exclusões e fluxo
        "nao_avaliados": nao_avaliados,
        "ordem_do_campo_22": ordem_do_campo_22,
    }


MOTIVO_SEM_A_ORDEM = (
    "lote sem os executores do campo 22 (sistemas_do_whisper): as saídas do Whisper "
    "antes do acerto e a verificação de defeito de instalação não foram aplicadas; o "
    "Genérico rodou sem o detector, e os arquivos "
    "da outra versão do detector, do large-v3 e dos itens 15 a 18 não são gravados. "
    "Só a linha de comando oficial (scripts/avaliar_estudo.py) passa os executores")


def _ordem_do_campo_22(config, participantes, sistemas):
    """Monta o que a fase do campo 22 precisa e a executa (`src/saidas_do_whisper.py`).

    Devolve (fase, declaração). A fase fica só em memória (tem texto transcrito); a declaração
    vai ao lote. O Genérico da principal roda sem o detector, fixado no registro (campo 15).
    """
    from src import saidas_do_whisper as SW

    banco = io_store.carregar_banco_de_sinais(config, list(participantes))
    metas, configs_usados = {}, {}
    for pessoa in participantes:
        _, meta = io_store.carregar_classificador(config, pessoa)
        _, config_usado, _ = _artefatos_da_varredura(meta)
        metas[pessoa], configs_usados[pessoa] = meta, config_usado
    fase = SW.executar_saidas_brutas(config, participantes, banco, metas, configs_usados,
                                     sistemas)
    fase["procedencia"] = {nome: _procedencia_do_transcritor(executor)
                           for nome, executor in sistemas.items()}
    declaracao = SW.declaracao_da_fase(fase, participantes, fase["procedencia"])
    return fase, declaracao


def _populacao_do_banco(config, participantes, sem_teste=None, doadores=()):
    """Quem está no banco e não entrou no lote, com motivo.

    Sem isto, a população do veredito seria só a lista digitada, e um participante deixado de
    fora sumiria sem registro. Voz de engenharia (`ENG###`) não conta. O motivo de quem não tem
    gravação de teste válida é calculado (`_motivo_sem_teste_valido`); `sem_teste` traz o de
    quem estava na lista e saiu por isso; quem doou ao Entre-pessoas leva também essa marca.
    """
    sem_teste = sem_teste or {}
    no_banco = [p for p in io_store.listar_participantes(config)
                if not io_store._e_engenharia(p)]
    fora = {}
    for p in no_banco:
        if p in participantes:
            continue
        if p in sem_teste:
            motivo = "estava na lista e saiu da avaliação no teste: " + sem_teste[p]
        else:
            try:
                motivo = _motivo_sem_teste_valido(config, p)
                if (motivo is None and p not in doadores
                        and io_store.grupo_do_participante(config, p) == "afi"):
                    motivo = MOTIVO_SEM_TREINO_VALIDO
            except (OSError, ValueError, KeyError):
                motivo = None
            motivo = motivo or MOTIVO_SEM_DECLARACAO
        if p in doadores:
            motivo += "; " + MOTIVO_DO_DOADOR
        fora[p] = motivo
    return {"no_banco": no_banco, "fora_do_lote": fora}


# Chaves que não saem na pasta pública. `detalhe_protegido`: a mensagem de erro da ponte do
# WhisperX traz a cauda do log do processo, e não se garante que ela não tenha texto transcrito;
# vai só para a auditoria.
CHAVES_PROTEGIDAS = ("transcricoes", "detalhe_protegido", "similaridades", "rankings")
# chave protegida só dentro de um bloco: (bloco, chave). No Genérico, as `probabilidades` são as
# similaridades de texto (docstring de `evaluate.avaliar_transcricao`); nas outras condições são
# do classificador.
CHAVES_PROTEGIDAS_EM_BLOCO = (("wer", "por_gravacao"), ("generico", "probabilidades"))


def _sem_transcricoes(valor, _bloco=None):
    """Cópia JSON-compatível sem texto transcrito, nem dado por gravação que derive dele, em
    nenhuma profundidade.
    """
    if isinstance(valor, dict):
        return {
            chave: _sem_transcricoes(item, chave)
            for chave, item in valor.items()
            if chave not in CHAVES_PROTEGIDAS
            and (_bloco, chave) not in CHAVES_PROTEGIDAS_EM_BLOCO
        }
    if isinstance(valor, list):
        return [_sem_transcricoes(item, _bloco) for item in valor]
    return valor


def _auditoria_de_transcricoes(lote):
    """Extrai o dado pessoal da via genérica para armazenamento protegido."""
    auditoria = []
    for registro in lote["registros"]:
        if "generico" not in registro["resultados"]:
            continue  # Genérico indisponível para esta pessoa: não há transcrição
        generico = registro["resultados"]["generico"]
        textos = generico.get("transcricoes")
        if textos is None:
            raise ValueError(
                "O Genérico de {!r} não trouxe transcrições para a auditoria "
                "protegida.".format(registro["participante"])
            )
        arquivos = registro["arquivos_teste"]
        if len(textos) != len(arquivos):
            raise ValueError(
                "A auditoria do Genérico de {!r} tem {} transcrições para {} "
                "arquivos.".format(
                    registro["participante"], len(textos), len(arquivos)
                )
            )
        # o detalhe de cada falha do transcritor, por índice da gravação; o WER por gravação sai
        # do público e fica aqui.
        wers = (generico.get("wer") or {}).get("por_gravacao") or [None] * len(arquivos)
        falhas = {f["indice"]: f.get("detalhe_protegido")
                  for f in generico.get("falhas_do_transcritor") or []}
        auditoria.append(
            {
                "participante": registro["participante"],
                "grupo": registro["grupo"],
                "falhas_do_transcritor": [
                    {"arquivo": arquivos[i]["arquivo"], "detalhe": detalhe}
                    for i, detalhe in sorted(falhas.items())
                ],
                "gravacoes": [
                    {
                        "arquivo": arquivo["arquivo"],
                        "sha256": arquivo["sha256"],
                        "rotulo_verdadeiro": verdadeiro,
                        "transcricao": transcricao,
                        "frase_casada": predicao,
                        "similaridade": similaridade,
                        "ranking": ranking,
                        "wer": wer,
                    }
                    for arquivo, verdadeiro, transcricao, predicao, similaridade, ranking, wer
                    in zip(
                        arquivos,
                        generico["verdadeiros"],
                        textos,
                        generico["predicoes"],
                        generico["similaridades"],
                        generico["rankings"],
                        wers,
                    )
                ],
            }
        )
    return auditoria


def _linhas_csv(lote):
    """Uma linha por (participante, condição): o sistema registrado no campo 15, com a
    configuração escolhida no treino. A coluna `papel` é sempre `principal`.
    """
    for registro in lote["registros"]:
        resultados = registro["resultados"]
        classificadores = registro.get("classificador_por_condicao") or {}
        for condicao in CONDICOES_OFICIAIS:
            if condicao not in resultados:
                continue  # indisponível; o motivo sai em `indisponiveis` e na tabela
            resultado = resultados[condicao]
            yield {
                "participante": registro["participante"],
                "grupo": registro["grupo"],
                "condicao": condicao,
                "classificador": classificadores.get(condicao) or "n/d",
                "papel": "principal",
                "uar": resultado["uar"],
                "acuracia": resultado["acuracia"],
                "top3": resultado["top3"],
                # a taxa de empate sai na tabela oficial, junto de toda acurácia. É reporte: não
                # muda uar/acuracia/top3.
                "taxa_de_empate": resultado.get("taxa_de_empate"),
                "n": resultado["n"],
            }


def _linhas_contrastes_csv(lote):
    for registro in lote["registros"]:
        for contraste, delta in registro["contrastes_uar"].items():
            yield {
                "participante": registro["participante"],
                "grupo": registro["grupo"],
                "contraste": contraste,
                "delta_uar": delta,
            }


def _texto_tabela(lote):
    linhas = [
        "# Avaliação oficial",
        "",
        "| participante | grupo | condição | classificador | papel | UAR | "
        "acurácia | top-3 | empate | n |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for linha in _linhas_csv(lote):
        # "-" é "não medido" (resultado antigo, sem o campo), não zero.
        empate = ("-" if linha.get("taxa_de_empate") is None
                  else "{:.6f}".format(linha["taxa_de_empate"]))
        linhas.append(
            "| {participante} | {grupo} | {condicao} | {classificador} | {papel} | "
            "{uar:.6f} | {acuracia:.6f} | {top3:.6f} | {empate} | {n} |".format(
                empate=empate, **linha
            )
        )
    ausentes = [(r["participante"], c, r.get("indisponiveis", {}).get(c, ""))
                for r in lote["registros"] for c in CONDICOES_OFICIAIS
                if c not in r["resultados"]]
    if ausentes:
        linhas.extend(["", "## Condições indisponíveis", "",
                       "| participante | condição | motivo |", "|---|---|---|"])
        for participante, condicao, motivo in ausentes:
            linhas.append("| {} | {} | {} |".format(
                participante, condicao, " ".join(str(motivo).split())))
    linhas.extend(
        [
            "",
            "## Contrastes de UAR",
            "",
            "| participante | grupo | contraste | ΔUAR |",
            "|---|---|---|---:|",
        ]
    )
    for linha in _linhas_contrastes_csv(lote):
        linhas.append(
            "| {participante} | {grupo} | {contraste} | {delta_uar:+.6f} |"
            .format(**linha)
        )
    linhas.extend(
        [
            "",
            "## Falhas do transcritor e desempate do kNN",
            "",
            "| participante | condição | falhas do transcritor (erro) | "
            "empates de votos antes | depois do desempate |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for registro in lote["registros"]:
        for condicao in CONDICOES_OFICIAIS:
            if condicao not in registro["resultados"]:
                continue
            resultado = registro["resultados"][condicao]
            bloco = resultado.get("desempate_pelo_vizinho")
            falhas = resultado.get("n_falhas_do_transcritor")
            linhas.append("| {} | {} | {} | {} | {} |".format(
                registro["participante"], condicao,
                "não se aplica" if falhas is None else falhas,
                "não se aplica" if bloco is None else bloco["n_empates_de_votos"],
                "não se aplica" if bloco is None else bloco["n_residuais"],
            ))
    linhas.extend(
        [
            "",
            "> Coluna `empate`: fração de gravações em que o topo de probabilidade",
            "> não foi único. Com t frases empatadas no topo, a gravação vale 1/t se a",
            "> verdadeira está entre elas e 0 se não está. O empate de votos do kNN é",
            "> desempatado pelo vizinho mais próximo; a seção acima dá os empates de",
            "> votos antes e depois do desempate. No Genérico, o empate que resta é do",
            "> casamento de texto; transcrição vazia e falha do transcritor contam como erro.",
            ">",
            "> UAR é a métrica primária; acurácia é secundária. As três condições usam",
            "> o mesmo teste reservado por participante. Com kNN k=1, a coluna top-3",
            "> é idêntica ao top-1 por construção: só uma classe recebe probabilidade",
            "> não nula.",
            "",
        ]
    )
    return "\n".join(linhas)


def _gravar_sistema_do_aparelho(config, lote, pasta):
    """Grava a classe do sistema (iOS, Android, indeterminado) de cada gravação dos participantes
    do lote e devolve a declaração para o `avaliacao.json`.

    Serve às análises descritivas e de sensibilidade por sistema; não muda o `acertos.csv`. Se o
    banco não puder ser percorrido, o arquivo não sai e a declaração leva só o tipo do erro,
    para a análise dizer que não tem a marca em vez de supô-la.
    """
    pessoas = sorted({r["participante"] for r in lote.get("registros", [])})
    try:
        linhas = exportar_acertos.sistema_do_aparelho_por_gravacao(config, pessoas)
    except (KeyError, OSError, ValueError) as erro:
        return {"arquivo": None,
                "motivo": "sistema do aparelho não gerado ({})".format(
                    type(erro).__name__)}
    destino = exportar_acertos.gravar_sistema_do_aparelho_csv(linhas, pasta)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "origem": "identificação do navegador gravada com cada envio; "
                      "só a classe, sem o texto da identificação"}


def populacao_com_quem_parou(config, participantes):
    """O lote e todo participante `P###` do banco.

    O lote só avalia quem tem as três condições, e quem parou antes do teste não está na lista
    avaliada (doa ao Entre-pessoas, campos 15 e 18). Os arquivos descritivos da coleta (datas
    das sessões, fidelidade) precisam dessa pessoa, com as sessões que fez.
    """
    from src import io_store

    if not any(io_store.CODIGO_DE_PARTICIPANTE.match(p) for p in participantes):
        return sorted(set(participantes))
    do_banco = [p for p in io_store.listar_participantes(config)
                if io_store.CODIGO_DE_PARTICIPANTE.match(p)]
    return sorted(set(participantes) | set(do_banco))


def _gravar_registro_das_sessoes(config, lote, pasta):
    """Campos 11 e 16 (seção 10): duração, aparelho, cômodo, local, quem acompanha, mudanças e
    orientação técnica por participante e sessão, e fala cortada nas sessões 3 a 6 por
    participante, sessão e frase (`src/registro_das_sessoes.py`)."""
    from src import registro_das_sessoes as R

    pessoas = [r["participante"] for r in lote.get("registros", [])]
    try:
        a, b = R.gravar_csvs(config, pessoas, pasta)
    except (KeyError, OSError, ValueError) as erro:
        return {"arquivos": None,
                "motivo": "registro das sessões não gerado ({})".format(type(erro).__name__)}
    return {"arquivos": [a.name, b.name],
            "origem": ("carimbos de recebimento e condições em categorias do banco; registro "
                       "da ingestão do Drive; arquivos da pesquisadora em "
                       "<store>/registro_da_pesquisadora")}


def _gravar_medidas_da_pagina(config, lote, pasta):
    """Campo 16: grava as medidas da página por participante do lote
    (`src/medidas_da_pagina.py`) e devolve a declaração para o `avaliacao.json`."""
    from src import medidas_da_pagina

    pessoas = [r["participante"] for r in lote.get("registros", [])]
    try:
        linhas = medidas_da_pagina.medidas_por_participante(config, pessoas)
    except (KeyError, OSError, ValueError) as erro:
        return {"arquivo": None,
                "motivo": "medidas da página não geradas ({})".format(type(erro).__name__)}
    destino = medidas_da_pagina.gravar_csv(linhas, pasta)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "origem": ("contagem de tentativas e intervalo medido pela página, gravados com "
                       "cada gravação; ajuda além da frase-modelo respondida uma vez por "
                       "sessão")}


def _gravar_fidelidade_da_coleta(config, lote, pasta, frases_validas):
    """Grava tentativas, motivos das regravações e tomadas não guardadas por pessoa, sessão e frase
    dos participantes do lote e dos `P###` do banco que ficaram fora dele (quem parou antes do
    teste e quem ainda está coletando), e devolve a declaração para o `avaliacao.json`.
    """
    do_lote = {r["participante"] for r in lote.get("registros", [])}
    try:
        pessoas = populacao_com_quem_parou(config, do_lote)
        linhas = exportar_acertos.fidelidade_por_frase(config, pessoas)
    except (KeyError, OSError, ValueError) as erro:
        return {"arquivo": None,
                "motivo": "fidelidade da coleta não gerada ({})".format(
                    type(erro).__name__)}
    destino = exportar_acertos.gravar_fidelidade_csv(
        _frases_mascaradas(linhas, frases_validas), pasta)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "participantes": len(pessoas),
            "fora_do_lote": sorted(set(pessoas) - do_lote),
            "origem": ("contagem de tentativas e motivos técnicos gravados com cada "
                       "gravação e registros de tomada não guardada trazidos pela "
                       "ingestão do Drive; contagens acumuladas não são somadas"),
            "nao_cobre": ("troca de canal (o receptor recusa sem registrar, e a "
                          "página a conta como recusa do servidor); tomada gravada "
                          "e não enviada quando o contador do navegador se perde; "
                          "tentativas de uma posição que o receptor já guardou sem "
                          "a página saber, quando a página é recarregada antes do novo envio "
                          "(o contador fica sem leitor no navegador), "
                          "ou que não chega a ser enviada; "
                          "o motivo da regravação quando a página é recarregada no "
                          "meio do envio (aparece como regravação sem motivo técnico); "
                          "sequência das sessões e intervalo entre elas (as datas "
                          "estão em datas_das_sessoes.csv)")}


def _gravar_escolha_forcada(config, lote, pasta):
    """Ligado, o arquivo traz as três versões para toda gravação de teste de quem teve o
    comparador; quem ficou sem ele aparece em `indisponivel_para`, com o motivo.
    """
    from src.escolha_forcada_calibrada import (
        DESCRICAO_DA_CALIBRACAO, REFERENCIA_DE_SILENCIO, VERSOES,
    )

    if not _whisper_forcado_ligado(config):
        return {"arquivo": None,
                "motivo": "comparador desligado (condicoes.whisper_forcado.ligado: "
                          "false); a hipótese 1c fica não calculável"}
    linhas, indisponivel = exportar_acertos.linhas_da_escolha_forcada(lote)
    destino = exportar_acertos.gravar_escolha_forcada_csv(linhas, pasta)
    falhas = {}
    for linha in linhas:
        if linha["falha"] == "1":
            por_versao = falhas.setdefault(linha["pessoa"], {})
            por_versao[linha["versao"]] = por_versao.get(linha["versao"], 0) + 1
    return {"arquivo": destino.name, "linhas": len(linhas),
            "versoes": list(VERSOES),
            "calibracao": DESCRICAO_DA_CALIBRACAO,
            "referencia_de_silencio": REFERENCIA_DE_SILENCIO,
            "empate": ("crédito 1/t: com t frases empatadas na maior nota, vale "
                       "1/t se a verdadeira está entre elas e 0 se não está, como "
                       "nas três condições"),
            "falha": ("coluna falha = 1 na gravação em que o programa falhou naquela "
                      "nota, depois de uma nova tentativa; conta como erro (acerto 0) "
                      "e a análise tira da comparação quem falhou em todas (campo 22)"),
            "falhas_por_participante_e_versao": falhas,
            "indisponivel_para": indisponivel}


def _gravar_sistemas_por_gravacao(lote, pasta):
    """Grava os arquivos por gravação de teste da ordem do campo 22 e devolve a declaração: a outra
    versão do detector, o large-v3 e os itens 15 a 18.

    Lote sem a ordem aplicada (sem os executores): nada é gravado, e cada arquivo leva o motivo;
    a análise então diz "não executada".
    """
    ordem = lote.get("ordem_do_campo_22") or {"aplicada": False,
                                              "motivo": "lote sem a declaração da ordem"}
    declaracao = {k: v for k, v in ordem.items()}
    arquivos = {}
    for bloco, nome in exportar_acertos.ARQUIVOS_DOS_SISTEMAS_POR_GRAVACAO.items():
        if not ordem.get("aplicada"):
            arquivos[nome] = {"arquivo": None, "motivo": ordem.get("motivo")}
            continue
        linhas, indisponivel = exportar_acertos.linhas_de_sistema_por_gravacao(lote, bloco)
        destino = exportar_acertos.gravar_sistema_por_gravacao_csv(linhas, pasta, bloco)
        falhas = {}
        for linha in linhas:
            if linha["falha"] == "1":
                falhas[linha["pessoa"]] = falhas.get(linha["pessoa"], 0) + 1
        arquivos[nome] = {"arquivo": destino.name, "linhas": len(linhas),
                          "sha256": hashlib.sha256(destino.read_bytes()).hexdigest(),
                          "falhas_por_participante": falhas,
                          "indisponivel_para": indisponivel}
    declaracao["arquivos"] = arquivos
    return declaracao


def _gravar_selecao_por_participante(lote, pasta):
    """Grava o `selecao_por_participante.csv` (campo 15) e a declaração."""
    linhas, indisponivel = exportar_acertos.linhas_da_selecao_por_participante(lote)
    if not linhas:
        return {"arquivo": None, "indisponivel_para": indisponivel,
                "motivo": "nenhum participante com a UAR da escolha guardada pela varredura"}
    destino = exportar_acertos.gravar_selecao_por_participante_csv(linhas, pasta)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "origem": ("UAR que a varredura guardou para a vencedora do Personalizado "
                       "(previsões das rodadas entre as sessões de treino); tende a ser "
                       "otimista, porque é a maior entre as configurações"),
            "indisponivel_para": indisponivel}


def _gravar_marcas_por_gravacao(config, lote, pasta, marcas=None):
    """Grava o `marcas_por_gravacao.csv` (campo 23, item 6) e a declaração.

    `marcas` = {pessoa: {arquivo: {barulho, fala_cortada, incerta}}} já lidas; None lê do banco
    (`exportar_acertos.marcas_do_banco`). Sem alguma marca de alguma gravação de teste, nada é
    gravado, com o motivo.
    """
    motivo = ""
    if marcas is None:
        marcas, motivo = exportar_acertos.marcas_do_banco(config, lote)
    if marcas is None:
        return {"arquivo": None, "motivo": motivo}
    linhas = exportar_acertos.linhas_das_marcas_por_gravacao(lote, marcas)
    destino = exportar_acertos.gravar_marcas_por_gravacao_csv(linhas, pasta)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "barulho": "caixa da página marcada pela família; sem marca = não relatado",
            "fala_cortada_e_incerta": "marcas da escuta (descritivas; campo 21)"}


def _gravar_configuracao_padrao(lote, pasta):
    """Grava o `personalizado_configuracao_padrao.csv` e devolve a declaração."""
    linhas, indisponivel = exportar_acertos.linhas_da_configuracao_padrao(lote)
    if not linhas:
        return {"arquivo": None, "indisponivel_para": indisponivel,
                "motivo": "nenhum participante com a configuração padrão calculada"}
    destino = exportar_acertos.gravar_configuracao_padrao_csv(linhas, pasta)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "papel": "sensibilidade da configuração padrão para todos: não decide",
            "indisponivel_para": indisponivel}


def _gravar_personalizado_so_sessao_1(lote, pasta):
    """Grava o `personalizado_so_sessao_1.csv` e devolve a declaração."""
    linhas, indisponivel = exportar_acertos.linhas_do_personalizado_so_sessao_1(lote)
    if not linhas:
        return {"arquivo": None, "indisponivel_para": indisponivel,
                "motivo": "nenhum participante com o Personalizado só da sessão 1"}
    destino = exportar_acertos.gravar_personalizado_so_sessao_1_csv(linhas, pasta)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "papel": "exploratória, campo 23, item 11: não decide",
            "indisponivel_para": indisponivel}


def _resumo_do_igualado(bloco):
    """O bloco do igualado sem os acertos por sorteio nem as doadoras."""
    if not isinstance(bloco, dict) or "indisponivel" in bloco:
        return bloco

    def _media_por_sorteio(resultados):
        return [float(np.mean(r["acertos"])) if r["acertos"] else None
                for r in resultados]

    def _reduzido(r):
        p = r.get("personalizado_reduzido")
        if not p:
            return None
        return {"semente": p["semente"], "sorteios": len(p["sorteios"]),
                "acerto_medio_por_sorteio": _media_por_sorteio(p["sorteios"])}

    padrao = bloco.get("configuracao_padrao")
    if isinstance(padrao, dict) and "indisponivel" not in padrao:
        padrao = {"configuracao": padrao.get("configuracao"),
                  "rodadas": len(padrao.get("rodadas") or []),
                  "dados_em": [exportar_acertos.ARQUIVO_DO_IGUALADO_NA_CONFIGURACAO_PADRAO,
                               exportar_acertos.ARQUIVO_DOS_SORTEIOS_NA_CONFIGURACAO_PADRAO]}
    centr = bloco.get("centragem_por_falante")
    if isinstance(centr, dict) and "indisponivel" not in centr:
        centr = {"centragem": centr.get("centragem"),
                 "escolha_da_configuracao": centr.get("escolha_da_configuracao"),
                 "configuracoes": [r["configuracao"] for r in centr.get("rodadas") or []],
                 "rodadas": len(centr.get("rodadas") or []),
                 "dados_em": [exportar_acertos.ARQUIVO_DO_IGUALADO_CENTRADO,
                              exportar_acertos.ARQUIVO_DOS_SORTEIOS_DO_IGUALADO_CENTRADO]}
    sem_ant = bloco.get("sem_comeco_antecipado")
    if isinstance(sem_ant, dict) and "indisponivel" not in sem_ant:
        sem_ant = {"limiar_ms": sem_ant.get("limiar_ms"),
                   "gravacoes_tiradas": sem_ant.get("gravacoes_tiradas"),
                   "configuracoes": [r["configuracao"] for r in sem_ant.get("rodadas") or []],
                   "rodadas": len(sem_ant.get("rodadas") or []),
                   "dados_em": [exportar_acertos.ARQUIVO_DO_IGUALADO_SEM_COMECO_ANTECIPADO,
                                exportar_acertos.ARQUIVO_DOS_SORTEIOS_SEM_COMECO_ANTECIPADO]}
    return {k: v for k, v in bloco.items()
            if k not in ("rodadas", "configuracao_padrao", "centragem_por_falante",
                         "sem_comeco_antecipado")} | {
        "configuracao_padrao": padrao,
        "centragem_por_falante": centr,
        "sem_comeco_antecipado": sem_ant,
        "rodadas": [{"sem": r["sem"], "configuracao": r["configuracao"],
                     "origem_da_configuracao": r["origem_da_configuracao"],
                     "selecao_da_configuracao": r.get("selecao_da_configuracao", []),
                     "semente": r["semente"], "sorteios": len(r["sorteios"]),
                     # a distribuição dos K sorteios: o acerto médio de cada sorteio no teste do
                     # alvo
                     "acerto_medio_por_sorteio": _media_por_sorteio(r["sorteios"]),
                     "celulas_reduzidas": r.get("celulas_reduzidas", []),
                     "personalizado_reduzido": _reduzido(r),
                     "configuracao_do_completo": r.get("configuracao_do_completo")}
                    for r in bloco.get("rodadas", [])],
        "dados_em": [exportar_acertos.ARQUIVO_DO_ENTRE_PESSOAS_IGUALADO,
                     exportar_acertos.ARQUIVO_DOS_SORTEIOS_DO_IGUALADO]}


def _gravar_igualado_na_configuracao_padrao(lote, pasta):
    """Os dois CSV do igualado na configuração padrão (campo 23, item 4)."""
    if not any("entre_pessoas_igualado" in r for r in lote.get("registros", [])):
        return {"arquivo": None, "motivo": "nenhum registro traz o igualado"}
    linhas, sorteios, indisponivel = exportar_acertos.linhas_do_entre_pessoas_igualado(
        lote, configuracao_padrao=True)
    if not linhas:
        return {"arquivo": None, "indisponivel_para": indisponivel,
                "motivo": "nenhum participante com o igualado na configuração padrão"}
    destino, destino_s = exportar_acertos.gravar_entre_pessoas_igualado_csv(
        linhas, sorteios, pasta, configuracao_padrao=True)
    return {"arquivo": destino.name, "linhas": len(linhas),
            "auditoria_dos_sorteios": destino_s.name,
            "indisponivel_para": indisponivel,
            "papel": "sensibilidade do campo 23, item 4, na hipótese 1b: não decide"}


def _gravar_igualado_com_centragem(lote, pasta):
    """Os dois CSV do igualado com centragem por falante (campo 23, item 9)."""
    if not any("entre_pessoas_igualado" in r for r in lote.get("registros", [])):
        return {"arquivo": None, "motivo": "nenhum registro traz o igualado"}
    linhas, sorteios, indisponivel = exportar_acertos.linhas_do_entre_pessoas_igualado(
        lote, variante="centragem_por_falante")
    if not linhas:
        return {"arquivo": None, "indisponivel_para": indisponivel,
                "motivo": "nenhum participante com o igualado centrado"}
    destino, destino_s = exportar_acertos.gravar_entre_pessoas_igualado_csv(
        linhas, sorteios, pasta, variante="centragem_por_falante")
    return {"arquivo": destino.name, "linhas": len(linhas),
            "auditoria_dos_sorteios": destino_s.name,
            "indisponivel_para": indisponivel,
            "papel": "exploratória do campo 23, item 9: não decide"}


def _gravar_sem_comeco_antecipado(lote, pasta):
    """Campo 23, item 7: o `comeco_das_gravacoes.csv`, o
    `personalizado_sem_comeco_antecipado.csv` e os dois CSV do igualado refeito sem as gravações
    de começo antecipado; devolve a declaração para o `avaliacao.json`."""
    papel = ("sensibilidade do campo 23, item 7: sem as gravações, de treino e de teste, com "
             "começo real a menos de {:g} ms do fim da frase-modelo; gravação sem a medida "
             "fica e é contada à parte; não decide".format(LIMIAR_DO_COMECO_ANTECIPADO_MS))
    linhas, indisponivel = exportar_acertos.linhas_do_comeco_das_gravacoes(lote)
    if not linhas:
        return {"arquivo": None, "indisponivel_para": indisponivel, "papel": papel,
                "motivo": "nenhum participante com o começo das gravações lido"}
    saida = {"papel": papel, "limiar_ms": LIMIAR_DO_COMECO_ANTECIPADO_MS,
             "arquivo": exportar_acertos.gravar_comeco_das_gravacoes_csv(linhas, pasta).name,
             "linhas": len(linhas), "indisponivel_para": indisponivel}
    linhas_p, indisponivel_p = exportar_acertos.linhas_do_personalizado_sem_comeco_antecipado(
        lote)
    saida["personalizado"] = (
        {"arquivo": exportar_acertos.gravar_personalizado_sem_comeco_antecipado_csv(
            linhas_p, pasta).name, "linhas": len(linhas_p),
         "indisponivel_para": indisponivel_p} if linhas_p else
        {"arquivo": None, "indisponivel_para": indisponivel_p,
         "motivo": "nenhum participante com o Personalizado refeito"})
    if any("entre_pessoas_igualado" in r for r in lote.get("registros", [])):
        linhas_i, sorteios, indisponivel_i = exportar_acertos.linhas_do_entre_pessoas_igualado(
            lote, variante="sem_comeco_antecipado")
        if linhas_i:
            destino, destino_s = exportar_acertos.gravar_entre_pessoas_igualado_csv(
                linhas_i, sorteios, pasta, variante="sem_comeco_antecipado")
            saida["igualado"] = {"arquivo": destino.name, "linhas": len(linhas_i),
                                 "auditoria_dos_sorteios": destino_s.name,
                                 "indisponivel_para": indisponivel_i}
        else:
            saida["igualado"] = {"arquivo": None, "indisponivel_para": indisponivel_i,
                                 "motivo": "nenhum participante com o igualado refeito"}
    else:
        saida["igualado"] = {"arquivo": None, "motivo": "nenhum registro traz o igualado"}
    return saida


def _gravar_entre_pessoas_igualado(lote, pasta):
    """Grava os dois CSV do igualado e devolve a declaração para os metadados."""
    if not any("entre_pessoas_igualado" in r for r in lote.get("registros", [])):
        return {"arquivo": None,
                "motivo": "nenhum registro do lote traz o Entre-pessoas igualado; a "
                          "H1b fica sem veredito"}
    linhas, sorteios, indisponivel = exportar_acertos.linhas_do_entre_pessoas_igualado(lote)
    destino, destino_s = exportar_acertos.gravar_entre_pessoas_igualado_csv(
        linhas, sorteios, pasta)
    # sha256 dos dois CSV e a versão do NumPy: a análise confere que leu os arquivos desta
    # avaliação, e os sorteios dependem do fluxo do `Generator.choice`, que o NumPy não garante
    # entre versões (NEP 19).
    return {"arquivo": destino.name, "linhas": len(linhas),
            "sha256": hashlib.sha256(destino.read_bytes()).hexdigest(),
            "auditoria_dos_sorteios": destino_s.name,
            "sha256_dos_sorteios": hashlib.sha256(destino_s.read_bytes()).hexdigest(),
            "versao_do_numpy": np.__version__,
            "indisponivel_para": indisponivel,
            "regra": ("mesma quantidade de gravações de treino, por frase e por sessão, "
                      "que o Personalizado do alvo, sorteada dos outros participantes do "
                      "grupo, só gravações únicas, sem reposição; K sorteios com semente "
                      "registrada; rodadas do jackknife sem cada outro participante, com "
                      "a mesma regra; numa célula em que os outros têm menos gravações, "
                      "a mesma quantidade sai dos dois braços (o Personalizado da "
                      "comparação é reduzido, sorteado das gravações dele, e vai como "
                      "versão 'personalizado_reduzido'); não há mínimo por célula, e "
                      "nenhuma frase sai da 1b por falta de doadores (campo 22)")}


def _gravar_entradas_da_h2(entradas, pasta, frases_validas):
    """Grava os arquivos por célula da hipótese 2 e devolve a declaração."""
    from src import entradas_da_h2 as eh2

    if entradas is None:
        return {"arquivos": {}, "motivo": "entradas da hipótese 2 não fornecidas",
                "nao_gravados": {m: eh2.MOTIVO_DO_MARCO_DE_VOZ
                                 for m in eh2.CHAVES_NAO_GRAVADAS}}
    linhas, declaracao = entradas
    gravados = eh2.gravar_entradas_da_h2(
        linhas, pasta, exportar_acertos._gravar_csv,
        mascarar=lambda ls: _frases_mascaradas(ls, frases_validas))
    return {"arquivos": gravados,
            "blocos_sem_indice": _frases_mascaradas(
                declaracao.get("blocos_sem_indice") or [], frases_validas),
            "pessoas_fora": declaracao.get("pessoas_fora") or {},
            "nao_gravados": declaracao.get("nao_gravados") or {}}


def gravar_avaliacao_oficial(config, lote, metadados=None, sti=None,
                             sti_ausente=None, variacao=None,
                             variacao_ausente=None, datas_das_sessoes=None,
                             inteligibilidade_no_treino=None, marcas_por_gravacao=None,
                             entradas_da_h2=None):
    """Grava JSON, CSV, tabela e figuras do lote; transcrição fica no store.

    `entradas_da_h2` é o par `(linhas, declaracao)` de `src.entradas_da_h2.entradas_do_banco`:
    os arquivos por célula que a hipótese 2 lê (covariáveis do campo 18, repetições do bloco).
    `None`: os arquivos não saem, e o `avaliacao.json` declara por quê; a análise relata essas
    sensibilidades como não executadas.
    """
    if lote.get("esquema") != "avaliacao_oficial":
        raise ValueError("Lote incompatível com a saída oficial.")
    auditoria = _auditoria_de_transcricoes(lote)
    publico = _rotulos_livres_mascarados(config, _sem_transcricoes(lote))

    base_resultados = Path(config["caminhos"]["resultados"])
    if not base_resultados.is_absolute():
        from src.config import RAIZ_PROJETO

        base_resultados = RAIZ_PROJETO / base_resultados
    base_resultados.mkdir(parents=True, exist_ok=True)
    base_protegida = io_store.pasta_store(config) / "transcricoes"
    base_protegida.mkdir(parents=True, exist_ok=True)

    instante = datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_UTC")
    nome = instante + "_avaliacao_oficial"
    destino = base_resultados / nome
    contador = 1
    # a auditoria protegida é conferida pelo nome do candidato: com `nome` fixo, uma auditoria
    # do mesmo segundo UTC já existente deixaria o laço sem fim, depois de anotar.
    while destino.exists() or (base_protegida / (destino.name + ".json")).exists():
        destino = base_resultados / "{}_{}".format(nome, contador)
        contador += 1
    nome = destino.name
    destino_auditoria = base_protegida / (nome + ".json")

    pasta_tmp = Path(tempfile.mkdtemp(prefix=".afi-avaliacao-", dir=base_resultados))
    arquivo_auditoria_tmp = base_protegida / ("." + nome + ".tmp")
    auditoria_publicada = False
    try:
        evaluate.gravar_config_usado(config, pasta_tmp)
        metadados_oficiais = {
            **(metadados or {}),
            "gerado_em_utc": datetime.now(timezone.utc).isoformat(),
            "auditoria_protegida": "AFI_DADOS/store/transcricoes/{}".format(
                destino_auditoria.name
            ),
        }
        destino_acertos = exportar_acertos.gravar_acertos_csv(lote, sti or {}, pasta_tmp)
        metadados_oficiais["acertos_csv"] = exportar_acertos.declaracao_do_sti(
            lote, sti, sti_ausente)
        # a análise pré-registrada confere que o acertos.csv que ela lê é este (campos 18 e 22)
        metadados_oficiais["acertos_csv"]["sha256"] = hashlib.sha256(
            Path(destino_acertos).read_bytes()).hexdigest()
        # a coluna `frase` dos CSV das medidas de consistência leva a mesma máscara de
        # `_rotulos_livres_mascarados` (rótulo livre de P### não sai cru)
        frases_validas = _frases_validas_por_pessoa(config, publico)
        # contagem de treino válido por frase e sessão
        exportar_acertos._gravar_csv(
            _frases_mascaradas(exportar_acertos.linhas_do_treino_por_sessao(lote),
                               frases_validas),
            exportar_acertos.COLUNAS_DO_TREINO_POR_SESSAO, pasta_tmp,
            "treino_por_sessao.csv")
        if variacao is not None:
            exportar_acertos.gravar_variacao_csv(
                variacao, sti, pasta_tmp,
                mascarar=lambda linhas: _frases_mascaradas(linhas, frases_validas))
        metadados_oficiais["variacao_de_duracao_e_intensidade"] = exportar_acertos.declaracao_da_variacao(
            lote, variacao, variacao_ausente)
        # as datas das sessões, para a análise contar as abertas no mesmo dia da anterior. Sem
        # elas, a análise diz que não sabe.
        if datas_das_sessoes is not None:
            exportar_acertos.gravar_datas_das_sessoes_csv(datas_das_sessoes, pasta_tmp)
        metadados_oficiais["datas_das_sessoes"] = (
            {"arquivo": "datas_das_sessoes.csv", "linhas": len(datas_das_sessoes)}
            if datas_das_sessoes is not None else
            {"arquivo": None, "motivo": "datas das sessões não fornecidas"})
        metadados_oficiais["entradas_da_h2"] = _gravar_entradas_da_h2(
            entradas_da_h2, pasta_tmp, frases_validas)
        # a taxa de erro do Genérico no treino das sessões 1 e 2 (análise exploratória
        # inteligibilidade × ganho); só contagens e a média, sem texto transcrito. O sha256 do
        # CSV deixa a análise conferir que o arquivo que ela lê é o que esta avaliação gravou.
        if isinstance(inteligibilidade_no_treino, list):
            from src.inteligibilidade import gravar_inteligibilidade_csv
            destino_i = gravar_inteligibilidade_csv(inteligibilidade_no_treino,
                                                    pasta_tmp)
            metadados_oficiais["inteligibilidade_no_treino"] = {
                "arquivo": destino_i.name,
                "linhas": len(inteligibilidade_no_treino),
                "sha256": hashlib.sha256(destino_i.read_bytes()).hexdigest(),
                "origem": "treino das sessões 1 e 2; nenhuma gravação de teste"}
        else:
            metadados_oficiais["inteligibilidade_no_treino"] = {
                "arquivo": None,
                "motivo": (inteligibilidade_no_treino
                           if isinstance(inteligibilidade_no_treino, str)
                           else "inteligibilidade no treino não fornecida")}
        metadados_oficiais["sistema_do_aparelho"] = _gravar_sistema_do_aparelho(
            config, lote, pasta_tmp)
        metadados_oficiais["fidelidade_da_coleta"] = _gravar_fidelidade_da_coleta(
            config, lote, pasta_tmp, frases_validas)
        metadados_oficiais["medidas_da_pagina"] = _gravar_medidas_da_pagina(
            config, lote, pasta_tmp)
        metadados_oficiais["registro_das_sessoes"] = _gravar_registro_das_sessoes(
            config, lote, pasta_tmp)
        metadados_oficiais["escolha_forcada"] = _gravar_escolha_forcada(
            config, lote, pasta_tmp)
        metadados_oficiais["ordem_do_campo_22"] = _gravar_sistemas_por_gravacao(
            lote, pasta_tmp)
        metadados_oficiais["selecao_por_participante"] = _gravar_selecao_por_participante(
            lote, pasta_tmp)
        metadados_oficiais["marcas_por_gravacao"] = _gravar_marcas_por_gravacao(
            config, lote, pasta_tmp, marcas_por_gravacao)
        metadados_oficiais["configuracao_padrao_para_todos"] = \
            _gravar_configuracao_padrao(lote, pasta_tmp)
        metadados_oficiais["personalizado_so_sessao_1"] = \
            _gravar_personalizado_so_sessao_1(lote, pasta_tmp)
        metadados_oficiais["entre_pessoas_igualado"] = _gravar_entre_pessoas_igualado(
            lote, pasta_tmp)
        metadados_oficiais["igualado_na_configuracao_padrao"] = \
            _gravar_igualado_na_configuracao_padrao(lote, pasta_tmp)
        metadados_oficiais["igualado_com_centragem_por_falante"] = \
            _gravar_igualado_com_centragem(lote, pasta_tmp)
        metadados_oficiais["sem_comeco_antecipado"] = _gravar_sem_comeco_antecipado(
            lote, pasta_tmp)
        # No avaliacao.json o igualado sai resumido: os acertos de cada sorteio e as doadoras
        # estão nos dois CSV (a análise lê o primeiro).
        for registro in publico.get("registros", []):
            if "entre_pessoas_igualado" in registro:
                registro["entre_pessoas_igualado"] = _resumo_do_igualado(
                    registro["entre_pessoas_igualado"])
        documento = {**publico, "metadados": metadados_oficiais}
        (pasta_tmp / "avaliacao.json").write_text(
            json.dumps(documento, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        with open(pasta_tmp / "metricas.csv", "w", encoding="utf-8", newline="") as arq:
            # `taxa_de_empate`: a taxa é publicada junto de toda acurácia. Coluna de reporte.
            campos = ["participante", "grupo", "condicao", "classificador", "papel",
                      "uar", "acuracia", "top3", "taxa_de_empate", "n"]
            escritor = csv.DictWriter(arq, fieldnames=campos)
            escritor.writeheader()
            escritor.writerows(_linhas_csv(lote))
        with open(pasta_tmp / "contrastes.csv", "w", encoding="utf-8", newline="") as arq:
            campos = ["participante", "grupo", "contraste", "delta_uar"]
            escritor = csv.DictWriter(arq, fieldnames=campos)
            escritor.writeheader()
            escritor.writerows(_linhas_contrastes_csv(lote))
        (pasta_tmp / "tabela_resumo.md").write_text(
            _texto_tabela(lote), encoding="utf-8"
        )
        for registro in lote["registros"]:
            for condicao in CONDICOES_OFICIAIS:
                if condicao not in registro["resultados"]:
                    continue
                resultado = registro["resultados"][condicao]
                evaluate.figura_matriz_confusao(
                    resultado["matriz_confusao"],
                    resultado["classes"],
                    pasta_tmp / "matriz_{}_{}.png".format(
                        registro["participante"], condicao
                    ),
                )

        arquivo_auditoria_tmp.write_text(
            json.dumps(
                {
                    "pasta_de_resultados": str(destino),
                    "participantes": auditoria,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        os.chmod(arquivo_auditoria_tmp, 0o600)
        os.replace(arquivo_auditoria_tmp, destino_auditoria)
        auditoria_publicada = True
        os.replace(pasta_tmp, destino)
    except Exception:
        if arquivo_auditoria_tmp.exists():
            arquivo_auditoria_tmp.unlink()
        if auditoria_publicada and destino_auditoria.exists():
            destino_auditoria.unlink()
        if pasta_tmp.exists():
            shutil.rmtree(pasta_tmp)
        raise

    return {"resultados": destino, "auditoria_protegida": destino_auditoria}
