"""Retirada de um participante (campo 22): apaga as gravações dele, as medidas derivadas e os
sistemas treinados com elas.

A retirada alcança: a pasta de gravações do participante (áudio e sidecar); o modelo dele e o
de todo participante cujo Entre-pessoas foi treinado com as gravações dele; o cache de
representações, inteiro, porque é endereçado pelo conteúdo do sinal e não pelo participante;
e as medidas derivadas, que são todo arquivo do store e de `results/` que nomeia o código
(`medidas_derivadas`). A ordem é modelos, cache, medidas derivadas e gravações por último: se
a operação falhar no meio, as gravações ainda existem e a retirada é refeita.

Medida derivada no store: arquivo ou pasta cujo caminho nomeia o código é apagado inteiro
(`escuta/<código>/`, `integridade/<código>.jsonl`); num `.jsonl` compartilhado saem as linhas
que nomeiam o código (registro de exclusões na leitura), e o mesmo nos CSV compartilhados do
registro da pesquisadora (`registro_da_pesquisadora/`) e em qualquer CSV do store com outros
participantes (`_csv_compartilhado`); na auditoria protegida das
transcrições sai o participante; outro arquivo que nomeia o código é apagado. Em `results/`,
cada pasta ou arquivo de primeiro nível que nomeia o código é apagado inteiro: as tabelas e
agregados de uma avaliação não se separam por participante. O módulo não retreina nem refaz a
avaliação. Pelo campo 22, antes da execução única o participante sai de todas as análises,
também como doador: os modelos invalidados são retreinados e a avaliação oficial roda sem ele;
depois dela, o resultado publicado não é refeito, e o relato diz só que houve uma retirada.

A retirada não guarda motivo: o campo 22 diz "without justification". O módulo cuida só do
banco local e de `results/`; o Drive (com a lixeira), a cópia baixada e as propriedades do Apps
Script ficam com o procedimento manual de `docs/data_policy.md`, que a saída do script lembra.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from src import io_store, registro_das_sessoes
from src.config import RAIZ_PROJETO


class RetiradaRecusada(ValueError):
    """A retirada não pôde ser executada inteira, e por isso não começou."""


def _pasta_originais(config, pessoa):
    return io_store.pasta_exemplos(config, pessoa) / pessoa


def _pasta_cache(config):
    return io_store.pasta_store(config) / "embeddings"


def _pasta_registro(config):
    return io_store.pasta_store(config) / "retiradas"


def _pasta_resultados(config):
    base = Path(config["caminhos"]["resultados"])
    return base if base.is_absolute() else RAIZ_PROJETO / base


# pastas do store que a retirada trata por conta própria (modelos e cache) ou que guardam o
# registro da retirada, que nomeia o participante por função
_FORA_DA_VARREDURA = ("modelos", "embeddings", "retiradas")


def _padrao_do_codigo(pessoa):
    """O código como palavra: P001 casa em "P001_s5_f00_0" e em "P001/", não em "P0011"."""
    return re.compile(rb"(?<![A-Za-z0-9])" + re.escape(pessoa.encode("utf-8")) + rb"(?![0-9])")


def _nomeia(padrao, caminho):
    try:
        return bool(padrao.search(caminho.read_bytes()))
    except OSError:
        return True  # ilegível não prova que não nomeia


def _primeiro_trecho_que_nomeia(padrao, base, caminho):
    """O prefixo de `caminho` (relativo a `base`) até a primeira parte que nomeia o código."""
    partes = caminho.relative_to(base).parts
    for i, parte in enumerate(partes):
        if padrao.search(parte.encode("utf-8")):
            return base.joinpath(*partes[:i + 1])
    return None


def _arquivos(base, pular=()):
    if not base.is_dir():
        return []
    return sorted(a for a in base.rglob("*") if a.is_file()
                  and a.relative_to(base).parts[0] not in pular)


def medidas_derivadas(config, pessoa):
    """O que, fora das gravações, dos modelos e do cache, nomeia `pessoa` no store e em
    `results/`, com o que a retirada faz em cada um.

    Devolve lista de pares `(acao, caminho)`, com `acao` em "apagar", "tirar as linhas" (um
    `.jsonl` compartilhado) e "tirar o participante" (a auditoria protegida das transcrições,
    lista `participantes`).
    """
    padrao = _padrao_do_codigo(pessoa)
    itens, vistos = [], set()
    store = io_store.pasta_store(config)
    for arquivo in _arquivos(store, _FORA_DA_VARREDURA):
        alvo = _primeiro_trecho_que_nomeia(padrao, store, arquivo)
        if alvo is not None:
            if alvo not in vistos:
                vistos.add(alvo)
                itens.append(("apagar", alvo))
            continue
        if not _nomeia(padrao, arquivo):
            continue
        if (arquivo.suffix == ".jsonl" or _registro_da_pesquisadora(store, arquivo)
                or _csv_compartilhado(padrao, arquivo)):
            itens.append(("tirar as linhas", arquivo))
        elif arquivo.suffix == ".json" and _lista_de_participantes(arquivo) is not None:
            itens.append(("tirar o participante", arquivo))
        else:
            itens.append(("apagar", arquivo))
    resultados = _pasta_resultados(config)
    for arquivo in _arquivos(resultados):
        primeiro = resultados / arquivo.relative_to(resultados).parts[0]
        if primeiro in vistos:
            continue
        if padrao.search(str(arquivo.relative_to(resultados)).encode("utf-8")) or \
                _nomeia(padrao, arquivo):
            vistos.add(primeiro)
            itens.append(("apagar", primeiro))
    return itens


def _registro_da_pesquisadora(store, arquivo):
    """Um CSV compartilhado de `<store>/registro_da_pesquisadora/` (local e acompanhante,
    orientação técnica; `src/registro_das_sessoes.py`): uma linha por participante e sessão,
    com os outros participantes no mesmo arquivo."""
    partes = arquivo.relative_to(store).parts
    return (arquivo.suffix == ".csv" and len(partes) == 2
            and partes[0] == registro_das_sessoes.PASTA_DA_PESQUISADORA)


def _csv_compartilhado(padrao, arquivo):
    """Um CSV do store com outros participantes (por exemplo `ics.csv` ou
    `servico_por_participante.csv` fora de `registro_da_pesquisadora/`): o cabeçalho não nomeia o
    código e alguma linha de dado também não. Dele saem só as linhas do código."""
    if arquivo.suffix != ".csv":
        return False
    try:
        linhas = arquivo.read_bytes().splitlines()
    except OSError:
        return False
    return (len(linhas) > 1 and not padrao.search(linhas[0])
            and any(not padrao.search(linha) for linha in linhas[1:] if linha.strip()))


def _lista_de_participantes(arquivo):
    try:
        dados = json.loads(arquivo.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(dados, dict) and isinstance(dados.get("participantes"), list):
        return dados
    return None


def _gravar_no_lugar(caminho, texto):
    """Troca o conteúdo de `caminho` de uma vez, com permissão 0600 (dado de guarda)."""
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=caminho.parent, delete=False, suffix=".tmp"
    ) as arquivo:
        arquivo.write(texto)
        temporario = Path(arquivo.name)
    os.chmod(temporario, 0o600)
    os.replace(temporario, caminho)


def _apagar_medida(padrao, acao, caminho):
    if acao == "tirar as linhas":
        linhas = caminho.read_text(encoding="utf-8").splitlines(keepends=True)
        _gravar_no_lugar(caminho, "".join(
            linha for linha in linhas if not padrao.search(linha.encode("utf-8"))))
        return
    if acao == "tirar o participante":
        dados = _lista_de_participantes(caminho)
        dados["participantes"] = [
            p for p in dados["participantes"]
            if not padrao.search(json.dumps(p, ensure_ascii=False).encode("utf-8"))]
        texto = json.dumps(dados, ensure_ascii=False, indent=2) + "\n"
        if not padrao.search(texto.encode("utf-8")):
            _gravar_no_lugar(caminho, texto)
            return
        # o código ainda aparece fora da lista: o arquivo sai inteiro
    if caminho.is_dir():
        _apagar(caminho)
    elif caminho.exists():
        caminho.unlink()


def pessoas_com_modelo(config):
    """Participantes que têm modelo persistido, pela pasta de modelos."""
    base = io_store.pasta_store(config) / "modelos"
    if not base.is_dir():
        return []
    return sorted(p.name for p in base.iterdir() if p.is_dir())


def modelos_contaminados(config, pessoa):
    """Modelos de outras pessoas cuja varredura usou `pessoa`.

    É a metade não óbvia da retirada. Lê `participantes_da_varredura` do meta, que o `pipeline`
    grava em toda persistência.
    """
    afetados = []
    for outra in pessoas_com_modelo(config):
        if outra == pessoa:
            continue
        try:
            _, meta = io_store.carregar_classificador(config, outra)
        except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
            # ilegível também não prova inocência
            afetados.append((outra, "o meta do modelo não pôde ser lido"))
            continue
        populacao = meta.get("participantes_da_varredura")
        if not isinstance(populacao, list):
            afetados.append(
                (outra, "o modelo não registra participantes_da_varredura")
            )
        elif pessoa in populacao:
            afetados.append((outra, "a varredura usou {!r}".format(pessoa)))
    return afetados


def planejar_retirada(config, pessoa):
    """O que a retirada vai fazer, sem fazer nada. Serve para confirmar antes.

    Devolve dicionário com `originais`, `modelo_proprio`, `modelos_contaminados`, `cache`,
    `gravacoes` e `medidas_derivadas`.
    """
    io_store.validar_nome_de_pessoa(pessoa)
    originais = _pasta_originais(config, pessoa)
    gravacoes = 0
    if originais.is_dir():
        gravacoes = len(list(originais.glob("exemplo_*.wav")))
    cache = _pasta_cache(config)
    modelo = io_store.pasta_store(config) / "modelos" / pessoa
    return {
        "pessoa": pessoa,
        "originais": originais if originais.is_dir() else None,
        "gravacoes": gravacoes,
        "modelo_proprio": modelo if modelo.is_dir() else None,
        "modelos_contaminados": modelos_contaminados(config, pessoa),
        "cache": cache if cache.is_dir() else None,
        "entradas_de_cache": len(list(cache.rglob("*.npy"))) if cache.is_dir() else 0,
        "medidas_derivadas": medidas_derivadas(config, pessoa),
    }


def _apagar(caminho):
    """Apaga pasta com o nome trocado antes, para a falha não deixar meia pasta."""
    if caminho is None or not caminho.exists():
        return False
    condenada = caminho.with_name("." + caminho.name + ".retirando")
    if condenada.exists():
        shutil.rmtree(condenada)
    os.replace(caminho, condenada)
    shutil.rmtree(condenada)
    return True


def executar_retirada(config, pessoa, confirmar=False):
    """Retira `pessoa`: apaga modelos afetados, o cache, as medidas derivadas e os originais,
    nessa ordem.

    `confirmar=True` é obrigatório. A operação é irreversível e não há desfazer: exigir a
    confirmação explícita no código evita que uma chamada acidental (um teste mal escrito, um
    script exploratório) apague dado real.
    """
    if not confirmar:
        raise RetiradaRecusada(
            "A retirada de {!r} apaga áudio, sidecar e modelos, e não tem desfazer. "
            "Chame com confirmar=True depois de conferir o plano em "
            "planejar_retirada(config, pessoa).".format(pessoa)
        )
    plano = planejar_retirada(config, pessoa)
    if plano["originais"] is None and plano["modelo_proprio"] is None:
        raise RetiradaRecusada(
            "Não há nada de {!r} neste banco: nem gravações em {} nem modelo. "
            "Confirme o identificador, retirar a pessoa errada é o erro que este "
            "aviso existe para evitar.".format(
                pessoa, _pasta_originais(config, pessoa)
            )
        )

    registro = {
        "esquema": "retirada_de_participante",
        "pessoa": pessoa,
        "em_utc": datetime.now(timezone.utc).isoformat(),
        "gravacoes_apagadas": plano["gravacoes"],
        "entradas_de_cache_apagadas": plano["entradas_de_cache"],
        "modelo_proprio_apagado": plano["modelo_proprio"] is not None,
        "medidas_derivadas": [
            {"acao": acao, "caminho": str(caminho)}
            for acao, caminho in plano["medidas_derivadas"]
        ],
        # o que mais importa neste registro: quem precisa ser retreinado
        "modelos_invalidados": [
            {"pessoa": outra, "porque": porque}
            for outra, porque in plano["modelos_contaminados"]
        ],
    }

    # Ordem de segurança: modelos, cache, originais. Ver o cabeçalho.
    for outra, _ in plano["modelos_contaminados"]:
        _apagar(io_store.pasta_store(config) / "modelos" / outra)
    _apagar(plano["modelo_proprio"])
    _apagar(plano["cache"])
    padrao = _padrao_do_codigo(pessoa)
    for acao, caminho in plano["medidas_derivadas"]:
        _apagar_medida(padrao, acao, caminho)
    _apagar(plano["originais"])

    base = _pasta_registro(config)
    base.mkdir(parents=True, exist_ok=True)
    nome = "{}_{}.json".format(
        datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_UTC"), pessoa
    )
    # gravação atômica e 0600: o registro nomeia um participante e fica no store protegido,
    # fora de results/.
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=base, delete=False, suffix=".tmp"
    ) as arquivo:
        json.dump(registro, arquivo, ensure_ascii=False, indent=2)
        arquivo.write("\n")
        temporario = Path(arquivo.name)
    os.chmod(temporario, 0o600)
    destino = base / nome
    os.replace(temporario, destino)
    registro["registro"] = destino
    return registro


def verificar_retirada(config, pessoa):
    """Depois da retirada: confere gravações originais, modelo próprio, modelos de outros e
    todo arquivo do store e de `results/` que ainda nomeia o código (`medidas_derivadas`).

    Devolve a lista de sobras; vazia significa que nada disso sobrou. O cache de
    representações não nomeia participante e não é conferido aqui; a retirada o apaga inteiro.
    """
    sobras = []
    originais = _pasta_originais(config, pessoa)
    if originais.exists():
        sobras.append("as gravações originais em {}".format(originais))
    modelo = io_store.pasta_store(config) / "modelos" / pessoa
    if modelo.exists():
        sobras.append("o modelo próprio em {}".format(modelo))
    for outra, porque in modelos_contaminados(config, pessoa):
        sobras.append("o modelo de {!r} ({})".format(outra, porque))
    for _, caminho in medidas_derivadas(config, pessoa):
        sobras.append("medida derivada em {}".format(caminho))
    return sobras
