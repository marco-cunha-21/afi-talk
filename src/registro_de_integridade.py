"""Registro dos sidecars das gravações, para a conferência de integridade (campo 21).

O sidecar de cada gravação guarda a frase, o conjunto, a sessão, o grupo e o SHA-256 do
áudio. O SHA-256 do áudio não protege o próprio sidecar; este registro guarda, fora da
pasta do participante, uma linha por gravação com o hash do sidecar:

  - só acrescenta linhas (JSON Lines), em `store/integridade/<código>.jsonl`;
  - cada linha traz o hash da anterior, e apagar ou editar uma linha quebra a cadeia;
  - o arquivo tem permissão 0600 e não vai para `results/`, porque nomeia participante e
    frase.

Limites: o registro detecta edição e remoção de sidecar; não as impede. Quem pode escrever
em `store/` pode refazer a cadeia inteira. Gravação que entrou no banco antes de o registro
existir não é coberta.
"""
from __future__ import annotations

import hashlib
import json
import os

# Os campos definitivos da gravação. Uma mudança em qualquer um deles muda o significado
# científico da gravação; é o que precisa ser detectável.
CAMPOS_DEFINITIVOS = ("rotulo", "conjunto", "grupo", "sessao", "sha256_audio", "taxa_origem")

PRIMEIRO_ELO = "0" * 64


def pasta_do_registro(config):
    from src import io_store

    return io_store.pasta_store(config) / "integridade"


def caminho_do_registro(config, pessoa):
    return pasta_do_registro(config) / (pessoa + ".jsonl")


def impressao(sidecar):
    """Hash apenas dos campos definitivos, em ordem fixa.

    O que se audita são os campos definitivos, não o arquivo byte a byte.
    """
    material = json.dumps(
        {campo: sidecar.get(campo) for campo in CAMPOS_DEFINITIVOS},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _ultimo_elo(caminho):
    if not caminho.exists():
        return PRIMEIRO_ELO
    ultimo = PRIMEIRO_ELO
    with open(caminho, encoding="utf-8") as arquivo:
        for linha in arquivo:
            if linha.strip():
                ultimo = json.loads(linha)["elo"]
    return ultimo


def _elo(anterior, registro):
    material = anterior + json.dumps(registro, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def anotar(config, pessoa, nome_do_arquivo, sidecar):
    """Acrescenta uma linha ao registro do participante; não reescreve linha."""
    caminho = caminho_do_registro(config, pessoa)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    registro = {"arquivo": nome_do_arquivo, "impressao": impressao(sidecar)}
    registro["elo"] = _elo(_ultimo_elo(caminho), registro)
    novo = not caminho.exists()
    with open(caminho, "a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
    if novo:
        os.chmod(caminho, 0o600)
    return registro


def verificar(config, pessoa):
    """Confere sidecars contra o registro. Devolve a lista de achados.

    Lista vazia = nenhuma divergência. Cada achado nomeia o arquivo e diz o que aconteceu,
    porque hash que falha é achado, não inconveniente.
    """
    from src import io_store

    caminho = caminho_do_registro(config, pessoa)
    achados = []
    if not caminho.exists():
        return ["Não há registro de integridade para {!r}: nada a conferir. "
                "Sem registro, a integridade não foi auditada.".format(pessoa)]

    linhas = []
    anterior = PRIMEIRO_ELO
    with open(caminho, encoding="utf-8") as arquivo:
        for numero, texto in enumerate(arquivo, 1):
            if not texto.strip():
                continue
            try:
                linha = json.loads(texto)
            except json.JSONDecodeError:
                achados.append("A linha {} do registro de {!r} está ilegível.".format(numero, pessoa))
                return achados
            esperado = _elo(anterior, {"arquivo": linha["arquivo"], "impressao": linha["impressao"]})
            if linha.get("elo") != esperado:
                achados.append(
                    "A cadeia do registro de {!r} quebra na linha {} ({}). "
                    "Isso significa que o próprio registro foi editado ou teve "
                    "linhas removidas.".format(pessoa, numero, linha["arquivo"])
                )
                return achados
            anterior = linha["elo"]
            linhas.append(linha)

    registrados = {linha["arquivo"]: linha["impressao"] for linha in linhas}
    presentes = {}
    for exemplo in io_store.listar_exemplos(config, pessoa):
        sidecar_caminho = exemplo["caminho"].with_suffix(".json")
        with open(sidecar_caminho, encoding="utf-8") as arquivo:
            presentes[sidecar_caminho.name] = impressao(json.load(arquivo))

    for nome, esperado in registrados.items():
        if nome not in presentes:
            achados.append(
                "O sidecar {} de {!r} está no registro e sumiu do disco. "
                "Remover um sidecar de teste vaza tanto quanto editá-lo.".format(nome, pessoa)
            )
        elif presentes[nome] != esperado:
            achados.append(
                "O sidecar {} de {!r} foi editado num campo definitivo "
                "(rótulo, conjunto, grupo, sessão, hash do áudio ou taxa). "
                "Esses campos são definitivos: mudar `conjunto` de "
                "'teste' para 'treino' é vazamento entre os conjuntos.".format(nome, pessoa)
            )
    for nome in presentes:
        if nome not in registrados:
            achados.append(
                "O sidecar {} de {!r} existe no disco e não está no registro. "
                "Ou entrou antes do registro existir, ou foi criado fora do "
                "`salvar_exemplo`.".format(nome, pessoa)
            )
    return achados
