"""Registro das avaliações feitas nas gravações de teste.

  - só acrescenta linhas (JSON Lines), em `store/integridade/avaliacoes_do_teste.jsonl`;
  - a linha é gravada antes de as gravações de teste serem lidas
    (`avaliacao_estudo.avaliar_estudo_em_lote`), e uma avaliação que falha no meio também
    fica registrada;
  - cada linha traz o hash da anterior; `verificar` diz em que linha a cadeia quebra;
  - o arquivo tem permissão 0600 e não vai para `results/`, porque nomeia participantes.

Depois de as gravações de teste de um participante terem sido avaliadas, o retreino do
modelo dele é recusado (`io_store.salvar_classificador`), e a recusa vira uma linha própria
(`evento: retreino_recusado`). As gravações de engenharia (`ENG###`) não têm essa restrição.

Limites: o registro não impede a avaliação; registra que houve. Quem pode escrever no
arquivo pode refazer a cadeia. Avaliação anterior à existência do registro não é coberta.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

PRIMEIRO_ELO = "0" * 64
NOME_DO_ARQUIVO = "avaliacoes_do_teste.jsonl"


def caminho_da_trilha(config):
    from src.registro_de_integridade import pasta_do_registro

    return pasta_do_registro(config) / NOME_DO_ARQUIVO


def _elo(anterior, registro):
    material = anterior + json.dumps(registro, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _sha256_json(valor):
    return hashlib.sha256(
        json.dumps(valor, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _commit():
    from src.config import RAIZ_PROJETO

    try:
        r = subprocess.run(["git", "-C", str(RAIZ_PROJETO), "rev-parse", "HEAD"],
                           capture_output=True, text=True)
    except OSError as e:
        return None, "git indisponível: {}".format(e)
    if r.returncode != 0:
        return None, "git falhou: {}".format(r.stderr.strip())
    return r.stdout.strip(), None


def ler(config):
    """Linhas da trilha, em ordem. Arquivo ausente = lista vazia."""
    caminho = caminho_da_trilha(config)
    if not caminho.exists():
        return []
    with open(caminho, encoding="utf-8") as arquivo:
        return [json.loads(t) for t in arquivo if t.strip()]


PORTAS = ("lote", "regua_comum", "motor")


def _e_avaliacao(linha):
    # linha antiga, sem `evento`: era sempre avaliação
    return linha.get("evento", "avaliacao") == "avaliacao"


def vezes_avaliado(config, pessoa):
    """Quantas avaliações registradas incluíram `pessoa` (recusas não contam)."""
    return sum(1 for linha in ler(config)
               if _e_avaliacao(linha) and pessoa in linha["participantes"])


def sha256_do_modelo(config, pessoa):
    """sha256 do `modelo.joblib` e do `modelo.json` ativos de `pessoa` (None se não há)."""
    from src import io_store

    pasta = io_store._pasta_modelo(config, pessoa)
    return {
        nome: (io_store.sha256_do_arquivo(pasta / nome)
               if (pasta / nome).exists() else None)
        for nome in ("modelo.joblib", "modelo.json")
    }


def _acrescentar(config, registro):
    caminho = caminho_da_trilha(config)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    anteriores = ler(config)
    anterior = anteriores[-1]["elo"] if anteriores else PRIMEIRO_ELO
    registro["elo"] = _elo(anterior, registro)
    novo = not caminho.exists()
    with open(caminho, "a", encoding="utf-8") as arquivo:
        arquivo.write(json.dumps(registro, ensure_ascii=False) + "\n")
    if novo:
        os.chmod(caminho, 0o600)
    return registro


def anotar(config, participantes, entradas, porta="lote"):
    """Acrescenta uma linha antes de o teste ser lido. Não reescreve linha.

    `entradas` é a identidade da população (`_identidades_da_populacao`); o sha256 dela e o do
    config identificam o que foi avaliado sem copiar dado pessoal. `porta` diz por onde o teste
    foi lido; o hash do modelo de cada participante vai junto.
    """
    if porta not in PORTAS:
        raise ValueError("Porta de avaliação desconhecida: {!r} (conhecidas: {})."
                         .format(porta, list(PORTAS)))
    anteriores = ler(config)
    commit, motivo_commit = _commit()
    registro = {
        "evento": "avaliacao",
        "porta": porta,
        "instante_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "motivo_sem_commit": motivo_commit,
        "participantes": sorted(participantes),
        "vez_por_participante": {
            p: 1 + sum(1 for l in anteriores
                       if _e_avaliacao(l) and p in l["participantes"])
            for p in sorted(participantes)
        },
        "sha256_do_modelo": {p: sha256_do_modelo(config, p) for p in sorted(participantes)},
        "sha256_das_entradas": _sha256_json(entradas),
        "sha256_do_config": _sha256_json(config),
    }
    return _acrescentar(config, registro)


def recusar_retreino_se_ja_olhado(config, pessoa):
    """Participante real cujo teste já foi olhado não é retreinado.

    Registra a recusa na trilha (linha própria, que não conta como avaliação) e levanta
    ValueError.
    """
    from src import io_store

    if io_store._e_engenharia(pessoa):
        return
    vezes = vezes_avaliado(config, pessoa)
    if vezes == 0:
        return
    commit, motivo_commit = _commit()
    _acrescentar(config, {
        "evento": "retreino_recusado",
        "instante_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": commit,
        "motivo_sem_commit": motivo_commit,
        "participante": pessoa,
        "vezes_avaliado": vezes,
        "sha256_do_modelo": sha256_do_modelo(config, pessoa),
    })
    raise ValueError(
        "O teste reservado de {!r} já foi avaliado {} vez(es) (trilha em {}). "
        "Retreinar depois de olhar o teste é recusado (campos 02 e 24: o teste é olhado uma "
        "única vez); a tentativa ficou registrada na trilha.".format(
            pessoa, vezes, caminho_da_trilha(config))
    )


def verificar(config):
    """Confere a cadeia. Lista vazia = íntegra; cada problema diz a linha."""
    caminho = caminho_da_trilha(config)
    if not caminho.exists():
        return ["Não há trilha de avaliações do teste. Sem o registro não dá para "
                "saber se o teste já foi lido."]
    anterior = PRIMEIRO_ELO
    with open(caminho, encoding="utf-8") as arquivo:
        for numero, texto in enumerate(arquivo, 1):
            if not texto.strip():
                continue
            try:
                linha = json.loads(texto)
            except json.JSONDecodeError:
                return ["A linha {} da trilha de avaliações está ilegível.".format(numero)]
            corpo = {k: v for k, v in linha.items() if k != "elo"}
            if linha.get("elo") != _elo(anterior, corpo):
                return ["A cadeia da trilha de avaliações quebra na linha {}: a "
                        "trilha foi editada ou teve linhas removidas.".format(numero)]
            anterior = linha["elo"]
    return []
