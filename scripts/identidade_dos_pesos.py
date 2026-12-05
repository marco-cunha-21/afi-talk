#!/usr/bin/env python3
"""Mede a revisão e o SHA-256 dos pesos que o estudo carrega, para o config.yaml e as chaves.

    HF_HUB_OFFLINE=1 python scripts/identidade_dos_pesos.py

Roda na pasta do repositório, com o ambiente do programa ativo e o `.venv-whisperx`
instalado. Com `HF_HUB_OFFLINE=1` nada é baixado: os pesos medidos são os do cache do Hub.

  1. carrega o XLSR-53 do cache (a revisão é o commit para onde `refs/main` aponta) e mede
     o SHA-256 dos tensores (`ExtratorEmbeddings.hash_dos_pesos`);
  2. sobe a ponte do WhisperX com `--aquecer` e lê da saudação o commit do modelo, o
     SHA-256 de cada arquivo do modelo e o SHA-256 dos tensores do detector de voz;
  3. imprime os valores e os dois trechos a colar, no config.yaml e em
     `analise/chaves.json`.

O script não lê dado de participante.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

CHECKPOINT = "facebook/wav2vec2-large-xlsr-53"


def commit_no_cache(repositorio):
    """O commit para onde `refs/main` aponta no cache local do Hub, ou None."""
    base = Path(os.environ.get("HF_HUB_CACHE")
                or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
                / "hub")
    ref = base / ("models--" + repositorio.replace("/", "--")) / "refs" / "main"
    return ref.read_text(encoding="utf-8").strip() if ref.exists() else None


def medir_xlsr(checkpoint=CHECKPOINT):
    from src.embeddings import ExtratorEmbeddings

    revisao = commit_no_cache(checkpoint)
    extrator = ExtratorEmbeddings(checkpoint, dispositivo="cpu", revisao=revisao)
    proc = extrator.procedencia
    return {"revisao": proc["commit_do_config_carregado"],
            "revisao_do_cache": revisao,
            "sha256_dos_tensores": proc["sha256_dos_tensores"]}


def medir_whisper(config):
    from src.identidade_dos_pesos import sha256_do_conjunto
    from src.transcritor import caminho_do_python

    generico = config["condicoes"]["generico"]
    venv = Path(generico.get("venv", ".venv-whisperx"))
    if not venv.is_absolute():
        venv = RAIZ / venv
    comando = [str(caminho_do_python(venv)), str(RAIZ / "src" / "ponte_whisperx.py"),
               "--modelo", str(generico.get("modelo", "medium")),
               "--idioma", str(generico.get("idioma", "pt")), "--aquecer"]
    r = subprocess.run(comando, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError("a ponte falhou: " + r.stderr[-1500:])
    saudacao = json.loads(r.stdout.strip().splitlines()[-1])
    pesos = saudacao["pesos"]
    return {"revisao": pesos["commit_carregado"],
            "sha256_dos_arquivos_um_a_um": pesos["sha256_dos_arquivos"],
            "sha256_dos_arquivos": sha256_do_conjunto(pesos["sha256_dos_arquivos"]),
            "sha256_do_vad": (pesos.get("vad") or {}).get("sha256_dos_tensores"),
            "classe_do_vad": (pesos.get("vad") or {}).get("classe")}


def trechos(xlsr, whisper):
    """Os dois trechos para colar (texto), a partir das medidas."""
    config = (
        "embeddings:\n"
        "  revisoes:\n    {c}: \"{r}\"\n"
        "  sha256_dos_tensores:\n    {c}: \"{h}\"\n"
        "condicoes:\n  generico:\n"
        "    revisao: \"{wr}\"\n    sha256_dos_arquivos: \"{wa}\"\n"
        "    sha256_do_vad: \"{wv}\"\n").format(
            c=CHECKPOINT, r=xlsr["revisao"], h=xlsr["sha256_dos_tensores"],
            wr=whisper["revisao"], wa=whisper["sha256_dos_arquivos"],
            wv=whisper["sha256_do_vad"])
    chaves = json.dumps({
        "pesos_xlsr53_revisao": xlsr["revisao"],
        "pesos_xlsr53_sha256_dos_tensores": xlsr["sha256_dos_tensores"],
        "pesos_whisper_revisao": whisper["revisao"],
        "pesos_whisper_sha256_dos_arquivos": whisper["sha256_dos_arquivos"],
        "pesos_vad_sha256_dos_tensores": whisper["sha256_do_vad"]}, indent=1)
    return config, chaves


def main(argv=None):
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    from src.config import carregar_config

    if os.environ.get("HF_HUB_OFFLINE") != "1":
        print("Atenção: sem HF_HUB_OFFLINE=1 o Hub pode entregar outra versão que a do "
              "cache que as simulações usaram.", file=sys.stderr)
    xlsr = medir_xlsr()
    whisper = medir_whisper(carregar_config())
    config, chaves = trechos(xlsr, whisper)
    print(json.dumps({"xlsr53": xlsr, "whisper": whisper}, indent=2))
    print("\n# trecho para o config.yaml (substitui as marcas)\n" + config)
    print("# trecho para analise/chaves.json e para CHAVES em "
          "analise/estudo/chaves.py\n" + chaves)
    return 0


if __name__ == "__main__":
    sys.exit(main())
