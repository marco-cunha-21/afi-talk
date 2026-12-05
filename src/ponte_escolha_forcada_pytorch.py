"""Ponte da escolha forçada: o lado filho do subprocesso (campo 15; Protocolo, seção 6).

Roda o pacote openai-whisper (PyTorch, ponto flutuante de 32 bits, CPU) com o checkpoint
original do Whisper de tamanho médio; recusa subir se o SHA-256 do arquivo difere do
registrado.

  - o áudio chega com a padronização comum, sem detector de voz, e é completado com zeros até
    30 s antes do espectrograma; gravação com mais de 30 s é pontuada nos primeiros 30 s, e a
    resposta diz que foi cortada;
  - prefixo imposto e não pontuado: início de transcrição, português, tarefa de transcrição,
    sem carimbos de tempo;
  - cada texto é codificado com um espaço inicial e seguido do fim de texto;
  - a resposta traz, por texto, a soma dos logaritmos naturais das probabilidades dos tokens
    do texto e do fim de texto (softmax dos logits, sem supressão de token) e o número desses
    tokens. A média por token e a calibrada com silêncio são calculadas no lado pai.

Modo livre (campo 23, item 18): o mesmo modelo, precisão e áudio em transcrição livre com
`whisper.decode` nas opções padrão, sem carimbos de tempo e sem detector de voz.

Protocolo, uma linha JSON por mensagem:
  filho → pai, ao carregar: {"pronto": true, "modelo", "versoes", "pesos", "decodificacao"}
  pai → filho: {"id", "taxa": 16000, "sinal_b64", "textos": [...]} ou {..., "modo": "livre"}
  filho → pai: {"id", "pontuacoes": [{"log_verossimilhanca", "tokens_pontuados"}, ...],
                "cortado_em_30s"}, {"id", "texto", "cortado_em_30s"} ou {"id", "erro"}
"""
import argparse
import base64
import hashlib
import json
import math
import os
import sys

TAXA = 16000
AMOSTRAS_DA_JANELA = 30 * TAXA
DISPOSITIVO = "cpu"
PRECISAO = "float32"


def sha256_do_arquivo(caminho):
    resumo = hashlib.sha256()
    with open(caminho, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def preparar_janela(sinal):
    """(janela de 30 s, cortado?), completa com zeros ou corta."""
    import numpy as np

    s = np.asarray(sinal, dtype=np.float32)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("o sinal precisa ser mono e não vazio")
    if not np.isfinite(s).all():
        raise ValueError("o sinal tem valores não finitos")
    cortado = s.size > AMOSTRAS_DA_JANELA
    if cortado:
        return s[:AMOSTRAS_DA_JANELA].copy(), True
    return np.concatenate([s, np.zeros(AMOSTRAS_DA_JANELA - s.size, np.float32)]), False


def log_softmax(v):
    import numpy as np

    v = np.asarray(v, dtype=np.float64)
    m = v.max(axis=-1, keepdims=True)
    return v - (m + np.log(np.exp(v - m).sum(axis=-1, keepdims=True)))


def parcelas_da_sequencia(logits, n_prefixo, tokens, fim_de_texto):
    """log P de cada token do texto e do fim de texto, dados os logits do decodificador com
    `prefixo + tokens` imposto.

    `logits` (L, V) são os de cada posição da entrada; a posição i prevê o token i + 1. O
    primeiro token do texto é previsto na última posição do prefixo (n_prefixo − 1) e o fim de
    texto na última posição do texto.
    """
    alvos = list(tokens) + [int(fim_de_texto)]
    lp = log_softmax(logits)
    if lp.shape[0] < n_prefixo + len(tokens):
        raise ValueError("logits mais curtos que a entrada imposta")
    parcelas = [float(lp[n_prefixo - 1 + j, alvo]) for j, alvo in enumerate(alvos)]
    if not all(math.isfinite(p) for p in parcelas):
        raise RuntimeError("log-probabilidade não finita")
    return parcelas


def nota_da_sequencia(parcelas):
    """{"log_verossimilhanca": soma, "tokens_pontuados": n (com o fim de texto)}."""
    return {"log_verossimilhanca": math.fsum(parcelas), "tokens_pontuados": len(parcelas)}


def principal():
    ap = argparse.ArgumentParser(description="Ponte da escolha forçada em PyTorch")
    ap.add_argument("--checkpoint", required=True,
                    help="caminho do checkpoint .pt do Whisper de tamanho médio")
    ap.add_argument("--sha256_do_checkpoint", required=True)
    ap.add_argument("--idioma", default="pt")
    ap.add_argument("--aquecer", action="store_true")
    a = ap.parse_args()

    protocolo = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    medido = sha256_do_arquivo(a.checkpoint)
    if medido != a.sha256_do_checkpoint:
        protocolo.write(json.dumps({"pronto": False, "erro": (
            "checkpoint com SHA-256 {} diferente do registrado {}: recusado".format(
                medido, a.sha256_do_checkpoint))}) + "\n")
        return 2

    import numpy as np
    import torch
    import whisper
    from whisper.tokenizer import get_tokenizer

    torch.set_grad_enabled(False)
    modelo = whisper.load_model(a.checkpoint, device=DISPOSITIVO).float().eval()
    tok = get_tokenizer(multilingual=True, language=a.idioma, task="transcribe")
    prefixo = list(tok.sot_sequence_including_notimestamps)
    saudacao = {
        "pronto": True, "modelo": "medium (checkpoint original)",
        "versoes": {"openai-whisper": getattr(whisper, "__version__", "?"),
                    "torch": torch.__version__},
        "pesos": {"sha256_do_checkpoint": medido},
        "decodificacao": {"dispositivo": DISPOSITIVO, "precisao": PRECISAO,
                          "prefixo": prefixo, "detector_de_voz": "nenhum",
                          "janela_s": 30, "metodo": "texto imposto; soma de log-softmax "
                          "dos tokens do texto e do fim de texto"},
    }
    protocolo.write(json.dumps(saudacao, ensure_ascii=False, default=str) + "\n")
    if a.aquecer:
        return 0

    for linha in sys.stdin:
        linha = linha.strip()
        if not linha:
            continue
        ident = None
        try:
            pedido = json.loads(linha)
            ident = pedido.get("id")
            if int(pedido["taxa"]) != TAXA:
                raise ValueError("a ponte espera 16000 Hz")
            sinal = np.frombuffer(base64.b64decode(pedido["sinal_b64"]), dtype=np.float32)
            janela, cortado = preparar_janela(sinal)
            mel = whisper.log_mel_spectrogram(torch.from_numpy(janela),
                                              n_mels=modelo.dims.n_mels)
            if pedido.get("modo", "pontuar") == "livre":
                opcoes = whisper.DecodingOptions(language=a.idioma, task="transcribe",
                                                 without_timestamps=True, fp16=False)
                texto = whisper.decode(modelo, mel, opcoes).text
                resposta = {"id": ident, "texto": texto.strip(), "cortado_em_30s": cortado}
            else:
                textos = pedido["textos"]
                if not isinstance(textos, list) or not textos:
                    raise ValueError("o pedido precisa de uma lista não vazia de textos")
                audio = modelo.embed_audio(mel[None])
                pontuacoes = []
                for texto in textos:
                    if not isinstance(texto, str) or not texto.strip() or "<|" in texto:
                        raise ValueError("texto inválido para pontuar: {!r}".format(texto))
                    tokens = list(tok.encode(" " + texto.strip()))
                    entrada = torch.tensor([prefixo + tokens])
                    logits = modelo.logits(entrada, audio)[0].float().numpy()
                    pontuacoes.append(nota_da_sequencia(
                        parcelas_da_sequencia(logits, len(prefixo), tokens, tok.eot)))
                resposta = {"id": ident, "pontuacoes": pontuacoes, "cortado_em_30s": cortado}
        except Exception as erro:  # a falha de um pedido não derruba a ponte
            resposta = {"id": ident, "erro": "{}: {}".format(type(erro).__name__, erro)}
        protocolo.write(json.dumps(resposta, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(principal())
