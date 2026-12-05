#!/usr/bin/env python3
"""Validação da medida da fala cortada contra o piso de ruído (anexo do pré-registro,
"Bordas").

O critério do registro: gravações com fala inteira e silêncio real nas bordas
precisam passar, e gravações com fala truncada, reprovar. Os sinais sintéticos
cobrem relações sinal-ruído de quadro abaixo e acima da faixa em que a medida de
referência falha (cerca de 28 a 34 dB).

Sinal sintético: uma "frase" de 1,2 s feita de harmônicos de uma fundamental de
~200 Hz com modulação silábica de 4 Hz e rampas de 30 ms, mais ruído branco no nível
que dá a relação sinal-ruído de quadro pedida. Não é fala: serve para medir onde a
borda é posta, não para dizer como a medida se comporta em fala apráxica.

Classes de caso (todas sintéticas):
- `CASOS` e `CASOS_LONGOS`: frase de 1,2 s e som contínuo de 12 e 15 s, inteiros, truncados no
  começo ou no fim, com começo antecipado (0,03 s) e sem silêncio nenhum;
- `CLASSES`: tomadas truncadas de 2 a 12 s que começam com um trecho fraco de 0,1 a 0,3 s, 10 a
  20 dB abaixo do pico, com 0,15 a 0,5 s de silêncio no fim; tomadas truncadas sem trecho fraco
  (frase e vogal longa com modulação funda) com 0,15 a 0,35 s de silêncio no fim; fala inteira de 2 a 12 s com começo fraco; fala inteira
  com ruído que muda 12 a 20 dB entre as pontas, com a ponta mais ruidosa a 20 a 40 dB do pico;
  fala inteira com a rampa de abertura do microfone (0,1 a 0,3 s).

Limiares efetivos (campo 21: "the effective thresholds ... are published"): para cada relação
sinal-ruído de `SNRS_DOS_LIMIARES`, o menor silêncio verdadeiro no começo (com 0,6 s no fim) e no
fim (com 0,6 s no começo) a partir do qual todas as repetições passam, numa varredura de 0,06 a
0,30 s em passos de 0,02 s.

Com `--pasta`, cada `.wav` precisa de um rótulo em `rotulos.json`
({"nome.wav": "inteira" | "truncada"}), dado por quem gravou; o script imprime só
contagens, sem nome de arquivo.
"""
import argparse
import json
import os
import sys

import numpy as np

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

TAXA = 16000
SEMENTE = 20261116


def frase_sintetica(rng, dur=1.2):
    t = np.arange(int(dur * TAXA)) / TAXA
    f0 = 200 * (1 + 0.05 * np.sin(2 * np.pi * 1.3 * t))
    fase = 2 * np.pi * np.cumsum(f0) / TAXA
    sinal = sum((0.6 ** k) * np.sin(k * fase + rng.uniform(0, 2 * np.pi)) for k in range(1, 9))
    envelope = 0.55 + 0.45 * np.sin(2 * np.pi * 4 * t - np.pi / 2)
    rampa = int(0.03 * TAXA)
    envelope[:rampa] *= np.linspace(0, 1, rampa)
    envelope[-rampa:] *= np.linspace(1, 0, rampa)
    s = sinal * envelope
    return s / np.abs(s).max() * 0.5


def montar(rng, antes_s, depois_s, snr_db, cortar_inicio_s=0.0, cortar_fim_s=0.0,
           inicio_fraco_s=0.0, duracao_s=1.2):
    """Silêncio + frase + silêncio, com a frase cortada se pedido, e ruído branco no nível que dá
    `snr_db` entre o quadro mais forte da frase e o quadro de ruído. `inicio_fraco_s` põe antes
    da frase um trecho de ruído filtrado 25 dB abaixo do pico, como uma fricativa fraca no
    começo da fala; o corte do início vale sobre a frase já com esse trecho.
    """
    frase = frase_sintetica(rng, duracao_s)
    if inicio_fraco_s:
        fric = rng.standard_normal(int(inicio_fraco_s * TAXA))
        fric = np.diff(fric, prepend=0.0)            # realça agudos, como um /s/
        fric *= 0.5 * 10 ** (-25 / 20) / np.sqrt(np.mean(fric ** 2))
        frase = np.concatenate([fric, frase])
    a, b = int(cortar_inicio_s * TAXA), len(frase) - int(cortar_fim_s * TAXA)
    frase = frase[a:b]
    sinal = np.concatenate([np.zeros(int(antes_s * TAXA)), frase,
                            np.zeros(int(depois_s * TAXA))])
    import librosa
    rms_frase = librosa.feature.rms(y=frase, frame_length=2048, hop_length=512)[0].max()
    ruido = rng.standard_normal(sinal.size)
    ruido *= rms_frase / 10 ** (snr_db / 20) / np.sqrt(np.mean(ruido ** 2))
    return (sinal + ruido).astype(np.float32)


CASOS = {
    # nome: (antes_s, depois_s, cortar_inicio_s, cortar_fim_s, inicio_fraco_s, esperado)
    "inteira_0.30": (0.30, 0.30, 0.0, 0.0, 0.0, "passa"),
    "inteira_0.20": (0.20, 0.20, 0.0, 0.0, 0.0, "passa"),
    "truncada_inicio": (0.0, 0.30, 0.15, 0.0, 0.0, "reprova"),
    "truncada_fim": (0.30, 0.0, 0.0, 0.15, 0.0, "reprova"),
    "comeco_antecipado_0.03": (0.03, 0.30, 0.0, 0.0, 0.0, "reprova"),
    "fim_antecipado_0.03": (0.30, 0.03, 0.0, 0.0, 0.0, "reprova"),
    "inteira_inicio_fraco": (0.30, 0.30, 0.0, 0.0, 0.12, "passa"),
    "truncada_no_inicio_fraco": (0.0, 0.30, 0.07, 0.0, 0.12, "reprova"),
}
# Som longo e contínuo, sem pausa (campo 21: acima de 10 s de som a gravação fica, classe 3).
# nome: duração da "frase" em segundos; os outros parâmetros vêm de CASOS.
CASOS_LONGOS = {
    "longa_12s_inteira_0.30": ((0.30, 0.30, 0.0, 0.0, 0.0, "passa"), 12.0),
    "longa_12s_inteira_0.20": ((0.20, 0.20, 0.0, 0.0, 0.0, "passa"), 12.0),
    "longa_15s_inteira_0.30": ((0.30, 0.30, 0.0, 0.0, 0.0, "passa"), 15.0),
    "longa_12s_truncada_inicio": ((0.0, 0.30, 0.15, 0.0, 0.0, "reprova"), 12.0),
    "longa_12s_truncada_fim": ((0.30, 0.0, 0.0, 0.15, 0.0, "reprova"), 12.0),
    "longa_12s_comeco_antecipado_0.03": ((0.03, 0.30, 0.0, 0.0, 0.0, "reprova"), 12.0),
    "longa_12s_sem_silencio": ((0.0, 0.0, 0.10, 0.10, 0.0, "reprova"), 12.0),
}
SNRS = (20, 24, 26, 28, 30, 32, 34, 36, 40, 50)


def _ruido_no_nivel(rng, sinal, rms_frase, snr_db, desnivel_db=0.0, degrau=None):
    """Ruído branco a `snr_db` abaixo do quadro mais forte; com `degrau` (amostra), o trecho
    antes do degrau fica `desnivel_db` dB acima (positivo) ou abaixo (negativo) do resto."""
    ruido = rng.standard_normal(sinal.size)
    ruido *= rms_frase / 10 ** (snr_db / 20) / np.sqrt(np.mean(ruido ** 2))
    if degrau is not None and desnivel_db:
        ganho = np.ones(sinal.size)
        if desnivel_db > 0:
            ganho[degrau:] = 10 ** (-desnivel_db / 20)
        else:
            ganho[:degrau] = 10 ** (desnivel_db / 20)
        ruido *= ganho
    return (sinal + ruido).astype(np.float32)


def _rms_maximo(x):
    import librosa
    return librosa.feature.rms(y=x, frame_length=2048, hop_length=512)[0].max()


def _trecho_fraco(rng, dur_s, abaixo_do_pico_db, rms_frase):
    """Ruído realçado nos agudos (como um /s/) com `abaixo_do_pico_db` dB sob o quadro mais forte."""
    fric = np.diff(rng.standard_normal(int(dur_s * TAXA)), prepend=0.0)
    return fric * rms_frase * 10 ** (-abaixo_do_pico_db / 20) / np.sqrt(np.mean(fric ** 2))


def truncada_com_comeco_fraco(rng, snr_db, duracao_s, fraco_s, fraco_db, fim_s):
    """Tomada truncada: começa no primeiro quadro com um trecho fraco e tem `fim_s` de silêncio."""
    frase = frase_sintetica(rng, duracao_s)
    rms = _rms_maximo(frase)
    sinal = np.concatenate([_trecho_fraco(rng, fraco_s, fraco_db, rms), frase,
                            np.zeros(int(fim_s * TAXA))])
    return _ruido_no_nivel(rng, sinal, rms, snr_db)


def truncada_abrupta(rng, snr_db, duracao_s, fim_s):
    """Tomada cortada 0,05 s depois do começo da frase, com `fim_s` de silêncio no fim."""
    frase = frase_sintetica(rng, duracao_s)
    rms = _rms_maximo(frase)
    sinal = np.concatenate([frase[int(0.05 * TAXA):], np.zeros(int(fim_s * TAXA))])
    return _ruido_no_nivel(rng, sinal, rms, snr_db)


def truncada_abrupta_vogal_modulada(rng, snr_db, duracao_s, fim_s, profundidade=0.6):
    """Vogal longa com modulação de amplitude funda, cortada 0,05 s depois do começo, com
    `fim_s` de silêncio no fim: o caso em que um único quadro de pico separava a fala."""
    t = np.arange(int(duracao_s * TAXA)) / TAXA
    fase = 2 * np.pi * rng.uniform(110, 240) * t
    v = sum((1 / k) * np.sin(k * fase) for k in range(1, 12))
    v = v * (1 - profundidade * (0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 5) * t)))
    rms = _rms_maximo(v)
    sinal = np.concatenate([v[int(0.05 * TAXA):], np.zeros(int(fim_s * TAXA))])
    return _ruido_no_nivel(rng, sinal, rms, snr_db)


def inteira_com_comeco_fraco(rng, snr_db, duracao_s, fraco_s, fraco_db):
    """Fala inteira com 0,3 s de silêncio, um trecho fraco, a frase e 0,5 s de silêncio."""
    frase = frase_sintetica(rng, duracao_s)
    rms = _rms_maximo(frase)
    sinal = np.concatenate([np.zeros(int(0.3 * TAXA)), _trecho_fraco(rng, fraco_s, fraco_db, rms),
                            frase, np.zeros(int(0.5 * TAXA))])
    return _ruido_no_nivel(rng, sinal, rms, snr_db)


def inteira_com_ruido_desigual(rng, snr_db, desnivel_db, fim_s=0.4):
    """Fala inteira de 4 s, 0,5 s antes e `fim_s` depois; a ponta mais ruidosa fica a `snr_db`
    do pico e a outra `abs(desnivel_db)` dB abaixo (positivo: começo mais ruidoso). O degrau fica
    no meio da frase."""
    frase = frase_sintetica(rng, 4.0)
    rms = _rms_maximo(frase)
    na = int(0.5 * TAXA)
    sinal = np.concatenate([np.zeros(na), frase, np.zeros(int(fim_s * TAXA))])
    return _ruido_no_nivel(rng, sinal, rms, snr_db, desnivel_db, degrau=na + frase.size // 2)


def inteira_com_rampa_do_microfone(rng, snr_db, rampa_s):
    """Fala inteira de 1,2 s com 0,35 s de silêncio antes e 0,4 s depois; o ganho sobe de 0 a 1
    nos primeiros `rampa_s` segundos, como na abertura do microfone."""
    x = montar(rng, 0.35, 0.4, snr_db).astype(np.float64)
    k = int(rampa_s * TAXA)
    x[:k] *= np.linspace(0, 1, k) ** 2
    return x.astype(np.float32)


# nome: (gerador(rng, snr), esperado, SNRs). Repetições: `--repeticoes` / 4, pelo menos 1.
CLASSES = {}
for _d in (2.0, 6.0, 12.0):
    for _q in (0.1, 0.3):
        for _db in (10, 15, 20):
            for _fim in (0.15, 0.5):
                CLASSES["truncada_comeco_fraco_{}s_{}s_-{}dB_fim{}".format(_d, _q, _db, _fim)] = (
                    (lambda rng, snr, d=_d, q=_q, db=_db, f=_fim:
                     truncada_com_comeco_fraco(rng, snr, d, q, db, f)), "reprova", (30, 45, 60))
    for _fim in (0.15, 0.25, 0.35):
        CLASSES["truncada_abrupta_{}s_fim{}".format(_d, _fim)] = (
            (lambda rng, snr, d=_d, f=_fim: truncada_abrupta(rng, snr, d, f)), "reprova",
            (30, 45, 60))
        CLASSES["truncada_abrupta_vogal_modulada_{}s_fim{}".format(_d, _fim)] = (
            (lambda rng, snr, d=_d, f=_fim: truncada_abrupta_vogal_modulada(rng, snr, d, f)),
            "reprova", (30, 45, 60))
    for _q in (0.1, 0.3):
        for _db in (10, 20):
            CLASSES["inteira_comeco_fraco_{}s_{}s_-{}dB".format(_d, _q, _db)] = (
                (lambda rng, snr, d=_d, q=_q, db=_db: inteira_com_comeco_fraco(rng, snr, d, q, db)),
                "passa", (30, 45, 60))
for _des in (12, 16, 20):
    for _sinal in (1, -1):
        for _fim in (0.4, 1.0):
            CLASSES["inteira_ruido_desigual_{:+d}dB_fim{}".format(_sinal * _des, _fim)] = (
                (lambda rng, snr, d=_sinal * _des, f=_fim: inteira_com_ruido_desigual(rng, snr, d, f)),
                "passa", (20, 24, 28, 32, 40))
for _r in (0.1, 0.2, 0.3):
    CLASSES["inteira_rampa_do_microfone_{}s".format(_r)] = (
        (lambda rng, snr, r=_r: inteira_com_rampa_do_microfone(rng, snr, r)), "passa",
        (20, 30, 40, 60))

SNRS_DOS_LIMIARES = (20, 26, 30, 34, 40, 60)
SILENCIOS_DOS_LIMIARES = tuple(round(0.06 + 0.02 * i, 2) for i in range(13))


def _passa(folga_ini, folga_fim, corte):
    return folga_ini >= corte["inicio_s"] and folga_fim >= corte["fim_s"]


def rodar_sintetico(config, percentil, margem, repeticoes=20):
    import librosa
    from src import preprocess

    top_db = config["audio"]["cortar_silencio"]["top_db"]
    corte = config["audio"]["criterios_da_classe_1"]["fala_cortada"]
    bordas = dict(config["audio"]["bordas"], percentil_do_piso=percentil, margem_db=margem)
    rng = np.random.default_rng(SEMENTE)
    tabela = {}
    casos = [(nome, c, 1.2) for nome, c in CASOS.items()] + [
        (nome, c, d) for nome, (c, d) in CASOS_LONGOS.items()]
    for nome, (antes, depois, ci, cf, fraco, esperado), duracao in casos:
        for snr in SNRS:
            ref_ok = nova_ok = 0
            for _ in range(repeticoes if duracao < 5 else max(1, repeticoes // 4)):
                r = montar(rng, antes, depois, snr, ci, cf, fraco, duracao)
                _, (i, f) = librosa.effects.trim(r, top_db=top_db)
                ref = _passa(i / TAXA, (len(r) - f) / TAXA, corte)
                n = preprocess.folgas_contra_o_piso(r, TAXA, top_db, bordas)
                nova = _passa(n["folga_inicio_s"], n["folga_fim_s"], corte)
                acerto = (lambda passou: passou if esperado == "passa" else not passou)
                ref_ok += acerto(ref)
                nova_ok += acerto(nova)
            tabela[f"{nome}|{snr}"] = {"caso": nome, "snr_db": snr, "esperado": esperado,
                                       "n": repeticoes if duracao < 5 else max(
                                           1, repeticoes // 4),
                                       "referencia_certa": int(ref_ok), "nova_certa": int(nova_ok)}
    n = max(1, repeticoes // 4)
    for nome, (gerar, esperado, snrs) in CLASSES.items():
        for snr in snrs:
            ref_ok = nova_ok = 0
            for _ in range(n):
                r = gerar(rng, snr)
                _, (i, f) = librosa.effects.trim(r, top_db=top_db)
                ref = _passa(i / TAXA, (len(r) - f) / TAXA, corte)
                m = preprocess.folgas_contra_o_piso(r, TAXA, top_db, bordas)
                nova = _passa(m["folga_inicio_s"], m["folga_fim_s"], corte)
                ref_ok += ref if esperado == "passa" else not ref
                nova_ok += nova if esperado == "passa" else not nova
            tabela[f"{nome}|{snr}"] = {"caso": nome, "snr_db": snr, "esperado": esperado,
                                       "n": n, "referencia_certa": int(ref_ok),
                                       "nova_certa": int(nova_ok)}
    return tabela


def limiares_efetivos(config, percentil, margem, repeticoes=10):
    """{snr: {"inicio_s": s, "fim_s": s}}: o menor silêncio verdadeiro da varredura a partir do
    qual todas as repetições passam naquela ponta (e todas as maiores da varredura também), com
    a outra ponta em 0,6 s; None se nenhum da varredura basta."""
    from src import preprocess

    top_db = config["audio"]["cortar_silencio"]["top_db"]
    corte = config["audio"]["criterios_da_classe_1"]["fala_cortada"]
    bordas = dict(config["audio"]["bordas"], percentil_do_piso=percentil, margem_db=margem)
    saida = {}
    for snr in SNRS_DOS_LIMIARES:
        saida[snr] = {}
        for ponta in ("inicio", "fim"):
            rng = np.random.default_rng([SEMENTE, snr, 0 if ponta == "inicio" else 1])
            todas = []
            for s in SILENCIOS_DOS_LIMIARES:
                ok = 0
                for _ in range(repeticoes):
                    antes, depois = (s, 0.6) if ponta == "inicio" else (0.6, s)
                    m = preprocess.folgas_contra_o_piso(
                        montar(rng, antes, depois, snr), TAXA, top_db, bordas)
                    ok += _passa(m["folga_inicio_s"], m["folga_fim_s"], corte)
                todas.append(ok == repeticoes)
            limiar = None
            for i, s in enumerate(SILENCIOS_DOS_LIMIARES):
                if all(todas[i:]):
                    limiar = s
                    break
            saida[snr][ponta + "_s"] = limiar
    return saida


def rodar_pasta(config, pasta, rotulos, percentil, margem):
    import soundfile as sf
    import librosa
    from src import preprocess

    top_db = config["audio"]["cortar_silencio"]["top_db"]
    corte = config["audio"]["criterios_da_classe_1"]["fala_cortada"]
    bordas = dict(config["audio"]["bordas"], percentil_do_piso=percentil, margem_db=margem)
    contagem = {"inteira": {"n": 0, "passou": 0}, "truncada": {"n": 0, "reprovou": 0}}
    for nome, rotulo in sorted(rotulos.items()):
        sinal, taxa = sf.read(os.path.join(pasta, nome), dtype="float32", always_2d=True)
        r = librosa.resample(sinal.mean(axis=1), orig_sr=taxa, target_sr=TAXA) \
            if taxa != TAXA else sinal.mean(axis=1)
        n = preprocess.folgas_contra_o_piso(r, TAXA, top_db, bordas)
        passou = _passa(n["folga_inicio_s"], n["folga_fim_s"], corte)
        contagem[rotulo]["n"] += 1
        if rotulo == "inteira":
            contagem[rotulo]["passou"] += int(passou)
        else:
            contagem[rotulo]["reprovou"] += int(not passou)
    return contagem


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--percentil", type=float, default=10.0)
    ap.add_argument("--margem", type=float, default=10.0)
    ap.add_argument("--repeticoes", type=int, default=20)
    ap.add_argument("--pasta")
    ap.add_argument("--rotulos")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    from src.config import carregar_config
    config = carregar_config()
    saida = {"semente": SEMENTE, "percentil_do_piso": a.percentil, "margem_db": a.margem,
             "marca": "SINTÉTICO", "sintetico": rodar_sintetico(config, a.percentil, a.margem,
                                                                a.repeticoes)}
    saida["limiares_efetivos"] = limiares_efetivos(config, a.percentil, a.margem,
                                                   max(1, a.repeticoes // 2))
    if a.pasta:
        rotulos = json.load(open(a.rotulos, encoding="utf-8"))
        saida["gravacoes"] = rodar_pasta(config, a.pasta, rotulos, a.percentil, a.margem)
        saida["marca"] = "sintético + gravações de engenharia"
    print("caso                     snr  esperado  referência  nova")
    for v in saida["sintetico"].values():
        print("{:<24} {:>4}  {:<8} {:>5}/{:<4} {:>5}/{}".format(
            v["caso"], v["snr_db"], v["esperado"], v["referencia_certa"], v["n"],
            v["nova_certa"], v["n"]))
    print("limiares efetivos (menor silêncio verdadeiro que passa em todas as repetições; "
          "a outra ponta com 0,6 s):")
    print("snr  começo_s  fim_s")
    for snr, v in saida["limiares_efetivos"].items():
        print("{:>3}  {}  {}".format(snr, v["inicio_s"], v["fim_s"]))
    if "gravacoes" in saida:
        print("gravações:", json.dumps(saida["gravacoes"], ensure_ascii=False))
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(saida, f, ensure_ascii=False, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
