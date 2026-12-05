"""Padronização do áudio (campo 19) e critérios da classe 1 medidos no áudio (campo 21).

A padronização é a mesma nas três condições: um canal, 16 kHz, corte do silêncio das pontas
(trecho mais de 30 dB abaixo do pico) e normalização de pico. Os valores vêm da seção `audio`
do config.yaml.

  preprocessar_sinal(sinal, taxa, config)      áudio em memória
  preprocessar_arquivo(caminho, config)        arquivo em disco
  aplicar_criterios_da_classe_1(sinal, ...)    saturação e fala cortada, no áudio guardado

O estudo grava WAV sem compressão (campo 11). Os outros formatos que o leitor aceita servem
às gravações de engenharia.
"""
from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

# Formatos lidos pelo pacote `av`; os de `FORMATOS_DIRETOS` são lidos pelo libsndfile.
FORMATOS_PELO_AV = (".m4a", ".aac", ".mp4", ".m4b", ".3gp", ".amr", ".wma")


# Rótulo fixo de cada tipo de falha (campo 21). Só o rótulo vai ao resultado; a mensagem, que
# pode trazer o nome e o caminho do arquivo, fica no registro sob AFI_DADOS.
TIPOS_DE_FALHA = frozenset({
    "vazio", "valores inválidos", "formato não suportado", "silencio",
    "curta demais", "não abre",
    # os dois critérios da classe 1 que dependem de valor fixado no config
    "saturada", "fala cortada",
})


class AudioInvalido(ValueError):
    """`tipo` é um dos TIPOS_DE_FALHA (ou None, se quem levantou não classificou)."""

    def __init__(self, mensagem, tipo=None):
        super().__init__(mensagem)
        self.tipo = tipo if tipo in TIPOS_DE_FALHA else None


def para_float_mono(sinal, mono=True):
    """Converte o sinal para float32 em [-1, 1] e, se pedido, para um canal só.

    Aceita os formatos que aparecem na prática:
      - int16/int32 → divide pelo fundo de escala do tipo (32768 para int16, a mesma
        convenção do librosa), garantindo [-1, 1];
      - estéreo como (2, n) (librosa) ou (n, 2) → média dos canais.
    """
    s = np.asarray(sinal)
    if s.size == 0:
        raise AudioInvalido("O áudio está vazio (nenhuma amostra).", tipo="vazio")

    if np.issubdtype(s.dtype, np.integer):
        s = s.astype(np.float32) / abs(np.iinfo(s.dtype).min)
    else:
        s = s.astype(np.float32)

    if not np.isfinite(s).all():
        raise AudioInvalido("O áudio contém valores inválidos (NaN ou infinito).",
                           tipo="valores inválidos")

    if mono and s.ndim == 2:
        # (canais, n) tem poucas linhas; (n, canais) tem poucas colunas.
        eixo_canais = 0 if s.shape[0] <= s.shape[1] else 1
        s = s.mean(axis=eixo_canais)

    if s.ndim != 1:
        raise AudioInvalido(
            "Formato de áudio não suportado: sinal com {} dimensões. O pipeline "
            "trabalha com sinal mono 1-D (estéreo 2-D é aceito apenas para "
            "conversão a mono).".format(s.ndim),
            tipo="formato não suportado",
        )
    return s


def normalizar_volume(sinal, metodo, rms_alvo=None):
    """Normaliza o volume do sinal.

    - "pico": divide pelo valor absoluto máximo → o pico do resultado é 1.
    - "rms": escala para que a energia média (RMS) seja `rms_alvo`; se isso
      empurrar algum pico para fora de [-1, 1], o sinal é cortado (clip) nesses
      limites, que são o teto físico do formato de áudio.
    """
    pico = float(np.abs(sinal).max())
    if pico == 0.0:
        raise AudioInvalido("O áudio é silêncio puro, não há o que normalizar.",
                           tipo="silencio")

    if metodo == "pico":
        return (sinal / pico).astype(np.float32)

    if metodo == "rms":
        if rms_alvo is None:
            raise ValueError("normalização 'rms' exige a chave audio.rms_alvo no config.yaml")
        rms = float(np.sqrt(np.mean(np.square(sinal, dtype=np.float64))))
        escalado = sinal * (rms_alvo / rms)
        return np.clip(escalado, -1.0, 1.0).astype(np.float32)

    raise ValueError("Estratégia de normalização desconhecida: {!r}".format(metodo))


def cortar_silencio(sinal, top_db):
    """Remove o silêncio das pontas da gravação (o miolo fica intacto).

    Usa librosa.effects.trim: descarta o que estiver `top_db` decibéis abaixo do pico do próprio
    sinal. Devolve o sinal aparado.
    """
    aparado, _indices = librosa.effects.trim(sinal, top_db=top_db)
    return aparado


def preprocessar_sinal(sinal, taxa_origem, config, normalizar=True):
    """O sinal padronizado: um canal, 16 kHz, pontas cortadas e pico normalizado (campo 19).

    Levanta AudioInvalido para silêncio digital e para menos de `duracao_minima_s` de som
    depois do corte (classe 1). `normalizar=False` devolve o sinal antes da normalização de
    pico, para a variação de intensidade entre repetições (`inconsistencia/variacao.py`).
    """
    cfg = config["audio"]

    if cfg["mono"] is not True:
        raise ValueError(
            "config.yaml: audio.mono deve ser true, todas as etapas do pipeline "
            "(corte de silêncio, duração, embeddings) assumem sinal 1-D mono."
        )

    s = para_float_mono(sinal, mono=cfg["mono"])

    if float(np.abs(s).max()) == 0.0:
        raise AudioInvalido("A gravação é silêncio digital.", tipo="silencio")

    taxa_alvo = cfg["taxa_amostragem"]
    if taxa_origem != taxa_alvo:
        s = librosa.resample(s, orig_sr=taxa_origem, target_sr=taxa_alvo)

    if cfg["cortar_silencio"]["ativo"]:
        s = cortar_silencio(s, top_db=cfg["cortar_silencio"]["top_db"])

    duracao = len(s) / taxa_alvo
    if duracao < cfg["duracao_minima_s"]:
        raise AudioInvalido(
            "A gravação ficou curta demais: {} s de som depois do corte das pontas; o "
            "mínimo é {} s.".format(
                "{:.2f}".format(duracao).replace(".", ","),
                "{:.2f}".format(cfg["duracao_minima_s"]).replace(".", ","),
            ),
            tipo="curta demais",
        )

    if not normalizar:
        return s.astype(np.float32)

    metodo = cfg["normalizacao"]
    rms_alvo = cfg.get("rms_alvo") if metodo == "rms" else None
    s = normalizar_volume(s, metodo=metodo, rms_alvo=rms_alvo)

    return s.astype(np.float32)


# Saturação e fala cortada são critérios da classe 1 e excluem. O mesmo bloco do config traz o
# limite da duração (`classe_3_duracao_contada_acima_de_s`): acima dele a gravação fica na
# análise (classe 3) e é contada (campo 21). Valor nulo não é aplicado, e o lote oficial recusa
# rodar (`exigir_criterios_da_classe_1`).
DURACAO_DA_CLASSE_3 = "classe_3_duracao_contada_acima_de_s"
CRITERIOS_DA_CLASSE_1 = ("saturacao", "fala_cortada", DURACAO_DA_CLASSE_3)
SINAL_DE_DURACAO = "duracao_acima_do_limite"
PONTAS_DA_FALA_CORTADA = ("inicio_s", "fim_s")
TETO_DE_AMOSTRA = 32767.0 / 32768.0
TIPO_DO_CRITERIO = {"saturacao": "saturada", "fala_cortada": "fala cortada"}
PAPEL_DO_CRITERIO = {"saturacao": "exclui", "fala_cortada": "exclui",
                     DURACAO_DA_CLASSE_3: "não exclui: a gravação fica (classe 3) e é contada"}
MOTIVO_SEM_VALOR = (
    "valor não fixado em audio.criterios_da_classe_1 do config.yaml; o programa não usa "
    "valor padrão")


class CriteriosDaClasse1SemValor(ValueError):
    """Trava: algum critério da classe 1 não tem valor fixado no config."""


def _numero_nao_negativo(valor, nome):
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ValueError("audio.criterios_da_classe_1.{} precisa ser número ou nulo; "
                         "veio {!r}.".format(nome, valor))
    valor = float(valor)
    if not np.isfinite(valor) or valor < 0:
        raise ValueError("audio.criterios_da_classe_1.{} precisa ser número finito e "
                         "não negativo; veio {!r}.".format(nome, valor))
    return valor


def criterios_da_classe_1(config):
    """Os valores do bloco `audio.criterios_da_classe_1` lidos do config, conferidos.

    Devolve {critério: valor ou None}; `fala_cortada` é {inicio_s, fim_s} ou None se alguma das
    duas pontas estiver sem valor. Bloco ausente vale o mesmo que todos nulos. Chave
    desconhecida, texto ou número negativo levantam ValueError.
    """
    bloco = (config.get("audio") or {}).get("criterios_da_classe_1")
    if bloco is None:
        bloco = {}
    if not isinstance(bloco, dict):
        raise ValueError("audio.criterios_da_classe_1 precisa ser um mapa; veio {!r}."
                         .format(bloco))
    desconhecidas = sorted(set(bloco) - set(CRITERIOS_DA_CLASSE_1))
    if desconhecidas:
        raise ValueError("audio.criterios_da_classe_1 tem chave(s) desconhecida(s): {}. "
                         "Valem {}.".format(desconhecidas, list(CRITERIOS_DA_CLASSE_1)))
    saida = {}
    for nome in ("saturacao", DURACAO_DA_CLASSE_3):
        v = bloco.get(nome)
        saida[nome] = None if v is None else _numero_nao_negativo(v, nome)
    corte = bloco.get("fala_cortada")
    if corte is None:
        saida["fala_cortada"] = None
    else:
        if not isinstance(corte, dict) or set(corte) != set(PONTAS_DA_FALA_CORTADA):
            raise ValueError("audio.criterios_da_classe_1.fala_cortada precisa ser "
                             "{{inicio_s, fim_s}}; veio {!r}.".format(corte))
        pontas = {p: (None if corte[p] is None
                      else _numero_nao_negativo(corte[p], "fala_cortada." + p))
                  for p in PONTAS_DA_FALA_CORTADA}
        saida["fala_cortada"] = None if any(v is None for v in pontas.values()) else pontas
    return saida


def criterios_sem_valor(config):
    """Os critérios da classe 1 ainda sem valor fixado, na ordem declarada."""
    valores = criterios_da_classe_1(config)
    return [nome for nome in CRITERIOS_DA_CLASSE_1 if valores[nome] is None]


def exigir_criterios_da_classe_1(config, onde="o lote oficial"):
    """Trava: recusa, com o motivo, enquanto algum critério estiver sem valor."""
    faltam = criterios_sem_valor(config)
    if faltam:
        raise CriteriosDaClasse1SemValor(
            "{} não roda: os critérios da classe 1 {} não têm valor em "
            "audio.criterios_da_classe_1 do config.yaml. Sem eles a exclusão "
            "registrada (campo 21) não pode ser aplicada, e o programa não usa valor "
            "padrão.".format(onde.capitalize(), ", ".join(faltam)))


def declaracao_dos_criterios_da_classe_1(config):
    """O que a leitura aplicou e o que não aplicou, para ir ao resultado."""
    valores = criterios_da_classe_1(config)
    return {
        "valores": valores,
        "aplicados": [n for n in CRITERIOS_DA_CLASSE_1 if valores[n] is not None],
        "nao_aplicados": {n: MOTIVO_SEM_VALOR for n in CRITERIOS_DA_CLASSE_1
                          if valores[n] is None},
        "papel": dict(PAPEL_DO_CRITERIO),
    }


def medir_criterios_da_classe_1(sinal, taxa_origem, config):
    """As medidas da gravação guardada, antes da normalização: fração de amostras no teto do
    formato de 16 bits, folga de silêncio no começo e no fim e duração depois do corte."""
    cfg = config["audio"]
    s = para_float_mono(sinal, mono=True)
    fracao = float(np.count_nonzero(np.abs(s) >= TETO_DE_AMOSTRA) / s.size)
    taxa_alvo = cfg["taxa_amostragem"]
    r = librosa.resample(s, orig_sr=taxa_origem, target_sr=taxa_alvo) \
        if taxa_origem != taxa_alvo else s
    if float(np.abs(r).max()) == 0.0:
        return {"fracao_no_teto": fracao, "folga_inicio_s": 0.0, "folga_fim_s": 0.0,
                "duracao_apos_corte_s": 0.0}
    top_db = cfg["cortar_silencio"]["top_db"]
    _, (ini, fim) = librosa.effects.trim(r, top_db=top_db)
    medidas = {"fracao_no_teto": fracao,
               "folga_inicio_s": float(ini) / taxa_alvo,
               "folga_fim_s": float(len(r) - fim) / taxa_alvo,
               "duracao_apos_corte_s": float(fim - ini) / taxa_alvo}
    # Protocolo, seção 9: a folga das bordas é medida contra o piso de ruído da própria
    # gravação; o corte que mede os 0,25 s de som continua a `top_db` abaixo do pico.
    bordas = cfg.get("bordas")
    if bordas and bordas.get("metodo") == "piso_de_ruido":
        nova = folgas_contra_o_piso(r, taxa_alvo, top_db, bordas)
        medidas["folga_inicio_s"] = nova["folga_inicio_s"]
        medidas["folga_fim_s"] = nova["folga_fim_s"]
    return medidas


# Quadros do corte das pontas (Protocolo, seção 9): 2.048 amostras com passo de 512, os do
# `librosa.effects.trim`.
QUADRO_DAS_BORDAS = 2048
PASSO_DAS_BORDAS = 512


def folgas_contra_o_piso(r, taxa, top_db, bordas):
    """Folga de silêncio no começo e no fim, medida contra o piso de ruído.

    O piso é o percentil `percentil_do_piso` do nível (dB) dos quadros: os quadros mais fracos
    da própria gravação. Um quadro é fala quando passa do maior entre `piso + margem_db` e `pico
    - top_db`. O segundo termo devolve a medida de referência quando o ruído é baixo; o primeiro
    impede que ruído de fundo a menos de `top_db` do pico conte como som e reprove a borda
    (Protocolo, seção 9). A conversão de quadro para amostra é a do `librosa.effects.trim`.

    Quando nenhum quadro passa de `piso + margem_db`, os quadros do percentil não são mais
    fracos que o som: é o som longo e contínuo, que ocupa mais de `100 - percentil_do_piso` %
    dos quadros. O piso é então procurado nos quadros ainda mais fracos, pelos percentis de
    `percentis_quando_o_piso_nao_separa`, em ordem, até algum quadro passar do limiar; se nenhum
    separa (som do começo ao fim), vale o limiar `pico - top_db`, e a borda é a da medida de
    referência. Sem esse passo, um som contínuo de mais de 10 s com silêncio real nas bordas
    saía com folga 0 nas duas pontas, como fala cortada, contra o campo 21 (classe 3).

    Por fim, as duas bordas são comparadas. O silêncio de cada uma é medido pelo quantil
    `quantil_do_silencio_da_borda` do nível dos quadros que ficaram fora da fala naquela ponta.
    Se o silêncio de uma ponta passa o da outra em mais de `desnivel_maximo_entre_as_bordas_db`,
    os quadros "silenciosos" daquela ponta não estão no piso de ruído: é o caso da fala cortada
    com um começo fraco e pouco silêncio no fim, em que os quadros mais fracos da gravação caem
    dentro da fala. Essa ponta é medida de novo com o limiar `silêncio da outra ponta + margem_db`
    (nunca abaixo de `pico - top_db`). O quantil alto deixa de fora a rampa de abertura do
    microfone, que põe quadros quase nulos no começo. A ponta só é medida de novo quando o
    silêncio dela fica a menos de `distancia_maxima_do_pico_para_medir_de_novo_db` do pico: um
    trecho tão perto do pico é fala fraca, e ruído de sala mais longe do pico (a faixa para a
    qual o piso existe) não reprova fala inteira quando muda de nível entre as pontas.

    Em cada percentil, a separação só vale se deixar pelo menos
    `minimo_de_quadros_consecutivos_na_separacao` quadros seguidos acima do limiar (8 passos de
    512 amostras são 0,256 s, o mínimo de som do campo 21). Sem isso, quando o silêncio real
    ocupa menos de 5 % dos quadros, o percentil 5 cai dentro da fala, um único quadro de pico
    passa do limiar e a fala cortada ganhava folga enorme nas duas pontas.
    """
    percentil = float(bordas["percentil_do_piso"])
    margem = float(bordas["margem_db"])
    rms = librosa.feature.rms(y=r, frame_length=QUADRO_DAS_BORDAS,
                              hop_length=PASSO_DAS_BORDAS)[0]
    db = librosa.amplitude_to_db(rms, ref=1.0, top_db=None)
    pico = float(db.max())
    minimo = int(bordas.get("minimo_de_quadros_consecutivos_na_separacao", 1))
    piso_separa = True
    for p in [percentil] + [float(x) for x in bordas.get(
            "percentis_quando_o_piso_nao_separa", ())]:
        piso = float(np.percentile(db, p))
        limiar = max(piso + margem, pico - float(top_db))
        acima = db > limiar
        fala = np.flatnonzero(acima)
        if fala.size and _maior_sequencia(acima) >= minimo:
            break
    else:
        piso_separa = False
        limiar = pico - float(top_db)
        fala = np.flatnonzero(db > limiar)
    if fala.size == 0:
        return {"folga_inicio_s": 0.0, "folga_fim_s": 0.0,
                "piso_db": piso, "limiar_das_bordas_db": limiar,
                "percentil_do_piso_usado": p, "piso_separa_o_som": piso_separa}
    primeiro, ultimo, remedida = _conferir_as_duas_bordas(
        db, int(fala[0]), int(fala[-1]), margem, pico - float(top_db), bordas, pico=pico)
    ini = int(librosa.frames_to_samples(primeiro, hop_length=PASSO_DAS_BORDAS))
    fim = min(len(r), int(librosa.frames_to_samples(ultimo + 1,
                                                    hop_length=PASSO_DAS_BORDAS)))
    return {"folga_inicio_s": float(ini) / taxa,
            "folga_fim_s": float(len(r) - fim) / taxa,
            "piso_db": piso, "limiar_das_bordas_db": limiar,
            "percentil_do_piso_usado": p, "piso_separa_o_som": piso_separa,
            "borda_medida_de_novo": remedida}


def _maior_sequencia(mascara):
    """O maior número de valores verdadeiros seguidos em `mascara`."""
    m = np.concatenate([[0], np.asarray(mascara, dtype=np.int8), [0]])
    d = np.diff(m)
    inicios, fins = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return int((fins - inicios).max()) if inicios.size else 0


def _conferir_as_duas_bordas(db, primeiro, ultimo, margem, limiar_do_pico, bordas, pico=None):
    """(primeiro, último quadro de fala, ponta medida de novo ou None): compara o silêncio das
    duas pontas e mede de novo a ponta cujo silêncio está acima do da outra em mais do desnível
    máximo e a menos da distância máxima do pico (docstring de `folgas_contra_o_piso`). Sem
    silêncio numa das pontas, nada muda: a folga daquela ponta já é 0."""
    desnivel = bordas.get("desnivel_maximo_entre_as_bordas_db")
    if desnivel is None or primeiro == 0 or ultimo >= db.size - 1:
        return primeiro, ultimo, None
    quantil = float(bordas["quantil_do_silencio_da_borda"])
    no_inicio = float(np.percentile(db[:primeiro], quantil))
    no_fim = float(np.percentile(db[ultimo + 1:], quantil))
    distancia = bordas.get("distancia_maxima_do_pico_para_medir_de_novo_db")
    perto = (-np.inf if distancia is None
             else float(db.max() if pico is None else pico) - float(distancia))
    if no_inicio > no_fim + float(desnivel) and no_inicio >= perto:
        acima = np.flatnonzero(db[:primeiro] > max(no_fim + margem, limiar_do_pico))
        return (int(acima[0]) if acima.size else primeiro), ultimo, "inicio"
    if no_fim > no_inicio + float(desnivel) and no_fim >= perto:
        acima = np.flatnonzero(db[ultimo + 1:] > max(no_inicio + margem, limiar_do_pico))
        return primeiro, (ultimo + 1 + int(acima[-1]) if acima.size else ultimo), "fim"
    return primeiro, ultimo, None


def reprovacoes_da_classe_1(medidas, valores):
    """[(critério, texto)] dos critérios com valor em que a gravação reprova.

    Critério sem valor não entra aqui (`declaracao_dos_criterios_da_classe_1` diz que ficou
    sem aplicação). A duração acima do limite não reprova (`duracao_acima_do_limite`).
    """
    saida = []
    if valores["saturacao"] is not None and medidas["fracao_no_teto"] > valores["saturacao"]:
        saida.append(("saturacao", "fração no teto {:.4f} acima de {:.4f}".format(
            medidas["fracao_no_teto"], valores["saturacao"])))
    corte = valores["fala_cortada"]
    if corte is not None and (medidas["folga_inicio_s"] < corte["inicio_s"]
                              or medidas["folga_fim_s"] < corte["fim_s"]):
        saida.append(("fala_cortada", "folga de {:.3f} s no início e {:.3f} s no fim, "
                      "mínimo {:.3f} s e {:.3f} s".format(
                          medidas["folga_inicio_s"], medidas["folga_fim_s"],
                          corte["inicio_s"], corte["fim_s"])))
    return saida


def duracao_acima_do_limite(medidas, valores):
    """{"duracao_acima_do_limite": bool}: a gravação tem mais de
    `classe_3_duracao_contada_acima_de_s` de som depois do corte das pontas.

    Campo 21: a gravação fica na análise (classe 3), e o número delas é relatado. Sem valor
    fixado, a marca é False e `declaracao_dos_criterios_da_classe_1` diz que o critério ficou
    sem valor.
    """
    limite = valores[DURACAO_DA_CLASSE_3]
    return {SINAL_DE_DURACAO: bool(limite is not None
                                   and medidas["duracao_apos_corte_s"] > limite)}


def aplicar_criterios_da_classe_1(sinal, taxa_origem, config):
    """Levanta AudioInvalido (tipo do critério) se a gravação reprova num critério que exclui e tem
    valor fixado; devolve as medidas quando passa, com a marca `duracao_acima_do_limite`.
    """
    medidas = medir_criterios_da_classe_1(sinal, taxa_origem, config)
    valores = criterios_da_classe_1(config)
    reprovadas = reprovacoes_da_classe_1(medidas, valores)
    if reprovadas:
        criterio, texto = reprovadas[0]
        raise AudioInvalido("Classe 1 ({}): {}.".format(TIPO_DO_CRITERIO[criterio], texto),
                            tipo=TIPO_DO_CRITERIO[criterio])
    medidas.update(duracao_acima_do_limite(medidas, valores))
    return medidas


def carregar_audio_bruto(caminho):
    """(sinal, taxa) do arquivo, na taxa e nos canais originais, sem padronizar."""
    if not Path(caminho).exists():
        raise FileNotFoundError("Arquivo de áudio não encontrado: {}".format(caminho))
    sufixo = Path(caminho).suffix.lower()
    if sufixo in FORMATOS_PELO_AV:
        return _carregar_com_av(caminho)
    try:
        return librosa.load(caminho, sr=None, mono=False)
    except Exception as erro:
        if sufixo not in FORMATOS_DIRETOS:
            try:
                return _carregar_com_av(caminho)
            except AudioInvalido:
                raise AudioInvalido(_mensagem_de_leitura(caminho, erro), tipo="não abre") from erro
        raise AudioInvalido(_mensagem_de_leitura(caminho, erro), tipo="não abre") from erro


def preprocessar_arquivo(caminho, config, normalizar=True, classe_1=False,
                         medidas_da_classe_1=None):
    """Carrega um arquivo de áudio do disco e o padroniza.

    O arquivo é lido na taxa e nos canais originais, e a padronização é a de
    `preprocessar_sinal`. Com `classe_1=True`, os critérios da classe 1 são aplicados ao
    áudio lido, e as medidas vão para `medidas_da_classe_1` (dicionário), se dado.
    """
    sinal, taxa_origem = carregar_audio_bruto(caminho)
    preprocessado = preprocessar_sinal(sinal, taxa_origem, config, normalizar=normalizar)
    if classe_1:
        medidas = aplicar_criterios_da_classe_1(sinal, taxa_origem, config)
        if medidas_da_classe_1 is not None:
            medidas_da_classe_1.update(medidas)
    return preprocessado


def _carregar_com_av(caminho):
    """Decodifica com `av` e devolve (sinal, taxa original), no formato do librosa com
    mono=False: `(n,)` para um canal e `(canais, n)` para mais de um, float32.
    """
    try:
        import av  # só é preciso para os formatos de `FORMATOS_PELO_AV`
    except ImportError as erro:
        raise AudioInvalido(
            "O arquivo {!r} está num formato que precisa do pacote `av` para ser "
            "lido (o leitor nativo não abre {}), e ele não está instalado. Instale "
            "com `pip install av`.".format(
                Path(caminho).name, Path(caminho).suffix.lower() or "este formato"
            ),
            tipo="não abre",
        ) from erro

    quadros = []
    try:
        with av.open(str(caminho)) as recipiente:
            if not recipiente.streams.audio:
                raise AudioInvalido(
                    "O arquivo {!r} foi aberto, mas não tem trilha de áudio.".format(
                        Path(caminho).name),
                    tipo="não abre",
                )
            fluxo = recipiente.streams.audio[0]
            taxa_origem = int(fluxo.rate)
            # float planar, na taxa e nos canais originais
            reamostrador = av.audio.resampler.AudioResampler(
                format="fltp", layout=fluxo.layout.name, rate=taxa_origem
            )
            for quadro in recipiente.decode(audio=0):
                for convertido in reamostrador.resample(quadro):
                    quadros.append(convertido.to_ndarray())
    except AudioInvalido:
        raise
    except Exception as erro:
        raise AudioInvalido(
            "O arquivo de áudio {!r} não pôde ser lido; parece corrompido ou "
            "incompleto ({}).".format(Path(caminho).name, erro),
            tipo="não abre",
        ) from erro

    if not quadros:
        raise AudioInvalido(
            "O arquivo de áudio {!r} abriu e não trouxe nenhuma amostra.".format(
                Path(caminho).name),
            tipo="não abre",
        )

    sinal = np.concatenate(quadros, axis=-1).astype(np.float32, copy=False)
    if sinal.shape[0] == 1:
        sinal = sinal[0]  # mono como (n,), igual ao librosa
    return sinal, taxa_origem


# Formatos que o libsndfile (via soundfile/librosa) lê direto, inclusive .opus.
FORMATOS_DIRETOS = (".wav", ".flac", ".ogg", ".opus", ".aiff", ".aif", ".au",
                    ".caf", ".mp3", ".w64", ".aifc")


def _mensagem_de_leitura(caminho, erro):
    """Mensagem de falha de leitura: o arquivo, o erro e os formatos lidos."""
    nome = Path(caminho).name
    sufixo = Path(caminho).suffix.lower()
    partes = ["O arquivo de áudio {!r} não pôde ser lido: {}".format(nome, erro)]
    if sufixo and sufixo not in FORMATOS_DIRETOS and sufixo not in FORMATOS_PELO_AV:
        partes.append(
            "O formato {} não está entre os que o programa lê. Lidos diretamente: {}. "
            "Lidos pelo pacote `av`: {}.".format(
                sufixo, ", ".join(FORMATOS_DIRETOS), ", ".join(FORMATOS_PELO_AV)))
    else:
        partes.append("O formato é reconhecido; o arquivo pode estar corrompido ou "
                      "incompleto.")
    return " ".join(partes)
