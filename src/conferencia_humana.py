"""Escuta das gravações (classe 2) e marcação manual do começo da fala.

Pré-registro, campos 06, 08, 17 e 21; Protocolo detalhado, seções 1 e 3.

Escuta. Antes de qualquer resultado sobre um participante, o pesquisador ouve todas as
gravações dele que passaram pela classe 1, vendo só um código opaco. A ficha tem três itens
(há fala do adolescente; há voz de outra pessoa; a fala parece cortada) e a marca "incerta".
Sem fala do adolescente ou com voz de outra pessoa: classe 2, a gravação sai das três
condições. Fala cortada: só descritiva (a exclusão é da classe 1). Incerta: fica na análise,
vai para a segunda escuta e entra na sensibilidade do campo 23, item 6.

Segunda escuta. A pesquisadora responsável, ou um segundo ouvinte designado por ela, repete
a escuta em 20% das gravações de cada participante, sorteadas com semente registrada, e em
toda gravação marcada como incerta. A concordância é calculada só nas sorteadas, por item, e
não muda a classificação.

Começo da fala. O pesquisador marca o começo em 20% das gravações de consistência de cada
participante, sorteadas. A diferença absoluta entre o começo manual e o automático sai com a
mediana, os percentis e os casos extremos, como descrição da concordância; ela não muda o
critério do começo (campo 17).

Arquivos da escuta de um participante, sob a pasta de dados (identificam participante e
arquivo, e por isso não vão para os resultados):
  store/escuta/<código>/mapa_cego.json         código opaco de cada gravação
  store/escuta/<código>/escutas.jsonl          uma linha por ficha, só acrescentada
  store/escuta/<código>/sorteio_escuta20.json  registro do sorteio da segunda escuta
  store/escuta/<código>/sorteio_onset20.json   registro do sorteio da marcação manual
"""
import datetime
import hashlib
import math
import random

FRACAO_DA_AMOSTRA = 0.20

ITENS_DA_FICHA = (
    "tem_fala_do_adolescente",
    "tem_voz_de_outra_pessoa",
    "esta_cortada",
)
RESPOSTAS = ("sim", "nao")

# O que a ferramenta mostra a quem ouve (Protocolo, seção 1).
CAMPOS_VISIVEIS_AO_OUVINTE = ("id_cego", "audio")

SEMENTE_DO_ESTUDO = "afi-2026"
TIPOS_DE_SORTEIO = {"escuta20": "segunda escuta", "onset20": "marcação manual do começo"}
BYTES_DA_SEMENTE = 8
SESSOES_DE_CONSISTENCIA = (3, 4)

PAPEIS_DE_OUVINTE = ("pesquisador", "segunda_ouvinte")
PASTA_DA_ESCUTA = "escuta"
MOTIVO_SEM_FALA = "classe 2: sem fala do adolescente (escuta)"
MOTIVO_DA_OUTRA_VOZ = "classe 2: voz de outra pessoa (escuta)"
MOTIVO_DA_INCERTA = "marcada como incerta na escuta: fica na análise principal"
MOTIVO_ENGENHARIA = "gravações de engenharia: a escuta é das gravações de participante"
MOTIVO_DISPENSADA = ("escuta dispensada por `escuta.exigir: false` no config, que só os "
                     "bancos sintéticos dos testes usam: a classe 2 não foi aplicada")


class EscutaIncompleta(RuntimeError):
    """A escuta do participante ainda não cobre todas as gravações que precisa cobrir."""


def escuta_exigida(config):
    """A escuta de todas as gravações é condição para o resultado de um participante
    (Protocolo, seção 1). Só `escuta.exigir: false` no config a dispensa."""
    return ((config or {}).get("escuta") or {}).get("exigir", True) is not False


# Sorteios de 20% (campo 08; Protocolo, seção 3)

def texto_da_semente(tipo, codigo):
    """'afi-2026|<tipo>|<código>' para `tipo` em `TIPOS_DE_SORTEIO`."""
    if tipo not in TIPOS_DE_SORTEIO:
        raise ValueError("tipo de sorteio {!r} fora de {}".format(tipo, sorted(TIPOS_DE_SORTEIO)))
    codigo = "" if codigo is None else str(codigo).strip()
    if not codigo:
        raise ValueError("O código do participante é obrigatório no sorteio de 20%.")
    return "{}|{}|{}".format(SEMENTE_DO_ESTUDO, tipo, codigo)


def semente_inteira(texto):
    """Os oito primeiros bytes do SHA-256 do texto (UTF-8), como inteiro sem sinal
    big-endian."""
    if texto is None or str(texto).strip() == "":
        raise ValueError("A semente é obrigatória.")
    return int.from_bytes(hashlib.sha256(str(texto).encode("utf-8")).digest()[:BYTES_DA_SEMENTE],
                          "big")


def tamanho_da_amostra(n, fracao=FRACAO_DA_AMOSTRA):
    """20% do universo, arredondado para cima; 0 com universo vazio."""
    if n <= 0:
        return 0
    return math.ceil(fracao * n)


def sorteio_de_vinte_por_cento(tipo, codigo, universo, quando=None):
    """Um sorteio de 20% de um participante, com o registro completo.

    `universo` são os identificadores das gravações do participante no banco depois da
    classe 1 (para `onset20`, as das sessões 3 e 4). O sorteio usa
    `random.Random(semente).sample` sobre os identificadores em ordem lexicográfica, sem
    reposição. O registro traz a data, o código, o tamanho do universo, o SHA-256 da lista
    ordenada (um identificador por linha) e a lista sorteada.
    """
    texto = texto_da_semente(tipo, codigo)
    universo = [str(i) for i in universo]
    ordenado = sorted(set(universo))
    if len(ordenado) != len(universo):
        raise ValueError("O universo tem identificadores repetidos.")
    k = tamanho_da_amostra(len(ordenado))
    inteiro = semente_inteira(texto)
    sorteadas = sorted(random.Random(inteiro).sample(ordenado, k)) if k else []
    return {"tipo": tipo, "codigo": str(codigo).strip(), "semente_texto": texto,
            "semente_inteira": inteiro, "n_universo": len(ordenado),
            "sha256_do_universo": hashlib.sha256(
                "".join(i + "\n" for i in ordenado).encode("utf-8")).hexdigest(),
            "n_sorteadas": k, "sorteadas": sorteadas,
            "sorteado_em": _carimbo(quando)}


# Ficha da escuta

def id_cego(id_original, semente):
    """Código opaco: não revela participante, frase nem ordem."""
    if semente is None or str(semente).strip() == "":
        raise ValueError("A semente é obrigatória.")
    return hashlib.sha256("{}|{}".format(semente, id_original).encode()).hexdigest()[:12]


def apresentar_ao_ouvinte(registro, semente):
    """O que a ferramenta mostra: o código opaco e o áudio. Qualquer outro campo de
    `registro` (frase pedida, sessão, previsão, acerto, índice) fica de fora."""
    return {"id_cego": id_cego(registro["id"], semente), "audio": registro["audio"]}


def _carimbo(quando):
    if quando is None:
        quando = datetime.datetime.now(datetime.timezone.utc)
    if not isinstance(quando, datetime.datetime) or quando.tzinfo is None:
        raise ValueError("quando precisa ser datetime com fuso; recebido {!r}.".format(quando))
    return quando.isoformat(timespec="seconds")


def registrar_escuta(id_cego_, ouvinte, respostas, quando=None, incerta=False):
    """Uma ficha: os três itens, cada um "sim" ou "nao", a marca `incerta` e a data."""
    if set(respostas) != set(ITENS_DA_FICHA):
        raise ValueError("A ficha tem três itens fechados ({}); recebido: {}.".format(
            ", ".join(ITENS_DA_FICHA), sorted(respostas)))
    for item, valor in respostas.items():
        if valor not in RESPOSTAS:
            raise ValueError("{}: resposta {!r} fora de {}.".format(item, valor, RESPOSTAS))
    if not isinstance(incerta, bool):
        raise ValueError("incerta precisa ser True ou False; recebido {!r}.".format(incerta))
    return {"id_cego": id_cego_, "ouvinte": ouvinte, "registrado_em": _carimbo(quando),
            "respostas": {i: respostas[i] for i in ITENS_DA_FICHA}, "incerta": incerta}


def classe_pela_escuta(respostas, incerta=False):
    """(classe, motivo) de uma ficha; classe None quando a gravação fica (campo 21).

    Sem fala do adolescente ou com voz de outra pessoa: classe 2. A gravação marcada
    como incerta fica. A resposta sobre fala cortada não exclui.
    """
    if set(respostas) != set(ITENS_DA_FICHA):
        raise ValueError("respostas fora da ficha: {}".format(sorted(respostas)))
    if incerta:
        return None, MOTIVO_DA_INCERTA
    if respostas["tem_fala_do_adolescente"] == "nao":
        return 2, MOTIVO_SEM_FALA
    if respostas["tem_voz_de_outra_pessoa"] == "sim":
        return 2, MOTIVO_DA_OUTRA_VOZ
    return None, ""


# Concordância entre a escuta e a segunda escuta (campo 06)

def _kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in RESPOSTAS)
    if pe == 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def concordancia_da_escuta(escutas_a, escutas_b):
    """Concordância por item entre dois ouvintes, nas gravações que os dois ouviram:
    proporção de concordância e kappa de Cohen. Quando o item não varia, o kappa sai
    como não calculável, ao lado da proporção."""
    a = {e["id_cego"]: e["respostas"] for e in escutas_a}
    b = {e["id_cego"]: e["respostas"] for e in escutas_b}
    comuns = sorted(set(a) & set(b))
    if not comuns:
        raise ValueError("Nenhuma gravação ouvida pelos dois ouvintes.")
    saida = {"n": len(comuns), "por_item": {}}
    for item in ITENS_DA_FICHA:
        xa = [a[i][item] for i in comuns]
        xb = [b[i][item] for i in comuns]
        kappa = _kappa(xa, xb)
        saida["por_item"][item] = {
            "proporcao": sum(x == y for x, y in zip(xa, xb)) / len(comuns),
            "kappa_de_cohen": kappa,
            "kappa_calculavel": kappa is not None,
        }
    return saida


# Começo da fala: marcação manual e concordância com o automático (campo 17)

def registrar_inicio(id_cego_, ouvinte, inicio_ms, quando=None):
    """Uma marcação manual do começo da fala, em ms desde o começo do arquivo."""
    v = float(inicio_ms)
    if not math.isfinite(v) or v < 0:
        raise ValueError("inicio_ms precisa ser número finito ≥ 0; recebido {!r}.".format(inicio_ms))
    return {"id_cego": id_cego_, "ouvinte": ouvinte, "inicio_ms": v,
            "registrado_em": _carimbo(quando)}


def inicio_automatico_ms(sinal, taxa, top_db):
    """O começo que o programa usa: o corte por energia de `src.preprocess`
    (`librosa.effects.trim` com `audio.cortar_silencio.top_db`), em ms."""
    import librosa
    import numpy as np
    _, (ini, _fim) = librosa.effects.trim(np.asarray(sinal, dtype=np.float32), top_db=top_db)
    return 1000.0 * ini / float(taxa)


def _percentil(ordenados, q):
    if len(ordenados) == 1:
        return ordenados[0]
    posicao = (len(ordenados) - 1) * q / 100.0
    baixo = math.floor(posicao)
    alto = min(baixo + 1, len(ordenados) - 1)
    return ordenados[baixo] + (ordenados[alto] - ordenados[baixo]) * (posicao - baixo)


def discordancia_do_inicio(manual_ms, automatico_ms):
    """Diferença absoluta em ms entre o começo manual e o automático: mediana, percentis
    e casos extremos (campo 17)."""
    comuns = sorted(set(manual_ms) & set(automatico_ms))
    if not comuns:
        raise ValueError("Nenhuma gravação com os dois começos.")
    dif = {i: abs(float(manual_ms[i]) - float(automatico_ms[i])) for i in comuns}
    v = sorted(dif.values())
    meio = len(v) // 2
    mediana = v[meio] if len(v) % 2 else (v[meio - 1] + v[meio]) / 2.0
    extremos = sorted(dif, key=lambda i: (-dif[i], i))[:3]
    return {"n": len(v), "por_gravacao_ms": dif, "mediana_ms": mediana,
            "percentis_ms": {str(q): _percentil(v, q) for q in (10, 25, 75, 90)},
            "maximo_ms": v[-1],
            "casos_extremos": [{"id_cego": i, "diferenca_ms": dif[i]} for i in extremos]}


# A escuta de um participante no banco

def _pasta(config, pessoa):
    from src import io_store
    io_store.validar_nome_de_pessoa(pessoa)
    return io_store.pasta_store(config) / PASTA_DA_ESCUTA / pessoa


def _semente_do_codigo_cego(pessoa):
    return "{}|codigo_cego|{}".format(SEMENTE_DO_ESTUDO, pessoa)


def _ler_json(caminho):
    import json
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def _gravar_json_novo(caminho, valor):
    """Grava um arquivo que não pode existir antes (0600)."""
    import json
    import os
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "x", encoding="utf-8") as f:
        json.dump(valor, f, ensure_ascii=False, indent=2, sort_keys=True)
    os.chmod(caminho, 0o600)


def _gravacoes_depois_da_classe_1(config, pessoa, sessoes=None):
    """Os arquivos do participante que passam pela classe 1, em ordem."""
    from src import io_store
    from src.preprocess import AudioInvalido, preprocessar_arquivo
    arquivos = []
    for exemplo in io_store.listar_exemplos(config, pessoa):
        if sessoes is not None and exemplo.get("sessao") not in sessoes:
            continue
        try:
            preprocessar_arquivo(exemplo["caminho"], config, classe_1=True)
        except AudioInvalido:
            continue
        arquivos.append(exemplo["caminho"].name)
    return sorted(arquivos)


def _ja_tem_resultado(config, pessoa):
    """Motivo, se o sistema já produziu resultado sobre o participante; senão ''."""
    from src import avaliacoes_do_teste, io_store
    if avaliacoes_do_teste.vezes_avaliado(config, pessoa) > 0:
        return "as gravações de teste de {} já foram avaliadas".format(pessoa)
    if (io_store.pasta_store(config) / "modelos" / pessoa).exists():
        return "já existe modelo treinado para {}".format(pessoa)
    return ""


def preparar_escuta(config, pessoa, quando=None):
    """Monta o mapa de códigos opacos das gravações do participante.

    Recusa se o sistema já produziu resultado sobre ele: a escuta vem antes de qualquer
    resultado, e a ferramenta não abre gravações de quem já tem resultado.
    """
    motivo = _ja_tem_resultado(config, pessoa)
    if motivo:
        raise ValueError("A escuta não pode começar: {}.".format(motivo))
    pasta = _pasta(config, pessoa)
    semente = _semente_do_codigo_cego(pessoa)
    universo = _gravacoes_depois_da_classe_1(config, pessoa)
    mapa = {id_cego(a, semente): a for a in universo}
    if len(mapa) != len(universo):
        raise ValueError("Dois arquivos deram o mesmo código opaco; nada foi gravado.")
    caminho = pasta / "mapa_cego.json"
    if caminho.exists():
        if _ler_json(caminho)["mapa"] != mapa:
            raise ValueError("O mapa de códigos de {} já existe e as gravações mudaram "
                             "desde a preparação. Nada foi reescrito.".format(pessoa))
    else:
        _gravar_json_novo(caminho, {"pessoa": pessoa, "preparado_em": _carimbo(quando),
                                    "mapa": mapa})
    return apresentar_para_escuta(config, pessoa, "pesquisador")


def _mapa(config, pessoa):
    caminho = _pasta(config, pessoa) / "mapa_cego.json"
    if not caminho.exists():
        raise ValueError("A escuta de {} não foi preparada (preparar_escuta).".format(pessoa))
    return _ler_json(caminho)["mapa"]


def _escutas(config, pessoa):
    import json
    caminho = _pasta(config, pessoa) / "escutas.jsonl"
    if not caminho.exists():
        return []
    with open(caminho, encoding="utf-8") as f:
        return [json.loads(t) for t in f if t.strip()]


def _sorteio(config, pessoa, tipo="escuta20"):
    caminho = _pasta(config, pessoa) / "sorteio_{}.json".format(tipo)
    return _ler_json(caminho) if caminho.exists() else None


def gravacoes_da_segunda_escuta(config, pessoa):
    """(sorteadas, incertas fora do sorteio): o que a segunda ouvinte ouve (campo 21;
    Protocolo, seção 1). Exige o sorteio feito."""
    sorteio = _sorteio(config, pessoa)
    if sorteio is None:
        raise ValueError("O sorteio da segunda escuta de {} ainda não foi feito.".format(pessoa))
    mapa = _mapa(config, pessoa)
    sorteadas = sorted(sorteio["sorteadas"])
    incertas = sorted(mapa[e["id_cego"]] for e in _escutas(config, pessoa)
                      if e["papel"] == "pesquisador" and e.get("incerta"))
    return sorteadas, [a for a in incertas if a not in set(sorteadas)]


def apresentar_para_escuta(config, pessoa, papel):
    """O que cada ouvinte recebe: código opaco e caminho do áudio de cada gravação.

    O pesquisador recebe todas; a segunda ouvinte, as sorteadas e as incertas.
    """
    if papel not in PAPEIS_DE_OUVINTE:
        raise ValueError("papel {!r} fora de {}".format(papel, PAPEIS_DE_OUVINTE))
    from src import io_store
    mapa = _mapa(config, pessoa)
    if papel == "segunda_ouvinte":
        sorteadas, incertas = gravacoes_da_segunda_escuta(config, pessoa)
        ouve = set(sorteadas) | set(incertas)
        mapa = {c: a for c, a in mapa.items() if a in ouve}
    pasta = io_store.pasta_exemplos(config, pessoa) / pessoa
    return [apresentar_ao_ouvinte({"id": mapa[codigo], "audio": str(pasta / mapa[codigo])},
                                  _semente_do_codigo_cego(pessoa))
            for codigo in sorted(mapa)]


def registrar_escuta_do_participante(config, pessoa, codigo_cego, papel, respostas,
                                     quando=None, incerta=False):
    """Acrescenta uma ficha ao arquivo do participante: uma por gravação e papel, sem
    reescrita. A segunda ouvinte só registra gravação sorteada ou marcada como incerta."""
    import json
    import os
    if papel not in PAPEIS_DE_OUVINTE:
        raise ValueError("papel {!r} fora de {}".format(papel, PAPEIS_DE_OUVINTE))
    mapa = _mapa(config, pessoa)
    if codigo_cego not in mapa:
        raise ValueError("Código {!r} não pertence às gravações de {}.".format(
            codigo_cego, pessoa))
    if papel == "segunda_ouvinte":
        sorteadas, incertas = gravacoes_da_segunda_escuta(config, pessoa)
        if mapa[codigo_cego] not in set(sorteadas) | set(incertas):
            raise ValueError("A segunda ouvinte só registra gravações sorteadas ou "
                             "marcadas como incertas.")
    for e in _escutas(config, pessoa):
        if e["id_cego"] == codigo_cego and e["papel"] == papel:
            raise ValueError("Já há ficha de {} para este código; nada foi reescrito."
                             .format(papel))
    registro = registrar_escuta(codigo_cego, papel, respostas, quando=quando, incerta=incerta)
    registro["papel"] = papel
    caminho = _pasta(config, pessoa) / "escutas.jsonl"
    caminho.parent.mkdir(parents=True, exist_ok=True)
    novo = not caminho.exists()
    with open(caminho, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False, sort_keys=True) + "\n")
    if novo:
        os.chmod(caminho, 0o600)
    return registro


def sortear_segunda_escuta(config, pessoa, quando=None):
    """O sorteio de 20% da segunda escuta: depois da escuta do pesquisador de todas as
    gravações do participante, uma vez só (campo 08)."""
    mapa = _mapa(config, pessoa)
    ouvidas = {mapa[e["id_cego"]] for e in _escutas(config, pessoa)
               if e["papel"] == "pesquisador"}
    faltam = sorted(set(mapa.values()) - ouvidas)
    if faltam:
        raise EscutaIncompleta("O sorteio da segunda escuta exige a escuta do pesquisador "
                               "de todas as gravações; faltam {}.".format(len(faltam)))
    caminho = _pasta(config, pessoa) / "sorteio_escuta20.json"
    if caminho.exists():
        raise ValueError("O sorteio da segunda escuta de {} já foi feito e não é refeito."
                         .format(pessoa))
    registro = sorteio_de_vinte_por_cento("escuta20", pessoa, sorted(mapa.values()),
                                          quando=quando)
    _gravar_json_novo(caminho, registro)
    return registro


def sortear_marcacao_do_inicio(config, pessoa, quando=None):
    """O sorteio de 20% das gravações de consistência (sessões 3 e 4) para a marcação
    manual do começo da fala, uma vez só (campo 08; Protocolo, seção 3)."""
    caminho = _pasta(config, pessoa) / "sorteio_onset20.json"
    if caminho.exists():
        raise ValueError("O sorteio da marcação manual de {} já foi feito e não é refeito."
                         .format(pessoa))
    universo = _gravacoes_depois_da_classe_1(config, pessoa, sessoes=SESSOES_DE_CONSISTENCIA)
    registro = sorteio_de_vinte_por_cento("onset20", pessoa, universo, quando=quando)
    _gravar_json_novo(caminho, registro)
    return registro


def exigir_sorteio_da_marcacao_do_inicio(config, pessoa, grupo=None):
    """Recusa (`EscutaIncompleta`) calcular o índice de um participante antes do sorteio de
    20 % das gravações de consistência para a marcação manual do começo (campo 08: o sorteio
    vem antes de qualquer cálculo do índice). As gravações de engenharia não passam por ele,
    e `escuta.exigir: false` o dispensa, como dispensa a escuta.
    """
    from src import io_store
    if grupo == "engenharia" or io_store.CODIGO_DE_ENGENHARIA.match(str(pessoa)):
        return
    if not escuta_exigida(config):
        return
    if _sorteio(config, pessoa, "onset20") is None:
        raise EscutaIncompleta(
            "O sorteio de 20 % das gravações de consistência de {} para a marcação manual "
            "do começo ainda não foi feito (`sortear_marcacao_do_inicio`). Ele vem antes de "
            "qualquer cálculo do índice (campo 08).".format(pessoa))


def decisoes_da_escuta(config, pessoa):
    """As decisões da escuta do pesquisador e o relato da segunda escuta.

    Devolve `por_arquivo` {arquivo: {classe, motivo, respostas, incerta,
    fala_cortada_pela_escuta, registrado_em}}, `sem_escuta`, a concordância nas
    sorteadas, as discordâncias, o relato das incertas fora do sorteio e o número de
    exclusões por voz de outra pessoa. A segunda escuta não muda a classificação.
    """
    mapa = _mapa(config, pessoa)
    escutas = _escutas(config, pessoa)
    primeira = {e["id_cego"]: e for e in escutas if e["papel"] == "pesquisador"}
    segunda = {e["id_cego"]: e for e in escutas if e["papel"] == "segunda_ouvinte"}
    por_arquivo = {}
    for codigo, e in primeira.items():
        incerta = bool(e.get("incerta"))
        classe, motivo = classe_pela_escuta(e["respostas"], incerta)
        por_arquivo[mapa[codigo]] = {
            "classe": classe, "motivo": motivo, "respostas": e["respostas"],
            "incerta": incerta,
            "fala_cortada_pela_escuta": e["respostas"]["esta_cortada"] == "sim",
            "registrado_em": e["registrado_em"]}
    sorteio = _sorteio(config, pessoa)
    sorteadas = set(sorteio["sorteadas"]) if sorteio else set()
    codigo_de = {a: c for c, a in mapa.items()}
    codigos_sorteados = {codigo_de[a] for a in sorteadas if a in codigo_de}
    nas_sorteadas = sorted(set(primeira) & set(segunda) & codigos_sorteados)
    concordancia = None
    if nas_sorteadas:
        concordancia = concordancia_da_escuta([primeira[c] for c in nas_sorteadas],
                                              [segunda[c] for c in nas_sorteadas])
    discordancias = []
    for codigo in sorted(set(primeira) & set(segunda)):
        itens = [i for i in ITENS_DA_FICHA
                 if primeira[codigo]["respostas"][i] != segunda[codigo]["respostas"][i]]
        if itens:
            discordancias.append({"arquivo": mapa[codigo], "itens": itens,
                                  "sorteada": codigo in codigos_sorteados})
    incertas = sorted(a for a, d in por_arquivo.items() if d["incerta"])
    incertas_fora = [a for a in incertas if a not in sorteadas]
    datas = sorted(e["registrado_em"] for e in escutas)
    return {"por_arquivo": por_arquivo,
            "sem_escuta": sorted(set(mapa.values()) - set(por_arquivo)),
            "sorteio": ({k: sorteio[k] for k in ("semente_texto", "n_universo",
                                                  "n_sorteadas", "sha256_do_universo",
                                                  "sorteado_em")}
                        if sorteio else None),
            "segunda_escuta_feita": len(segunda),
            "concordancia_nas_sorteadas": concordancia,
            "discordancias": discordancias,
            "incertas": incertas,
            "incertas_fora_do_sorteio": {
                "arquivos": incertas_fora,
                "com_segunda_escuta": sum(1 for a in incertas_fora
                                          if codigo_de[a] in segunda)},
            "exclusoes_por_voz_de_outra_pessoa": sum(
                1 for d in por_arquivo.values() if d["motivo"] == MOTIVO_DA_OUTRA_VOZ),
            "primeira_e_ultima_escuta": (datas[0], datas[-1]) if datas else None}


def exclusoes_da_escuta(config, pessoa, arquivos, grupo=None):
    """A classe 2 das gravações `arquivos` de um participante, para a leitura do banco
    (`io_store.carregar_banco_de_sinais`).

    Recusa (`EscutaIncompleta`) se alguma gravação não tem a ficha do pesquisador ou se o
    sorteio de 20 % da segunda escuta ainda não foi feito: o sorteio vem depois da escuta do
    pesquisador e antes de qualquer resultado sobre o participante (campo 08). As gravações
    de engenharia não passam pela escuta.
    """
    vazio = {"excluidas": {}, "incertas": [], "fala_cortada_pela_escuta": []}
    if grupo == "engenharia":
        return dict(vazio, aplicada=False, motivo=MOTIVO_ENGENHARIA)
    if not escuta_exigida(config):
        return dict(vazio, aplicada=False, motivo=MOTIVO_DISPENSADA)
    try:
        decisoes = decisoes_da_escuta(config, pessoa)
    except ValueError as erro:
        raise EscutaIncompleta(str(erro))
    faltam = sorted(a for a in arquivos if a not in decisoes["por_arquivo"])
    if faltam:
        raise EscutaIncompleta(
            "{} gravação(ões) de {} não têm a ficha da escuta do pesquisador (a primeira: "
            "{}). A escuta vem antes de qualquer resultado do sistema sobre o "
            "participante.".format(len(faltam), pessoa, faltam[0]))
    if decisoes["sorteio"] is None:
        raise EscutaIncompleta(
            "O sorteio de 20 % da segunda escuta de {} ainda não foi feito "
            "(`sortear_segunda_escuta`). Ele vem depois da escuta do pesquisador e antes de "
            "qualquer resultado sobre o participante (campo 08).".format(pessoa))
    excluidas = {}
    for a in arquivos:
        d = decisoes["por_arquivo"][a]
        if d["classe"] is not None:
            excluidas[a] = {"classe": d["classe"], "motivo": d["motivo"]}
    return {"aplicada": True, "excluidas": excluidas,
            "incertas": sorted(a for a in arquivos if decisoes["por_arquivo"][a]["incerta"]),
            "fala_cortada_pela_escuta": sorted(
                a for a in arquivos
                if decisoes["por_arquivo"][a]["fala_cortada_pela_escuta"]),
            "exclusoes_por_voz_de_outra_pessoa": sum(
                1 for e in excluidas.values() if e["motivo"] == MOTIVO_DA_OUTRA_VOZ),
            "segunda_escuta_feita": decisoes["segunda_escuta_feita"],
            "sorteio": decisoes["sorteio"],
            "concordancia_nas_sorteadas": decisoes["concordancia_nas_sorteadas"],
            "discordancias": decisoes["discordancias"],
            "incertas_fora_do_sorteio": decisoes["incertas_fora_do_sorteio"],
            "primeira_e_ultima_escuta": decisoes["primeira_e_ultima_escuta"]}
