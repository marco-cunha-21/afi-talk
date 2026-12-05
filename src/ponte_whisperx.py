"""Ponte do WhisperX, o lado filho do subprocesso (roda no .venv-whisperx).

Executado pelo Python de `.venv-whisperx`, onde o WhisperX tem as versões dele (torch 2.8,
huggingface_hub abaixo de 1.0), separadas das do programa. O lado pai é
`src/transcritor.py` (`TranscritorWhisperX`): modelo carregado uma vez, transcrições em série,
uma linha JSON por mensagem.

  filho → pai, ao carregar: {"pronto": true, "modelo", "versoes", "pesos", "decodificacao", ...}
  pai → filho: {"id", "taxa": 16000, "sinal_b64": float32 little-endian em base64,
                "sem_detector"?, "initial_prompt"?}
  filho → pai: {"id", "texto", "trechos", "sem_detector"} ou {"id", "erro"}

O stdout fica só para o protocolo: o descritor 1 é duplicado no início e o stdout comum vai
para o stderr, com o que as bibliotecas imprimem.

Uso manual (aquecer/baixar o modelo, uma vez):
    .venv-whisperx/bin/python src/ponte_whisperx.py --modelo medium --aquecer
"""
import argparse
import base64
import json
import os
import sys

# Parâmetros de decodificação fixos desta ponte; saem na saudação para entrar na procedência.
# Mudar qualquer um muda o piso do estudo (o Genérico): depois do pré-registro, não é ajuste de
# engenharia.
DISPOSITIVO = "cpu"
# Pré-registro (campo 15; anexo, seção 6): ponto flutuante de 32 bits, o padrão do executor em
# CPU.
TIPO_DE_COMPUTO = "float32"
TAXA = 16000
JANELA_SEM_DETECTOR_S = 30
TAMANHO_DO_LOTE = 8
PACOTES_DA_PROCEDENCIA = ("whisperx", "faster-whisper", "ctranslate2", "torch")


def versoes_dos_pacotes(pacotes=PACOTES_DA_PROCEDENCIA):
    """Versão instalada de cada pacote; ausente vira texto com o motivo."""
    from importlib import metadata

    versoes = {}
    for pacote in pacotes:
        try:
            versoes[pacote] = metadata.version(pacote)
        except metadata.PackageNotFoundError:
            versoes[pacote] = "ausente: pacote não instalado neste venv"
    return versoes


def opcoes_efetivas(modelo):
    """As opções de decodificação que o modelo carregado vai usar, como dict.

    O whisperx guarda-as em `modelo.options` (feixe, temperaturas, supressões etc.). Se a
    biblioteca mudar e o atributo sumir, devolve o motivo em vez de fingir que não há opção
    nenhuma.
    """
    import dataclasses

    opcoes = getattr(modelo, "options", None)
    if opcoes is None:
        return "NAO_LIDO: o modelo carregado não expõe `options`"
    if dataclasses.is_dataclass(opcoes):
        return dataclasses.asdict(opcoes)
    if hasattr(opcoes, "_asdict"):
        return dict(opcoes._asdict())
    return "NAO_LIDO: `options` de tipo {} não é conversível".format(type(opcoes).__name__)


def parametros_do_vad(modelo):
    """Classe do detector de voz e os limiares que o whisperx guarda no modelo."""
    detector = getattr(modelo, "vad_model", None)
    limiares = getattr(modelo, "_vad_params", None)
    return {
        "detector": type(detector).__name__ if detector is not None
        else "NAO_LIDO: o modelo carregado não expõe `vad_model`",
        "limiares": dict(limiares) if isinstance(limiares, dict)
        else "NAO_LIDO: o modelo carregado não expõe `_vad_params`",
    }


def _busca_de_modulo():
    """`modulo_com_tensores` de src/identidade_dos_pesos.py, carregado pelo caminho.

    A ponte roda no .venv-whisperx, fora do pacote `src`; o módulo da identidade só usa a
    biblioteca padrão, por isso é lido direto do arquivo vizinho.
    """
    try:
        from src.identidade_dos_pesos import modulo_com_tensores
        return modulo_com_tensores
    except ImportError:
        import importlib.util
        caminho = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "identidade_dos_pesos.py")
        spec = importlib.util.spec_from_file_location("identidade_dos_pesos_da_ponte", caminho)
        modulo = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(modulo)
        return modulo.modulo_com_tensores


def _modulo_com_tensores(objeto, profundidade=4):
    """O primeiro objeto com `state_dict()` não vazio em `objeto` ou dentro dele.

    A busca percorre também mapeamentos (o VAD do WhisperX 3.8.6 guarda o módulo com os pesos em
    `vad_pipeline._inferences`) e ignora módulos com `state_dict()` vazio; a busca mora em
    src/identidade_dos_pesos.py.
    """
    return _busca_de_modulo()(objeto, profundidade)


def identidade_do_vad(modelo):
    """Classe do detector de voz e sha256 dos tensores que ele carregou.

    O VAD decide quais gravações viram transcrição vazia; seus pesos fazem parte da identidade
    do Genérico. O sha256 é o mesmo procedimento de `ExtratorEmbeddings.hash_dos_pesos` (nome,
    tipo, forma e bytes de cada tensor, em ordem de nome). Sem módulo com tensores acessível, a
    lacuna fica escrita.
    """
    import hashlib

    import torch

    detector = getattr(modelo, "vad_model", None)
    modulo = _modulo_com_tensores(detector)
    if modulo is None:
        return {"classe": type(detector).__name__ if detector is not None else None,
                "sha256_dos_tensores": "NAO_LIDO: nenhum módulo com tensores no VAD"}
    resumo = hashlib.sha256()
    for nome, tensor in sorted(modulo.state_dict().items()):
        dado = tensor.detach().to("cpu").contiguous()
        resumo.update(nome.encode("utf-8"))
        resumo.update(str(dado.dtype).encode("utf-8"))
        resumo.update(str(tuple(dado.shape)).encode("utf-8"))
        if dado.numel():
            resumo.update(dado.reshape(-1).view(torch.uint8).numpy().tobytes())
    return {"classe": type(detector).__name__, "modulo": type(modulo).__name__,
            "sha256_dos_tensores": resumo.hexdigest()}


def identidade_dos_pesos(caminho_do_modelo, revisao_pedida=None):
    """Quais pesos a ponte carregou: commit do snapshot e sha256 dos arquivos.

    O commit sai do nome da pasta do snapshot no cache do Hub (`.../snapshots/<commit>`); fora
    desse layout, a lacuna fica escrita. O sha256 é medido nos arquivos do modelo (`model.bin`,
    `config.json`, `tokenizer.json`, `vocabulary.txt`), não inferido do nome do blob. Nenhum
    caminho completo sai daqui, porque ele traz o nome do usuário da máquina.
    """
    import hashlib

    pasta = os.path.realpath(str(caminho_do_modelo))
    pai = os.path.basename(os.path.dirname(pasta))
    commit = os.path.basename(pasta) if pai == "snapshots" else (
        "NAO_LIDO: o modelo não veio de um snapshot do cache do Hub"
    )
    arquivos = {}
    for nome in sorted(os.listdir(pasta)):
        alvo = os.path.join(pasta, nome)
        if not os.path.isfile(alvo):
            continue
        resumo = hashlib.sha256()
        with open(alvo, "rb") as fluxo:
            for bloco in iter(lambda: fluxo.read(1 << 20), b""):
                resumo.update(bloco)
        arquivos[nome] = resumo.hexdigest()
    return {
        "revisao_pedida": revisao_pedida if revisao_pedida is not None else (
            "NAO_FIXADA: sem --revisão, vale a versão corrente do Hub/cache"
        ),
        "commit_carregado": commit,
        "sha256_dos_arquivos": arquivos or "NAO_LIDO: a pasta do modelo não tem arquivos",
    }


def trechos_sem_detector(n_amostras, taxa=TAXA, janela_s=JANELA_SEM_DETECTOR_S):
    """Os trechos que substituem o detector de voz (anexo, seção 6).

    A gravação inteira como um único trecho; se passar de 30 s (o sinal já chega com as pontas
    cortadas), trechos consecutivos de até 30 s, como os que o detector entrega ao
    decodificador. Devolve [(início_s, fim_s)].
    """
    n = int(n_amostras)
    if n <= 0:
        raise ValueError("sinal vazio não tem trecho")
    passo = int(janela_s * taxa)
    return [(i / taxa, min(i + passo, n) / taxa) for i in range(0, n, passo)]


def detector_inteiro(trechos):
    """Substituto do detector de voz do WhisperX que devolve `trechos` prontos: o Genérico sem
    o detector recebe a gravação inteira como um trecho, ou trechos consecutivos de até 30 s
    (campo 15; Protocolo, seção 6). O teste com o pacote real é o de `AFI_TESTES_REAIS=1`.
    """
    from whisperx.vads import Vad  # import tardio: só existe no ambiente da ponte

    class _DetectorInteiro(Vad):
        def __init__(self):
            pass

        @staticmethod
        def preprocess_audio(audio):
            return audio

        def __call__(self, *_a, **_k):
            return list(trechos)

        @staticmethod
        def merge_chunks(segmentos, *_a, **_k):
            return [{"start": float(i), "end": float(f), "segments": [(float(i), float(f))]}
                    for i, f in segmentos]

    return _DetectorInteiro()


def com_initial_prompt(opcoes, texto):
    """Cópia das opções do decodificador com `initial_prompt` (dataclass ou tupla nomeada); tipo
    desconhecido é recusado, em vez de ignorar o texto.
    """
    import dataclasses
    if dataclasses.is_dataclass(opcoes):
        return dataclasses.replace(opcoes, initial_prompt=str(texto))
    if hasattr(opcoes, "_replace"):
        return opcoes._replace(initial_prompt=str(texto))
    raise ValueError("as opções do decodificador ({}) não aceitam initial_prompt".format(
        type(opcoes).__name__))


# Campo 23, item 15: as frases separadas por uma vírgula seguida de um espaço.
SEPARADOR_DO_ITEM_15 = ", "


def texto_inicial_das_frases(frases):
    """O texto inicial do item 15 do campo 23: as frases como escritas em `frases_alvo` do
    config.yaml (minúsculas, com acento, sem pontuação final), em ordem alfabética, separadas por
    uma vírgula seguida de um espaço. A ordem é a dos pontos de código; nas doze frases do estudo
    ela coincide com a alfabética sem acentos, e o texto inteiro está no campo 23.
    """
    frases = [str(f).strip() for f in frases]
    if not frases or any(not f for f in frases) or len(set(frases)) != len(frases):
        raise ValueError("o texto inicial precisa das frases, sem frase vazia nem repetida")
    return SEPARADOR_DO_ITEM_15.join(sorted(frases))


def transcrever(modelo, sinal, sem_detector=False, initial_prompt=None):
    """(texto, trechos) de uma gravação.

    `trechos` é o número de trechos devolvidos pela transcrição (com o detector, um por trecho
    de fala detectado): zero trechos com o detector é gravação esvaziada pelo detector,
    diferente de transcrição vazia (trechos com texto vazio). O texto é o de todos os trechos,
    unidos por um espaço (campo 15). `initial_prompt` serve só ao item 15 do campo 23 e é
    passado às opções do decodificador.
    """
    original_vad = modelo.vad_model
    original_opcoes = modelo.options
    try:
        if sem_detector:
            modelo.vad_model = detector_inteiro(trechos_sem_detector(sinal.size))
        if initial_prompt is not None:
            modelo.options = com_initial_prompt(original_opcoes, initial_prompt)
        resultado = modelo.transcribe(sinal, batch_size=TAMANHO_DO_LOTE)
    finally:
        modelo.vad_model = original_vad
        modelo.options = original_opcoes
    segmentos = resultado.get("segments", [])
    texto = " ".join(seg.get("text", "").strip() for seg in segmentos).strip()
    return texto, len(segmentos)


def resolver_modelo(modelo, revisao=None, baixar=None):
    """Pasta local do modelo, na revisão pedida (None = a corrente).

    A ponte resolve a pasta antes de carregar e carrega a pasta: assim o que a procedência
    declara é o que o whisperx leu.
    """
    if os.path.isdir(str(modelo)):
        return str(modelo)
    if baixar is None:
        from faster_whisper.utils import download_model as baixar
    return baixar(str(modelo), revision=revisao)


def principal():
    parser = argparse.ArgumentParser(description="Ponte WhisperX (lado filho)")
    parser.add_argument("--modelo", default="medium")
    parser.add_argument("--idioma", default="pt")
    parser.add_argument(
        "--revisao", default=None,
        help="commit do Hub a carregar; ausente = versão corrente, declarada",
    )
    parser.add_argument(
        "--aquecer", action="store_true",
        help="só carrega/baixa o modelo, confirma e sai (sem servir transcrições)",
    )
    argumentos = parser.parse_args()

    # Canal exclusivo do protocolo; prints de bibliotecas caem no stderr.
    protocolo = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    import numpy as np
    import whisperx

    pasta_do_modelo = resolver_modelo(argumentos.modelo, argumentos.revisao)
    modelo = whisperx.load_model(
        pasta_do_modelo, device=DISPOSITIVO, compute_type=TIPO_DE_COMPUTO,
        language=argumentos.idioma,
    )
    saudacao = {
        "pronto": True,
        "modelo": argumentos.modelo,
        "versoes": versoes_dos_pacotes(),
        "pesos": dict(identidade_dos_pesos(pasta_do_modelo, argumentos.revisao),
                      vad=identidade_do_vad(modelo)),
        "decodificacao": {
            "dispositivo": DISPOSITIVO,
            "tipo_de_computo": TIPO_DE_COMPUTO,
            "tamanho_do_lote": TAMANHO_DO_LOTE,
            "idioma": argumentos.idioma,
            "opcoes_do_modelo": opcoes_efetivas(modelo),
            # O VAD decide o que chega ao decodificador: fala curta cortada por ele vira
            # transcrição vazia, que é SEM_CORRESPONDENCIA no casamento.
            "vad": parametros_do_vad(modelo),
        },
    }
    # default=str: opção exótica (ex.: tupla de numpy) vira texto, não derruba a carga
    protocolo.write(json.dumps(saudacao, ensure_ascii=False, default=str) + "\n")
    if argumentos.aquecer:
        return 0

    for linha in sys.stdin:
        linha = linha.strip()
        if not linha:
            continue
        identificador = None
        try:
            pedido = json.loads(linha)
            identificador = pedido.get("id")
            taxa = int(pedido["taxa"])
            if taxa != 16000:
                raise ValueError(
                    "a ponte espera áudio a 16000 Hz (saída da padronização de áudio); veio {} Hz".format(taxa)
                )
            sinal = np.frombuffer(
                base64.b64decode(pedido["sinal_b64"]), dtype=np.float32
            ).copy()
            if sinal.size == 0:
                raise ValueError("o sinal chegou vazio à ponte")
            texto, trechos = transcrever(
                modelo, sinal, sem_detector=bool(pedido.get("sem_detector", False)),
                initial_prompt=pedido.get("initial_prompt"))
            resposta = {"id": identificador, "texto": texto, "trechos": trechos,
                        "sem_detector": bool(pedido.get("sem_detector", False))}
        except Exception as erro:  # a falha de uma transcrição não mata a ponte
            resposta = {
                "id": identificador,
                "erro": "{}: {}".format(type(erro).__name__, erro),
            }
        protocolo.write(json.dumps(resposta, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(principal())
