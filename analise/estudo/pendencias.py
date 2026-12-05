"""Peças pendentes do congelamento (campo 18): o que falta para esta versão ser a congelada.

Módulo separado das chaves para que a verificação da regra dos dois métodos
(`scripts/verificar_regra_dois_metodos.py`) não o carregue: implementar uma peça e tirá-la daqui
não muda a identidade dessa verificação (Protocolo, seção 8). Quem usa é a linha de comando da
análise (`principal.py`).
"""
from .chaves import CHAVES, CHAVES_SO_NO_ARQUIVO, MARCA_A_PREENCHER, marcas_a_preencher


# O valor de cada chave de `CHAVES_SO_NO_ARQUIVO` quando o arquivo congelado não a traz.
AUSENTES_DO_ARQUIVO = {"h1b_verificacao_dos_dois_metodos": "pendente",
                       "h1c_sha256_das_listas_de_tokens": MARCA_A_PREENCHER}


def chaves_do_programa(congeladas):
    """As chaves da execução no padrão: `CHAVES` mais as que só existem no arquivo congelado
    (`CHAVES_SO_NO_ARQUIVO`: o resultado da verificação da regra dos dois métodos e o SHA-256
    das listas de tokens), com o valor de `congeladas`; ausente do arquivo, o de
    `AUSENTES_DO_ARQUIVO`."""
    return dict(CHAVES, **{k: str(congeladas.get(k, AUSENTES_DO_ARQUIVO[k]))
                           for k in CHAVES_SO_NO_ARQUIVO})

PENDENCIAS_POSSIVEIS = {
    "verificacao_dos_dois_metodos": (
        "o resultado da verificação da regra dos dois métodos (campo 18) não está em "
        "`h1b_verificacao_dos_dois_metodos`"),
    "checkpoint_da_escolha_forcada": (
        "o checkpoint da escolha forçada e o SHA-256 dele (campo 15) não estão no "
        "config.yaml"),
    "listas_de_tokens": (
        "as 24 listas de tokens da escolha forçada e o SHA-256 delas (Protocolo, seção 6) "
        "não estão em `h1c_sha256_das_listas_de_tokens`"),
    "valores_a_preencher": "há chave com valor ainda marcado como a preencher",
}

# Peças que o pré-registro promete antes da execução única e que esta versão ainda não
# implementa (docs/osf_map.md, "Registered and not implemented in this version"), com os campos
# que as prometem. Cada uma fica pendente até ser implementada e testada; quem a implementa a
# tira daqui no mesmo commit. Uma análise exploratória não implementada é relatada como não
# executada (campo 18) e não é pendência.
PECAS_SEM_IMPLEMENTACAO = {
    "ferramenta_da_escuta": (
        "06, 21",
        "a ferramenta da escuta, que apresenta cada gravação só com um código e o áudio "
        "(campos 06 e 21; Protocolo, seção 1)"),
    "data_da_escolha_dos_blocos": (
        "07",
        "o registro, com data, da escolha clínica dos blocos de consistência antes da primeira "
        "sessão de cada participante, e a conferência dele (campo 07; Protocolo, seção 2)"),
    "marco_de_voz": (
        "17, 20",
        "o cálculo do marco de voz da sensibilidade da hipótese 2 e os parâmetros dele "
        "(campos 17 e 20)"),
    "classe_1_por_faixa_de_ruido": (
        "21", "a taxa da classe 1 por faixa de ruído de fundo (campo 21)"),
    "ambiente_nas_gravacoes_de_engenharia": (
        "22",
        "a conferência do ambiente nas 48 gravações de engenharia antes de processar gravação "
        "de participante (campo 22; Protocolo, seção 6)"),
}
PENDENCIAS_POSSIVEIS.update({k: v for k, (_campos, v) in PECAS_SEM_IMPLEMENTACAO.items()})


def pendencias_do_congelamento(chaves, config):
    """{peça: descrição} do que falta para esta versão ser a congelada (campo 18): as peças
    lidas das chaves e do config.yaml e as `PECAS_SEM_IMPLEMENTACAO`.

    Com alguma peça pendente, o modo pré-registrado roda, mas o resultado não sai rotulado como
    a análise do estudo.
    """
    pendentes = []
    # ausente das chaves vale como pendente
    if str(chaves.get("h1b_verificacao_dos_dois_metodos", "pendente")).strip() == "pendente":
        pendentes.append("verificacao_dos_dois_metodos")
    forcado = (((config or {}).get("condicoes") or {}).get("whisper_forcado") or {})
    if config is None or any(
            MARCA_A_PREENCHER in str(forcado.get(c, MARCA_A_PREENCHER))
            for c in ("checkpoint", "sha256_do_checkpoint")):
        pendentes.append("checkpoint_da_escolha_forcada")
    if MARCA_A_PREENCHER in str(chaves.get("h1c_sha256_das_listas_de_tokens",
                                           MARCA_A_PREENCHER)):
        pendentes.append("listas_de_tokens")
    if marcas_a_preencher(chaves):
        pendentes.append("valores_a_preencher")
    pendentes.extend(PECAS_SEM_IMPLEMENTACAO)
    return {p: PENDENCIAS_POSSIVEIS[p] for p in pendentes}
