"""Configuração compartilhada dos testes.

Garante que a raiz do projeto esteja no sys.path, para que os testes possam
fazer `from src... import ...` independentemente de onde o pytest for chamado.
"""
import os
import sys
from pathlib import Path

# Uma thread do OpenMP: o tempo dos testes deixa de depender das CPUs livres; os números não
# mudam (docs/reproduce.md, seção 3).
os.environ.setdefault("OMP_NUM_THREADS", "1")

RAIZ = Path(__file__).resolve().parent.parent
for _pasta in (RAIZ / "tests", RAIZ / "scripts", RAIZ / "analise", RAIZ):
    if str(_pasta) not in sys.path:
        sys.path.insert(0, str(_pasta))


# Lista de quatro configurações nas camadas do extrator minúsculo, na ordem da registrada
# (um vizinho e regressão logística numa camada, depois os dois na camada seguinte).
GRADE_RASA = [
    {"nome": "knn1_c1", "camada": 1, "classificador": "knn_k1"},
    {"nome": "log_c1", "camada": 1, "classificador": "regressao_logistica"},
    {"nome": "knn1_c2", "camada": 2, "classificador": "knn_k1"},
    {"nome": "log_c2", "camada": 2, "classificador": "regressao_logistica"},
]


def banco_sintetico_com_grade_rasa(cfg):
    """Troca a lista de configurações pela de `GRADE_RASA` nas fixtures cujo extrator
    sintético tem poucas camadas.

    A grade do `config.yaml` pede as camadas 12 e 18 do XLSR-53. Os extratores
    minúsculos destes testes expõem de 3 a 5 estados, e com a lista registrada toda
    combinação sairia "não aplicável". A seleção continua sendo a registrada (quatro
    configurações, mesma ordem de desempate, primeira da lista como padrão); só as
    camadas mudam. Como nas outras fixtures deste arquivo, a fixture declara o que usa em vez
    de herdar o que não lhe serve.
    """
    grade = cfg.setdefault("condicoes", {}).setdefault("grade_fixa", {})
    grade.update(ativa=True, criterio="uar", minimo_por_frase_na_sessao=2,
                 minimo_de_pontos=4, pontos=[dict(p) for p in GRADE_RASA])
    return cfg


def banco_sintetico_so_personalizado(cfg):
    """Ativa só o Personalizado nas fixtures de engenharia de uma pessoa, sem transcritor.

    O `config.yaml` ativa as três condições do pré-registro. Antes elas herdavam
    o padrão antigo, só o personalizado; como nas outras fixtures deste arquivo,
    a fixture passa a declarar o que usa em vez de herdar.

    Se esta linha fosse a única forma de a suíte passar, as três condições
    estariam sem cobertura.
    """
    cfg.setdefault("condicoes", {})["ativas"] = ["personalizado"]
    return cfg


def lote_sintetico_sem_escolha_forcada(cfg):
    """Desliga o comparador da hipótese 1c nas fixtures cujo lote sintético não o traz.

    O `config.yaml` congela `condicoes.whisper_forcado.ligado: true` (a hipótese 1c
    faz parte da análise registrada). Ligado, a saída oficial exige, em cada
    registro do lote, o bloco da escolha forçada, e a linha de comando abre o
    pontuador do Whisper. Os lotes destas fixtures são sintéticos, sem esse
    bloco: eles exercitam STI, mascaramento, fidelidade, registros e variação,
    não o comparador. Como nas outras fixtures deste arquivo, a fixture declara o que
    usa em vez de herdar o que não lhe serve.

    Se esta linha fosse a única forma de a suíte passar, o comparador estaria
    sem cobertura.
    """
    cfg.setdefault("condicoes", {}).setdefault("whisper_forcado", {})["ligado"] = False
    return cfg


# Com `AFI_EXIGIR_TEXTOS=1`, o gancho abaixo transforma em falha o `skip` cujo
# motivo indica arquivo que falta: um motivo que cita a variável `AFI_ESTUDO`
# (pasta, fora do repositório, de onde testes de conferência de textos leem) ou
# que diz que o arquivo está ausente, não existe, está fora do repositório ou é
# ignorado. Assim uma suíte "verde" não esconde conferências puladas por falta
# de arquivo. Skip de ambiente (WhisperX, testes reais opt-in, pypdf, git
# ausente, versão antiga que não roda aqui) não vira falha. Sem a variável,
# todo skip continua skip.
import re

VARIAVEL_EXIGIR_TEXTOS = "AFI_EXIGIR_TEXTOS"
_SKIP_DE_TEXTO = re.compile(
    r"AFI_ESTUDO|ausente|n[aã]o existe|fora do reposit|ignorad", re.IGNORECASE)
_SKIP_DE_AMBIENTE = re.compile(
    r"whisperx|AFI_TESTES_REAIS|pypdf|git n[aã]o est|neste ambiente", re.IGNORECASE)


def skip_vira_falha(motivo, ambiente=None):
    """True se, com a variável ligada, este skip tem de virar falha."""
    ambiente = os.environ if ambiente is None else ambiente
    if ambiente.get(VARIAVEL_EXIGIR_TEXTOS) != "1":
        return False
    motivo = str(motivo)
    return bool(_SKIP_DE_TEXTO.search(motivo)) and not _SKIP_DE_AMBIENTE.search(motivo)


import pytest  # noqa: E402


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    resultado = yield
    relatorio = resultado.get_result()
    if relatorio.skipped and isinstance(relatorio.longrepr, tuple):
        motivo = relatorio.longrepr[2]
        if skip_vira_falha(motivo):
            relatorio.outcome = "failed"
            relatorio.longrepr = (
                "{}=1: o skip virou falha. Motivo do skip: {}".format(
                    VARIAVEL_EXIGIR_TEXTOS, motivo))


def criterios_da_classe_1_que_nao_reprovam(cfg):
    """Preenche `audio.criterios_da_classe_1` com valores que não reprovam.

    Valores que não excluem nenhuma gravação (fração no teto acima de 1, folga
    mínima de 0 s, limite de duração de um bilhão de segundos), para as fixtures do
    lote, que exercitam o fluxo e as máscaras. Os limiares reais têm testes próprios
    em campo_21_exclusao.
    """
    cfg.setdefault("audio", {})["criterios_da_classe_1"] = {
        "saturacao": 1.0, "fala_cortada": {"inicio_s": 0.0, "fim_s": 0.0},
        "classe_3_duracao_contada_acima_de_s": 1.0e9}
    return cfg


# Chaves de engenharia
# O config.yaml do repositório diz só o desenho registrado. Vários testes exercitam, com
# dados sintéticos, peças que o desenho não usa: classificadores com 3 e 5 vizinhos (para
# testar a grade e os casos não aplicáveis), a divisão posicional dos bancos sem sessão e a
# normalização por RMS. Essas chaves entram aqui, só para os testes, por cima do que
# `carregar_config()` lê do arquivo. O teste `tests/campo_07_desenho/test_config_do_repositorio.py` lê o arquivo
# direto e confere que nenhuma delas está nele.
import copy  # noqa: E402

import src.config as _config_do_projeto  # noqa: E402

CHAVES_DE_ENGENHARIA = {
    ("classificadores", "knn", "valores_k"): [1, 3, 5],
    ("splits",): {"esquema": "tres_vias",
                  "fracoes": {"treino": 0.6, "teste": 0.2, "consistencia": 0.2},
                  "estratificado_por_classe": True},
    ("audio", "rms_alvo"): 0.1,
    # os bancos sintéticos dos testes não têm fichas de escuta; os testes da escuta ligam
    ("escuta", "exigir"): False,
}
_carregar_config_do_arquivo = _config_do_projeto.carregar_config


def _carregar_config_com_engenharia(*args, **kwargs):
    cfg = _carregar_config_do_arquivo(*args, **kwargs)
    if args or kwargs:
        return cfg          # um arquivo dado pelo teste vale como está
    for caminho, valor in CHAVES_DE_ENGENHARIA.items():
        no = cfg
        for chave in caminho[:-1]:
            no = no.setdefault(chave, {})
        no[caminho[-1]] = copy.deepcopy(valor)
    return cfg


_config_do_projeto.carregar_config = _carregar_config_com_engenharia
