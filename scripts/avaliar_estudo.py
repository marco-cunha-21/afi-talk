#!/usr/bin/env python3
"""Avalia Genérico, Entre-pessoas e Personalizado no mesmo teste reservado e grava
JSON, CSV, tabela e matrizes de confusão, com a procedência do ambiente (commit,
versões dos pacotes). Com `condicoes.whisper_forcado.ligado`, grava também o
`escolha_forcada.csv` da hipótese 1c (três versões da escolha forçada nas mesmas
gravações de teste). Recusa rodar com a árvore Git suja.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from src import selecao
from src.avaliacao_estudo import avaliar_estudo_em_lote, gravar_avaliacao_oficial
from src.escolha_forcada import criar_pontuador_pytorch
from src.config import carregar_config
from src.exportar_acertos import datas_das_sessoes, sti_do_banco, variacao_do_banco
from src.inteligibilidade import inteligibilidade_no_treino
from src.transcritor import criar_transcritor, opcoes_do_large_v3


def _git(*argumentos):
    resultado = subprocess.run(
        ["git", *argumentos], cwd=RAIZ, capture_output=True, text=True
    )
    if resultado.returncode != 0:
        raise RuntimeError(
            "git {} falhou: {}".format(" ".join(argumentos), resultado.stderr.strip())
        )
    return resultado.stdout.strip()


CHAVES_CONGELADAS = RAIZ / "analise" / "chaves.json"


def conferir_selecao_registrada(config, caminho=CHAVES_CONGELADAS):
    """Recusa o config cuja lista de configurações difere da registrada.

    Compara a lista de configurações do config, na ordem, com `grade_de_configuracoes` do
    arquivo congelado (pré-registro, campo 15). A ordem entra na comparação porque é ela que
    define a configuração padrão (a primeira) e o desempate do programa. Devolve a lista de
    diferenças por extenso; vazia quando concordam.
    """
    congeladas = json.loads(Path(caminho).read_text(encoding="utf-8"))
    try:
        lista = selecao.lista_como_texto(config)
    except ValueError as erro:
        lista = "lista inválida ({})".format(erro)
    observado = {"grade_de_configuracoes": lista}
    return [
        "{}: o config diz {!r}, o registro diz {!r}".format(
            chave, valor, congeladas.get(chave))
        for chave, valor in observado.items()
        if valor != congeladas.get(chave)
    ]


def _metadados_do_ambiente():
    pacotes = {}
    # scipy (métricas, testes) e soundfile (leitura do áudio) entram na procedência. A versão do
    # WhisperX vem da saudação da ponte, em `procedencia_do_generico` de cada registro.
    for nome in ("numpy", "scipy", "scikit-learn", "torch", "transformers",
                 "librosa", "soundfile"):
        try:
            pacotes[nome] = version(nome)
        except PackageNotFoundError:
            pacotes[nome] = None
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "pacotes": pacotes,
    }


def _populacao_das_datas(config, participantes):
    """Quem entra no arquivo de datas: o lote e todo participante `P###` do banco.

    As datas são o único caminho pelo qual quem parou antes do teste chega ao fluxo de
    participantes da análise, com as sessões que fez. A regra é a mesma do arquivo de fidelidade
    (`populacao_com_quem_parou`).
    """
    from src.avaliacao_estudo import populacao_com_quem_parou

    return populacao_com_quem_parou(config, participantes)


def _datas_das_sessoes_ou_nada(config, participantes):
    """As datas das sessões; se o banco não puder ser lido, `None` com o motivo na tela (o
    `avaliacao.json` então declara "não fornecidas" e a análise não conta).
    """
    try:
        return datas_das_sessoes(config, _populacao_das_datas(config, participantes))
    except (KeyError, OSError, ValueError) as erro:
        print("Atenção: datas das sessões não geradas: {}: {}".format(type(erro).__name__, erro))
        return None


def _entradas_da_h2_ou_nada(config, lote):
    """Os arquivos por célula da H2; se falharem, `None` com o motivo na tela (o `avaliacao.json`
    declara "não fornecidas" e a análise não executa essas sensibilidades). A avaliação oficial
    não para por causa delas.
    """
    from src.entradas_da_h2 import entradas_do_banco

    try:
        return entradas_do_banco(config, lote)
    except (KeyError, OSError, ValueError) as erro:
        print("Atenção: entradas da H2 não geradas: {}: {}".format(
            type(erro).__name__, erro))
        return None


def _conferir_divisao_registrada(config, participantes):
    """Campo 07: recusa o lote oficial se algum sidecar trouxer um conjunto fora do que o protocolo
    dá à sessão (`conferir_conjuntos_pelo_protocolo`). Vale para a lista e para todo `P###` do
    grupo com AFI no banco, que pode doar ao Entre-pessoas sem estar na lista (campos 15 e 18).
    """
    from src import io_store
    from src.avaliacao_estudo import (_identidades_da_populacao,
                                      conferir_conjuntos_pelo_protocolo)
    com_afi = [p for p in io_store.listar_participantes(config)
               if io_store.CODIGO_DE_PARTICIPANTE.match(p)
               and {e["grupo"] for e in io_store.listar_exemplos(config, p)} == {"afi"}]
    conferir_conjuntos_pelo_protocolo(
        config, _identidades_da_populacao(config, sorted(set(participantes) | set(com_afi))))


def _inteligibilidade_ou_nada(config, participantes, transcritor):
    """A taxa de erro do Genérico no treino das sessões 1 e 2, por participante.

    Falha sozinha: sem ela, a função devolve o motivo em texto, o `avaliacao.json` o declara e a
    análise exploratória diz que não tem a medida; a avaliação oficial segue. O motivo leva só o
    tipo do erro, sem a mensagem, que pode conter caminho.
    """
    # import local: mantém intacto o cabeçalho de importações do módulo
    from src.inteligibilidade import GravacaoForaDoTreino

    try:
        return inteligibilidade_no_treino(config, participantes, transcritor)
    except GravacaoForaDoTreino:
        motivo = ("barreira de independência: uma gravação fora do treino das "
                  "sessões 1 e 2 chegou à medida; medida não calculada")
    except (KeyError, OSError, ValueError, RuntimeError) as erro:
        motivo = "falha ao calcular a medida ({}); medida não calculada".format(
            type(erro).__name__)
    print("Atenção: inteligibilidade no treino não gerada: {}".format(motivo))
    return motivo


def _pontuador_forcado_ou_nada(config):
    """O Whisper da escolha forçada (hipótese 1c), aberto uma vez para o lote.

    Só com `condicoes.whisper_forcado.ligado`; desligado, nada é aberto e a saída oficial
    declara o comparador desligado.
    """
    opcoes = ((config.get("condicoes") or {}).get("whisper_forcado") or {})
    if not opcoes.get("ligado", False):
        return None
    return criar_pontuador_pytorch(config)


def _sistemas_do_campo_22(config, transcritor, pontuador_forcado):
    """Os executores da ordem do campo 22: o Genérico (o mesmo transcritor das condições), o
    large-v3 (mesmo executor, pesos registrados de `condicoes.generico_large_v3`) e a escolha
    forçada em PyTorch.
    """
    return {"generico": transcritor,
            "large_v3": criar_transcritor(config, opcoes_do_large_v3(config)),
            "escolha_forcada": pontuador_forcado}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Avalia as três condições no mesmo teste reservado e gera JSON, CSV, "
            "tabela e matrizes oficiais. Exige árvore Git limpa."
        )
    )
    parser.add_argument(
        "participantes",
        nargs="+",
        help="códigos explícitos dos participantes, por exemplo P001 P002; a lista que "
             "deixa de fora alguém do grupo com AFI com treino e teste válidos no banco é "
             "recusada antes de ler o teste (campos 20 e 21)",
    )
    parser.add_argument("--config", type=Path, default=RAIZ / "config.yaml")
    argumentos = parser.parse_args(argv)

    sujo = _git("status", "--porcelain", "--untracked-files=all")
    if sujo:
        parser.error(
            "a árvore Git não está limpa; um resultado oficial precisa apontar "
            "para um commit reproduzível. Revise/commite antes de executar."
        )

    config = carregar_config(argumentos.config)
    diferencas = conferir_selecao_registrada(config)
    if diferencas:
        parser.error(
            "a seleção do config não é a registrada: {}. O resultado oficial "
            "só sai com a lista de configurações registrada.".format("; ".join(diferencas))
        )
    # Campo 07: a divisão registrada é a das sessões (1 e 2 treino, 3 e 4 consistência, 5 e 6
    # teste). O lote oficial recusa qualquer sidecar com outro conjunto antes de abrir modelo ou
    # teste; o divisor `tres_vias` do config não entra neste caminho.
    _conferir_divisao_registrada(config, argumentos.participantes)
    transcritor = criar_transcritor(config)
    pontuador_forcado = None
    sistemas = {}
    try:
        pontuador_forcado = _pontuador_forcado_ou_nada(config)
        # STI e variação são calculados antes do lote. Eles leem só o conjunto de consistência,
        # não o teste; se falhassem depois do lote, a execução pararia sem resultado com a
        # consulta ao teste já anotada. O STI do acertos.csv vem do conjunto de consistência.
        sti, sti_ausente = sti_do_banco(config, argumentos.participantes)
        # Variação descritiva ao lado do STI, na mesma população.
        variacao, variacao_ausente = variacao_do_banco(
            config, argumentos.participantes)
        # Taxa de erro do Genérico no treino das sessões 1 e 2, também antes do lote: lê só
        # treino, e a medida fica independente do teste.
        inteligibilidade = _inteligibilidade_ou_nada(
            config, argumentos.participantes, transcritor)
        # Ordem do campo 22 (pré-registro): os executores do Genérico, do large-v3 e da escolha
        # forçada, abertos antes do lote; sem algum, o lote para como defeito de instalação, sem
        # resultado.
        sistemas = _sistemas_do_campo_22(config, transcritor, pontuador_forcado)
        lote = avaliar_estudo_em_lote(
            config,
            argumentos.participantes,
            transcritor=transcritor,
            pontuador_forcado=pontuador_forcado,
            sistemas_do_whisper=sistemas,
        )
        saidas = gravar_avaliacao_oficial(
            config,
            lote,
            metadados=_metadados_do_ambiente(),
            sti=sti,
            sti_ausente=sti_ausente,
            variacao=variacao,
            variacao_ausente=variacao_ausente,
            # para a análise contar sessões no mesmo dia da anterior
            datas_das_sessoes=_datas_das_sessoes_ou_nada(config, argumentos.participantes),
            inteligibilidade_no_treino=inteligibilidade,
            # os arquivos por célula da H2 (campo 18): covariáveis e repetições
            entradas_da_h2=_entradas_da_h2_ou_nada(config, lote),
        )
    finally:
        for aberto in (transcritor, pontuador_forcado, sistemas.get("large_v3")):
            fechar = getattr(aberto, "fechar", None)
            if fechar is not None:
                fechar()

    print("Avaliação oficial concluída.")
    print("Resultados: {}".format(saidas["resultados"]))
    print("Auditoria protegida: {}".format(saidas["auditoria_protegida"]))
    for pessoa, motivo in sorted(sti_ausente.items()):
        print("Atenção: Sem STI no acertos.csv para {}: {}".format(pessoa, motivo))
    for pessoa, motivo in sorted(variacao_ausente.items()):
        print("Atenção: Sem variação para {}: {}".format(pessoa, motivo))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
