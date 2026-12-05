"""Carregamento do config.yaml, usado por todos os módulos do pipeline.

Um único lugar sabe onde o config mora e como lê-lo; o resto do código
recebe o dicionário pronto. Isso garante que qualquer módulo (e qualquer
teste) leia as mesmas escolhas.
"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

# Raiz do projeto = pasta acima de src/
RAIZ_PROJETO = Path(__file__).resolve().parent.parent

# Variável de ambiente que diz onde os dados de participante moram.
VARIAVEL_DOS_DADOS = "AFI_DADOS"


def dentro_do_repositorio(absoluta):
    """`absoluta` (já resolvida) é o repositório ou está dentro dele.

    A comparação ignora maiúsculas: no macOS o sistema de arquivos não as diferencia, e
    `.../REPOSITORIO/dados` é a mesma pasta.
    """
    raiz = str(RAIZ_PROJETO).casefold()
    alvo = str(Path(absoluta)).casefold()
    return alvo == raiz or alvo.startswith(raiz.rstrip(os.sep) + os.sep)


def checkout_do_projeto_acima(absoluta):
    """A primeira pasta, de `absoluta` para cima, que é outra cópia do projeto: tem
    `src/receptor.py` e `pagina_coleta/`. None se não houver. A regra vale para toda cópia.
    """
    for pasta in [Path(absoluta), *Path(absoluta).parents]:
        if (pasta / "src" / "receptor.py").is_file() and (pasta / "pagina_coleta").is_dir():
            return pasta
    return None


class RaizDosDadosNaoDefinida(RuntimeError):
    """`AFI_DADOS` ausente."""


def raiz_dos_dados():
    """Pasta onde ficam os dados de participante, sempre fora do repositorio.

    Dado de participante não entra no caminho do repositório, nem em pasta ignorada: ignorar
    protege contra o git e não protege contra cópia, backup ou sincronização de nuvem.
    """
    bruto = os.environ.get(VARIAVEL_DOS_DADOS)
    if not bruto or not bruto.strip():
        raise RaizDosDadosNaoDefinida(
            "A variável de ambiente {0} não está definida, e sem ela o sistema não "
            "sabe onde guardar os dados de participante.\n\n"
            "Defina-a apontando para uma pasta fora do repositório e fora de "
            "qualquer pasta sincronizada por nuvem:\n"
            "    export {0}=~/dados-afi          # macOS/Linux\n"
            "    $env:{0} = \"$HOME\\dados-afi\"    # Windows (PowerShell)\n\n"
            "Atenção: Não use ~/Documents, ~/Desktop nem ~/Área de Trabalho: no macOS elas "
            "costumam ser sincronizadas pelo iCloud, e a regra existe porque ignorar no "
            "git não protege contra sincronização.\n"
            "Não há pasta padrão: dado de participante dentro do repositório é o erro que "
            "não se desfaz.".format(
                VARIAVEL_DOS_DADOS
            )
        )
    raiz = Path(bruto).expanduser()
    # A variável apontando para dentro do repositório é a mesma violação por outra porta;
    # recusar aqui faz esta função medir o invariante, e não só "alguém definiu alguma coisa".
    absoluta = (raiz if raiz.is_absolute() else Path.cwd() / raiz).resolve()
    outro = checkout_do_projeto_acima(absoluta)
    if outro is not None and not dentro_do_repositorio(absoluta):
        raise RaizDosDadosNaoDefinida(
            "{} aponta para dentro de um checkout do projeto ({}), e a regra de guarda proíbe "
            "dado de participante no caminho de qualquer cópia do repositório. "
            "Aponte para fora do repositório e fora de pasta sincronizada.".format(
                VARIAVEL_DOS_DADOS, outro))
    if dentro_do_repositorio(absoluta):
        raise RaizDosDadosNaoDefinida(
            "{} aponta para dentro do repositório ({}), e a regra de guarda proíbe dado de "
            "participante no caminho do repositório mesmo em pasta ignorada, "
            "ignorar protege contra o git, não contra backup e sincronização de "
            "nuvem. Aponte para fora do repositório e fora de pasta sincronizada.".format(
                VARIAVEL_DOS_DADOS, absoluta
            )
        )
    return raiz


def carregar_config(caminho=None):
    """Lê o config.yaml e devolve um dicionário com todas as escolhas do projeto.

    Parâmetros
    ----------
    caminho : str | Path | None
        caminho para um arquivo de configuração alternativo. Se None (o comum),
        usa o config.yaml da raiz do projeto.
    """
    caminho = Path(caminho) if caminho is not None else RAIZ_PROJETO / "config.yaml"
    if not caminho.exists():
        raise FileNotFoundError(
            "Arquivo de configuração não encontrado: {}".format(caminho)
        )
    with open(caminho, encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


