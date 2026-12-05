"""As três condições do estudo (campo 15).

  generico        Whisper medium em transcrição livre, com a transcrição casada com a mais
                  parecida das doze frases (`src/transcritor.py`);
  entre_pessoas   XLSR-53 congelado, média no tempo dos quadros de uma camada e um
                  classificador treinado com gravações de treino de outros participantes do
                  grupo, sem as do participante avaliado;
  personalizado   a mesma representação e os mesmos classificadores, treinados só com as
                  gravações de treino do próprio participante.

As três recebem o mesmo áudio padronizado (`src/preprocess.py`) e são avaliadas nas mesmas
gravações de teste. Cada condição declara a via técnica no atributo `via`:

  "embeddings"    `montar(banco, alvo)` lê {pessoa: {"embeddings", "rotulos", "divisao"}};
  "transcricao"   `montar(banco, alvo)` lê {pessoa: {"sinais", "rotulos", "divisao"}}.

A seleção de configuração usa só gravações de treino: as do participante, no Personalizado,
e as dos doadores, no Entre-pessoas. As gravações de consistência não entram em nenhum
sistema, e as de teste só são classificadas depois da seleção (campo 07).
"""
from __future__ import annotations

import numpy as np

from src.transcritor import frases_alvo_para


class CondicaoIndisponivel(RuntimeError):
    """A condição existe, mas o banco atual não tem os dados que ela exige."""


def _treino_do_participante(dados):
    """Aplica o split: devolve (X, y) somente do conjunto de treino da pessoa."""
    indices = dados["divisao"]["treino"]
    if not indices:
        raise ValueError("O conjunto de treino deste participante está vazio.")
    X = np.asarray(dados["embeddings"])[indices]
    y = np.asarray([str(dados["rotulos"][i]) for i in indices], dtype=object)
    return X, y


def _sessoes_do_treino(dados):
    """Sessões das gravações de treino, na mesma ordem de `_treino_do_participante`.

    Devolve None quando o banco não traz o vetor `sessoes` (bancos de versões anteriores não têm
    o campo), e o esquema que depende dele precisa dizer isso.
    """
    sessoes = dados.get("sessoes")
    if not sessoes:
        return None
    indices = dados["divisao"]["treino"]
    if len(sessoes) < max(indices) + 1:
        return None
    return [sessoes[i] for i in indices]


class Condicao:
    """Contrato: montar(banco, alvo) devolve um 'preparo', o pacote de dados que
    evaluate.avaliar_preparo sabe avaliar (pelo campo "esquema").
    """

    nome = "?"
    via = "embeddings"

    def montar(self, banco, alvo):
        raise NotImplementedError


class CondicaoPersonalizado(Condicao):
    """A condição de interesse: conhece a própria pessoa.

    Treina nos exemplos de treino da própria pessoa. Na seleção, a configuração é avaliada
    deixando uma sessão de treino de fora por vez (LOSO, campo 15).
    """

    nome = "personalizado"
    via = "embeddings"

    def __init__(self, esquema="loso"):
        """`esquema` é "loso" (leave-one-session-out), o de `condicoes.esquema_de_selecao`."""
        if esquema != "loso":
            raise ValueError(
                "Esquema do personalizado desconhecido: {!r}. A seleção registrada usa "
                "\"loso\" (leave-one-session-out).".format(esquema)
            )
        self.esquema = esquema

    def montar(self, banco, alvo):
        if alvo not in banco:
            raise ValueError(
                "Participante {!r} não está no banco (há: {}).".format(alvo, sorted(banco))
            )
        dados = banco[alvo]
        X, y = _treino_do_participante(dados)
        preparo = {"condicao": self.nome, "alvo": alvo, "esquema": self.esquema, "X": X, "y": y}

        sessoes = _sessoes_do_treino(dados)
        if sessoes is None:
            raise CondicaoIndisponivel(
                "O personalizado foi pedido com esquema LOSO, mas o banco de "
                "{!r} não traz o número da sessão de cada gravação. O campo "
                "`sessao` nem sempre existiu; gravações anteriores a ele "
                "não o têm, e sem a sessão a validação por sessão não se monta. Regrave "
                "as gravações de treino com a sessão.".format(alvo)
            )
        if len(set(sessoes)) < 2:
            raise CondicaoIndisponivel(
                "O personalizado foi pedido com esquema LOSO, mas as gravações "
                "de treino de {!r} vêm de {} sessão(ões), o LOSO precisa de 2 "
                "ou mais. Não é falta de implementação: não se deixa uma sessão "
                "de fora de um conjunto que tem uma sessão.".format(alvo, len(set(sessoes)))
            )
        preparo["sessoes"] = sessoes
        return preparo


class CondicaoEntrePessoas(Condicao):
    """O controle: conhece "a AFI em geral", não a pessoa.

    Mesmo extrator congelado + kNN do personalizado, mas o classificador treina nos exemplos de
    treino dos outros participantes do mesmo grupo, sem as do alvo. Exige 2+ participantes;
    com uma única voz levanta Condicaoindisponível com explicação (dados de vários participantes
    só existem depois da coleta).
    """

    nome = "entre_pessoas"
    via = "embeddings"

    def __init__(self, agregacao_da_selecao="agrupada"):
        # A nota de seleção pode ser a média das UARs por colega deixado de fora
        # ("media_por_pessoa"), opção ainda em verificação. O padrão é "agrupada": uma UAR sobre
        # as predições juntas.
        if agregacao_da_selecao not in AGREGACOES_DA_SELECAO_ENTRE_PESSOAS:
            raise ValueError(
                "condicoes.agregacao_da_selecao_entre_pessoas precisa ser um de {}; "
                "veio {!r}.".format(AGREGACOES_DA_SELECAO_ENTRE_PESSOAS,
                                    agregacao_da_selecao))
        self.agregacao_da_selecao = agregacao_da_selecao

    def montar(self, banco, alvo):
        if alvo not in banco:
            raise ValueError(
                "Participante {!r} não está no banco (há: {}).".format(alvo, sorted(banco))
            )
        grupo_do_alvo = banco[alvo].get("grupo")
        if grupo_do_alvo is None:
            raise ValueError(
                "O participante {!r} está sem grupo no banco. O entre-pessoas "
                "precisa saber o grupo para treinar só dentro dele, regrave o "
                "exemplo ou corrija o sidecar.".format(alvo)
            )

        # filtro por grupo: o protocolo define o treino do entre-pessoas em "outros adolescentes
        # com AFI", do mesmo grupo. Gravação de engenharia não entra em treino de análise.
        outros = [
            pessoa for pessoa in sorted(banco)
            if pessoa != alvo
            and banco[pessoa].get("grupo") == grupo_do_alvo
            and banco[pessoa].get("grupo") != "engenharia"
        ]
        if grupo_do_alvo == "engenharia":
            raise CondicaoIndisponivel(
                "O participante-alvo {!r} é do grupo 'engenharia' (voz de "
                "engenharia). O entre-pessoas é uma condição do estudo e não roda "
                "sobre vozes de engenharia, elas serviriam de treino umas para "
                "as outras e produziriam um número sem significado "
                "científico.".format(alvo)
            )
        if not outros:
            fora_do_grupo = [
                pessoa for pessoa in sorted(banco)
                if pessoa != alvo and banco[pessoa].get("grupo") != grupo_do_alvo
            ]
            detalhe = ""
            if fora_do_grupo:
                detalhe = (
                    " Há {} outro(s) participante(s) no banco, mas de grupo "
                    "diferente, e o treino do entre-pessoas fica dentro do "
                    "grupo do alvo ({!r}), por desenho.".format(
                        len(fora_do_grupo), grupo_do_alvo
                    )
                )
            raise CondicaoIndisponivel(
                "A condição 'entre_pessoas' treina na fala de outros "
                "participantes do mesmo grupo e por isso exige 2+ pessoas do "
                "grupo {!r} no banco.{} Com uma única voz, apenas "
                "'personalizado' e 'generico' rodam, os dados de "
                "vários participantes só existem depois da coleta do "
                "estudo.".format(grupo_do_alvo, detalhe)
            )

        # Este preparo é o que a varredura avalia para escolher camada e classificador do Entre-
        # pessoas. Ele não lê embedding nem rótulo do alvo; do alvo só se usa o grupo, acima.
        if len(outros) < 2:
            raise CondicaoIndisponivel(
                "A configuração do Entre-pessoas é escolhida só com os outros "
                "participantes do grupo {!r}, sem as gravações do alvo. "
                "Isso deixa uma outra pessoa de fora por vez e exige 2+ "
                "outras pessoas do grupo; há {} ({}).".format(
                    grupo_do_alvo, len(outros), ", ".join(outros)
                )
            )

        blocos_X, blocos_y, pessoas = [], [], []
        for pessoa in outros:
            X, y = _treino_do_participante(banco[pessoa])
            blocos_X.append(X)
            blocos_y.append(y)
            pessoas.extend([pessoa] * len(y))

        return {
            "condicao": self.nome,
            "alvo": alvo,
            "esquema": "entre_os_outros",
            "X": np.vstack(blocos_X),
            "y": np.concatenate(blocos_y),
            "pessoas": pessoas,
            "agregacao": self.agregacao_da_selecao,
        }


class CondicaoGenerico(Condicao):
    """O piso: a ferramenta de prateleira, sem adaptação nenhuma.

    Caminho de transcrição (sem wav2vec e sem classificador): o transcritor converte
    cada gravação em texto e o texto é casado com a frase-alvo mais próxima do conjunto fechado
    (src/transcritor.py). Não usa exemplo de participante nenhum: a referência são as frases-
    alvo escritas. Roda com uma única pessoa.
    """

    nome = "generico"
    via = "transcricao"

    def __init__(self, transcritor=None, frases_definidas=None, taxa=16000):
        self.transcritor = transcritor
        self.frases_definidas = frases_definidas or {}
        self.taxa = taxa

    def montar(self, banco, alvo):
        if alvo not in banco:
            raise ValueError(
                "Participante {!r} não está no banco (há: {}).".format(alvo, sorted(banco))
            )
        if self.transcritor is None:
            raise ValueError(
                "A condição genérica precisa de um transcritor, na seleção, "
                "selecionar_configuracoes resolve a ponte do WhisperX sozinha "
                "(criar_transcritor); em testes/engenharia, injete um mock com "
                "transcrever(sinal, taxa) -> str."
            )

        dados = banco[alvo]
        indices = dados["divisao"]["treino"]
        if not indices:
            raise ValueError("O conjunto de treino deste participante está vazio.")

        rotulos = [str(dados["rotulos"][i]) for i in indices]
        # o grupo decide se o fallback vale (só engenharia).
        frases_alvo = frases_alvo_para({"frases_alvo": self.frases_definidas}, rotulos,
                                       grupo=dados.get("grupo"))
        # auditabilidade: quais rótulos caíram no fallback de engenharia (rótulo vira frase), no
        # estudo real, todas devem vir do config
        frases_por_fallback = sorted(
            {r for r in rotulos if r not in (self.frases_definidas or {})}
        )
        return {
            "condicao": self.nome,
            "alvo": alvo,
            "esquema": "transcricao",
            "sinais": [dados["sinais"][i] for i in indices],
            "rotulos": rotulos,
            "frases_alvo": frases_alvo,
            "frases_por_fallback": frases_por_fallback,
            "transcritor": self.transcritor,
            "taxa": self.taxa,
        }


AGREGACOES_DA_SELECAO_ENTRE_PESSOAS = ("agrupada", "media_por_pessoa")

CONDICOES = {
    CondicaoPersonalizado.nome: CondicaoPersonalizado,
    CondicaoEntrePessoas.nome: CondicaoEntrePessoas,
    CondicaoGenerico.nome: CondicaoGenerico,
}


def _esquema_de_selecao(config):
    """O esquema que seleciona a configuração do personalizado.

    Vem do `config.yaml` (`condicoes.esquema_de_selecao`) e o padrão é `loso`, o único
    aceito (campo 15: rodadas entre as sessões de treino 1 e 2).
    """
    esquema = (config.get("condicoes") or {}).get("esquema_de_selecao", "loso")
    if esquema != "loso":
        raise ValueError(
            "condicoes.esquema_de_selecao precisa ser \"loso\"; veio {!r}.".format(esquema)
        )
    return esquema


def criar_condicoes(config, transcritor=None):
    """Instancia as condições ativas no config.yaml (condicoes.ativas), na ordem.

    `transcritor` é injetado na condição genérica (via de transcrição); as condições de
    embeddings não o usam. Sem transcritor, o genérico só falha quando montar for chamado, com a
    orientação de integração do WhisperX.
    """
    ativas = config["condicoes"]["ativas"]
    if not ativas:
        raise ValueError("condicoes.ativas está vazio no config.yaml, ative ao menos uma.")
    instancias = []
    for nome in ativas:
        if nome not in CONDICOES:
            raise ValueError(
                "Condição desconhecida: {!r}. Disponíveis: {}.".format(nome, sorted(CONDICOES))
            )
        if nome == CondicaoGenerico.nome:
            instancias.append(
                CondicaoGenerico(
                    transcritor=transcritor,
                    frases_definidas=config.get("frases_alvo"),
                    taxa=config["audio"]["taxa_amostragem"],
                )
            )
        elif nome == CondicaoPersonalizado.nome:
            # O esquema de seleção vem do config; o único aceito é o LOSO.
            instancias.append(
                CondicaoPersonalizado(esquema=_esquema_de_selecao(config))
            )
        elif nome == CondicaoEntrePessoas.nome:
            # a agregação da nota de seleção (padrão: "agrupada")
            instancias.append(CondicaoEntrePessoas(
                (config.get("condicoes") or {}).get(
                    "agregacao_da_selecao_entre_pessoas", "agrupada")))
        else:
            instancias.append(CONDICOES[nome]())
    return instancias
