# AFI-Talk

AFI-Talk é o código de um estudo pré-registrado de reconhecimento de fala para adolescentes com apraxia de fala na infância (AFI), em português brasileiro. O estudo pergunta se um reconhecedor treinado com poucas gravações de um adolescente identifica qual de doze frases do dia a dia ele está repetindo com mais acerto do que o Whisper e do que o mesmo tipo de reconhecedor treinado com outros adolescentes com AFI.

**Situação (dezembro de 2026).** O estudo está pré-registrado no OSF. Nenhum participante foi gravado ainda, e o programa de análise deste repositório não está congelado.

**Pré-registro (OSF):** https://doi.org/10.17605/OSF.IO/R3M26. Usa o formulário OSF Preregistration; entre os anexos estão um Protocolo detalhado, a lista das doze frases e as tabelas de simulação, que são o `simulacoes/Simulacoes_tabelas.pt-BR.md` deste repositório. O pré-registro manda onde este repositório diferir dele.

**Onde está cada regra registrada.** O [docs/osf_map.md](docs/osf_map.md) percorre os campos do pré-registro que têm regra no programa e dá, para cada regra, a função que a implementa e o teste que a confere e, no fim, as regras registradas que esta versão ainda não implementa ou implementa só em parte. O programa de análise só é congelado depois de essas estarem implementadas e testadas; até lá, ele rotula os próprios resultados como incompletos. O repositório não tem dado de participante nem resultado do estudo.

Links: [repositório da página de gravação (coleta-afi)](https://github.com/marco-cunha-21/coleta-afi) · [English version](README.md)

**Comece por aqui.**

- [`src/classifier.py`](src/classifier.py) e [`src/selecao.py`](src/selecao.py): os dois classificadores e a escolha entre as quatro configurações registradas, feita só com as sessões de treino.
- [`analise/estudo/sequencia_h1.py`](analise/estudo/sequencia_h1.py): a regra de decisão registrada da hipótese 1 (função `decidir_a_h1`).
- [`simulacoes/holm_1a_1b/`](simulacoes/holm_1a_1b/): a simulação dessa regra em dados sintéticos, com as tabelas em `resultados/tabelas.md`.
- [`docs/osf_map.md`](docs/osf_map.md): cada regra registrada, a função que a implementa e o teste que a confere.

## O estudo

Reconhecedores de fala treinados sobretudo com fala típica tendem a errar mais em fala atípica. Estudos anteriores com outros distúrbios de fala, citados no pré-registro, encontraram menos erros em reconhecedores adaptados às gravações da própria pessoa do que em reconhecedores gerais. Este estudo pergunta se isso vale para adolescentes com AFI, numa tarefa fechada: o adolescente ouve uma frase-modelo e a repete, e cada sistema tem de dizer qual das doze frases foi pedida.

Cada participante grava seis sessões no celular da família, em dias diferentes, sempre no mesmo lugar (em casa ou no consultório da fonoaudióloga do adolescente):

| Sessões | Papel | Conteúdo | Gravações |
|---|---|---|---|
| 1 e 2 | treino | as doze frases, quatro repetições de cada por sessão | 96 |
| 3 e 4 | consistência (só a hipótese 2) | oito das frases, em blocos de doze repetições, quatro frases por sessão | 96 |
| 5 e 6 | teste reservado | as doze frases, três repetições de cada por sessão | 72 |

Nenhum sistema vê as gravações de consistência ou de teste no treino. As hipóteses são decididas no grupo com AFI; o grupo com desenvolvimento típico cumpre o mesmo protocolo, como referência descritiva.

Três sistemas classificam as mesmas gravações de teste:

| Sistema | Treinado com | Como funciona |
|---|---|---|
| Personalizado | as gravações de treino do próprio adolescente (até oito por frase) | o modelo wav2vec 2.0 XLSR-53, congelado, transforma cada gravação num vetor; um classificador de vizinho mais próximo ou de regressão logística, escolhido por participante só com as sessões de treino, indica a frase |
| Entre-pessoas igualado | a mesma quantidade de gravações de treino por frase e sessão, de outros adolescentes com AFI | o mesmo procedimento; a quantidade de fala fica fixa, e muda de quem é a fala, junto com o celular e a sala dessa pessoa |
| Genérico | nenhum dado do estudo | o Whisper medium (via WhisperX) transcreve a gravação livremente, e a transcrição é associada à mais parecida das doze frases |

Da gravação às hipóteses:

```mermaid
flowchart LR
  A[Gravação no celular da família] --> B[Padronização do áudio e critérios automáticos de qualidade]
  B --> C[Personalizado]
  B --> D[Entre-pessoas igualado]
  B --> E[Genérico: Whisper]
  C --> F[UAR por participante e sistema]
  D --> F
  E --> F
  F --> G[Hipótese 1: ganhos do Personalizado]
  B --> H[Índice de variabilidade das gravações de consistência]
  H --> I[Hipótese 2]
  C -->|acerto por frase| I
```

As doze frases:

| | | | |
|---|---|---|---|
| me ajuda | estou com dor | preciso descansar | não quero |
| espera um pouco | deixa eu fazer | vamos conversar | posso ir junto |
| vem aqui | não estou bem | eu não gosto | eu consigo |

**Desfecho.** Para cada participante e sistema, a taxa média de acerto por frase (UAR): a proporção de gravações de teste identificadas corretamente dentro de cada frase, com a média entre as frases, de modo que cada frase pesa o mesmo. O acaso é 1/12 (8,33%). O ganho de um participante é a UAR do Personalizado menos a UAR do sistema de comparação.

**Hipótese 1 (confirmatória)**, em três partes:

- **1a.** Personalizado contra Genérico: teste t de uma amostra sobre o ganho médio.
- **1b.** Personalizado contra Entre-pessoas igualado. É sempre calculada e relatada, e recebe veredito qualquer que seja o resultado da 1a. Cada sistema igualado é treinado com os outros participantes, e por isso os ganhos não são independentes; a 1b só é sustentada se dois erros-padrão que levam isso em conta (o teste t corrigido para reamostragem e o jackknife por participante) indicarem ganho.
- **1c.** Personalizado contra o Whisper restrito às doze frases (escolha forçada: o Whisper pontua cada frase escrita como transcrição da gravação, em três versões da nota). O valor p dela é o maior dos três, um por versão.

A 1a e a 1b são testadas juntas pelo procedimento de Holm a 4% unilateral: o menor dos dois valores p é comparado com 2%, e o outro com 4%. Se uma das duas ficar sem veredito, a outra é testada sozinha a 4%. A 1c é testada a 4% só se a 1a e a 1b forem sustentadas. Se a verificação da regra dos dois métodos reprovar a regra, a 1b sai sem veredito. As regras completas, com elegibilidade, dados faltantes e cada limiar, estão no pré-registro.

**Hipótese 2 (exploratória)** pergunta se, dentro de cada adolescente, as frases produzidas com mais variação acústica entre repetições (um índice espaço-temporal da envoltória de amplitude, calculado nos blocos de consistência) são as que o Personalizado acerta menos.

O resultado traz ainda, sem veredito, o ganho do Personalizado sobre o Whisper large-v3 e as análises exploratórias do campo 23.

**Alcance.** A tarefa é a imitação imediata de uma frase-modelo, com o mesmo lugar, o mesmo celular e a mesma posição em todas as sessões. O estudo não mede reconhecimento em conversa, e os vereditos vão valer para estas doze frases nesta tarefa.

## Por que treino e teste vêm de sessões diferentes

Uma versão inicial do sistema, testada com a voz do próprio pesquisador, escolhia sozinha a camada do modelo de fala que acertava mais. Ela escolheu a primeira camada, que guarda principalmente o som da gravação, e acertou quase todas as frases num teste em que as gravações de treino e de teste vinham de uma sessão só. Numa demonstração ao vivo, em 7 de agosto de 2026, com a mesma voz em outro dia e outro computador, errou com confiança máxima. As gravações daquela sessão tinham sido feitas em sequência, com poucos minutos entre elas, e as condições da gravação bastavam para separar as frases.

Desde então, as gravações de treino e de teste vêm sempre de sessões diferentes, gravadas em dias diferentes, e a configuração de cada sistema é escolhida só com as sessões de treino.

## Versões

| Commit | Data | O que é |
|---|---|---|
| `ad973ae` (tag `v0.1-referencia`) | 19 de outubro de 2026 | commit de referência citado pelo pré-registro; antecede o registro e ainda aplica regras anteriores |
| `a7db284` | 16 de novembro de 2026 | acrescenta três simulações citadas pelo pré-registro, os README em inglês e em português e o arquivo de citação; o programa de análise não muda |
| commits depois de `a7db284` | a partir de 5 de dezembro de 2026 | implementa a maior parte das regras registradas (as que faltam estão em [docs/osf_map.md](docs/osf_map.md)); ver [CHANGELOG.md](CHANGELOG.md) e [docs/differences_from_reference_commit.md](docs/differences_from_reference_commit.md) |
| tag `v1.0-congelada` | ainda não | a versão congelada, a única que processa gravações de participantes |

O histórico nunca é reescrito: toda mudança depois do commit de referência é um commit novo. A versão congelada é identificada pelo commit e pelo SHA-256 do conjunto de arquivos do programa de análise (`python analise/analise_do_estudo.py --hashes`), publicados por atualização datada do pré-registro antes de ela processar qualquer gravação de participante (campo 18).

## Pastas

| Caminho | Conteúdo |
|---|---|
| `analise/` | o programa de análise (linha de comando em `analise_do_estudo.py`, módulos em `estudo/`) e as definições congeladas dele (`chaves.json`) |
| `src/` | padronização do áudio e medidas da classe 1, representações do XLSR-53, classificadores, escolha da configuração, os sistemas Personalizado, Entre-pessoas e Entre-pessoas igualado, transcrição pelo Whisper e escolha forçada, avaliação oficial e exportação, o receptor da página de gravação, o banco de gravações, as regras da escuta e a retirada |
| `inconsistencia/` | o índice de variabilidade usado na hipótese 2 |
| `scripts/` | pontos de entrada pela linha de comando: treino dos sistemas Personalizados, avaliação oficial, ingestão, conferência técnica, dados sintéticos, demonstração, verificação da regra dos dois métodos, retirada |
| `simulacoes/` | simulações com dados sintéticos usadas para planejar a análise, as saídas publicadas em `resultados/` e `Simulacoes_tabelas.md`, as tabelas que o pré-registro cita |
| `pagina_coleta/` | os pictogramas ARASAAC mostrados na página de gravação e os identificadores deles; a página fica no repositório coleta-afi |
| `tests/` | os testes, agrupados por campo do pré-registro |
| `docs/` | guia de reprodução, mapa do pré-registro para o código, diferenças em relação ao commit de referência, formato dos arquivos de entrada do programa de análise ([docs/input_files.md](docs/input_files.md)), política de dados (em inglês) |
| `config.yaml` | o desenho registrado: frases, sessões, configurações, revisões dos modelos e os SHA-256 |

Identificadores, comentários, mensagens do programa e as chaves dos arquivos de resultado estão em português. O [docs/osf_map.md](docs/osf_map.md#glossary) tem um glossário dos nomes do código para os termos do pré-registro (em inglês), e o [tests/README.md](tests/README.md) lista as pastas de teste (`campo_NN_...` é o campo NN).

## Como rodar

Ambiente de referência: macOS arm64, Python 3.12. Nada abaixo baixa modelo nem toca em dado de participante. No Linux sem GPU, acrescente `--extra-index-url https://download.pytorch.org/whl/cpu` à linha do `pip install`.

```
git clone https://github.com/marco-cunha-21/afi-talk.git
cd afi-talk
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock
python analise/analise_do_estudo.py --help
python scripts/demonstracao.py /tmp/afi-demo                 # alguns segundos
python -m pytest tests -q --disable-warnings                 # cerca de 15 minutos na máquina de referência
```

- A demonstração grava um conjunto de dados sintéticos, roda a análise nele e imprime um resumo dos vereditos, em português, como todas as mensagens do programa.
- Os testes que precisam dos modelos reais ou do ambiente do WhisperX só rodam com `AFI_TESTES_REAIS=1`.
- O sistema Genérico roda num segundo ambiente (`requirements-whisperx.lock.txt`), chamado por subprocesso.
- No modo padrão, o programa de análise só roda a partir de um clone Git limpo; fora disso, ele para e indica `--modo em_verificacao`.

Detalhes, com os tempos de execução e o modo de esconder os avisos esperados da suíte de testes: [docs/reproduce.md](docs/reproduce.md) (em inglês).

**Simulações.** Precisam só de numpy e scipy (`simulacoes/requirements.txt`) e não usam gravação nenhuma. Para refazer uma simulação publicada e compará-la com o resultado publicado (cerca de um minuto):

```
cd simulacoes/h1
python frases_faltantes.py /tmp/frases_faltantes.json 2000
python ../conferir_simulacao.py /tmp/frases_faltantes.json resultados/frases_faltantes.json
```

Cada saída publicada registra qual versão do programa de análise a produziu ([docs/reproduce.md](docs/reproduce.md), seção 6). O arquivo `simulacoes/Simulacoes_tabelas.md` é gerado das saídas publicadas por `simulacoes/gerar_tabelas.py` (a versão em português, `Simulacoes_tabelas.pt-BR.md`, com `--idioma pt`), e `python simulacoes/gerar_tabelas.py --verificar` confere que o arquivo ainda corresponde a elas. A verificação da regra da 1b está em `simulacoes/verificacao_dois_metodos/`, e o [docs/reproduce.md](docs/reproduce.md), seção 3, mostra como comparar a identidade dela com o código.

## Termos usados nesta página

- *Campo N*: um campo numerado do formulário OSF Preregistration; o campo 23, por exemplo, lista as análises exploratórias.
- *Procedimento de Holm*: um modo de testar duas hipóteses mantendo a chance de qualquer falso positivo no nível escolhido, aqui 4%. A parte com o menor valor p tem de passar a 2%; só então a outra é comparada com 4%.
- *2% e 4%*: níveis de significância unilaterais, o maior valor p que ainda conta como sustentação.
- *Teste t corrigido para reamostragem*: o teste t com a correção de Nadeau e Bengio, que aumenta a variância do ganho médio para levar em conta a dependência entre os ganhos.
- *Jackknife*: o ganho é recalculado deixando de fora um participante por vez, e a dispersão desses valores dá um segundo erro-padrão.
- *Verificação da regra dos dois métodos*: uma execução das funções do programa em dados sintéticos sem ganho verdadeiro, que mede com que frequência a regra da 1b declara ganho a 4%. A regra reprova se essa taxa passar de 5% em algum cenário. A verificação rodou com o programa desta versão e aprovou a regra (maior taxa 2,00%; `simulacoes/verificacao_dois_metodos/`); se uma função que ela usa mudar antes do congelamento, ela roda de novo, e a 1b só recebe veredito se ela aprovar.
- *Classe 1*: os critérios automáticos de cada gravação (saturação, fala cortada no começo ou no fim); a gravação que reprova é excluída (campo 21).
- *Veredito*: a decisão registrada sobre uma parte da hipótese 1, sustentada ou não sustentada. Uma parte fica sem veredito quando vale um dos motivos registrados, por exemplo menos de três participantes elegíveis.
- *Avaliação oficial*: a execução única dos três sistemas nas gravações de teste (`scripts/avaliar_estudo.py`); ela grava os arquivos que o programa de análise lê.
- *Escuta*: uma pessoa ouve cada gravação e marca as que não têm fala do adolescente ou têm a voz de outra pessoa (classe 2, campo 21).

## Dados e privacidade

Não há gravações, transcrições, sistemas treinados nem dados por gravação de participantes neste repositório, e nada disso será publicado: a voz pode identificar quem fala.

- Os resultados por participante aparecem só pelo código.
- Dos resultados da avaliação oficial (pasta `results/`) e da análise, só cinco arquivos se tornam públicos. O `scripts/versao_publica.py` grava e confere esses arquivos e recusa qualquer característica do participante (idade, sexo, aparelho, notas de escala e semelhantes) ao lado de um código. A lista está no [docs/data_policy.md](docs/data_policy.md).
- Os sistemas treinados com gravações de participantes não são publicados, porque um classificador de vizinho mais próximo guarda as representações das gravações de treino.
- As gravações ficam fora do repositório, sob códigos de participante, numa conta do projeto sob controle da pesquisadora responsável.
- Uma retirada apaga o áudio do participante, as medidas derivadas e os sistemas treinados com as gravações dele, em todas as cópias. Um resultado já publicado não é refeito. O procedimento, com os passos manuais, está em [docs/data_policy.md](docs/data_policy.md).

O estudo foi aprovado pelo Comitê de Ética em Pesquisa do Centro de Ciências da Saúde da Universidade Federal da Paraíba (CAAE 00394526.8.0000.5188; parecer 8.739.574, de 17 de setembro de 2026).

## Página de gravação

As famílias abrem a página por um link pessoal, no próprio celular. O adolescente vê só os pictogramas da frase, para que a tarefa não vire leitura em voz alta. Cada tomada tem três toques: Ouvir (toca a frase-modelo), Gravar e Parar. A página é publicada a partir do [repositório coleta-afi](https://github.com/marco-cunha-21/coleta-afi).

Os pictogramas foram criados por Sergio Palao para o ARASAAC (https://arasaac.org), são propriedade do Governo de Aragão e são distribuídos sob a licença CC BY-NC-SA 4.0; um foi adaptado, com a retirada do texto de um balão de fala. A atribuição completa, como a licença exige: [ATTRIBUTION.md](ATTRIBUTION.md).

## Como citar

Para citar o estudo, cite o registro no OSF: https://doi.org/10.17605/OSF.IO/R3M26. Para citar o código, use o `CITATION.cff`.

## Autor

Marco Antonio Collavini Cunha

## Licença

Código sob a licença MIT (`LICENSE`). Documentação e figuras sob CC BY 4.0 (`LICENSE-CONTENT.md`). Os pictogramas do ARASAAC mantêm a licença própria, CC BY-NC-SA 4.0 (`ATTRIBUTION.md`).
