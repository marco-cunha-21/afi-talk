# Input files of the analysis program

`analise/analise_do_estudo.py <dir_dados> <saida.json>` reads only CSV and JSON files in
`<dir_dados>`. It reads no audio and no transcript. The official evaluation
(`scripts/avaliar_estudo.py`, through `src/exportar_acertos.py`) writes these files;
`scripts/gerar_dados_sinteticos.py` writes a synthetic `acertos.csv` in the same format.

`acertos.csv` is always required. In the preregistered mode, the four files that the official
evaluation writes for Hypothesis 1 are required too (`treino_por_sessao.csv`,
`entre_pessoas_igualado.csv`, `escolha_forcada.csv`, `generico_large_v3.csv`;
`estudo/principal.py:INSUMOS_OBRIGATORIOS`): without one of them the analysis stops with exit
status 3 and writes no result. Each other file feeds one analysis; when it is missing, that
analysis is written into the result as not run, with the reason, and nothing is put in its
place. In the other modes, the four files are optional too. A file that is present and malformed stops the analysis or the part that
reads it, with the line and the reason. The result records the SHA-256 and the size of every
input file the analysis reads, or that a file was not found (`procedencia.entradas`). In the
preregistered mode, avaliacao.json is required, with the commit of the official evaluation
(`metadados.git_commit`), and that commit must be the commit of the analysis.

All files are UTF-8 CSV with a header row, except avaliacao.json. `pessoa` is the
participant code and `gravacao` the file name of a test recording, the same in every file and
in the three systems. `acerto` is always written as exact text: `0`, `1` or `1/t`, where t
(2 to 12) is the number of phrases tied at the top score and the requested phrase is among
them.

## `acertos.csv` (required)

One line per participant, test recording and system. Written by
`src/exportar_acertos.py:gravar_acertos_csv`; read by `estudo/leitura.py:ler`.

| Column | Content | Checked by the program |
|---|---|---|
| `pessoa` | participant code | |
| `grupo` | `afi` (the group of Hypotheses 1 and 2) or `tipico` | another value, an empty value, or two groups for one participant stops the analysis |
| `sessao` | 5 or 6 | a session other than 5 or 6 stops the analysis: the index comes from sessions 3 and 4 and the accuracy from sessions 5 and 6 (field 07) |
| `frase` | label of the requested phrase | a label outside `frases_alvo` of `config.yaml` stops the analysis; outside the preregistered mode, a file with no label among the twelve is read as synthetic data with its own labels |
| `condicao` | `personalizado`, `entre_pessoas` (the complete cross-speaker system) or `generico` | |
| `acerto` | `0`, `1` or `1/t` | any other form stops the analysis; `1/t` requires the t tied phrases in `predito`, with the requested phrase among them |
| `predito` | the phrase answered; on a tie, the tied phrases in alphabetical order separated by `\|`; empty when the system gave no answer | |
| `sti` | variability index of the phrase (field 17), empty for a phrase without a valid block | a non-numeric value stops the analysis; an index in more than 8 phrases of a participant stops it; fewer than 4 phrases with an index takes the participant out of Hypothesis 2 only |
| `gravacao` | file name of the test recording | the same recording twice in one condition of one participant stops the analysis |
| `causa` | `acertou`, `predicao_errada`, `empate_no_topo`, `sem_saida` or `falha_tecnica`; the analysis also accepts `gravacao_ausente`, which only the synthetic generator writes | a value outside this list, a cause that contradicts `acerto` or `predito`, or a cause in only part of the lines stops the analysis |

Optional columns. Without `causa` (or with it empty in every line) the reason of each error is
unknown: recordings marked `gravacao_ausente` are not recognized, and item 3 of field 23 per
participant is not computed. Without `gravacao`, the check that the three systems have the same test recordings compares
the number of lines per phrase and session; 1b, 1c, the large-v3 comparison and the
sensitivities pair the systems by `pessoa` and `gravacao`.

The cause `sem_saida` is an empty transcript (the Generic system of the main comparison runs
without the voice activity detector); `falha_tecnica` is a failure of the program that persisted after a new
attempt and counts as an error (field 22). A recording excluded in classes 1 or 2 leaves the
three systems and has no line in the file the official evaluation writes; its class and reason
are in avaliacao.json. In the synthetic file, a line with `gravacao_ausente` stands for such a
recording.

In the preregistered mode the analysis stops when the three systems do not have the same test
recordings of a participant (field 18). The Generic system with no line at all for a participant
is the unavailable system of field 22: the participant leaves Hypothesis 1, with the reason
(`estudo/h1a.py:h1a_frases_fixas`). The full cross-speaker system with no line for a participant
removes no one from Hypothesis 1, which needs only the contrast with the Generic system.

The synthetic generator writes the columns `pessoa` to `causa`, plus
`consistencia.csv` and verdade.json, which the analysis program does not read.

## Files of Hypothesis 1 and its comparisons

### `treino_por_sessao.csv`

Number of valid training recordings per participant, phrase and training session. Columns
`pessoa`, `frase`, `sessao`, `validas` (the program uses `pessoa`, `sessao` and `validas`,
which must be integers). Read by `estudo/leitura.py:ler_treino_por_sessao`; a training
session counts as done when some phrase has at least two valid recordings in it (field 20).

Missing: in the preregistered mode the analysis stops (exit status 3); in the other modes the
training sessions are not checked and the program prints a warning. The official evaluation and `scripts/demonstracao.py`
write it; `scripts/gerar_dados_sinteticos.py` does not.

### `entre_pessoas_igualado.csv` and `entre_pessoas_igualado_sorteios.csv`

The matched cross-speaker system of Hypothesis 1b, one line per participant, round, draw and
test recording. Columns `pessoa`, `versao` (`igualado`, `personalizado_reduzido` or
`completo`), `sem` (empty in the main round, the code of the participant left out in a
jackknife round), `sorteio` (1 to 20 for `igualado` and `personalizado_reduzido`; 0 for
`completo`, which appears only in the jackknife rounds), `frase`, `sessao`, `gravacao`,
`acerto`. An optional column `calculavel` must be `1`. Read by
`estudo/h1b.py:conferir_entre_pessoas_igualado`.

The register of the draws has one line per donor recording of each draw, with the columns
`pessoa`, `sem`, `braco` (`igualado` or `personalizado_reduzido`), `sorteio`, `doadora`,
`arquivo_doado`, `frase_doada`, `sessao_doada`, `semente`; the exporter also writes `camada`,
`classificador` and `origem_da_configuracao`. The program checks the draws against the
seeds and the rounds declared in avaliacao.json (`estudo/h1b.py:conferir_sorteios_do_igualado`).

Missing `entre_pessoas_igualado.csv`: the preregistered mode stops; in the other modes 1b receives no verdict. Missing the register of the
draws or avaliacao.json: in the preregistered mode 1b receives no verdict; in the other
modes the check is reported as not done. A difference between the files and the declared
seeds refuses 1b in any mode.

`entre_pessoas_igualado_configuracao_padrao.csv` (sensitivity 4 of 1b) and
`entre_pessoas_igualado_centragem_por_falante.csv` (field 23, item 9) have the same format;
each one is written with its own register of draws.

### `escolha_forcada.csv`

The forced choice of Hypothesis 1c, one line per test recording and score. Columns `pessoa`,
`frase`, `sessao`, `gravacao`, `versao` (`media_por_token`, which decides 1c, `soma` or
`calibrada_silencio`), `acerto`, and the optional `falha` (`0` or `1`; a failure counts as an
error and must have `acerto` 0) and `empate` (`0` or `1`; a tie is worth `1/t` or `0`, and a
failure is not a tie); the exporter also writes `causa`. The ties are counted by participant
next to the UAR (field 16). Read by
`estudo/h1.py:ler_sistema_por_gravacao`. Every test recording of 1a needs a line.

Missing: the preregistered mode stops; in the other modes 1c has no result and receives no verdict.

### Files in the format of one system per recording

`generico_large_v3.csv` (secondary comparison with Whisper large-v3),
`generico_outra_versao_do_vad.csv` (field 23, item 2: the Generic system with the default
detector), `escolha_forcada_calibrada_no_participante.csv` (item 16), `molde_dtw.csv` (item 17),
`transcricao_livre_no_executor_da_escolha_forcada.csv` (item 18) and
`generico_com_frases_como_contexto.csv` (item 15). Item 1 also reads these files, and
`escolha_forcada.csv`, for the UAR of each system. Required columns `pessoa`, `frase`,
`sessao`, `gravacao`, `acerto`; optional `falha` (`0` or `1`), `empate` (`0` or `1`, checked
against `acerto` and counted next to the UAR; without it the count is not made) and `versao`
(empty in `generico_large_v3.csv`); the exporter writes `pessoa`, `frase`, `sessao`, `gravacao`,
`acerto`, `empate`, `falha`, `causa`. The `causa` column is a record for the reader, which
the analysis does not read; it separates a recording emptied by the voice activity detector
(`esvaziada_pelo_detector`) from an empty transcript (`sem_saida`) and from a failure of the
program (`falha_tecnica`). In the large-v3 comparison and in items 15 to 18, a
participant with a failure of the program in every test recording leaves that comparison,
with the reason. Every test recording of 1a needs a line; the UAR of each system comes from
those recordings and the evaluable phrases, and a line of another recording is not used.

Missing: that comparison is written as not run, with the reason; a missing `generico_large_v3.csv` stops the preregistered mode. The official evaluation writes
`generico_com_frases_como_contexto.csv` from the outputs of the phase of field 22 (item 15:
the twelve phrases, separated by a comma and a space, as the initial text of the decoder).

### `personalizado_configuracao_padrao.csv`

The Personalized system in the default configuration (field 23, item 4). Columns `pessoa`,
`frase`, `sessao`, `gravacao`, `acerto`, `configuracao`, `igual_a_selecionada`. Every test
recording of 1a needs a line. Missing: item 4 is not run.

### `comeco_das_gravacoes.csv`, `personalizado_sem_comeco_antecipado.csv`, `entre_pessoas_igualado_sem_comeco_antecipado.csv`

Field 23, item 7. `comeco_das_gravacoes.csv`: one line per training and test recording of each
evaluated participant, columns `pessoa`, `gravacao`, `conjunto`, `sessao`, `intervalo_ms` (the
interval between the end of the model phrase and the actual start of the recording, sent by the
page; empty without the measure) and `antecipada` (`1` below 300 ms, `0` otherwise, also
without the measure). A mark that disagrees with the interval, or a test recording of 1a
without a line, leaves item 7 not run. `personalizado_sem_comeco_antecipado.csv`: the
Personalized system retrained without the early training recordings, on the same test
recordings, with the columns of `personalizado_so_sessao_1.csv` plus
`gravacoes_de_treino_tiradas`. `entre_pessoas_igualado_sem_comeco_antecipado.csv`: the matched
cross-speaker system and the reduced Personalized system redone without them, in the format of
`entre_pessoas_igualado.csv`. Missing: item 7 is not run, with the reason.

### `personalizado_so_sessao_1.csv`

The Personalized system trained on session 1 only (field 23, item 11). Columns `pessoa`,
`frase`, `sessao`, `gravacao`, `acerto`, `configuracao`, `gravacoes_de_treino`, all required.
Missing: the training curve is not run.

### `marcas_por_gravacao.csv`

Marks per recording for item 6 of field 23. Columns `pessoa`, `gravacao`, `barulho` (noise
marked by the family: `1` only when the box of the recording page is `sim`; `nao_marcado` or no
mark is not reported, Protocol, section 7), `fala_cortada` (truncated speech marked in the
listening review), `incerta` (recording marked as uncertain), each `0` or `1`; item 6 removes a
recording with any of the three. Another value, or a missing file, leaves item 6 not run, with the reason.

### `selecao_por_participante.csv`

The configuration chosen for each participant. Columns `pessoa`, `configuracao`, `esquema`,
`usa_configuracao_padrao`, `uar_da_escolha`; the program reads `pessoa` and
`usa_configuracao_padrao` (`1` or `0`; the fraction by group, field 15). Missing: the fraction
is not computed.

## Files of Hypothesis 2

One file per cell (participant and phrase), with the columns `pessoa`, `frase`, `valor`. Their
names are frozen settings in `analise/chaves.json`; `src/entradas_da_h2.py` writes them.

| Setting in `analise/chaves.json` | File | `valor` |
|---|---|---|
| `sensibilidade_h2_sessao_do_bloco` | `h2_sessao_do_bloco_por_celula.csv` | 3 or 4, the session of the day the valid block was recorded (the cell covariate) |
| `h2_repeticoes_do_bloco` | `h2_repeticoes_do_bloco_por_celula.csv` | integer from 6 to 12 (complete blocks only) |
| `h2_indice_marco_de_voz` | `h2_indice_marco_de_voz_por_celula.csv` | index with the voicing landmark as onset |

An empty `valor` means no value for that cell. A non-numeric value, a value outside the
domain, a repeated cell or a missing column stops the analysis. Missing file: that sensitivity
of Hypothesis 2 is not run, with the reason. The official evaluation does not write the file of
the voicing-landmark criterion.

## Descriptive and exploratory files

| File | Columns the program reads | Missing |
|---|---|---|
| `datas_das_sessoes.csv` | `pessoa`, `sessao`, `primeira_gravacao_em` and `ultima_gravacao_em` (local ISO timestamps; the first ten characters give the day), `banco_ilegivel` (filled when the exporter could not read the participant's database); the exporter also writes `gravacoes` and `gravacoes_sem_data` | the interval between sessions, the sessions on the same day and the sessions done per participant are not computed |
| `inteligibilidade_no_treino.csv` | `pessoa`, `taxa_de_erro_somada` (required when the file exists), `motivo`; written by `src/inteligibilidade.py` with the word error counts and rate of the Generic system on the training recordings and the share of transcripts identical to the requested phrase | item 13 of field 23 is not run |
| `ics.csv` | `pessoa` (participant code) and `ics_media` (the ICS mean: mean of the seven items, or of the other six with one item unanswered; empty with two or more unanswered), and no other column: no name and no item answers (Detailed Protocol, Section 11). Another column, an empty or repeated code, or a mean outside 1 to 5 stops the analysis, and the message does not show the value. The result reports the scale in aggregate only, by group (field 16), and item 19 of field 23 (Spearman coefficient, 95% interval and n, for the participants eligible for Hypothesis 1 with an ICS mean). Synthetic example: `tests/campo_23_exploratorias/sintetico/ics.csv` | the scale is not reported, and item 19 of field 23 is not run, with the reason |
| `servico_por_participante.csv` | `pessoa`, `servico` (pseudonymized code, `S` and 1 to 3 digits; another form, a missing column or a repeated participant stops the analysis, and the message does not show the value) | item 14 of field 23 reports no service category |
| `sessoes_por_participante.csv` | written by the official evaluation (below); the analysis reads only `pessoa` and `local` (`casa` or `consultorio`; another value stops the analysis, and the message does not show it), for the location in item 14 of field 23 | item 14 reports no location, with the reason |
| `sistema_do_aparelho_por_gravacao.csv` | `pessoa`, `gravacao`, `sessao`, `sistema` (`ios`, `android` or `indeterminado`), `discordancia` (empty, `sim` or `nao`); the exporter writes the columns of `src/exportar_acertos.py:COLUNAS_DO_SISTEMA` | item 14 of field 23 reports no operating-system category, and the figure of item 13 has no colors by system; a value outside these lists has the same effect, with the reason |
| `medidas_da_pagina.csv` | `pessoa` and the numeric columns `posicoes_de_treino`, `posicoes_de_treino_regravadas`, `fracao_de_posicoes_de_treino_regravadas`, `posicoes_de_treino_sem_contagem`, `intervalo_modelo_gravacao_n`, `intervalo_modelo_gravacao_sem_medida`, `intervalo_modelo_gravacao_min_ms`, `intervalo_modelo_gravacao_p25_ms`, `intervalo_modelo_gravacao_mediana_ms`, `intervalo_modelo_gravacao_p75_ms`, `intervalo_modelo_gravacao_max_ms`, `sessoes_com_ajuda`, `sessoes_sem_ajuda`, `sessoes_sem_resposta_da_ajuda` (empty: no value), and `motivo`; written by `src/medidas_da_pagina.py` from the sidecars of the database (number of takes of each kept recording, interval measured by the page) and from the session reports (`relatos_da_sessao.jsonl`). The result puts each participant's line next to the gain over the Generic system (field 16; `medidas_da_pagina` in the result). A missing column, a non-numeric value or a repeated participant leaves the measures not reported, with the line and the reason, and the rest of the analysis runs | the measures are reported as not available, with the reason |

## avaliacao.json

Written by the official evaluation (`src/avaliacao_estudo.py`). The program reads from it the
blocks of the matched cross-speaker system of each participant (`registros`, with the rounds
and the count per phrase and session), the SHA-256 of `entre_pessoas_igualado.csv` and of its
register of draws (`metadados.entre_pessoas_igualado`) and the SHA-256 of
`inteligibilidade_no_treino.csv` (`metadados.inteligibilidade_no_treino`). Missing or without
the SHA-256: the draws of 1b are not checked (see above) and the origin of the intelligibility
measure is reported as not verified. It also reads `nao_avaliados`, everyone in the database who
was not evaluated on the test (donors, listed participants without a valid test recording,
participants of the typically developing group left out of the list), with group and reason,
and shows that reason in the flow of participants. From the `fluxo_de_gravacoes` of each
record (received, excluded in class 1 at ingestion, excluded in class 1 and in class 2 when the
database is read, analyzed, by session, set and phrase) and from
`exclusoes_por_voz_de_outra_pessoa`, it reports the exclusions by class and the number of
exclusions for the voice of another person by participant (field 21; `exclusoes` in the flow of
participants; null when the file or the key is missing). Each record of `registros` also carries
`convergencia_da_regressao_logistica` (field 15: the logistic regression fits that did not
converge within the iteration limit, with the warning), which the analysis does not read.

## Files written next to them and not read

The official evaluation also writes `variacao_ao_lado_do_sti.csv` (loudness and duration
variation of each block) and `fidelidade_da_coleta.csv` (positions recorded, attempts and
recordings again per phrase and session), `sessoes_por_participante.csv` (per participant and
session: recordings kept, days with recordings, duration between the first and the last receipt
in minutes, device, room and position of the phone as categories and whether device or room
changed since session 1, location, accompanying person and their change, technical guidance
given after the session, and whether anything was different that day, `sim`, `nao` or `sem
resposta`; fields 11 and 16; the analysis reads only the location, for item 14 of field 23) and
`fala_cortada_nas_sessoes_3_a_6.csv` (per participant, session and phrase of sessions 3 to 6,
the recordings received and those rejected for truncated speech on entry to the database; field
11). The analysis program does not read the others; avaliacao.json declares them (`metadados.medidas_da_pagina`,
`metadados.registro_das_sessoes`).

These files come from the data store, outside the repository. The session report
(`relatos_da_sessao.jsonl`, in the participant's folder of recordings) keeps, for each session, only the code, the session,
the answer about help beyond the model phrase (`sim` or `nao`) and the date; the ingestion
copies nothing else from the report on Drive, and the first report of a session counts. The
researcher's files are in `<store>/registro_da_pesquisadora/`: `local_e_acompanhante.csv`
(`pessoa`, `a_partir_da_sessao`, `local` in `casa` or `consultorio`, `acompanhante` in
`familiar` or `fonoaudiologa`) and `orientacao_tecnica.csv` (`pessoa`, `depois_da_sessao`,
`data`, `itens`, one or more of `distancia_20_30_cm`, `menos_ruido_no_mesmo_comodo`,
`mesmo_navegador`, `fechar_outros_aplicativos` separated by `|`). A value outside these lists
is not copied, and the line is reported with the reason. No free text is read or written. The
device answer enters the database also as a keyed hash (`dispositivo_impressao`, HMAC-SHA256
with the salt in `<store>/sal_das_impressoes`, created on the first recording), used only to
compare sessions. The salt stays in the store; whoever has the store with the salt can test
guesses of short answers (`docs/data_policy.md`). Before the hash, the answer is reduced to
letters and digits without accents, in lower case, without the brand and line names that do
not tell devices apart (`src/io_store.py:texto_normalizado_do_aparelho`), and joined without
spaces: "iPhone 13" and "iphone13", or "Galaxy A14" and "Samsung Galaxy A14", give the same
hash. A different word ("celular da mãe" and "o celular da mãe"), a different order of the
other words or a typo still counts as a change. What of these files is public is in `docs/data_policy.md`, section "What
leaves `results/`".
