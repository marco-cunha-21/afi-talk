# Data policy

**No participant data is in this repository. Recordings, transcripts, representations
computed from the recordings, trained systems and per-recording results will not be
published.** Per-participant results are published only under the participant code, in the
five files listed under "What leaves `results/`".

## Why

- A voice can identify the speaker. The audio files are associated only with a participant
  code, and that is not enough to make them anonymous.
- A nearest-neighbor classifier stores the representations of its training recordings. A system
  trained on participant recordings is therefore treated as participant data.

## Where the data are

The recordings are kept outside the repository, under participant codes (the letter P and three
digits), in an account created only for the project, under the control of the principal
investigator. The program reads the location from the environment variable `AFI_DADOS` and
refuses a location inside a copy of this repository (`src/config.py`).

## What the repository contains instead

- Synthetic data generators: `scripts/gerar_dados_sinteticos.py`, `scripts/demonstracao.py`
  and the generators in `simulacoes/`. They draw correct and incorrect answers, or Gaussian
  vectors, from a declared model. There is no audio, no voice and no person in them.
- Simulation results in `simulacoes/*/resultados/`, all synthetic.
- `tests/campo_23_exploratorias/sintetico/ics.csv`, an invented example of the file of field
  23, item 19 (made-up codes and means).

## What protects the repository

- `.gitignore` excludes every audio format that phones, browsers and messaging apps produce,
  trained models and arrays of representations in the usual formats, compressed archives,
  credential files, the `results/` folder and the data folders.
- Transcripts, the protected audit of the transcripts and the record of withdrawals go to the
  data store under `AFI_DADOS`, never to `results/`. `results/` names participants only by code
  and test recordings by file name.
- The recording database keeps no free text from the family. Of the questions of each session,
  it keeps the room, the position of the phone and "something different today" as categories,
  and of the answer about the device only the terms that classify the operating system (system,
  brand, line, short model number); of the report after the session, only the yes or no about
  help beyond the model phrase (`src/io_store.py:condicoes_sem_texto_livre`,
  `scripts/ingerir_do_drive.py:filtrar_relato`). A number in the device answer is kept only right
  after a brand or line word, and only one, so pieces of a document or phone number do not pass.
  To detect a change of device between sessions, the database also keeps a keyed hash of the
  device answer (HMAC-SHA256 with a salt created in the data store, `sal_das_impressoes`), not
  the answer. The salt stays in the store and is never copied to the repository or to
  `results/`. The hash protects the answer only from someone who has the database without the
  salt: whoever has a copy of the store, salt included, can test guesses of short answers until
  a hash matches. If the store is moved or restored without the salt while it already holds
  hashes, ingestion stops and asks for the salt (a new salt would mark every later session as a
  change of device). The answer as the family wrote it stays only in the sidecar on the Drive of the
  project account. The researcher's files of location, accompanying person and technical
  guidance take values from closed lists only.
- `results/` is inside the clone. With real data, keep the clone outside any folder synchronized
  by a cloud service (on macOS, `~/Documents` and `~/Desktop` are often synchronized by
  iCloud): ignoring a folder in Git does not keep it out of a backup or a synchronization.
- Published results show participants only by code, and the parent intelligibility scale only
  in aggregate: the public version leaves out the mean of a group with fewer than three
  answers (`src/versao_publica.py`).

## What leaves `results/`

Only these five files are public, written and checked by `scripts/versao_publica.py <evaluation
folder> <analysis result> <new folder>` (`src/versao_publica.py`), which refuses any other file
and any column or key of characterization next to a participant code (field 16: "No
characterization data are linked to an adolescent in public reports"). In the JSON the check is
a positive list: a participant code may appear only as a key of the per-participant maps of the
analysis (gain per participant, who is out and why, the per-participant measures), with only
the keys of those blocks; as the value of `pessoa` in a row with the listed keys; or in the
listed lists of participants. Any other map from code to value, list of codes under a category,
row with another key, or characterization key at any depth of a participant block is refused.
The JSON also leaves out the SHA-256 of the internal characterization files (for example
`sessoes_por_participante.csv`, `sistema_do_aparelho_por_gravacao.csv`, `ics.csv`), which a
small file would let someone confirm a guess against; the hashes stay in the internal result:

| File | Content |
|---|---|
| resultado_da_analise.json | the analysis result; the help beyond the model phrase is summed over the group, not given per participant; the internal figure is not referenced |
| `medidas_da_pagina.csv` | per code: share of training positions recorded again and distribution of the interval between the model phrase and the recording |
| `sessoes_por_participante.csv` | per code and session: recordings kept, days, duration, whether device, room, location or accompanying person changed, technical guidance given |
| `fala_cortada_nas_sessoes_3_a_6.csv` | per code, session and phrase: recordings received and rejected for truncated speech |
| `inteligibilidade_sem_cor.png` | the figure of item 13 of field 23, without the color by device system |

Everything else in `results/` is internal and is not published: among others `acertos.csv`,
avaliacao.json, `sistema_do_aparelho_por_gravacao.csv` (manufacturer, model, system and browser
of each recording), the internal `sessoes_por_participante.csv` (device, room, position, location,
accompanying person, "anything different"), `medidas_da_pagina.csv` with the help per session,
the per-recording tables and the figure of item 13 colored by device system. The tables of item 14 of
field 23 are in the result with only the number of participants in each category, with no mean
or other value; a category with fewer than three participants or with the whole group is shown
only with a mark, and so is the smallest of the other categories with participants still shown
with their number, in the same classification and group (all of them, when several tie as the
smallest); the public version refuses any other value there, a missing operating system or
location category and a single category without the mark. The internal result also records, in
each classification and group, the total of the group and the number of participants in each
category, the suppressed ones included; the public version uses them before writing, redoing
the whole suppression rule from the numbers, refuses any table that differs from what the rule
gives, and publishes neither.

## Withdrawal

Withdrawal is possible at any time, without justification, and deletes the audio files, the
derived measures and the systems trained with the participant's recordings (preregistration,
field 22). Before the single analysis run, the participant is removed from all
analyses, including as a donor. After it, the published result is not redone, and the report
states only that a withdrawal occurred.

The recordings and what derives from them are in five places. Steps 1 to 3 are manual; the
withdrawal command does not reach them and does not check them. Record the date of each step.

1. Receiver (Google Apps Script project). First revoke the participant's link, so that nothing
   new arrives: in the script properties, delete `SEGREDO_<code>`. Then delete the properties
   `CANAL_<code>_s<N>` (device and room of each session), `INICIO_<code>_s<N>` (start of each
   session) and `RELATO_<code>_s<N>` (the report after each session). In the collection
   program (coleta-afi repository), the function `revogarParticipante` of `Codigo.gs` deletes
   the secret first and then these properties; check in the script properties that none is left.
2. Google Drive. Delete the participant's folder in the study folder, then empty the Drive
   trash; otherwise the files stay in the trash for 30 days.
3. Downloaded copy. Delete the participant's folder in the local copy downloaded from Drive for
   ingestion (audio and sidecars).
4. Local data store and `results/`: `scripts/retirar_participante.py <code>` shows the plan;
   `--executar --confirmo <code>` deletes; `--verificar` lists what is left. It deletes the
   recordings, the participant's model, the models of other participants that used the
   recordings as donor, the cache of representations (whole) and the derived measures: every
   file of the data store and of `results/` that names the code (the listening review, the
   integrity record, their lines in the record of exclusions and in the researcher's files of
   location, accompanying person and technical guidance, their entry in the protected
   transcript audit, and every first-level folder of `results/` that names them, deleted
   whole). In a CSV of the data store shared by several participants (the researcher's files,
   among them `ics.csv` and `servico_por_participante.csv`), only the participant's lines are
   deleted. The command records no reason. Its output states that it checked only the local
   store and `results/`, and lists the manual steps.
   The researcher keeps `ics.csv` (code and ICS mean) and `servico_por_participante.csv` (code and
   pseudonymized service) in `<store>/registro_da_pesquisadora/`, with the files of location and
   guidance, and copies them into the evaluation folder before the single analysis run; the answers
   of the scale in the form and the characterization (age, sex, clinical report) are outside the
   program, and what happens to them on withdrawal follows the consent form.
5. Systems of other participants. The command lists the invalidated models. Before the single
   analysis run, they are retrained and the official evaluation runs without the participant.
   After it, nothing is retrained or redone (`src/retirada.py` neither retrains nor runs the
   evaluation).

## Ethics approval

Research Ethics Committee of the Health Sciences Center, Federal University of Paraíba
(CAAE 00394526.8.0000.5188; approval 8.739.574, 17 September 2026).
