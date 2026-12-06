# Differences from the reference commit

The preregistration cites three commits of this repository:

- `ad973ae` (19 October 2026), the reference commit. It predates the preregistration and
  still applies rules that predate it.
- `a7db284` (16 November 2026), which adds three simulations, the README and the citation
  file, without changing the analysis program.
- `b5d6ac1` (5 December 2026), which adds the result of the check of the two-method rule
  (`simulacoes/verificacao_dois_metodos/verificacao.json`). It is a commit of this version.

The preregistration states that its text governs, that the frozen version implements the
registered rules and receives its own tag, and that this file lists the differences. This page
lists what changed between `a7db284` and this version, by field of the preregistration. Nothing in the
history was rewritten: every change is a commit after `a7db284`.

This version implements the registered rules listed below. It is not yet the frozen version:
the rules that are still missing are listed at the end of [osf_map.md](osf_map.md), and the
preregistration requires them before the freeze.

## Analysis program (`analise/analise_do_estudo.py` and `analise/estudo/`)

| Field | At the reference commit | In this version |
|---|---|---|
| 18 | The program stopped with an error on any call from the command line, including `--help` (the module had no docstring and the argument parser read it) | It runs; a test calls `--help` and an end-to-end run on synthetic data |
| 03, 20 | After 1a, the forced choice and 1b formed a family tested by the Holm procedure at 4% | The Holm procedure at 4% applies to 1a and 1b (the smaller p value against 2%, the other against 4%; a part without a verdict leaves the other alone at 4%); 1c is tested at 4% only when both are supported (`analise/estudo/sequencia_h1.py`). The earlier family (forced choice and 1b after 1a) is kept only for the simulation that compares the rules (`simulacoes/sequencia/regra_anterior.py`) |
| 18, 20 | Without 1a supported, 1b was reported as exploratory with p values | 1b is always computed; a part without a verdict (1a, 1b or 1c) is reported as estimate and 95% interval (in 1b, with the larger standard error), without t, p value or 92% interval; the sign-flip permutation alongside 1a is computed only when 1a has a verdict |
| 03, 15, 20 | The forced-choice comparison required winning against three scores (sum, mean per token, silence-calibrated) | 1c is still decided by the three scores, now by the largest of the three one-sided p values, on the participants with a result on all three, and only after 1a and 1b are supported |
| 20 | Eligibility accepted any two sessions and one evaluable phrase, with the minimum of four applied later | Training done in both training sessions, at least one valid recording in each of sessions 5 and 6, a Generic result and four evaluable phrases |
| 20, 21 | A phrase without the minimum of training recordings left the three systems | A phrase is evaluable with three valid test recordings, whatever the training; a phrase without training stays in the answer set and counts as an error of the Personalized and cross-speaker systems; there is no sensitivity analysis with a training requirement |
| 20, 22 | "No verdict" only for fewer than three participants or zero variance | Also when one of the twelve phrases is evaluable for no eligible participant (1a and 1c; the large-v3 comparison is then left without an estimate), when a draw has no matched classifier (1b) and when the forced choice has no result (1c); 1c also needs three participants |
| 15, 22 | A phrase left 1b when the donors lacked recordings | Both sides are reduced to the number the donors have, down to zero, and no phrase leaves 1b |
| 20 | Label "conclusão plena" with eight or more participants | Only the label "preliminar, nesta amostra" from three to seven participants |
| 03, 15 | No comparison with Whisper large-v3 | Secondary comparison with mean gain, standard error and 95% interval, without p value |
| 03, 23 | t test over the means per service | No test and no strata: only the number of participants is reported by device system, location and service category, in each category with three or more participants and fewer than the whole group, with no mean, and with complementary suppression (item 14 of field 23); the verdicts do not extend to other services |
| 18 | Hypothesis 2 used only the participants eligible for Hypothesis 1 | Participants with CAS, eligible or not for Hypothesis 1 (`participantes_da_h2`) |
| 18, 19, 20 | Two of the four cell covariates of Hypothesis 2 were undefined | Three sensitivity analyses in a single table, with coefficient and p value: the session of the block as covariate, complete blocks only and the voicing-landmark criterion for speech onset; the p value of Hypothesis 2 is reported without adjustment and without a 5% reference; cell accuracy only as a proportion |
| 20, 23 | Sensitivity analyses of Hypothesis 1 spread over several outputs | Single table of items 2 to 7 of field 23 in the registered order, with the list of disagreements; item 3 of field 23 also per participant (share without a Generic answer, difference between the two versions, count by cause, accuracy of the Personalized system next to chance); negative gains and smallest gain alongside a supported verdict; absolute accuracy alongside 1a; three individual categories |
| 16 | UAR only | Raw accuracy as secondary outcome; word error rate computed with jiwer and summed per participant, and the share of transcripts identical to the requested phrase; next to each UAR, the number and share of recordings with a tie for the highest score |
| 18 | A run in exploratory mode with the registered settings was labeled as the analysis of the study | The exploratory mode is always labeled exploratory; the preregistered mode labels its result as incomplete while a piece of the freeze is pending |
| 18 | Each participant had an exact McNemar test and a Newcombe interval per comparison | No test per participant: Wald interval with Welch-Satterthwaite degrees of freedom, on variances of at least one disagreement per phrase (1/n_f), with two-stage resampling and the Newcombe interval as descriptive sensitivities |
| 18 | Test recordings present in one system and missing in another were left out of that comparison, or marked as an error in it, and the analysis went on | The preregistered mode stops, with exit status 3 and no result, when the systems of Hypothesis 1 (Personalized and Generic in `acertos.csv`; the matched cross-speaker system in each draw of the main round; the forced choice on each of its three scores) do not have the same test recordings of a participant; the other modes print a warning and record the pairs of systems in `mesmas_gravacoes_de_teste` |
| 22 | The dates of the sessions were read and sessions opened on the day the previous one ended were counted | Also the interval between sessions, in days from the day of the last recording of the previous session done to the day of the first recording of the session, per participant and session, with minimum, median and maximum (`intervalo_entre_sessoes`) |
| 18, 20, 23 | The Wilcoxon test was reported next to 1a, and exploratory comparisons had a p value from eight participants upward | Only the sign-flip permutation next to 1a; no analysis of field 23 has a p value, and the nineteen items of field 23 are written under their numbers (absolute accuracy first, with the number of participants with a UAR of 95% or more in each system) |
| 18 | A part of Hypothesis 1 was reported with the 92% and the 95% intervals | One interval per result: 92% for a part with a verdict, 95% for a part without a verdict and for the descriptions |
| 18 | No check that the input files came from the official evaluation of the same commit | In the preregistered mode it stops (exit status 3, no result) when avaliacao.json is missing, records another commit or another SHA-256 of `acertos.csv`, when one of the four files written for Hypothesis 1 is missing, or when a participant lacks a system without the recorded reason (fields 18, 20 and 22) |
| 18, 24 | One file, identified by one SHA-256 | `analise/analise_do_estudo.py` is the command line; the program is in the modules of `analise/estudo/`, and every result records the SHA-256 of each file and one hash of the set (see [reproduce.md](reproduce.md), section 6) |

## System modules (`src/`)

| Field | At the reference commit | In this version |
|---|---|---|
| 15 | No code chose among the four configurations | `src/selecao.py`: choice with the training sessions only, tie-breaking by accuracy, top-3 and order, and the default configuration when a phrase has fewer than two valid recordings in a training session |
| 15 | No code produced the matched cross-speaker system | `src/entre_pessoas_igualado.py`: 20 draws with the same donor order per session, configuration chosen leaving one donor out, reduced Personalized system, jackknife rounds. The donors are all participants in the CAS group with valid training recordings, eligible or not, including those who stopped before the test (`src/io_store.py:doadores_do_grupo_com_afi`); a donor outside the evaluated list donates in every jackknife round |
| 15 | Seed 42 reached only the `random_state` of the classifiers | Seed 42 is also set on the global numpy state at the start of training and of the official evaluation (`src/classifier.py:aplicar_semente_global`); no number changes, because no code of the program draws from the global state |
| 15 | The function robustez_do_segundo_classificador of src/analise.py compared, on the selection rows, the winning configuration with the second classifier, an analysis the preregistration does not register | No repetition with a second classifier: metricas.csv, tabela_resumo.md and avaliacao.json report the registered systems only |
| 15 | The convergence warning of the logistic regression was not captured: it went to the standard error output only, and no result file recorded it | A fit that does not converge within 2,000 iterations is used as it is, and the warning is recorded in varredura.json, modelo.json and avaliacao.json (`src/classifier.py:RegressaoLogisticaComAviso`) |
| 15 | With a single donor, the cross-speaker system was unavailable (`src/conditions.py` required two other participants of the group) | The default configuration, with the reason, in the full and in the matched cross-speaker systems; with no donor, both are unavailable |
| 15 | Generic system in int8, WhisperX without a pinned version, with the voice activity detector | float32, WhisperX 3.8.6 pinned in `requirements-whisperx.lock.txt`; the main comparison and large-v3 run without the detector, and the version with the detector is the sensitivity analysis of item 2 of field 23 (`src/saidas_do_whisper.py`) |
| 15 | The forced-choice executor was not in the repository | `src/ponte_escolha_forcada_pytorch.py` (openai-whisper in PyTorch), the only executor of the forced choice |
| 21 | Truncated speech measured against 30 dB below the peak | Measured against the noise floor of the recording; for a continuous sound over more than about 90% of the frames, the floor is sought in the weaker frames (`src/preprocess.py:folgas_contra_o_piso`) |
| 22 | No order of the Whisper outputs and no check for an installation defect | `src/saidas_do_whisper.py`, `src/defeito_de_instalacao.py` |
| 11, 21, 22 | The receiver, the recording database, the listening review and the withdrawal were not in the repository | `src/receptor.py`, `src/io_store.py`, `src/registro_de_integridade.py`, `src/conferencia_humana.py`, `src/retirada.py`. The local receiver takes engineering recordings and refuses participant codes, which enter through the ingestion of the project account. The class 2 exclusions of a participant are refused before the draw of the second listening, and the index before the draw of the manual onset marking |
| 11, 16 | No code reported the measures of the recording page or the record of the sessions, and the database kept the family's free-text answers | `src/medidas_da_pagina.py` (share of training positions recorded again, interval between the model phrase and the recording, help beyond the model phrase per session, next to the gain), `src/registro_das_sessoes.py` (duration, device, room, location, accompanying person and their changes, technical guidance, truncated speech in sessions 3 to 6), `src/io_store.py:condicoes_sem_texto_livre` (the session questions kept as categories; of the device, only the terms that classify the operating system and a keyed hash of the answer, used to detect a change of device) |
| 11 | No technical check of the sessions | `scripts/conferencia_tecnica.py`, with the registered limit of two class 1 recordings per session; another value is refused |
| 21 | No module counted the exclusions | Class 1 and class 2 apart, the exclusions for another person's voice and the recordings above the duration limit (class 3) counted in avaliacao.json and in the flow of participants |
| 15 | No script trained the Personalized systems of a list of participants | `scripts/treinar_participantes.py`, the step between ingestion and official evaluation |
| 18 | No module wrote the files that the analysis program reads | `src/avaliacao_estudo.py`, `src/exportar_acertos.py`, `scripts/avaliar_estudo.py`. A phrase with no valid training recording stays in the response set and its test recordings count as errors (field 21); a phrase with no valid test recording, or with fewer than three, is evaluated on the recordings that exist, and the analysis drops it from the three systems (fields 17, 20 and 22); a listed participant without any valid test recording leaves the evaluation with the reason, and everyone in the database who is not evaluated is reported with group, reason, exclusions and flow of recordings (fields 20, 21 and 22); a list that leaves out a CAS participant with valid training and test recordings is refused before the test is read (fields 20 and 21); in the typically developing group only the Personalized and Generic systems are required (field 23, item 10) |

## Repository

| Field | At the reference commit | In this version |
|---|---|---|
| 07, 15 | `config.yaml` listed a random 60/20/20 split, classifiers with 3 and 5 neighbors, working flags and unused keys | `config.yaml` states only the registered design; a test reads the file and checks it |
| 18 | No tests, no pinned versions | `tests/`, grouped by field; `requirements.txt` and `requirements.lock`; continuous integration; a synthetic data generator and an end-to-end demo (`scripts/gerar_dados_sinteticos.py`, `scripts/demonstracao.py`) |
| 18 | No code for the check of the two-method rule | `scripts/verificar_regra_dois_metodos.py`, with the registered parameters as defaults; it writes its result after each cell, resumes a run and joins cells run in separate processes |
| 17 | `inconsistencia/agregar.py` imported a module that was not in the repository | The module (`src/io_store.py`) is in the repository |
| 16, 24 | No code wrote the public version of `results/` | `scripts/versao_publica.py` writes a closed list of five files and refuses any characterization next to a participant code ([data_policy.md](data_policy.md)); `.gitignore` covers the researcher's files, the salt of the device hashes and the internal figure of item 13 |
| 13, 18 | The file `Simulacoes_tabelas.md` cited by the preregistration did not exist | `simulacoes/Simulacoes_tabelas.md`, generated from the published results and checked on every push |
| 24 | No content license and no attribution file | `LICENSE-CONTENT.md` (CC BY 4.0 for the texts) and `ATTRIBUTION.md` (ARASAAC pictograms, CC BY-NC-SA 4.0) |
| 24 | `pagina_coleta/` held a working copy of the recording page that was not the version served to the families | The page lives in the coleta-afi repository; `pagina_coleta/` keeps the pictograms shown on the page, with their identifiers and sources |

## What did not change

- The JSON files of the simulation results published up to `a7db284` in
  `simulacoes/*/resultados/`. They keep the SHA-256 of the analysis program of the reference
  commit (see [reproduce.md](reproduce.md), section 6). The files added in this version, in
  `simulacoes/holm_1a_1b/resultados/` and in the two `nivel_2pct/` folders, were written by the
  analysis program after it was split into modules. The `tabelas.md` files next to them were
  regenerated with editorial changes.
- The computations of the simulation scripts. The changes in the scripts are:
  `simulacoes/sequencia/sequencia_completa.py` reads the earlier Holm rule from
  `simulacoes/sequencia/regra_anterior.py` instead of the analysis program; a new run
  records the hash of the set of files of the analysis program instead of the hash of one
  file; the default pilot of `simulacoes/entre_pessoas/h1b_igualado_dois_metodos.py` and
  `simulacoes/entre_pessoas/t_comum_igualado.py` is 2,000, the size that the published
  results record; `simulacoes/entre_pessoas_sorteio/sorteio_doadores.py` takes the output
  file as an argument; functions that no script called were removed from
  `simulacoes/entre_pessoas/comum.py` and `simulacoes/entre_pessoas/gerador.py`.
- The results of the functions of the analysis program that those simulations call
  (`ganho_frases_fixas`, `teste_da_h1b_dois_metodos`, `_decidir_pelas_frases_fixas`,
  `teste_nadeau_bengio_leave_one_out`). Section 4 of [reproduce.md](reproduce.md) says which
  reruns were compared with the published files.
- The frozen revisions and SHA-256 of the model weights.

## Names

At the reference commit the analysis program was already at `analise/analise_do_estudo.py`
with its settings in `analise/chaves.json`, and these paths are kept because the
preregistration cites them. The mode that runs the study data is called `pre_registrado` in
this version (`estudo` at the reference commit).
