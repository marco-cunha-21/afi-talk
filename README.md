# AFI-Talk

AFI-Talk is the code of a preregistered study of speech recognition for adolescents with childhood apraxia of speech (CAS), in Brazilian Portuguese. The study asks whether a recognizer trained on a few recordings of one adolescent identifies which of twelve everyday phrases that adolescent is repeating more often than Whisper does, and more often than the same kind of recognizer trained on other adolescents with CAS.

**Status (December 2026).** The study is preregistered on OSF. No participant has been recorded yet, and the analysis program in this repository is not frozen.

**Preregistration (OSF):** https://doi.org/10.17605/OSF.IO/R3M26. It uses the OSF Preregistration form; its attachments include a Detailed Protocol, the list of the twelve phrases and the simulation tables, which are `simulacoes/Simulacoes_tabelas.md` of this repository. Where this repository and the preregistration differ, the preregistration prevails.

**Where each registered rule is.** [docs/osf_map.md](docs/osf_map.md) goes through the fields of the preregistration that have a rule in the program and gives, for each rule, the function that implements it and the test that checks it, and, at the end, the registered rules that this version does not implement yet or implements only in part. The analysis program is frozen only after those are implemented and tested; until then it labels its own results as incomplete. The repository holds no participant data and no study results.

Links: [recording page repository (coleta-afi)](https://github.com/marco-cunha-21/coleta-afi) · [Versão em português](README.pt-BR.md)

**Start here.**

- [`src/classifier.py`](src/classifier.py) and [`src/selecao.py`](src/selecao.py): the two classifiers and the choice among the four registered configurations, made with the training sessions only.
- [`analise/estudo/sequencia_h1.py`](analise/estudo/sequencia_h1.py): the registered decision rule for Hypothesis 1 (function `decidir_a_h1`).
- [`simulacoes/holm_1a_1b/`](simulacoes/holm_1a_1b/): the simulation of that rule on synthetic data, with its tables in `resultados/tabelas.md`.
- [`docs/osf_map.md`](docs/osf_map.md): each registered rule, the function that implements it and the test that checks it.

## The study

Speech recognizers trained mostly on typical speech tend to make more errors on atypical speech. Earlier studies of other speech disorders, cited in the preregistration, found that recognizers adapted to each person's own recordings made fewer errors than general ones. This study asks whether the same holds for adolescents with CAS, in a closed task: the adolescent hears a model phrase and repeats it, and each system has to say which of the twelve phrases was requested.

Each participant records six sessions on the family's phone, on different days, always in the same place (at home or at the office of the adolescent's speech-language pathologist):

| Sessions | Role | Content | Recordings |
|---|---|---|---|
| 1 and 2 | training | the twelve phrases, four repetitions each per session | 96 |
| 3 and 4 | consistency (Hypothesis 2 only) | eight of the phrases, in blocks of twelve repetitions, four phrases per session | 96 |
| 5 and 6 | held-out test | the twelve phrases, three repetitions each per session | 72 |

No system ever sees the consistency or test recordings during training. The hypotheses are tested on the CAS group; the typically developing group completes the same protocol as a descriptive reference.

Three systems classify the same test recordings:

| System | Trained on | How it works |
|---|---|---|
| Personalized | the adolescent's own training recordings (up to eight per phrase) | a frozen wav2vec 2.0 XLSR-53 model turns each recording into a vector; a nearest-neighbor or logistic-regression classifier, chosen per participant using the training sessions only, picks the phrase |
| Matched cross-speaker | the same number of training recordings per phrase and session, from other adolescents with CAS | the same procedure; it keeps the amount of speech fixed and changes whose speech it is, together with that person's phone and room |
| Generic | no study data | Whisper medium (run through WhisperX) transcribes the recording freely, and the transcript is matched to the most similar of the twelve phrases |

From a recording to the hypotheses:

```mermaid
flowchart LR
  A[Recording on the family's phone] --> B[Audio standardization and automatic quality checks]
  B --> C[Personalized]
  B --> D[Matched cross-speaker]
  B --> E[Generic: Whisper]
  C --> F[UAR per participant and system]
  D --> F
  E --> F
  F --> G[Hypothesis 1: gains of the Personalized system]
  B --> H[Variability index of the consistency recordings]
  H --> I[Hypothesis 2]
  C -->|accuracy per phrase| I
```

The twelve phrases:

| | | | |
|---|---|---|---|
| me ajuda (help me) | estou com dor (I'm in pain) | preciso descansar (I need to rest) | não quero (I don't want to) |
| espera um pouco (wait a moment) | deixa eu fazer (let me do it) | vamos conversar (let's talk) | posso ir junto (can I go too) |
| vem aqui (come here) | não estou bem (I'm not well) | eu não gosto (I don't like it) | eu consigo (I can do it) |

**Outcome.** For each participant and system, the unweighted average recall (UAR): the share of test recordings identified correctly within each phrase, averaged over the phrases, so that every phrase counts the same. Chance is 1/12 (8.33%). A participant's gain is the Personalized UAR minus the UAR of the comparison system.

**Hypothesis 1 (confirmatory)** has three parts:

- **1a.** Personalized against Generic: one-sample t test on the mean gain.
- **1b.** Personalized against Matched cross-speaker. It is always computed and reported, and it receives a verdict whatever the result of 1a. Each matched system is trained on the other participants, so the gains are not independent; 1b is supported only if two standard errors that account for this (a corrected resampled t test and a participant-level jackknife) both indicate a gain.
- **1c.** Personalized against Whisper restricted to the twelve phrases (forced choice: Whisper scores each written phrase as a transcript of the recording, in three versions of the score). Its p value is the largest of the three, one per score.

1a and 1b are tested together by the Holm procedure at 4% one-sided: the smaller of their two p values is compared with 2%, and the other with 4%. If one of them has no verdict, the other is tested alone at 4%. 1c is tested at 4% only if 1a and 1b are both supported. If the check of the two-method rule fails, 1b is reported without a verdict. The full rules, including eligibility, missing data and every threshold, are in the preregistration.

**Hypothesis 2 (exploratory)** asks whether, within each adolescent, the phrases produced with more acoustic variability across repetitions (a spatiotemporal index of the amplitude envelope, computed on the consistency blocks) are the phrases the Personalized system identifies correctly less often.

The result also reports, without a verdict, the gain of the Personalized system over Whisper large-v3 and the exploratory analyses of field 23.

**Scope.** The task is immediate imitation of a model phrase, with the same place, phone and position in every session. The study does not measure recognition in conversation, and its verdicts will apply to these twelve phrases in this task.

## Why training and test come from different sessions

An early version of the system, tested with the researcher's own voice, chose by itself the layer of the speech model that scored best. It chose the first layer, which mostly keeps the sound of the recording, and it identified almost every phrase in a test whose training and test recordings came from a single session. In a live demonstration on 7 August 2026, with the same voice on another day and another computer, it was wrong with maximum confidence. The recordings of that session had been made in sequence, a few minutes apart, so the conditions of the recording were enough to tell the phrases apart.

Since then, training and test recordings always come from different sessions, recorded on different days, and the configuration of each system is chosen with the training sessions only.

## Versions

| Commit | Date | What it is |
|---|---|---|
| `ad973ae` (tag `v0.1-referencia`) | 19 October 2026 | reference commit cited by the preregistration; it predates the registration and still applies earlier rules |
| `a7db284` | 16 November 2026 | adds three simulations cited by the preregistration, the English and Portuguese READMEs and the citation file; the analysis program is unchanged |
| commits after `a7db284` | from 5 December 2026 | implements most of the registered rules (the missing ones are listed in [docs/osf_map.md](docs/osf_map.md)); see [CHANGELOG.md](CHANGELOG.md) and [docs/differences_from_reference_commit.md](docs/differences_from_reference_commit.md) |
| tag `v1.0-congelada` | not yet | the frozen version, the only one that processes participant recordings |

The history is never rewritten: every change after the reference commit is a new commit. The frozen version is identified by its commit and by the SHA-256 of the set of files of the analysis program (`python analise/analise_do_estudo.py --hashes`), published in a dated update of the preregistration before it processes any participant recording (field 18).

## Repository layout

| Path | Contents |
|---|---|
| `analise/` | the analysis program (command line in `analise_do_estudo.py`, modules in `estudo/`) and its frozen settings (`chaves.json`) |
| `src/` | audio preprocessing and class 1 measurements, XLSR-53 representations, classifiers, choice of the configuration, the Personalized, cross-speaker and matched cross-speaker systems, Whisper transcription and forced choice, official evaluation and export, the receiver of the recording page, the recording database, the rules of the listening review and withdrawal |
| `inconsistencia/` | the variability index used in Hypothesis 2 |
| `scripts/` | command-line entry points: training of the Personalized systems, official evaluation, ingestion, technical check, synthetic data, demo, check of the two-method rule, withdrawal |
| `simulacoes/` | simulations on synthetic data used to plan the analysis, their published outputs in `resultados/`, and `Simulacoes_tabelas.md`, the tables the preregistration cites |
| `pagina_coleta/` | the ARASAAC pictograms shown on the recording page and their identifiers; the page itself is in the coleta-afi repository |
| `tests/` | the test suite, grouped by field of the preregistration |
| `docs/` | reproduction guide, map from the preregistration to the code, differences from the reference commit, format of the input files of the analysis program ([docs/input_files.md](docs/input_files.md)), data policy |
| `config.yaml` | the registered design: phrases, sessions, configurations, model revisions and their SHA-256 |

Identifiers, comments, program messages and the keys of the result files are in Portuguese. [docs/osf_map.md](docs/osf_map.md#glossary) has a glossary from the Portuguese names to the terms of the preregistration, and [tests/README.md](tests/README.md) lists the test folders (`campo_NN_...` is field NN).

## Running the code

Reference environment: macOS arm64, Python 3.12. Nothing below downloads a model or touches participant data. On Linux without a GPU, add `--extra-index-url https://download.pytorch.org/whl/cpu` to the `pip install` line.

```
git clone https://github.com/marco-cunha-21/afi-talk.git
cd afi-talk
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements.lock
python analise/analise_do_estudo.py --help
python scripts/demonstracao.py /tmp/afi-demo                 # a few seconds
python -m pytest tests -q --disable-warnings                 # about 15 minutes on the reference machine
```

- The demo writes a synthetic data set, runs the analysis on it and prints a summary of the verdicts. The summary is in Portuguese, like every message of the program.
- Tests that need the real models or the WhisperX environment run only with `AFI_TESTES_REAIS=1`.
- The Generic system runs in a second environment (`requirements-whisperx.lock.txt`), called through a subprocess.
- In its default mode the analysis program runs only from a clean Git clone; otherwise it stops and tells you to use `--modo em_verificacao`.

Details, including run times and how to hide the expected warnings of the test suite: [docs/reproduce.md](docs/reproduce.md).

**Simulations.** They need only numpy and scipy (`simulacoes/requirements.txt`) and use no recordings. To rerun one published simulation and compare it with the published result (about one minute):

```
cd simulacoes/h1
python frases_faltantes.py /tmp/frases_faltantes.json 2000
python ../conferir_simulacao.py /tmp/frases_faltantes.json resultados/frases_faltantes.json
```

Each published output records which version of the analysis program produced it ([docs/reproduce.md](docs/reproduce.md), section 6). `simulacoes/Simulacoes_tabelas.md` is generated from the published outputs by `simulacoes/gerar_tabelas.py`, and `python simulacoes/gerar_tabelas.py --verificar` checks that the file still matches them. The check of the 1b rule is in `simulacoes/verificacao_dois_metodos/`, and [docs/reproduce.md](docs/reproduce.md), section 3, shows how to compare its identity with the code.

## Terms used on this page

- *Field N*: a numbered field of the OSF Preregistration form; field 23, for example, lists the exploratory analyses.
- *Holm procedure*: a way to test two hypotheses while keeping the chance of any false positive at the chosen level, here 4%. The part with the smaller p value must pass 2%; only then is the other compared with 4%.
- *2% and 4%*: one-sided significance levels, the largest p value that still counts as support.
- *Corrected resampled t test*: the t test with the correction of Nadeau and Bengio, which enlarges the variance of the mean gain to account for the dependence between the gains.
- *Jackknife*: the gain is recomputed leaving out one participant at a time, and the spread of those values gives a second standard error.
- *Check of the two-method rule*: a run of the program's functions on synthetic data with no true gain, which measures how often the 1b rule declares a gain at 4%. The rule fails if that rate exceeds 5% in some scenario. The check ran with the program of this version and the rule passed (highest rate 2.00%; `simulacoes/verificacao_dois_metodos/`); if a function it uses changes before the freeze, it is run again, and 1b has no verdict unless it passes.
- *Class 1*: the automatic checks of each recording (clipping, speech cut off at the start or end); a recording that fails is excluded (field 21).
- *Verdict*: the registered decision on a part of Hypothesis 1, supported or not supported. A part has no verdict when one of the registered reasons applies, for example fewer than three eligible participants.
- *Official evaluation*: the single run of the three systems on the test recordings (`scripts/avaliar_estudo.py`); it writes the files that the analysis program reads.
- *Listening review*: a person listens to each recording and marks those with no speech of the adolescent or with another person's voice (class 2, field 21).

## Data and privacy

No participant recordings, transcripts, trained systems or per-recording data are in this repository, and none will be published: a voice can identify the speaker.

- Per-participant results appear only under a participant code.
- Of the results of the official evaluation (folder `results/`) and of the analysis, only five files are made public. `scripts/versao_publica.py` writes and checks them, and it refuses any participant characteristic (age, sex, device, scale scores and the like) next to a participant code. The list is in [docs/data_policy.md](docs/data_policy.md).
- Systems trained on participant recordings are not published, because a nearest-neighbor classifier stores the representations of its training recordings.
- The recordings are kept outside the repository, under participant codes, in a project account controlled by the principal investigator.
- A withdrawal deletes the participant's audio, the derived measures and the systems trained with their recordings, in every copy. A result already published is not redone. The procedure, with its manual steps, is in [docs/data_policy.md](docs/data_policy.md).

The study was approved by the Research Ethics Committee of the Health Sciences Center, Federal University of Paraíba (CAAE 00394526.8.0000.5188; approval 8.739.574, 17 September 2026).

## Recording page

Families open the page through a personal link on their own phone. The adolescent sees only the pictograms of the phrase, so that the task does not become reading aloud. Each take has three taps: Listen (the model phrase plays), Record and Stop. The page is published from the [coleta-afi repository](https://github.com/marco-cunha-21/coleta-afi).

The pictograms were created by Sergio Palao for ARASAAC (https://arasaac.org), are the property of the Government of Aragón and are distributed under CC BY-NC-SA 4.0; one was adapted by removing the text of a speech bubble. Full attribution, as the license requires: [ATTRIBUTION.md](ATTRIBUTION.md).

## Citation

To cite the study, cite the OSF registration: https://doi.org/10.17605/OSF.IO/R3M26. To cite the code, use `CITATION.cff`.

## Author

Marco Antonio Collavini Cunha

## License

Code under the MIT license (`LICENSE`). Documentation and figures under CC BY 4.0 (`LICENSE-CONTENT.md`). The ARASAAC pictograms keep their own license, CC BY-NC-SA 4.0 (`ATTRIBUTION.md`).
