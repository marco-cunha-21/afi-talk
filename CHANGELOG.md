# Changelog

The history is never rewritten: every change after the commits that the preregistration cites
is a new commit. Fields are those of the OSF preregistration form.

## Commits after a7db284 (from 5 December 2026): implementation of the preregistered rules

What this version does compared with the reference commit `ad973ae`. Each change, field by
field: [docs/differences_from_reference_commit.md](docs/differences_from_reference_commit.md).

- **Analysis program.** It runs from the command line and is split into the modules of
  `analise/estudo/`. Hypothesis 1 follows the registered structure: Holm procedure at 4% over
  1a and 1b, then 1c at 4% only when both are supported. Hypothesis 2 includes every participant
  with CAS. Field 23 has its nineteen items, none with a p value. In the preregistered mode an
  error outside the registered reasons for no verdict stops the run, with exit status 3 and no
  result. Every result records the SHA-256 of the program and of each input file (fields 03,
  18, 20 and 23).
- **Systems.** Choice of the configuration with the training sessions only, the matched
  cross-speaker system, the Generic system in float32 with WhisperX pinned, and the
  forced-choice executor (field 15).
- **Recordings.** Receiver, recording database without free text, integrity record, ingestion,
  class 1 measures against the noise floor of each recording, rules of the listening review,
  record of the sessions and measures of the recording page (fields 11, 16 and 21).
- **Official evaluation.** The training step and the modules that write the files the analysis
  program reads (fields 15, 18, 20, 21 and 22).
- **Privacy and withdrawal.** A closed list of five public files of `results/`, written by
  `scripts/versao_publica.py`, and a withdrawal that deletes the participant's audio and
  derived measures, with the manual steps listed in `docs/data_policy.md` (fields 16, 22 and
  24). Item 14 of field 23 publishes only the number of participants per category, with
  complementary suppression, which the public version redoes from the counts before writing.
- **Configuration.** `config.yaml` states only the registered design; dependencies are pinned.
- **Tests and documentation.** Test suite grouped by field, continuous integration, synthetic
  data generator, an end-to-end demo and `docs/`.
- **Simulations.** The battery of the Holm procedure over 1a and 1b and the power of each part
  at 2% (field 13), written by the analysis program of this version. `Simulacoes_tabelas.md` is
  generated from the published results and has a check mode. The check of the two-method rule
  records, as its identity, the SHA-256 of each file of the repository it loads or reads and of
  the values of `config.yaml` it reads, and the versions of Python, numpy, scipy and
  scikit-learn. Its run with the registered parameters passed the rule
  (`simulacoes/verificacao_dois_metodos/`), and `analise/chaves.json` records it as "aprovada".
  The result was added in commit `b5d6ac1` (5 December 2026), which the preregistration cites.
- **Recording page.** `pagina_coleta/` keeps only the ARASAAC pictograms in use; the page is
  published from the coleta-afi repository.

Not yet implemented: the registered rules listed at the end of
[docs/osf_map.md](docs/osf_map.md). The preregistration requires them before the analysis
program is frozen.

## a7db284 (16 November 2026)

Adds the three simulations cited in the Detailed Protocol, Section 8, the README in English
and Portuguese and the citation file. The analysis program is unchanged.

## ad973ae (19 October 2026)

Reference commit cited by the preregistration: system modules, analysis program, recording
page and simulations. It predates the preregistration and applies earlier rules.
