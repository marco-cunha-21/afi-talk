# Tests

The tests are grouped by field of the OSF preregistration form, so that a rule in the
preregistration can be traced to its tests. [docs/osf_map.md](../docs/osf_map.md) lists the
rules of each field and the code that implements them.

| Folder | Field |
|---|---|
| `campo_07_desenho/` | 07 Study design: sessions, sets, phrases, the settings in `config.yaml` |
| `campo_08_aleatorizacao/` | 08 Randomization: the draws of the matched cross-speaker system |
| `campo_11_coleta/` | 11 Data collection procedures: receiver, ingestion, recording database |
| `campo_15_sistemas/` | 15 Manipulated variables: the systems, the choice of the configuration, the official evaluation |
| `campo_16_medidas/` | 16 Measured variables: UAR, ties, causes, error rates |
| `campo_17_indice/` | 17 Indices: the variability index of Hypothesis 2 |
| `campo_18_modelos/` | 18 Statistical models: the tests of Hypotheses 1 and 2, intervals, modes of the program |
| `campo_20_inferencia/` | 20 Inference criteria: the sequence of Hypothesis 1, eligibility, sensitivity analyses |
| `campo_21_exclusao/` | 21 Data exclusion: class 1 measurements and the listening review |
| `campo_22_faltantes/` | 22 Missing data: consistency blocks, order of the outputs, unavailable systems, withdrawal |
| `campo_23_exploratorias/` | 23 Exploratory analysis |

Everything runs on synthetic signals and tiny models built on the fly. `conftest.py` adds, for
the tests only, a few settings that the registered design does not use (see the comment there).
Files whose names do not start with `test_` are helpers shared by several tests (synthetic
recording database, synthetic batches, a random split, a generator of correct and incorrect
answers with a known effect, a clean Git copy of the repository).

Control tests check that a valid input is accepted: the check returns without an error and
nothing is written to the record of evaluated participants (`_nada_anotado` in
`campo_15_sistemas/test_travas_do_lote_e_dos_sidecars.py`).

`test_hash_das_chaves_congeladas` (`campo_20_inferencia/test_h1a_h1b_e_chaves.py`) fixes the
SHA-256 of `analise/chaves.json`: a change in the frozen settings fails it until the new hash
is written into the test, with the decision that changed the settings.

```
python -m pytest tests -q                          # everything
python -m pytest tests/campo_20_inferencia -q      # one field
```
