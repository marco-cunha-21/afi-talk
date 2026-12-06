# Reproducing

Sections 1 to 6 download no model and touch no participant data: everything in them runs on
synthetic data. Section 7 downloads Whisper medium. Commands run from the root of the clone
unless a block starts with `cd`. Paths under `/tmp` are examples: any new folder outside the
clone works.

## 1. Environment

Reference environment: macOS arm64, Python 3.12.13. `requirements.lock` records every package
of that environment at its version; `requirements.txt` pins only the direct dependencies, to
the same versions. The continuous integration installs `requirements.txt` on
Ubuntu, where the indirect dependencies can resolve to newer versions than those of the lock.

```
git clone https://github.com/marco-cunha-21/afi-talk.git
cd afi-talk
python3.12 -m venv .venv
. .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.lock
```

On Linux, add `--extra-index-url https://download.pytorch.org/whl/cpu` to the `pip install`
line to get the CPU build of PyTorch; without it pip installs the CUDA build and its `nvidia-*`
packages, which nothing on this page needs. On macOS arm64 the packages are about
300 MB to download and 1.4 GB installed; no model is downloaded. The locks pin `av` 18.1.1:
18.1.0, the version of the reference environment, was yanked from PyPI for a fault when decoding
audio with custom channel layouts, fixed in 18.1.1.

## 2. Tests

```
python -m pytest tests -q
```

The tests are grouped by field of the preregistration (`tests/campo_07_desenho/`,
`tests/campo_15_sistemas/` and so on; see [osf_map.md](osf_map.md)). They use synthetic signals
and tiny models built on the fly. Tests that need the real models or the WhisperX environment
run only with `AFI_TESTES_REAIS=1` and are skipped otherwise. In one process the suite takes
about 15 minutes on an arm64 Mac.

The suite prints several thousand expected warnings, most of them about synthetic sessions
recorded seconds apart. `python -m pytest tests -q --disable-warnings` hides the summary of
warnings without changing any test.

## 3. Analysis program

```
python analise/analise_do_estudo.py --help
python scripts/demonstracao.py /tmp/afi-demo
```

The second command writes a synthetic data set to `/tmp/afi-demo`, runs the analysis on it in
`em_verificacao` mode and prints a summary; the full result is `/tmp/afi-demo/resultado.json`.
The demo shows Hypothesis 1b without a verdict (the synthetic set has no matched
cross-speaker files), so 1a is tested alone at 4%. 1c is
not tested, because it is tested only when 1a and 1b are both supported, and it has no
estimate, because the synthetic set has no forced-choice file. Each part carries the reason
the program records. The summary is printed in Portuguese, like every message of the program. The synthetic set includes an `ics.csv`, so the summary
ends with the three coefficients of field 23, item 19, with interval and n. The files the program reads, column by column, are described in
[input_files.md](input_files.md).

Other synthetic scenarios (no effect, heterogeneous gains, missing phrases, a participant with
one test session only):

```
python scripts/gerar_dados_sinteticos.py --help
python scripts/gerar_dados_sinteticos.py /tmp/afi-nulo --cenario nulo
python analise/analise_do_estudo.py /tmp/afi-nulo /tmp/afi-nulo/resultado.json --modo em_verificacao
```

The generator writes `acertos.csv`, `consistencia.csv`, `ics.csv` and verdade.json. Only the demo also
writes `treino_por_sessao.csv`; without it, the program prints that the training sessions
(field 20) were not checked. In `em_verificacao` mode 1a can still receive a verdict; the
preregistered mode stops (below).

Modes of the analysis program:

| `--modo` | When | What it requires |
|---|---|---|
| `pre_registrado` (default) | the single run on the study data | the settings of `analise/chaves.json` unchanged, a clone with a clean Git tree, avaliacao.json with the commit of the evaluation, the same as the commit of the analysis, and phrase labels among the twelve of `config.yaml`; the commit goes into the result |
| `em_verificacao` | synthetic data, tests, this page | the same settings; no clean tree; the result is labeled "análise em verificação" |
| `exploratorio` | trying other settings | nothing; the result is labeled exploratory |

From a zip archive, or with untracked files in the clone, the default mode refuses to run and
points to `--modo em_verificacao`.

The default mode also stops, with exit status 3 and no result, when the systems of Hypothesis 1
(including the matched cross-speaker system and the forced choice) do not have the same test
recordings of a participant (field 18); the message names the participant
and the pair of systems. The other modes print the same finding as a warning and record it in
`mesmas_gravacoes_de_teste`. It stops in the same way when one of the four files that the
official evaluation writes for Hypothesis 1 is missing (`treino_por_sessao.csv`,
`entre_pessoas_igualado.csv`, `escolha_forcada.csv`, `generico_large_v3.csv`): a missing file
does not turn into "no verdict" (fields 18 and 20). In every mode, an input file that is
present and malformed stops the analysis with exit status 3; a wrong command line gives exit
status 2.

While a piece of the freeze is pending (the forced-choice checkpoint and its SHA-256, the
token lists, and the pieces listed in `docs/osf_map.md` as not implemented), the default mode
runs and labels its result as incomplete, with the list of what is missing
(`modo.pendencias_do_congelamento`). Only a run with nothing pending is labeled as the
analysis of the study.

The check of the two-method rule (`scripts/verificar_regra_dois_metodos.py`, Detailed
Protocol, Section 8) records as its identity the SHA-256 of each code file it loads, of the
values of `config.yaml` it reads and the library versions; `--identidade` prints it. Its
result goes only into `analise/chaves.json` (`h1b_verificacao_dos_dois_metodos`), which the
check does not load, and the pending pieces are listed in `analise/estudo/pendencias.py`, which
it does not load either. A piece implemented after the check goes into a file outside that
identity, so that the published identity still matches the frozen files.

The published run of the check is `simulacoes/verificacao_dois_metodos/verificacao.json`
(SHA-256 `d79930753bf476781aa6081b6696b10751f6a27a18a9b1ee981720b880086b62`), with the
registered parameters (the defaults): the 24 cells, six worlds with 3, 5, 8 and 12
participants, each run in its own process and joined with `--juntar`. The rule passed: the
highest rejection rate at 4% was 2.00% (`entre_alta`, N = 8, 40 of 2,000), and the file has the
rate, the Wilson interval and the counts of every cell. `analise/chaves.json` records
`h1b_verificacao_dos_dois_metodos` as "aprovada". The identity in the file (`sha256`) is the one
this version prints:

```
python scripts/verificar_regra_dois_metodos.py - --identidade > /tmp/identidade.json
python -c "import json; a = json.load(open('/tmp/identidade.json')); b = json.load(open('simulacoes/verificacao_dois_metodos/verificacao.json'))['sha256']; v = [k for k in b if k.startswith('vers')][0]; print('same files' if {k: a[k] for k in a if k != v} == {k: b[k] for k in b if k != v} else 'different files'); print('versions here:', a[v], '| published:', b[v])"
```

The first line compares the SHA-256 of every code file and of the values read from
`config.yaml`. The second shows the versions of Python, numpy, scipy and scikit-learn, which
are also part of the identity: the published run used Python 3.12.13 and the versions of
`requirements.lock`, and another 3.12 release changes only that line. A full rerun takes
hundreds of hours of CPU; with ten processes at a time:

```
mkdir -p /tmp/verificacao
export OMP_NUM_THREADS=1
for N in 12 8 5 3; do for M in nulo_exato nulo_heterogeneo entre_baixa entre_media entre_alta pior_caso; do echo "$M $N"; done; done |
  xargs -P 10 -n 2 sh -c 'python scripts/verificar_regra_dois_metodos.py /tmp/verificacao/$0_N$1.json --mundos $0 --n $1 --retomar'
python scripts/verificar_regra_dois_metodos.py /tmp/verificacao.json --juntar /tmp/verificacao/*_N*.json
```

`OMP_NUM_THREADS=1` holds the OpenMP library of scikit-learn to one thread: the script calls
`threadpool_limits(1)` before that library is loaded, and the call does not reach it. The
published run started without the variable and was restarted once with it, each cell resuming
from its last saved point (`--retomar`). The variable changes the CPU time, not the numbers: a
reduced run of two cells gave byte-identical files with and without it.

Keep virtual environments and results outside the clone or under the names that
`.gitignore` covers (`.venv/`, `.venv-whisperx`, `results/`). With participant data, the clone
itself must be outside any folder synchronized by a cloud service, since `results/` holds
per-recording results by participant code (`docs/data_policy.md`).

## 4. Simulations

The simulations need only numpy and scipy:

```
python3.12 -m venv .venv-sim && . .venv-sim/bin/activate
pip install -r simulacoes/requirements.txt
```

The result files published up to `a7db284` were generated with Python 3.13.16, numpy 2.5.3
and scipy 1.18.1. Those of `holm_1a_1b/` and of the two `nivel_2pct/` folders were generated
with Python 3.12.13 and the versions of `simulacoes/requirements.txt` (numpy 2.5.2, scipy
1.18.0). Reruns with Python 3.12 and these versions gave the same values as the files
generated on Python 3.13; the continuous integration runs the simulations on Python 3.13.

Rerun one published simulation outside the repository and compare it with the published
result (less than a minute):

```
cd simulacoes/h1
python frases_faltantes.py /tmp/frases_faltantes.json 2000
python ../conferir_simulacao.py /tmp/frases_faltantes.json resultados/frases_faltantes.json
```

`conferir_simulacao.py` compares every value except the run time, the package versions and the
SHA-256 of the analysis program.

The result files record the seed (`semente_raiz`, or `semente` in `entre_pessoas_sorteio/`),
the number of replicates and the other arguments needed to rerun them. Only the files of
`h1/` name their script (`script`); in the other folders the script is identified by the
folder and by Appendix B of `Simulacoes_tabelas.md`. Every result file records the Python,
numpy and scipy versions except three: `entre_pessoas_sorteio/sorteio_doadores.json`,
`holm_1a_1b/resultados/resumo.json` (a summary of the four files next to it, written by
`holm_1a_1b/tabela.py`) and `sequencia/resultados/calibracao.json`, which holds only the
calibrated values. Write the new output outside `resultados/`, as above, so that the
published file stays as the reference.

Compared with the published files for this version, with every value equal: the full reruns
of `h1/frases_faltantes.py`, `h1/frases_seis_ou_mais.py`,
`entre_pessoas/h1b_igualado_dois_metodos.py` (world `nulo_exato`, three participants),
`entre_pessoas/t_comum_igualado.py` (world `entre_media`, three participants) and the
calibration of `sequencia/sequencia_completa.py`. The other simulations take from minutes to
more than an hour each; they were rerun with fewer replicates in this version and in the
version before the analysis program was split into modules, and gave equal results. The
continuous integration reruns `h1/frases_faltantes.py` and `h1/frases_seis_ou_mais.py` on
every push.

`simulacoes/sequencia/sequencia_completa.py` (seed 20261006) is the battery of the earlier
rules: the fixed sequence of 1a, 1b and 1c, compared with the Holm procedure over the forced
choice and 1b that the reference commit applied. The analysis program contains neither rule;
the simulation keeps its own copy in `simulacoes/sequencia/regra_anterior.py`.

The battery of the registered rule, the Holm procedure over 1a and 1b and then 1c (Detailed
Protocol, Section 8), is `simulacoes/holm_1a_1b/holm_1a_1b_depois_1c.py` (seed 20261125), with
the generators of `sequencia_completa.py`; each replicate is checked against
`decidir_a_h1` of the analysis program. Rerun of three participants (about six minutes), from
the root of the clone:

```
cd ../..                        # back to the root, after the block above
python simulacoes/holm_1a_1b/holm_1a_1b_depois_1c.py A 3 10000 /tmp/holm_a3.json simulacoes/sequencia/resultados/calibracao.json
python simulacoes/conferir_simulacao.py /tmp/holm_a3.json simulacoes/holm_1a_1b/resultados/a3.json
```

The published files `a3.json`, `a5.json`, `a8.json` and `a12.json` were written by the analysis
program after it was split into modules, with its test functions, each replicate checked against
`decidir_a_h1`. The `sha256_programa` they record (6e160aa6...) is that of
`analise/analise_do_estudo.py`, the entry point, as it was when the battery ran; the entry point
changed afterwards (this version: ffd8e1b8...), and `--hashes` gives the hash of each module and
of the set. Running `a3` with this version, as above, gives the same counts, rates and intervals
(`conferir_simulacao.py`). The earlier
files, written by the program of the reference commit `ad973ae` (06dff422...) and checked
against its `holm_da_familia`, had the same counts, rates and Wilson intervals in all four
files.

The power of each part at 2% (field 13 and Detailed Protocol, Section 8) comes from
`h1/a_nivel.py` and `entre_pessoas/h1b_igualado_dois_metodos.py` run with `--com_2pct`, which
adds the level of 2% without changing the draws; the results are in `h1/resultados/nivel_2pct/`
and `entre_pessoas/resultados/nivel_2pct/`, written by the analysis program after it was split
into modules (the earlier files, from the reference commit, had the same values). They record
the hash of the set of this version, `7c77f225...`. The full reruns of
`h1/a_nivel.py S1 20000 --com_2pct` and of `entre_pessoas/h1b_igualado_dois_metodos.py
pior_caso 8 10000 ... 2000 --com_2pct` gave every value equal to the published files. The percentages in the text are `"{:.2f}".format(100 * rate)` of the rate stored in
the JSON file, the rule of `simulacoes/h1/tabela.py`; with 20,000 replicates, three of the
values fall on a half (0.51565, 0.86045 and 0.32935 of 1a) and print, by the binary floating
point of the stored rate, as 51.57, 86.05 and 32.93.

## 5. Simulation tables

`simulacoes/Simulacoes_tabelas.md` (and its Portuguese version) is the file the preregistration
cites. It is generated from the published JSON files and never edited by hand:

```
python simulacoes/gerar_tabelas.py                  # writes simulacoes/Simulacoes_tabelas.md
python simulacoes/gerar_tabelas.py --idioma pt      # writes simulacoes/Simulacoes_tabelas.pt-BR.md
python simulacoes/gerar_tabelas.py --verificar      # exit status 1 if the file differs from the JSON files
```

## 6. The SHA-256 of the analysis program

The analysis program is `analise/analise_do_estudo.py`, the command line, plus the modules of
`analise/estudo/` and `src/escolha_forcada.py`, which they import. The command line only
parses the arguments and calls the modules.

- `python analise/analise_do_estudo.py --hashes` prints the SHA-256 of each of those files and
  one hash of the set. The hash of the set is the SHA-256 of a UTF-8 text with one line
  `path sha256` per file (one space between them), each line ending in a newline, the last
  one included, and the lines sorted by the byte order of the path. By hand:
  `python analise/analise_do_estudo.py --hashes | grep -v conjunto | awk '{print $2, $1}' | LC_ALL=C sort | sha256sum`
  (on macOS, `shasum -a 256`).
- The program writes both into every result (`procedencia.programa.arquivos` and
  `procedencia.programa.sha256_do_conjunto`), with a hash of the settings and the commit it ran
  from. The hash of the set identifies the version of the analysis program only; a change in
  any of its files changes it. It does not cover the rest of `src/` (the systems, class 1,
  the selection, the draws and the official evaluation), `inconsistencia/` or `config.yaml`;
  the commit identifies those. The preregistered mode runs only on a clean tree and stops,
  with exit status 3, when avaliacao.json is missing, has no `git_commit` or records a commit
  different from the commit of the analysis.
- A simulation run with this version writes the hash of the set into its JSON
  (`sha256_programa`), except the battery of `simulacoes/holm_1a_1b/`, which writes the hash
  of the entry point `analise/analise_do_estudo.py`.
- The published results of the battery of `simulacoes/holm_1a_1b/` and of the five files in
  `nivel_2pct/` were produced after the program was split into modules (section 4). The other published simulation results were
  produced at the reference commit `ad973ae`, when the program was one file. They record the SHA-256 of that file,
  `06dff422ce043397fe239258249abb8e7d9b335f4c3afe26d0bf81d17870d1c1`, and were not rewritten.
  To check it in a clone:

  ```
  git show ad973ae:analise/analise_do_estudo.py | sha256sum      # or: shasum -a 256
  ```

- The program of this version has other hashes, because the analysis changed to implement the
  preregistration (see [differences_from_reference_commit.md](differences_from_reference_commit.md)).
  The functions that the published simulations call still return the same numbers (section 4).

## 7. The Generic system

The Generic system (WhisperX) runs in its own environment, called through a subprocess, because
WhisperX pins library versions that conflict with the main environment:

```
python3.12 -m venv .venv-whisperx
.venv-whisperx/bin/python -m pip install -r requirements-whisperx.lock.txt
.venv-whisperx/bin/python src/ponte_whisperx.py --modelo medium --aquecer
```

The last command downloads Whisper medium (about 1.5 GB). The program checks the revision and
the SHA-256 of the weights against `config.yaml` and refuses different weights. This step is
not needed for anything else on this page.
