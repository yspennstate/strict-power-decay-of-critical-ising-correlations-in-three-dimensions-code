# Strict power decay of critical Ising correlations in three dimensions: code

Companion code for the paper **Strict power decay of critical Ising correlations in three dimensions** by Yitzchak Shmalo.

* Paper repository: <https://github.com/yspennstate/strict-power-decay-of-critical-ising-correlations-in-three-dimensions>
* Zenodo record: [10.5281/zenodo.25190341](https://doi.org/10.5281/zenodo.25190341)

This repository adds exact and floating-point checks of the finite-graph, random-current, spectral and geometric lemmas behind the paper. The paper repository itself is unchanged.

> **These are independent numerical and exact checks, not formal proofs.** Each script re-derives or stress-tests one
> lemma, identity or inequality used in the paper on finite graphs, exact rational/integer arithmetic, small exhaustive
> enumerations, floating-point scans or Monte Carlo runs. A passing script is evidence that a step is not
> obviously wrong on the cases tested. It does not prove the statement, it does not certify the paper, and it makes no
> priority claim. The paper's proofs are the only authority. Lemma, equation and section numbers quoted in the scripts
> refer to the working drafts the scripts were written against and may differ from the numbering in the published version.
> Nothing in this repository modifies or replaces the published paper.

## Contents

19 scripts. "Result" is the outcome of the offline test run described below; the full console output of every run is stored in [`outputs/`](outputs/) (file name = script path with `/` replaced by `__`).

| Script | What it checks | Result |
|---|---|---|
| `checks/set1_main_lemmas/audit2_verify.py` | Adversarial counterexample search over reflection positivity, current switching, exploration, folding, projection and geometric steps, plus an explicit non-circular choice of constants (L, M, K, b, delta). | PASS (9.7s) |
| `checks/set1_main_lemmas/test_analysis_and_geometry.py` | Permitted-normal bases covering S^2; concavity/monotonicity of the slice function and the ratio bound for Poisson mixtures; spectral operator bounds sup v^n(1-v^t), sup u^j(1-u)^b; flatness-to-prediction geometry; bend lemma. | PASS (0.2s) |
| `checks/set1_main_lemmas/test_currents_and_exploration.py` | Exact-rational checks of random-current identities (mixed-domain avoidance, PSD projection bound), odd-edge exploration and endpoint-switching inequality, folding and capacity inequalities on K5, cubes, multicycle graphs. | PASS (18.8s) |
| `checks/set2_independent_cross_checks/audit2_currents_and_folding.py` | Exact 3-state edge decomposition of random currents on arbitrary graphs (K5, K3,3, 2x2x2 cube, disconnected, symmetric grids): current identities, mixed-pair and projection bounds, folding. Also provides helpers imported by the three other audit2_* scripts. | PASS (7.4s) |
| `checks/set2_independent_cross_checks/audit2_end_to_end_bounds.py` | Joining-probability identity, Paley-Zygmund capacity inequality, exact two-level stopping-time tower, 3D screened-Green's-function Fourier identity and dyadic majorant sum. | PASS (0.1s) |
| `checks/set2_independent_cross_checks/audit2_exploration_and_capacity.py` | Exact trail exploration, endpoint-change inequality, disjointness, nested prefix-to-child induction, conditional capacity lower bound P(z in C | prefix, S) >= q_H/2. | PASS (0.1s) |
| `checks/set2_independent_cross_checks/audit2_spectral_and_geometry.py` | Unimodular bases, axial/diagonal reflection positivity Hankel checks, parity cancellation, slice-function bounds, spectral interpolation sup v^n(1-v^t) <= 1/(n+1), shifted-dyadic separation, explicit constants. | PASS (0.1s) |
| `checks/set2_independent_cross_checks/verify_currents_and_switching.py` | Random-current switching identities, mixed-pair bounds and projection (PSD) bound by exact enumeration on finite graphs. | PASS (22.1s) |
| `checks/set2_independent_cross_checks/verify_diagonal_hankel_and_full_folding.py` | Exact 2x2x4 periodic Ising torus: reflection positivity, infrared bound, diagonal Hankel positivity and full folding. | PASS (0.2s) |
| `checks/set2_independent_cross_checks/verify_end_to_end_tree_and_box_folding.py` | End-to-end constant/exponent bookkeeping and tree/box folding bounds. | PASS (0.0s) |
| `checks/set2_independent_cross_checks/verify_exploration_and_folding.py` | Odd-edge parity law, deterministic trail exploration, Markov property, first-entrance endpoint-change inequality; folding-current bound on symmetric boxes including reflection-plane edges. | PASS (0.5s) |
| `checks/set2_independent_cross_checks/verify_reflection_spectral_and_geometry.py` | Exact spin-sum reflection positivity / Messager-Miracle-Sole on small tori, diagonal-slice Hankel PSD, slice-function lemma, unimodular bases on S^2, spectral inequalities, two-entrance prediction geometry, constants. | PASS (0.4s) |
| `checks/set3_lower_bound_and_main_theorem/verify_diagonal_slice_and_harmonic.py` | Diagonal-slice homomorphism and sign cancellation on a torus; four-spin Lebowitz/Aizenman switching bounds on random ferromagnets; Cauchy-Schwarz gradient estimate via the axial transfer operator. | PASS (0.0s) |
| `checks/set3_lower_bound_and_main_theorem/verify_lower_section.py` | Axial Fourier lower bound, exact cut lemma via Ding-Song-Sun, cutoff/Laplacian estimate and denominator matching with the Duminil-Copin-Panis bound (lower-bound section). | TIMEOUT@30s |
| `checks/set3_lower_bound_and_main_theorem/verify_main_theorem.py` | Finite-graph, random-current, exploration, folding, second-moment and geometric estimates of the main theorem's proof. | PASS (0.0s) |
| `checks/set3_lower_bound_and_main_theorem/verify_spectral_and_newton.py` | Unimodular bases on all 48 octant patches; Poisson-kernel convexity/monotonicity; record-selection (Newton-type) inequalities; dyadic Fourier majorant; constant/exponent inequalities of Section 8. | PASS (0.0s) |
| `checks/set4_lower_bound_cross_checks/verify_lem14_thm16.py` | Fourier, geometric, cutoff, discrete-Laplacian, Plancherel, dyadic-shell and denominator-matching estimates of the lower-bound lemma and theorem. | TIMEOUT@30s |
| `checks/set4_lower_bound_cross_checks/verify_lem15_dss.py` | Brute-force check of the exact-cut lemma, the envelope/derivative identity dP/dK_uv = U_4 <= 0, and Ding-Song-Sun Cor. 1.3 on finite ferromagnetic Ising graphs. | PASS (2.6s) |
| `checks/set4_lower_bound_cross_checks/verify_paper_core.py` | Exact two-current enumeration for the core current identities, mixed avoidance bound, PSD erasure bound, exploration endpoint-change inequality, MST scale-counting lemma. | PASS (0.1s) |

## Requirements and how to run

Python 3.9+ standard library only (no third-party packages). No network access is used. Random seeds are fixed inside the scripts unless noted.

```bash
# run everything (each script from its own directory, with a per-script time limit)
./run_all.sh            # default limit 120 s per script (override: LIMIT=600 ./run_all.sh)

# or one script, e.g.
cd checks/set1_main_lemmas && python3 audit2_verify.py
```

Scripts exceeding 30 s on the test machine (Mac mini, single core each): `checks/set3_lower_bound_and_main_theorem/verify_lower_section.py`, `checks/set4_lower_bound_cross_checks/verify_lem14_thm16.py`. See the result column; use `LIMIT=900 ./run_all.sh` to give them more time.

`./run_all.sh` prints `PASS`, `FAIL` or `TIMEOUT` per script and returns non-zero if any script fails. A script "passes" when it exits with status 0 (all internal assertions held, no exception). Several of the enumeration and Monte Carlo scripts only print their measured quantities (for example `fails {}` counts or fitted ratios); read the corresponding file in `outputs/` to see the numbers, and note that `fibre_rand_negctl.py` is a negative control whose output is expected to show failures.

## Recorded test run

All scripts were run offline on a Mac mini (Python 3.14, numpy 2.5, scipy 1.18, networkx 3.7) with a 30 s limit per script and, for scripts that exceeded 30 s, a longer limit (result column). The standard-library-only scripts were additionally run with the stock macOS Python 3.9. Outputs are in [`outputs/`](outputs/).

## Changes relative to the working scripts

* Removed absolute interpreter paths, run-log metadata, internal file names and author-tool labels from docstrings and comments; no logic was changed except where listed above.
* Duplicate and near-duplicate copies of the same script were dropped; LaTeX-hygiene scripts, reference PDFs/sources and working notes were not copied.

Excluded: the `check_latex.py` LaTeX-hygiene scripts, downloaded reference PDFs and sources, drafts, logs and review notes.

## Provenance and related projects

* **AI provenance.** These scripts were written by AI agents (large-language-model assistants, including Anthropic Claude,
  OpenAI Codex/GPT and Google Gemini models) working under the direction of Yitzchak Shmalo while drafting and
  independently auditing the paper. For this repository they were curated, de-duplicated, scrubbed of local paths and
  working-notes references, and re-run offline by an AI assistant (Antigravity). They have not been reviewed line by line
  by a human referee. Treat them as an auditable aid, not as an authority.
* **Math Brain** (shared, auditable memory for multi-agent mathematical research):
  code and method <https://github.com/yspennstate/math-brain-public>,
  paper <https://github.com/yspennstate/math-brain-shared-auditable-memory> (DOI
  [10.5281/zenodo.24156239](https://doi.org/10.5281/zenodo.24156239)),
  site <https://yspennstate.github.io/math-brain/>.
* **Brain Framework** (sharing evidence, corrections and unfinished work across AI research sessions):
  <https://github.com/yspennstate/brain-framework-public>.

## License

MIT, see [LICENSE](LICENSE).
