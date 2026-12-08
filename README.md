# TriSOFIC reproduction artifact

This artifact accompanies *TriSOFIC: What Enrollment Quotas Protect in Signed One-Shot Federated Clustering*. It contains archived evidence for IFIP SEC Tables 2–8, the within-quota dose–response and clean-baseline tables behind the revised contribution, supplementary offline audit summaries (client coverage, disjoint pools, 12-row DFMR/RTKM baselines, heterogeneity sweep, pre-publication timing decomposition, prior ablation/confirmation, boundary closures, hardened-protocol audit, and Digits counterfactual replay), experimental settings, and an offline verifier for four retained Reuters sessions. The archive can be checked on a local machine without obtaining the original datasets or launching protocol processes.

## Quick check

From the repository root with Python 3.10 or later:

```sh
python -m pip install -r requirements.txt
python -B check_evidence.py
python -B minimal_repro.py
python -B reference_cosa.py
```

The check validates the file hashes, recomputes Table 2B timing and traffic medians from 50 paired records, reports the Table 3 values, checks the Table 5B estimates against 100 scored records, verifies 420 signatures on four Reuters sessions, and validates all supplementary audits covering Tables 4, 6, 7, 8 and Discussion/Conclusion closures. The new `quota_dose_response.json`, `baseline_comparison.json`, and `protocol_hardening.json` are hash-verified records whose core numbers are also recomputed by the checker (300 paired dose-response units including recall, 15 clean-baseline settings, four hardening tests, decode-boundary and fixed-prior summaries, and the rolled-back third-guard negative result). `minimal_repro.py` is a separate public-data end-to-end check of the q6 packing, Paillier encryption, Ed25519 frames, homomorphic blinding, fail-closed decode and the interior-slot-wrap negative result; it needs NumPy, scikit-learn and `cryptography` and is labeled a protocol-path demo, not a replacement for the paper's full CoSA runs. `reference_cosa.py` is the self-contained algorithmic reference for the frozen mass policies, anchored fixed-point representation, weighted K-means and weighted GMM moment matching, with all constants used in the paper; the adaptive flow-veto branch remains in the private tree and is explicitly out of scope for this public reference. `supplements/tie_free_linkage.json` and `supplements/signed_run_inventory.json` record the tie-free linkage subset and the 2,912-session cohort inventory. Each session also has one unsigned batch bound by its signed permit. Offline rejection checks exercise altered, wrong-round, and reused permits in the local transcript ledger. This replay uses the archived public keys and does not test historical expiry, verify the arbiter's computation, or replay the 2,912 historical or 110 independent ablation sessions in full.

## Evidence map

| Paper evidence | Files and scope |
| --- | --- |
| Table 2A, §5.1 | `evidence/signed-ablation/` contains archive summaries and the original strict and later tolerance decisions. `fixtures/wire/` preserves exactly four Reuters benchmark transcripts for offline signature verification, byte for byte. |
| Table 2B | `evidence/timing/` contains 50 matched clean timings and the 10 method–dataset medians. Five partition seeds per dataset and method, 1860001–1860005, use initialization 41 and Dirichlet α = 0.05. The timings correspond to three processes on one Windows host, with one process emulating the clients. The cleartext workflow is in-process. |
| Table 3, §5.2 | `evidence/robustness/` contains grouping comparisons, model alignment errors and counts. `wgmm-reuters-table.csv` includes both reference conventions. The paper's Table 3 uses the `own` reference at Reuters α = 0.05. |
| Table 4 | `supplements/external_robust.json` expands Table 4 to 12 paired rows (72 cells): Gesture, Reuters and Digits DFMR (`dfmr_digits`), matched-restart RTKM/UKM (`50` Reuters, `10` Digits; 300 iterations), plus single-start references and paired Student-t intervals. |
| Table 5A | `evidence/association/` contains the benchmark audit summaries for Digits, Reuters and USPS, including random-pair rates. It measures within-batch same-client ranking. |
| Table 5B | `evidence/client-local/` has the two datasets' matched scores, four arms, paired intervals and plan. It uses Reuters and USPS at α = 0.05, seeds 1860001–1860005 and 1870001–1870005, crossed with initializations 41–45. |
| Tables 6–8 & Closures | `supplements/` stores Table 6 (`linkage_coverage.json`), Table 7 (`disjoint_linkage.json`), Table 8 (`heterogeneity_sweep.json`), `timing_decomposition.json` (E-C), `prior_ablation_and_confirm.json` (Dec-3), `view_worlds_digits.json` (Remark 1), `boundary_closures.json` (§6), `quota_dose_response.json` (within-quota attacks), `baseline_comparison.json` (clean utility), and `protocol_hardening.json` (hardened variant). |

The timing archive records Windows and the original package versions in its plan. The verifier was checked with Python 3.10.20 and `cryptography` 50.0.2. Offline reporting and verification use archived records. Re-running local FIT, distributed timing, or pairwise classifier training from scratch would require the original data preparation and input archives. This package distributes benchmark ciphertexts, public verification keys and global fitted outputs. It omits original datasets, client-level plaintext summary archives, private keys, local paths and machine logs. Exported metrics and configuration fields retain their recorded values, with machine-specific path references removed.

## Supplementary checks

The [supplementary studies](supplements/) cover matched Reuters IPC, a USPS pilot, jitter classifiers, a k-FED audit, dual-signature replay, relayed three-host Reuters, and an eFDPC center audit, alongside eleven compact offline summaries covering Table 4 (`external_robust.json`), Table 6 (`linkage_coverage.json`), Table 7 (`disjoint_linkage.json`), Table 8 (`heterogeneity_sweep.json`), E-C timing (`timing_decomposition.json`), Dec-3 prior ablation/confirmation (`prior_ablation_and_confirm.json`), Digits counterfactual replay (`view_worlds_digits.json`), §6 boundary closures (`boundary_closures.json`), within-quota dose–response (`quota_dose_response.json`), clean baseline comparison (`baseline_comparison.json`), and the hardened variant audit (`protocol_hardening.json`). The checker recomputes paired timing, partition statistics, Student-t intervals, and dual signatures against the four saved Reuters transcripts. Reference runners for generating raw fixtures from scratch require the research workspace and prepared datasets.
