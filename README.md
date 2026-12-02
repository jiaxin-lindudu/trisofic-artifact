# TriSOFIC reproduction artifact

This artifact accompanies *TriSOFIC: Signed Three-Party Execution of One-Shot Federated Clustering*. It contains archived evidence for IFIP SEC Tables 2–4, experimental settings, and an offline verifier for four retained Reuters sessions. The archive can be checked on a local machine without obtaining the original datasets or launching protocol processes.

## Quick check

From the repository root with Python 3.10 or later:

```sh
python -m pip install -r requirements.txt
python -B check_evidence.py
```

The check validates the file hashes, recomputes Table 2B timing and traffic medians from 50 paired records, reports the Table 3 values, checks the Table 4B estimates against 100 scored records, and verifies 420 signatures on four Reuters sessions. Each session also has one unsigned batch bound by its signed permit. Offline rejection checks exercise altered, wrong-round, and reused permits in the local transcript ledger. This replay uses the archived public keys and does not test historical expiry, verify the arbiter's computation, or replay the 2,912 historical or 110 independent ablation sessions in full.

## Evidence map

| Paper evidence | Files and scope |
| --- | --- |
| Table 2A, §5.1 | `evidence/signed-ablation/` contains archive summaries and the original strict and later tolerance decisions. `fixtures/wire/` preserves exactly four Reuters benchmark transcripts for offline signature verification, byte for byte. |
| Table 2B | `evidence/timing/` contains 50 matched clean timings and the 10 method–dataset medians. Five partition seeds per dataset and method, 1860001–1860005, use initialization 41 and Dirichlet α = 0.05. The timings correspond to three processes on one Windows host, with one process emulating the clients. The cleartext workflow is in-process. |
| Table 3, §5.2 | `evidence/robustness/` contains grouping comparisons, model alignment errors and counts. `wgmm-reuters-table.csv` includes both reference conventions. The paper's Table 3 uses the `own` reference at Reuters α = 0.05. |
| Table 4A | `evidence/association/` contains the benchmark audit summaries for Digits, Reuters and USPS, including random-pair rates. It measures within-batch same-client ranking. |
| Table 4B | `evidence/client-local/` has the two datasets' matched scores, four arms, paired intervals and plan. It uses Reuters and USPS at α = 0.05, seeds 1860001–1860005 and 1870001–1870005, crossed with initializations 41–45. |

The timing archive records Windows and the original package versions in its plan. The verifier was checked with Python 3.10.20 and `cryptography` 50.0.2. Offline reporting and verification use archived records. Re-running local FIT, distributed timing, or pairwise classifier training from scratch would require the original data preparation and input archives. This package distributes benchmark ciphertexts, public verification keys and global fitted outputs. It omits original datasets, client-level plaintext summary archives, private keys, local paths and machine logs. Exported metrics and configuration fields retain their recorded values, with machine-specific path references removed.

## Supplementary checks

The [seven supplementary studies](supplements/) cover matched Reuters IPC, a USPS pilot, jitter classifiers, a k-FED audit, dual-signature replay, relayed three-host Reuters, and an eFDPC center audit. The checker recomputes paired timing and partition statistics, checks the pilot counts, and verifies dual signatures against the four saved Reuters transcripts. The reference runners require the research workspace and prepared datasets.
