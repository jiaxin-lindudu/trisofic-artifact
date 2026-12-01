# Supplementary checks

The root `python -B check_evidence.py` command reads these exports offline. It recomputes the matched Reuters IPC medians and paired ratios from ten archived pair-level timing records, and checks the published rounding, counts and intervals for the other four studies.

| Record | Scope |
| --- | --- |
| Reuters IPC | Five Reuters partitions at initialization 41. Both arms use 50 independent clients, a verifier and an arbiter on one Windows host with six logical CPUs. Times are grouped by operator and arm. |
| USPS pilot | Four signed runs from one partition and initialization. The record contains numerical agreement and verification counts from the original offline replay. |
| Jitter classifiers | 100 q6 input units with eight jitter fits and four q6 controls on two held-out cohorts. The record exports scores and paired intervals. |
| k-FED audit | 150 matched clean units in the center-only, offline audit. The upstream method and source revision are recorded. |
| Dual-signature replay | Four archived Reuters replays, frame-size summaries and missing-result rejection flags. The original Reuters signature checks still run via the root command. |

The historical runners in `drivers/` document how measurements were collected. They retain the research workspace dependencies and input conventions. Re-running those drivers requires the corresponding research modules, original data preparation, and input archives. This public package supports offline evidence checks, without re-running protocol processes, fitting classifiers, or verifying the original USPS wire signatures. The exports omit USPS raw wire frames, local data, client-level plaintext inputs, private keys, and process or machine logs.
