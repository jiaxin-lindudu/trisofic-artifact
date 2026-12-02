# Supplementary checks

The root check runs entirely offline. It recomputes the Reuters IPC and relayed three-host timing summaries from the ten paired records in each study, and recomputes the jitter, k-FED, and eFDPC means and Student-t intervals. It checks the USPS pilot counts and reverifies the four retained Reuters sessions in both signature modes.

| Record | Scope |
| --- | --- |
| Reuters IPC | Five Reuters partitions at initialization 41. Both arms use 50 independent clients, a verifier and an arbiter on one Windows host with six logical CPUs. Times are grouped by operator and arm. |
| USPS pilot | Four signed runs from one partition and initialization. The record contains numerical agreement and verification counts from the original offline replay. |
| Jitter classifiers | 100 q6 input units with eight jitter fits and four q6 controls on two held-out cohorts. The exports include per-partition scores, paired deltas, and Student-t intervals. |
| k-FED audit | 150 matched clean units in the center-only, offline audit. The exports include three settings of ten partition scores and the upstream source revision. |
| Dual-signature replay | Four archived Reuters replays, frame-size summaries and missing-result rejection flags. The root checker builds and verifies dual envelopes from the original signed frames and checks rejection when the arbiter result is missing. |
| Relayed three-host Reuters | Ten pairs over five frozen Reuters partitions at initialization 41. Both arms use SSH-forwarded TCP. The verifier and arbiter communicate through the local controller. The exports retain the 190.661 s signed-cleartext WGMM round and its 145.668 s publication-to-ACK interval. |
| eFDPC audit | 150 clean units, exported as ten partition scores per setting with paired lift contrasts and nonfinite support counts. The scope is server-reconstructed density peak centers before mass filtering. |

The reference runners in drivers/ document measurement procedures. Reruns require the research workspace, native author implementation and prepared data as applicable. The jitter, k-FED, and eFDPC runners accept TRISOFIC_WORKSPACE and TRISOFIC_AUDIT_HELPERS. The jitter runner also accepts TRISOFIC_LOCAL_TRANSFORM_HELPERS, and eFDPC accepts TRISOFIC_EFDPC_WORK, TRISOFIC_EFDPC_SOURCE and TRISOFIC_EFDPC_RESULTS. The WAN launcher reads role connection settings from TRISOFIC_WAN_{VERIFIER,ARBITER}_{HOST,PORT,USER,RUN_ROOT,PYTHON,KNOWN_HOSTS} and prompts for credentials as needed. Drivers stay outside the standalone check's dependencies.

The exports contain aggregate or per-pair measurements and partition-level scores. They omit raw client inputs, private keys, local machine paths, network endpoints, process logs and the original USPS wire frames.
