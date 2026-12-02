"""Validate the archived TriSOFIC evidence and recheck retained signatures."""

from collections import defaultdict
from csv import DictReader
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import mean, median

from experiments.paper_ablation_wire_verify import reverify
from supplemental_evidence import verify_supplements


ROOT = Path(__file__).resolve().parent


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8-sig"))


def verify_hashes():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    for line in lines:
        digest, file = line.split("  ", 1)
        require(sha256((ROOT / file).read_bytes()).hexdigest() == digest, file)
    print(f"Verified SHA-256 for {len(lines)} files.")


def timing():
    units = load("evidence/timing/pairs.json")
    groups = defaultdict(list)
    for row in units:
        require(all(row["checks"].values()), row["case"]["case_id"])
        groups[row["case"]["dataset"], row["case"]["method"]].append(row)
    require(len(units) == 50 and len(groups) == 10, "Expected 50 pairs in ten groups")
    with (ROOT / "evidence/timing/comparison.csv").open(encoding="utf8", newline="") as f:
        results = list(DictReader(f))
    require(len(results) == 10, "Timing comparison row count")
    for row in results:
        cases = groups[row["dataset"], row["method"]]
        require(len(cases) == 5 and int(row["n"]) == 5, "Timing group count")
        expected = {"wire_bytes_median": median(c["wire_bytes"] for c in cases)}
        for key in cases[0]["timings"]:
            if f"{key}_median" in row:
                expected[f"{key}_median"] = median(c["timings"][key] for c in cases)
        for key, value in expected.items():
            require(isclose(float(row[key]), value, rel_tol=1e-10, abs_tol=1e-12), (row["dataset"], row["method"], key))
    print("Table 2B: 10 groups of paired timing and traffic medians reproduced.")


def robustness():
    with (ROOT / "evidence/robustness/wgmm-reuters-table.csv").open(encoding="utf8", newline="") as f:
        rows = {(r["condition"], r["metric"]): r for r in DictReader(f) if r["reference"] == "own"}
    print("Table 3: Reuters own-reference values (adaptive / fixed grouping).")
    for condition, metrics in (("covariance-f20", ("center", "pred", "cov", "M2")),
                               ("mean_shift-f20", ("center", "pred", "low_support_recall"))):
        for metric in metrics:
            row = rows[condition, metric]
            values = [float(row[k]) for k in ("frozen", "fixed_grouping_F")]
            fmt = ".2%" if metric in {"pred", "low_support_recall"} else ".5f"
            print(f"  {condition} {metric}: " + " / ".join(format(v, fmt) for v in values))


def client_local():
    summary = load("evidence/client-local/summary.json")
    units = load("evidence/client-local/pairs.json")
    require(len(units) == summary["unit_count"] == 100, "Client-local pair count")
    groups = defaultdict(list)
    for case in units:
        groups[case["dataset"], case["partition_seed"]].append(case)
    metrics = ("mean_distance_precision_at_1pct", "diagonal_distance_auroc",
               "diagonal_distance_precision_at_1pct", "joint_auroc", "joint_precision_at_1pct",
               "test_ari", "test_low_support_recall", "covariance_error", "anchored_second_moment_error")
    for dataset in ("reuters", "usps"):
        blocks = [g for (name, _), g in groups.items() if name == dataset]
        require(len(blocks) == 10 and all(len(g) == 5 for g in blocks), (dataset, "client-local grid"))
        for arm in summary["arms"]:
            for metric in metrics:
                value = mean(mean(case["arms"][arm][metric] for case in g) for g in blocks)
                expected = summary["by_dataset"][dataset][arm]["metrics"][metric]["mean"]
                require(isclose(value, expected, abs_tol=1e-12), (dataset, arm, metric, value, expected))
    print("Table 4B: 8 sets of nine metrics match the archived partition means.")


def wire():
    cases = [reverify(p) for p in sorted((ROOT / "fixtures/wire").iterdir()) if p.is_dir()]
    require(len(cases) == 4 and all(c["passed"] for c in cases), "Wire transcript verification")
    require(all(c["signed_frames"] == 105 and c["captured_application_frames"] == 106 for c in cases), "Wire frame count")
    checks = sum(sum(c["negative_checks"].values()) for c in cases)
    require(checks == 12, "Offline negative-test count")
    print("Reuters replay: 420 signatures, 4 permit-bound batches, 12/12 rejection checks.")


if __name__ == "__main__":
    verify_hashes()
    timing()
    robustness()
    client_local()
    wire()
    verify_supplements(ROOT / "supplements", ROOT / "fixtures/wire")
