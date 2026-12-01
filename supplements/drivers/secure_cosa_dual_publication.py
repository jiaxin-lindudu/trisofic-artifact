"""Opt-in dual-signature publication envelope for the signed TriSOFIC prototype.

The two nested frames retain the original signed bytes under canonical JSON.
Clients need both verification keys from trusted provisioning. Forwarding the
arbiter's translated model also reveals the common shift to those clients.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.paper_ablation_wire_verify import reverify
from experiments.secure_cosa_evidence_transport import _validate_models
from trisofic.secure_cosa.verified_messages import (
    MessageError,
    canonical_bytes,
    frame_digest,
    load_public_key,
    parse_canonical,
    verify_frame,
)


PROFILE = "trisofic-dual-publication-v1"
MAX_FRAME_BYTES = 128 * 1024 * 1024
MAX_ENVELOPE_BYTES = 2 * MAX_FRAME_BYTES + 1024
VERIFIER = "independent_verifier"
ARBITER = "decryption_arbiter"
CLIENT = "client"
SHIFT_ATOL = 1e-12


def require(condition: bool, error: str) -> None:
    if not condition:
        raise MessageError(error)


def digest_value(value) -> str:
    return frame_digest(canonical_bytes(value))


def open_role_frame(raw, key, round_id, kind, sender, recipient):
    return verify_frame(key, raw, expected_round_id=round_id,
                        expected_message_type=f"evidence_{kind}",
                        expected_sender=sender, expected_recipient=recipient,
                        max_bytes=MAX_FRAME_BYTES)["payload"]


def make_dual_publication(publication: bytes, arbiter_result: bytes) -> bytes:
    """Forward both signed frames without requiring another signing operation."""
    return canonical_bytes({
        "profile": PROFILE,
        "publication": parse_canonical(publication, max_bytes=MAX_FRAME_BYTES),
        "arbiter_result": parse_canonical(arbiter_result, max_bytes=MAX_FRAME_BYTES),
    })


def verify_dual_publication(envelope, *, round_id, config, verifier_key,
                            arbiter_key, expected_receipts):
    """Verify both roles, wire bindings, receipt inclusion and output relation.

    The caller passes trusted keys and hashes of receipts it already verified.
    This function checks the transcript relation, without rerunning aggregation.
    It also works when a client knows only its own receipt.
    """
    value = parse_canonical(envelope, max_bytes=MAX_ENVELOPE_BYTES)
    fields = {"profile", "publication", "arbiter_result"}
    require(type(value) is dict and set(value) == fields and value["profile"] == PROFILE,
            "The negotiated profile requires both signed frames")
    cfg = open_role_frame(config, verifier_key, round_id, "config", VERIFIER, CLIENT)
    job = cfg["job"]
    pub = open_role_frame(canonical_bytes(value["publication"]), verifier_key,
                          round_id, "publication", VERIFIER, CLIENT)
    arbiter_raw = canonical_bytes(value["arbiter_result"])
    result = open_role_frame(arbiter_raw, arbiter_key, round_id, "result", ARBITER, VERIFIER)
    pub_fields = {"config_id", "manifest", "manifest_id", "batch_id", "response_id", "model_id", "models"}
    require(set(pub) == pub_fields and set(result) == {"config_id", "batch_id", "job_id", "models"},
            "Publication or result schema mismatch")
    require(pub["config_id"] == result["config_id"] == frame_digest(config)
            and pub["batch_id"] == result["batch_id"]
            and result["job_id"] == digest_value(job)
            and pub["response_id"] == frame_digest(arbiter_raw),
            "Result is not bound to this configuration, batch, job and publication")
    manifest = pub["manifest"]
    require(type(manifest) is dict and set(manifest) == set(cfg["roster"])
            and pub["manifest_id"] == digest_value(manifest)
            and bool(expected_receipts)
            and all(manifest.get(client) == receipt for client, receipt in expected_receipts.items()),
            "Publication omits a verified receipt or mismatches the enrolled roster")
    require(pub["model_id"] == digest_value(pub["models"]), "Publication model digest mismatch")
    visible = _validate_models(pub["models"], job)
    translated = _validate_models(result["models"], job)
    require(set(visible) == set(translated), "Result and publication label different models")
    offsets = []
    for name, model in visible.items():
        arbiter_model = translated[name]
        offsets.append(np.asarray(arbiter_model["centers"]) - np.asarray(model["centers"]))
        require(all(canonical_bytes(model[k]) == canonical_bytes(arbiter_model[k])
                    for k in model if k != "centers"), "Unblinding modified non-center fields")
    offsets = np.concatenate(offsets, axis=0)
    encoding = job["encoding"]
    bound = min(encoding["blinding_bound"], encoding["max_abs_value"] / 4)
    require(np.all(np.abs(offsets[0]) <= bound + SHIFT_ATOL)
            and np.all(np.abs(offsets - offsets[0]) <= SHIFT_ATOL),
            "The models do not differ by one admissible shift")
    return {
        "round_id": round_id,
        "model_id": pub["model_id"],
        "manifest_id": pub["manifest_id"],
        "batch_id": pub["batch_id"],
        "response_id": pub["response_id"],
        "max_offset_residual": float(np.max(np.abs(offsets - offsets[0]))),
    }


def replay(case_dir: Path) -> dict:
    """Check a sealed session and its optional publication envelope in memory."""
    baseline = reverify(case_dir)
    require(baseline["passed"], "The archived round did not pass offline re-verification")
    meta = parse_canonical((case_dir / "transcript.json").read_bytes(), max_bytes=MAX_FRAME_BYTES)
    config = (case_dir / "verifier_to_client_config_bytes.000.bin").read_bytes()
    pub = (case_dir / "verifier_to_client_publication_bytes.000.bin").read_bytes()
    arb = (case_dir / "arbiter_to_verifier_result_bytes.000.bin").read_bytes()
    verified_receipts = {client: frame_digest((case_dir / f"verifier_to_client_receipts_bytes.{i:03d}.bin").read_bytes())
                         for i, client in enumerate(sorted(meta["client_public_keys"]))}
    args = dict(round_id=meta["round_id"], config=config,
                verifier_key=load_public_key(bytes.fromhex(meta["verifier_key"])),
                arbiter_key=load_public_key(bytes.fromhex(meta["arbiter_key"])),
                expected_receipts=verified_receipts)
    envelope = make_dual_publication(pub, arb)
    checked = verify_dual_publication(envelope, **args)
    incomplete = canonical_bytes({"profile": PROFILE,
                                  "publication": parse_canonical(pub, max_bytes=MAX_FRAME_BYTES)})
    try:
        verify_dual_publication(incomplete, **args)
    except MessageError:
        missing_result_rejected = True
    else:
        raise RuntimeError("Dual-signature profile unexpectedly accepted one frame")
    return {"case_id": case_dir.name, **checked, "original_publication_bytes": len(pub),
            "arbiter_result_bytes": len(arb), "dual_publication_bytes": len(envelope),
            "missing_result_rejected": missing_result_rejected,
            "archived_signed_frames": baseline["signed_frames"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wire", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = sorted(p for p in args.wire.iterdir() if p.is_dir())
    require(len(cases) == 4, "Expected the four sealed Reuters wire sessions")
    records = [replay(case) for case in cases]
    report = {"profile": PROFILE, "mode": "offline replay with pinned public keys",
              "scope": "Reuters saved transcripts. No live clients received the forwarded result.",
              "forwarded_view": "Authorized clients see the translated model and can derive the shift.",
              "translation_atol": SHIFT_ATOL, "verified": len(records), "runs": records,
              "scope_limit": "Verifies provenance, receipt inclusion and a common shift. No computation proof."}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(f"Verified both signatures in {len(records)}/4 saved sessions; 4/4 incomplete envelopes rejected.")


if __name__ == "__main__":
    main()
