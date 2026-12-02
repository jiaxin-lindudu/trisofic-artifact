"""Recheck the dual-signature publications from the four saved Reuters rounds."""

from math import isfinite
from pathlib import Path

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
SHIFT_ATOL = 1e-12
ARBITER = "decryption_arbiter"
VERIFIER = "independent_verifier"
CLIENT = "client"


def _require(condition, reason):
    if not condition:
        raise MessageError(reason)


def _digest(value):
    return frame_digest(canonical_bytes(value))


def _open_frame(raw, key, round_id, kind, sender, recipient):
    return verify_frame(
        key, raw,
        expected_round_id=round_id,
        expected_message_type=f"evidence_{kind}",
        expected_sender=sender,
        expected_recipient=recipient,
        max_bytes=MAX_FRAME_BYTES,
    )["payload"]


def _bound_receipts(case, verifier, round_id, roster, config_id):
    manifest = {}
    for index, client in enumerate(sorted(roster)):
        raw = (case / f"verifier_to_client_receipts_bytes.{index:03d}.bin").read_bytes()
        upload = (case / f"client_to_verifier_bytes.{index:03d}.bin").read_bytes()
        receipt = _open_frame(raw, verifier, round_id, "receipt", VERIFIER, client)
        expected = {"config_id": config_id, "submission_id": frame_digest(upload)}
        _require(receipt == expected, "Receipt is not bound to its configuration and submission")
        manifest[client] = frame_digest(raw)
    return manifest


def _center_rows(model, fields, k, dimension):
    _require(type(model) is dict and set(model) == fields, "Invalid final model fields")
    rows = model["centers"]
    _require(type(rows) is list and len(rows) == k, "Invalid final center count")
    for row in rows:
        _require(type(row) is list and len(row) == dimension, "Invalid final center dimension")
        _require(all(type(x) in (int, float) for x in row), "Final centers must be numeric")
    return rows


def _maximum_shift_residual(translated, published, job):
    _require(bool(published) and translated.keys() == published.keys(),
             "Translated and published model labels differ")
    aggregation = job["aggregation"]
    method, k, dimension = (
        aggregation["method"], aggregation["k"], aggregation["dimension"],
    )
    _require(method in {"wkm", "wgmm"} and k > 0 and dimension > 0,
             "Unsupported aggregation configuration")
    fields = {"centers"} if method == "wkm" else {"centers", "covariances", "weights"}
    encoding = job["encoding"]
    bound = min(encoding["blinding_bound"], encoding["max_abs_value"] / 4)
    _require(isfinite(bound) and bound >= 0, "Invalid configured shift bound")

    reference = None
    max_residual = 0.0
    for name, model in published.items():
        other = translated[name]
        original_rows = _center_rows(model, fields, k, dimension)
        translated_rows = _center_rows(other, fields, k, dimension)
        for key in fields - {"centers"}:
            _require(canonical_bytes(model[key]) == canonical_bytes(other[key]),
                     f"Unblinding changed {key}")
        for original_row, translated_row in zip(original_rows, translated_rows):
            try:
                offsets = [float(right) - float(left) for right, left in zip(translated_row, original_row)]
            except OverflowError as error:
                raise MessageError("Final centers exceed the float range") from error
            _require(all(isfinite(x) and abs(x) <= bound + SHIFT_ATOL for x in offsets),
                     "Model translation exceeds its configured bound")
            if reference is None:
                reference = offsets
            max_residual = max(
                max_residual, max(abs(x - initial) for x, initial in zip(offsets, reference)),
            )
    _require(max_residual <= SHIFT_ATOL, "Models do not differ by one common shift")
    return max_residual


def _verify_envelope(raw, verifier, arbiter, round_id, config_id, job, batch_id, manifest):
    envelope = parse_canonical(raw, max_bytes=MAX_ENVELOPE_BYTES)
    fields = {"profile", "publication", "arbiter_result"}
    _require(type(envelope) is dict and set(envelope) == fields and envelope["profile"] == PROFILE,
             "Dual-signature envelope requires both signed frames")
    result_raw = canonical_bytes(envelope["arbiter_result"])
    result = _open_frame(result_raw, arbiter, round_id, "result", ARBITER, VERIFIER)
    publication = _open_frame(
        canonical_bytes(envelope["publication"]), verifier, round_id, "publication", VERIFIER, CLIENT,
    )
    result_binding = {"config_id": config_id, "batch_id": batch_id, "job_id": _digest(job)}
    _require(set(result) == result_binding.keys() | {"models"}
             and all(result[key] == expected for key, expected in result_binding.items()),
             "Arbiter result bindings differ")
    _require(type(publication.get("models")) is dict and type(result["models"]) is dict,
             "Missing final models")
    publication_binding = {
        "config_id": config_id,
        "batch_id": batch_id,
        "manifest": manifest,
        "manifest_id": _digest(manifest),
        "response_id": frame_digest(result_raw),
        "model_id": _digest(publication["models"]),
    }
    _require(set(publication) == publication_binding.keys() | {"models"}
             and all(publication[key] == expected for key, expected in publication_binding.items()),
             "Publication bindings or receipt manifest differ")
    return _maximum_shift_residual(result["models"], publication["models"], job)


def _replay(case):
    meta = parse_canonical((case / "transcript.json").read_bytes(), max_bytes=MAX_FRAME_BYTES)
    _require(meta["version"] == 1, "Unsupported fixture version")
    verifier = load_public_key(bytes.fromhex(meta["verifier_key"]))
    arbiter = load_public_key(bytes.fromhex(meta["arbiter_key"]))
    round_id = meta["round_id"]
    config_raw = (case / "verifier_to_client_config_bytes.000.bin").read_bytes()
    config = _open_frame(config_raw, verifier, round_id, "config", VERIFIER, CLIENT)
    roster = meta["client_public_keys"]
    _require(type(roster) is dict and len(roster) == 50 and config["roster"] == roster,
             "Expected the 50 archived clients in the signed configuration")
    _require(_digest(config["job"]) == meta["job_id"], "Signed configuration job differs")
    config_id = frame_digest(config_raw)
    manifest = _bound_receipts(case, verifier, round_id, roster, config_id)
    batch_id = frame_digest((case / "verifier_to_arbiter_batch_bytes.000.bin").read_bytes())

    publication = (case / "verifier_to_client_publication_bytes.000.bin").read_bytes()
    result = (case / "arbiter_to_verifier_result_bytes.000.bin").read_bytes()
    frames = {
        "profile": PROFILE,
        "publication": parse_canonical(publication, max_bytes=MAX_FRAME_BYTES),
        "arbiter_result": parse_canonical(result, max_bytes=MAX_FRAME_BYTES),
    }
    envelope = canonical_bytes(frames)
    pinned = (verifier, arbiter, round_id, config_id, config["job"], batch_id, manifest)
    max_residual = _verify_envelope(envelope, *pinned)

    del frames["arbiter_result"]
    try:
        _verify_envelope(canonical_bytes(frames), *pinned)
    except MessageError:
        pass
    else:
        raise MessageError("Accepted a dual-signature envelope without the arbiter result")

    # The root checker authenticates the complete original transcript separately.
    frame_count = len(list(case.glob("*.bin")))
    _require(frame_count == 106, "Expected 105 signed frames and one permit-bound batch")
    return {
        "arbiter_result_bytes": len(result),
        "archived_signed_frames": frame_count - 1,
        "dual_publication_bytes": len(envelope),
        "max_offset_residual": max_residual,
        "missing_result_rejected": True,
        "original_publication_bytes": len(publication),
    }


def verify_dual_replays(directory: Path, summary: dict) -> None:
    """Verify the archived dual publications and compare their measured fields."""
    cases = sorted(entry for entry in directory.iterdir() if entry.is_dir())
    _require(len(cases) == summary["verified"] == len(summary["runs"]) == 4,
             "Expected four saved Reuters dual-signature cases")
    records = [_replay(case) for case in cases]
    _require(records == summary["runs"], "Cryptographic replay differs from the archived dual summary")
    max_residual = max(record["max_offset_residual"] for record in records)
    ratios = [record["dual_publication_bytes"] / record["original_publication_bytes"]
              for record in records]
    _require(f"{max_residual:.2e}" == "2.78e-17", "Maximum common-shift residual differs")
    _require((f"{min(ratios):.2f}", f"{max(ratios):.2f}") == ("1.66", "2.00"),
             "Dual-signature publication-size ratios differ")
    print("Dual signatures: 4/4 cryptographic replays and 4/4 missing-result rejections.")
