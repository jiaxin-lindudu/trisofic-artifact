"""Check saved B1 application frames with pinned public keys and an offline transcript ledger."""

import argparse
from pathlib import Path

from trisofic.secure_cosa.verified_messages import (
    MessageError, canonical_bytes, frame_digest, load_public_key, parse_canonical, verify_frame,
)

MAX_BYTES = 128 * 1024 * 1024
CLIENT = "client"
VERIFIER = "independent_verifier"
ARBITER = "decryption_arbiter"
DEFAULT = Path("results/ablation_signed_reuters_20261127")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(value):
    return frame_digest(canonical_bytes(value))


def reverify(case_dir):
    meta = parse_canonical((case_dir / "transcript.json").read_bytes(), max_bytes=MAX_BYTES)
    require(meta["version"] == 1, "Unsupported transcript format")
    roster = meta["client_public_keys"]
    keys = {**roster, VERIFIER: meta["verifier_key"], ARBITER: meta["arbiter_key"]}
    public = {name: load_public_key(bytes.fromhex(key)) for name, key in keys.items()}
    round_id = meta["round_id"]
    seen = set()
    n_signed = 0

    def read_frame(link, number=0):
        name = f"{link}.{number:03d}.bin"
        require(name not in seen, "Transcript expected frame twice")
        seen.add(name)
        return (case_dir / name).read_bytes()

    def open_frame(raw, kind, sender, recipient, expected_round=round_id):
        return verify_frame(public[sender], raw, expected_round_id=expected_round,
                            expected_message_type=f"evidence_{kind}", expected_sender=sender,
                            expected_recipient=recipient, max_bytes=MAX_BYTES)["payload"]

    def signed(link, kind, sender, recipient, number=0):
        nonlocal n_signed
        raw = read_frame(link, number)
        body = open_frame(raw, kind, sender, recipient)
        n_signed += 1
        return body, raw

    offer, _ = signed("arbiter_to_verifier_key_bytes", "key_offer", ARBITER, VERIFIER)
    config, config_raw = signed("verifier_to_client_config_bytes", "config", VERIFIER, CLIENT)
    config_id = frame_digest(config_raw)
    job_id = fingerprint(config["job"])
    require(job_id == meta["job_id"] == offer["job_id"], "Job binding differs")
    require(config["roster"] == roster, "Pinned roster differs from signed configuration")
    require(offer["modulus"] == config["modulus"]
            and offer["key_id"] == config["key_id"] == fingerprint(offer["modulus"]),
            "Paillier public key binding differs")
    manifest = {}
    for index, client_id in enumerate(sorted(roster)):
        submission, upload_raw = signed("client_to_verifier_bytes", "submission", client_id, VERIFIER, index)
        receipt, receipt_raw = signed("verifier_to_client_receipts_bytes", "receipt", VERIFIER, client_id, index)
        require(submission["config_id"] == config_id, "Submission configuration binding differs")
        require(receipt == {"config_id": config_id, "submission_id": frame_digest(upload_raw)},
                "Receipt does not bind its signed submission")
        manifest[client_id] = frame_digest(receipt_raw)

    batch = read_frame("verifier_to_arbiter_batch_bytes")
    batch_id = frame_digest(batch)
    batch_payload = parse_canonical(batch, max_bytes=MAX_BYTES)
    fields = {"mean", "weight"}
    if config["job"]["aggregation"]["method"] == "wgmm":
        fields.add("variance")
    require(set(batch_payload) == {"records"} and batch_payload["records"]
            and all(set(record) == fields for record in batch_payload["records"]),
            "Authorized batch unexpectedly carries other fields")
    permit, permit_raw = signed("verifier_to_arbiter_permit_bytes", "permit", VERIFIER, ARBITER)
    manifest_id = fingerprint(manifest)
    require(permit == dict(config_id=config_id, manifest_id=manifest_id, batch_id=batch_id,
                           job_id=job_id, verify_by=config["deadline"]), "Permit bindings differ")
    result, result_raw = signed("arbiter_to_verifier_result_bytes", "result", ARBITER, VERIFIER)
    require(all(result[field] == expected for field, expected in
                (("config_id", config_id), ("batch_id", batch_id), ("job_id", job_id))),
            "Arbiter result bindings differ")
    publication, _ = signed("verifier_to_client_publication_bytes", "publication", VERIFIER, CLIENT)
    required = dict(config_id=config_id, manifest=manifest, manifest_id=manifest_id, batch_id=batch_id,
                    response_id=frame_digest(result_raw), model_id=fingerprint(publication["models"]))
    require(all(publication[field] == expected for field, expected in required.items()),
            "Publication provenance differs")
    require(seen == {p.name for p in case_dir.glob("*.bin")}, "Transcript frame set differs")

    def must_reject(action):
        try:
            action()
        except MessageError:
            return True
        return False

    # Offline rejection fixtures. Only the test copy is altered.
    corrupt = parse_canonical(permit_raw, max_bytes=MAX_BYTES)
    corrupt["body"]["payload"]["batch_id"] = "0" * 64
    altered = canonical_bytes(corrupt)
    wrong_round = round_id + "-offline-test-other-round"
    consumed = set()

    def accept_once(raw):
        body = open_frame(raw, "permit", VERIFIER, ARBITER)
        key = (round_id, body["batch_id"])
        if key in consumed:
            raise MessageError("Permit already consumed in this transcript")
        consumed.add(key)
        return body

    accept_once(permit_raw)
    negatives = {
        "tampered_permit_rejected": must_reject(lambda: open_frame(altered, "permit", VERIFIER, ARBITER)),
        "wrong_round_permit_rejected": must_reject(
            lambda: open_frame(permit_raw, "permit", VERIFIER, ARBITER, wrong_round)),
        "consumed_permit_rejected_by_transcript_ledger": must_reject(lambda: accept_once(permit_raw)),
    }
    return dict(case_id=case_dir.name, round_id=round_id, job_id=job_id, signed_frames=n_signed,
                captured_application_frames=len(seen), passed=all(negatives.values()), negative_checks=negatives,
                transcript_sha256=frame_digest((case_dir / "transcript.json").read_bytes()),
                negative_fixtures=dict(tampered_permit_hex=altered.hex(), wrong_expected_round=wrong_round,
                                       repeated_permit_sha256=frame_digest(permit_raw)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    cases = [p for p in sorted((args.out / "wire").iterdir()) if p.is_dir()]
    require(len(cases) == 4, "Expected exactly four selected B1 transcripts")
    results = []
    for path in cases:
        try:
            results.append(reverify(path))
        except (ValueError, OSError, KeyError, TypeError) as exc:
            results.append(dict(case_id=path.name, passed=False, error=str(exc)))
    accepted = [case["case_id"] for case in results if case["passed"]]
    passed = len(accepted) == 4
    summary = dict(passed=passed, accepted_case_ids=accepted, cases=results,
                   scope="Pinned public keys from the trusted local evaluation fixture. "
                         "Replay rejection uses ephemeral transcript state. "
                         "Historical expiry and arbiter computation are outside this replay check.")
    with (args.out / "wire_verification.json").open("xb") as handle:
        handle.write(canonical_bytes(summary))
    print(f"{len(accepted)}/4 archived transcripts verified, "
          f"{sum(case.get('signed_frames', 0) for case in results)} positive signatures")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
