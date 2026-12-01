"""Strict, authenticated wire frames for the independent-verifier prototype.

Signatures bind exact canonical bytes to a protocol, round, type, sender and
recipient. They authenticate the signing key; they do not establish truth of
the payload or authorization of a computation. Trusted public-key assignment,
round admission, one-use permits and replay state belong to the role layer.

The canonical JSON profile is project-specific, not RFC 8785: UTF-8, sorted
object keys, no whitespace, finite Python JSON numbers, no duplicate keys, and
byte equality to re-serialization. Integer and floating representations remain
distinct. Ciphertexts and other public wire values are serialized by callers.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

PROTOCOL = "secure-cosa-verified-wire-v1"
DEFAULT_MAX_BYTES = 32 * 1024 * 1024
MAX_DEPTH = 64
_SIGNATURE_DOMAIN = b"CoSA authenticated frame\x00secure-cosa-verified-wire-v1\x00"
_BODY_FIELDS = {"protocol", "round_id", "message_type", "sender", "recipient", "payload"}


class MessageError(ValueError):
    """A message is malformed, noncanonical, misbound or unauthenticated."""


def _check_json_value(value, depth=0):
    if depth > MAX_DEPTH:
        raise MessageError("JSON nesting exceeds the configured limit")
    if value is None or type(value) in (bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise MessageError("Nonfinite numbers are forbidden")
        return
    if type(value) is str:
        try:
            value.encode("utf-8", errors="strict")
        except UnicodeEncodeError as error:
            raise MessageError("Strings must contain valid UTF-8 Unicode") from error
        return
    if type(value) is list:
        for item in value:
            _check_json_value(item, depth + 1)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise MessageError("JSON object keys must be strings")
            _check_json_value(key, depth + 1)
            _check_json_value(item, depth + 1)
        return
    raise MessageError("Only plain JSON values are permitted")


def canonical_bytes(value):
    """Serialize a plain JSON value using the exact project wire profile."""
    _check_json_value(value)
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False,
                          allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise MessageError("Value cannot be canonically serialized") from error


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise MessageError("Duplicate JSON object key")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise MessageError("Nonfinite JSON constants are forbidden")


def _check_bytes(data, max_bytes):
    if type(max_bytes) is not int or max_bytes <= 0:
        raise MessageError("Byte limit must be a positive integer")
    if type(data) is not bytes or not data or len(data) > max_bytes:
        raise MessageError("Expected nonempty bytes within the configured limit")


def parse_canonical(data, *, max_bytes=DEFAULT_MAX_BYTES):
    """Parse only exact canonical UTF-8 bytes; reject ambiguous JSON forms."""
    _check_bytes(data, max_bytes)
    try:
        value = json.loads(data.decode("utf-8", errors="strict"),
                           object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    except (ValueError, UnicodeError, RecursionError) as error:
        raise MessageError("Malformed or ambiguous JSON") from error
    if canonical_bytes(value) != data:
        raise MessageError("Message bytes are not in the canonical wire profile")
    return value


def generate_signing_key():
    return Ed25519PrivateKey.generate()


def private_key_bytes(key):
    """Export 32-byte private material for controlled IPC; never put it in logs."""
    if not isinstance(key, Ed25519PrivateKey):
        raise MessageError("Expected an Ed25519 private key")
    return key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                             serialization.NoEncryption())


def public_key_bytes(key):
    """Export a public key, accepting a signing key as a convenience."""
    if isinstance(key, Ed25519PrivateKey):
        key = key.public_key()
    if not isinstance(key, Ed25519PublicKey):
        raise MessageError("Expected an Ed25519 public or private key")
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def load_private_key(raw):
    if type(raw) is not bytes or len(raw) != 32:
        raise MessageError("An Ed25519 raw private key requires exactly 32 bytes")
    return Ed25519PrivateKey.from_private_bytes(raw)


def load_public_key(raw):
    if type(raw) is not bytes or len(raw) != 32:
        raise MessageError("An Ed25519 raw public key requires exactly 32 bytes")
    return Ed25519PublicKey.from_public_bytes(raw)


def _check_label(label):
    if (type(label) is not str or not label or len(label) > 256
            or any(ord(character) < 32 or ord(character) == 127 for character in label)):
        raise MessageError("Frame labels must be nonempty strings without control characters")
    _check_json_value(label)


def sign_frame(private_key, payload, *, round_id, message_type, sender, recipient,
               max_bytes=DEFAULT_MAX_BYTES):
    """Sign a JSON-object payload with explicit protocol and routing bindings."""
    if not isinstance(private_key, Ed25519PrivateKey):
        raise MessageError("Expected an Ed25519 private signing key")
    if type(payload) is not dict:
        raise MessageError("A signed payload must be a JSON object")
    for label in (round_id, message_type, sender, recipient):
        _check_label(label)
    body = {"protocol": PROTOCOL, "round_id": round_id, "message_type": message_type,
            "sender": sender, "recipient": recipient, "payload": payload}
    encoded_body = canonical_bytes(body)
    _check_bytes(encoded_body, max_bytes)
    signature = private_key.sign(_SIGNATURE_DOMAIN + encoded_body)
    frame = canonical_bytes({"body": body, "signature": base64.b64encode(signature).decode("ascii")})
    _check_bytes(frame, max_bytes)
    return frame


def verify_frame(public_key, frame, *, expected_round_id, expected_message_type,
                 expected_sender, expected_recipient, max_bytes=DEFAULT_MAX_BYTES):
    """Return the authenticated body after all bindings pass.

    The caller supplies a public key from its trusted role registry, never a
    key announced inside the unverified message. This function is deliberately
    stateless: rejection of a second otherwise valid frame is a role-layer task.
    """
    if not isinstance(public_key, Ed25519PublicKey):
        raise MessageError("Expected a trusted Ed25519 public verification key")
    parsed = parse_canonical(frame, max_bytes=max_bytes)
    if type(parsed) is not dict or set(parsed) != {"body", "signature"}:
        raise MessageError("Signed frame fields do not match the schema")
    body = parsed["body"]
    if type(body) is not dict or set(body) != _BODY_FIELDS or type(body["payload"]) is not dict:
        raise MessageError("Signed body fields do not match the schema")
    expected = {"round_id": expected_round_id, "message_type": expected_message_type,
                "sender": expected_sender, "recipient": expected_recipient}
    for field, value in expected.items():
        _check_label(value)
        _check_label(body[field])
        if body[field] != value:
            raise MessageError("Frame binding does not match the expected role, type or round")
    if body["protocol"] != PROTOCOL:
        raise MessageError("Frame protocol is not supported")
    signature_text = parsed["signature"]
    if type(signature_text) is not str:
        raise MessageError("Signature must be canonical base64 text")
    try:
        signature = base64.b64decode(signature_text.encode("ascii"), validate=True)
    except (ValueError, UnicodeError, binascii.Error) as error:
        raise MessageError("Signature is not valid base64") from error
    if len(signature) != 64 or base64.b64encode(signature).decode("ascii") != signature_text:
        raise MessageError("Signature length or base64 encoding is invalid")
    try:
        public_key.verify(signature, _SIGNATURE_DOMAIN + canonical_bytes(body))
    except InvalidSignature as error:
        raise MessageError("Signature authentication failed") from error
    return body


def frame_digest(frame):
    """Hash exact frame bytes; authentication must be checked separately."""
    if type(frame) is not bytes:
        raise MessageError("Frame digest requires exact bytes")
    return hashlib.sha256(frame).hexdigest()
