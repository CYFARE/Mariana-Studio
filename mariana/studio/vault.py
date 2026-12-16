"""At-rest encryption for Studio's stored credentials (stdlib only).

Credentials in ``agent-workspace`` (provider keys, OAuth tokens, notification
secrets, integration environments) are encrypted with RFC 8439
ChaCha20-Poly1305 using a 256-bit key from ``MARIANA_SECRET_KEY`` or
``agent-workspace/secret.key`` (mode 0600, generated on first use).  Encrypted
values carry an ``enc:v1:`` prefix; plaintext values written by older versions
load unchanged and migrate on the next save.  ``rotate_key`` re-encrypts every
known secret document under a fresh key.

The pure-Python AEAD is fast enough for small secrets (microseconds-kilobytes)
and avoids adding a dependency; large payloads are never passed here.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
import secrets as _random
import struct
import threading
from pathlib import Path

from ..workspace import ensure_workspace, read_json, write_json

PREFIX = "enc:v1:"
KEY_BYTES = 32
NONCE_BYTES = 12
TAG_BYTES = 16
_MAX_PLAIN = 1_000_000
_CONSTANTS = struct.unpack("<4I", b"expand 32-byte k")
_SECRET_FIELD = re.compile(
    r"^(?:api_?key|token|access_?token|refresh_?token|id_?token|secret|client_?secret|"
    r"password|passwd|credential|credentials|authorization|private_?key|passphrase|"
    r"turn_?credential|bot_?token|webhook_?url|url|signing_?secret|auth_?token)$",
    re.IGNORECASE,
)
_CONTAINER_FIELDS = frozenset({"headers", "env"})
_TEXT_EXTENSIONS = (".key",)


class VaultError(RuntimeError):
    """The stored secret could not be encrypted, decrypted or rotated."""


def _rotl(value: int, shift: int) -> int:
    return ((value << shift) & 0xFFFFFFFF) | (value >> (32 - shift))


def _quarter_round(state: list[int], a: int, b: int, c: int, d: int) -> None:
    state[a] = (state[a] + state[b]) & 0xFFFFFFFF
    state[d] = _rotl(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & 0xFFFFFFFF
    state[b] = _rotl(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b]) & 0xFFFFFFFF
    state[d] = _rotl(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & 0xFFFFFFFF
    state[b] = _rotl(state[b] ^ state[c], 7)


def chacha20_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    """One 64-byte ChaCha20 block (RFC 8439 section 2.3)."""
    if len(key) != KEY_BYTES or len(nonce) != NONCE_BYTES:
        raise VaultError("ChaCha20 requires a 32-byte key and a 12-byte nonce")
    state = list(_CONSTANTS)
    state.extend(struct.unpack("<8I", key))
    state.append(int(counter) & 0xFFFFFFFF)
    state.extend(struct.unpack("<3I", nonce))
    working = state[:]
    for _ in range(10):
        _quarter_round(working, 0, 4, 8, 12)
        _quarter_round(working, 1, 5, 9, 13)
        _quarter_round(working, 2, 6, 10, 14)
        _quarter_round(working, 3, 7, 11, 15)
        _quarter_round(working, 0, 5, 10, 15)
        _quarter_round(working, 1, 6, 11, 12)
        _quarter_round(working, 2, 7, 8, 13)
        _quarter_round(working, 3, 4, 9, 14)
    return struct.pack("<16I", *((working[i] + state[i]) & 0xFFFFFFFF
                                 for i in range(16)))


def _chacha20_xor(key: bytes, nonce: bytes, data: bytes, counter: int = 1) -> bytes:
    out = bytearray(len(data))
    offset = 0
    block_counter = counter
    while offset < len(data):
        stream = chacha20_block(key, block_counter, nonce)
        block_counter = (block_counter + 1) & 0xFFFFFFFF
        chunk = data[offset:offset + 64]
        for index, byte in enumerate(chunk):
            out[offset + index] = byte ^ stream[index]
        offset += len(chunk)
    return bytes(out)


def _poly1305_mac(message: bytes, key: bytes) -> bytes:
    if len(key) != 32:
        raise VaultError("Poly1305 requires a 32-byte one-time key")
    r = int.from_bytes(key[:16], "little")
    r &= 0x0FFFFFFC0FFFFFFC0FFFFFFC0FFFFFFF
    s = int.from_bytes(key[16:32], "little")
    prime = (1 << 130) - 5
    accumulator = 0
    for offset in range(0, len(message), 16):
        block = message[offset:offset + 16]
        number = int.from_bytes(block + b"\x01", "little")
        accumulator = ((accumulator + number) * r) % prime
    accumulator = (accumulator + s) & ((1 << 128) - 1)
    return accumulator.to_bytes(16, "little")


def _pad16(data: bytes) -> bytes:
    remainder = len(data) % 16
    return b"" if remainder == 0 else b"\x00" * (16 - remainder)


def chacha20_poly1305_encrypt(key: bytes, nonce: bytes, plaintext: bytes,
                              aad: bytes = b"") -> tuple[bytes, bytes]:
    """Return ``(ciphertext, tag)`` for ChaCha20-Poly1305 (RFC 8439 section 2.8)."""
    if len(nonce) != NONCE_BYTES:
        raise VaultError("A 12-byte nonce is required")
    one_time = chacha20_block(key, 0, nonce)[:32]
    ciphertext = _chacha20_xor(key, nonce, plaintext, counter=1)
    mac_data = (aad + _pad16(aad) + ciphertext + _pad16(ciphertext)
                + struct.pack("<QQ", len(aad), len(ciphertext)))
    return ciphertext, _poly1305_mac(mac_data, one_time)


def chacha20_poly1305_decrypt(key: bytes, nonce: bytes, ciphertext: bytes,
                              tag: bytes, aad: bytes = b"") -> bytes:
    if len(nonce) != NONCE_BYTES or len(tag) != TAG_BYTES:
        raise VaultError("Malformed encrypted secret")
    one_time = chacha20_block(key, 0, nonce)[:32]
    mac_data = (aad + _pad16(aad) + ciphertext + _pad16(ciphertext)
                + struct.pack("<QQ", len(aad), len(ciphertext)))
    expected = _poly1305_mac(mac_data, one_time)
    import hmac
    if not hmac.compare_digest(expected, tag):
        raise VaultError("Encrypted secret failed authentication; check the secret key")
    return _chacha20_xor(key, nonce, ciphertext, counter=1)


def _decode_key(raw) -> bytes | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        if len(text) == KEY_BYTES * 2 and all(char in "0123456789abcdefABCDEF"
                                              for char in text):
            key = bytes.fromhex(text)
        else:
            key = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except (ValueError, binascii.Error):
        return None
    return key if len(key) == KEY_BYTES else None


class SecretVault:
    """Key lookup and value encryption for one Studio workspace."""

    def __init__(self, root: Path, key_path: Path | None = None):
        self.root = Path(root).resolve()
        self.workspace = ensure_workspace(self.root)
        self.key_path = Path(key_path) if key_path else self.workspace / "secret.key"
        self._lock = threading.Lock()
        self._cached: tuple[tuple, bytes] | None = None

    def _source(self) -> tuple[str, str]:
        env = os.environ.get("MARIANA_SECRET_KEY", "")
        if env.strip():
            return "env", env
        return "file", ""

    def key(self, *, create: bool = True) -> bytes:
        source, env = self._source()
        try:
            stat = self.key_path.stat()
            signature = (source, env, stat.st_mtime_ns, stat.st_size)
        except OSError:
            signature = (source, env, 0, 0)
        with self._lock:
            cached = self._cached
            if cached is not None and cached[0] == signature:
                return cached[1]
        if source == "env":
            key = _decode_key(env)
            if key is None:
                raise VaultError(
                    "MARIANA_SECRET_KEY must be 32 bytes in hex or base64; fix it or unset "
                    "it to use agent-workspace/secret.key")
        else:
            key = None
            if self.key_path.is_file():
                try:
                    key = _decode_key(self.key_path.read_text(encoding="utf-8"))
                except OSError as error:
                    raise VaultError(f"Could not read {self.key_path.name}: {error}") from error
                if key is None:
                    raise VaultError(
                        f"{self.key_path} is not a valid 32-byte key; restore it from backup "
                        "before reading encrypted credentials")
            elif create:
                key = _random.token_bytes(KEY_BYTES)
                self.key_path.parent.mkdir(parents=True, exist_ok=True)
                temporary = self.key_path.with_name(
                    f".{self.key_path.name}.{_random.token_hex(4)}.tmp")
                try:
                    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                         0o600)
                    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                        handle.write(key.hex())
                    os.replace(temporary, self.key_path)
                    os.chmod(self.key_path, 0o600)
                finally:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError:
                        pass
            else:
                raise VaultError("No secret key is available")
        try:
            stat = self.key_path.stat()
            signature = (source, env, stat.st_mtime_ns, stat.st_size)
        except OSError:
            signature = (source, env, 0, 0)
        with self._lock:
            self._cached = (signature, key)
        return key

    def is_encrypted(self, value) -> bool:
        return isinstance(value, str) and value.startswith(PREFIX)

    def encrypt(self, value) -> str:
        if not isinstance(value, str) or not value or value.startswith(PREFIX):
            return value
        key = self.key()
        nonce = _random.token_bytes(NONCE_BYTES)
        payload = value.encode("utf-8")
        ciphertext, tag = chacha20_poly1305_encrypt(key, nonce, payload)
        encoded = base64.urlsafe_b64encode(nonce + tag + ciphertext).decode("ascii")
        return PREFIX + encoded

    def decrypt(self, value) -> str:
        if not isinstance(value, str) or not value.startswith(PREFIX):
            return value
        key = self.key(create=False)
        try:
            raw = base64.urlsafe_b64decode(value[len(PREFIX):] + "=" * (
                -len(value[len(PREFIX):]) % 4))
        except (ValueError, binascii.Error) as error:
            raise VaultError("Malformed encrypted secret value") from error
        if len(raw) < NONCE_BYTES + TAG_BYTES:
            raise VaultError("Malformed encrypted secret value")
        nonce = raw[:NONCE_BYTES]
        tag = raw[NONCE_BYTES:NONCE_BYTES + TAG_BYTES]
        ciphertext = raw[NONCE_BYTES + TAG_BYTES:]
        return chacha20_poly1305_decrypt(key, nonce, ciphertext, tag).decode(
            "utf-8", errors="replace")

    def protect(self, value, *, field: str = "value"):
        """Encrypt a JSON-like document in place of copy, selected fields only."""
        return _protect(self, value, top_key="")

    def unprotect(self, value):
        """Decrypt every ``enc:v1:`` string in a JSON-like document."""
        return _unprotect(self, value)

    def status(self) -> dict:
        source, _ = self._source()
        try:
            self.key(create=True)
            ready = True
            error = ""
        except VaultError as failure:
            ready = False
            error = str(failure)
        return {
            "encryption": "chacha20-poly1305",
            "key_source": source,
            "key_path": self._relative(self.key_path),
            "ready": ready,
            "error": error,
        }

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError:
            return str(path)

    def rotate_key(self, new_key: bytes | None = None) -> dict:
        """Re-encrypt every known secret document under a fresh key."""
        documents = {}
        old_key = self.key(create=False)
        files = [self.workspace / "endpoints.json",
                 self.workspace / "provider-auth.json",
                 self.workspace / "settings.json",
                 self.workspace / "notifications.json",
                 self.workspace / "custom-tools.json",
                 self.workspace / "remote" / "connections.json"]
        for path in files:
            if path.is_file():
                raw = read_json(path, None)
                if raw is not None:
                    documents[path] = self.unprotect(raw)
        replacement = new_key or _random.token_bytes(KEY_BYTES)
        if len(replacement) != KEY_BYTES:
            raise VaultError("The new key must be 32 bytes")
        # Write the new key first under a temp file, then replace; if a document
        # fails to re-encrypt we restore the old key before returning.
        old_bytes = self.key_path.read_bytes() if self.key_path.is_file() else None
        source, _ = self._source()
        if source == "env":
            raise VaultError(
                "MARIANA_SECRET_KEY is set; rotate the environment variable and restart "
                "instead of rotating the key file")
        temporary = self.key_path.with_name(f".{self.key_path.name}.{_random.token_hex(4)}.tmp")
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(replacement.hex())
            os.replace(temporary, self.key_path)
            with self._lock:
                self._cached = None
            for path, document in documents.items():
                protected = _protect(self, document, top_key="")
                write_json(path, protected, mode=0o600)
            return {"rotated": True, "files": len(documents),
                    "alternatives": 0, "old_key_present": old_key is not None}
        except Exception:
            if old_bytes is not None:
                try:
                    self.key_path.write_bytes(old_bytes)
                    os.chmod(self.key_path, 0o600)
                except OSError:
                    pass
            with self._lock:
                self._cached = None
            raise
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def _protect(vault: SecretVault, value, *, top_key: str):
    if isinstance(value, str):
        return vault.encrypt(value)
    if isinstance(value, list):
        return [_protect(vault, item, top_key=top_key) for item in value]
    if isinstance(value, tuple):
        return [_protect(vault, item, top_key=top_key) for item in value]
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            name = str(key)
            if isinstance(item, str) and (_SECRET_FIELD.match(name)
                                          or top_key in _CONTAINER_FIELDS):
                out[key] = vault.encrypt(item)
            elif isinstance(item, (dict, list, tuple)):
                out[key] = _protect(vault, item, top_key=name)
            else:
                out[key] = item
        return out
    return value


def _unprotect(vault: SecretVault, value):
    if isinstance(value, str):
        return vault.decrypt(value) if value.startswith(PREFIX) else value
    if isinstance(value, list):
        return [_unprotect(vault, item) for item in value]
    if isinstance(value, tuple):
        return [_unprotect(vault, item) for item in value]
    if isinstance(value, dict):
        return {key: _unprotect(vault, item) for key, item in value.items()}
    return value


__all__ = [
    "PREFIX", "SecretVault", "VaultError", "chacha20_block",
    "chacha20_poly1305_decrypt", "chacha20_poly1305_encrypt",
]
