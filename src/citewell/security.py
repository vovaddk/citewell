"""API keys and the caller they stand for."""

import hashlib
import secrets
import uuid
from dataclasses import dataclass

from citewell.models import Role

KEY_PREFIX = "cw_"


def new_key() -> tuple[str, str, bytes]:
    """Return the key (shown once), its visible prefix and the hash to store."""
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    return key, key[:10], hash_key(key)


def hash_key(key: str) -> bytes:
    """Plain SHA-256: the key is 256 random bits, so there is no dictionary to slow down."""
    return hashlib.sha256(key.encode()).digest()


@dataclass(frozen=True, slots=True)
class Principal:
    """Who is asking. Built from the API key only, never from document or model text."""

    key_id: uuid.UUID
    user_id: uuid.UUID
    workspace_id: uuid.UUID
    role: Role

    def has(self, role: Role) -> bool:
        return self.role.level >= role.level
