"""Request and response bodies."""

import re
import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from citewell.models import Role, Visibility
from citewell.retrieval import Mode


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    @field_validator("*")
    @classmethod
    def _no_control_characters(cls, value: Any) -> Any:
        # PostgreSQL cannot store NUL, and none of the others means anything here.
        if isinstance(value, str) and re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", value):
            raise ValueError("Control characters are not allowed.")
        return value


class _Row(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Me(BaseModel):
    workspace: str
    user_id: uuid.UUID
    email: str
    role: Role
    answers: str
    embedder: str


class MemberIn(_Body):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+$", max_length=254)
    role: Role


class MemberOut(_Row):
    user_id: uuid.UUID
    email: str
    role: Role


class KeyIn(_Body):
    name: str = Field(min_length=1, max_length=100)
    role: Role = Role.VIEWER


class KeyOut(_Row):
    id: uuid.UUID
    name: str
    prefix: str
    role: Role
    created_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None


class NewKeyOut(KeyOut):
    key: str = Field(description="Shown once. Only its hash is stored.")


class UploadOut(BaseModel):
    id: uuid.UUID
    version: int
    unchanged: bool


class DocumentOut(BaseModel):
    id: uuid.UUID
    name: str
    visibility: Visibility
    mine: bool
    latest_version: int
    indexed_version: int
    status: str
    attempts: int
    error: str | None
    passages: int
    changes: dict[str, int | None]
    created_at: datetime


class DocumentPatch(_Body):
    visibility: Visibility
    readers: list[uuid.UUID] = Field(
        default_factory=list[uuid.UUID],
        max_length=100,
        description="Members who may read a restricted document besides its owner and admins.",
    )


class SearchIn(_Body):
    query: str = Field(min_length=1, max_length=2_000)
    mode: Mode = "hybrid"
    top_k: int = Field(default=8, ge=1, le=30)


class PassageOut(_Row):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document: str
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    text: str
    score: float


class OpenPassage(BaseModel):
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document: str
    heading_path: list[str]
    page_start: int | None
    page_end: int | None
    text: str
    before: str | None
    after: str | None


class QuestionIn(_Body):
    question: str = Field(min_length=3, max_length=2_000)


class UsageOut(BaseModel):
    questions: int
    by_status: dict[str, int]
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal
    unknown_cost: int = Field(description="Questions whose cost is not known.")


class AuditOut(_Row):
    id: int
    actor_id: uuid.UUID | None
    key_id: uuid.UUID | None
    action: str
    target: str | None
    detail: dict[str, Any]
    created_at: datetime
