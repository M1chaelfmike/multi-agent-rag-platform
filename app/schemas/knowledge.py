from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StringConstraints,
    computed_field,
    model_validator,
)

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=255,
                                        pattern=r"^[^\x00-\x1f\x7f]+$")]
Description = Annotated[str, StringConstraints(strip_whitespace=True, max_length=5000)]
Options = dict[str, JsonValue]
Visibility = Literal["private", "public"]
UserRole = Literal["USER", "ADMIN", "SUPER_ADMIN"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class CreateKB(Input):
    # slug remains the compatibility identifier used by the existing UI.
    slug: Name | None = None
    name: Name | None = None
    description: Description | None = None
    visibility: Visibility = "private"
    confidentiality: StrictBool = True
    settings: Options = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_name(self):
        if self.name is None and self.slug is None:
            raise ValueError("name or slug is required")
        if self.name is not None and self.slug is not None and self.name != self.slug:
            raise ValueError("name and slug must match")
        self.name = self.name or self.slug
        return self


class Revision(Input):
    rev: int = Field(strict=True, ge=0)


class EditKB(Revision):
    slug: Name | None = None
    name: Name | None = None
    description: Description | None = None
    visibility: Visibility | None = None
    confidentiality: StrictBool | None = None
    settings: Options | None = None
    state: Literal["active", "archived"] | None = None

    @model_validator(mode="after")
    def validate_edit(self):
        if not self.model_fields_set - {"rev"}:
            raise ValueError("PATCH must contain at least one editable field")
        for field_name in ("slug", "name", "visibility", "confidentiality", "settings", "state"):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null")
        if self.name is not None and self.slug is not None and self.name != self.slug:
            raise ValueError("name and slug must match")
        if self.name is None and self.slug is not None:
            self.name = self.slug
        return self


class Membership(Revision):
    actions: set[Literal["view", "add"]]

    @model_validator(mode="after")
    def require_view(self):
        if self.actions and "view" not in self.actions:
            raise ValueError("Membership requires view")
        return self


class BatchMembership(Revision):
    user_ids: list[UUID] = Field(min_length=1, max_length=100)


class Admission(Input):
    asset_id: UUID
    name: Name
    promote: StrictBool = False
    confidential: StrictBool = True
    overrides: Options | None = None
    selected_id: UUID | None = None


class ChangeGrant(Revision):
    action: Literal["view", "use", "add", "reuse", "modify", "delete", "process", "preview", "history",
                    "download", "search", "control", "select", "manage", "grant"]
    effect: Literal["allow", "deny", "revoke"]
    expiry: AwareDatetime | None = None

    @model_validator(mode="after")
    def no_expiring_revoke(self):
        if self.effect == "revoke" and self.expiry is not None:
            raise ValueError("Unexpected deadline")
        return self


class EditDocument(Revision):
    confidential: StrictBool | None = None
    name: Name | None = None
    overrides: Options | None = None


class View(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class Library(View):
    kb_id: UUID
    owner_id: UUID | None
    name: str
    slug: str
    description: str | None
    visibility: Visibility
    confidential: bool
    settings: Options
    state: str
    config_rev: int
    rev: int
    created_at: AwareDatetime
    updated_at: AwareDatetime
    owner_display: str | None = None
    document_count: int = Field(default=0, ge=0)
    deletion_id: UUID | None = None
    undo_expires_at: AwareDatetime | None = None

    @computed_field
    @property
    def lifecycle_status(self) -> str:
        return self.state

    @computed_field
    @property
    def confidentiality(self) -> bool:
        return self.confidential


class OwnerOption(View):
    label: str
    employee_id: str | None = None
    owner_id: UUID | None = None
    owner_status: Literal["normal", "deleted", "unknown"]


class OwnerOptions(View):
    items: list[OwnerOption]


MemberStatus = Literal["ACTIVE", "DISABLED", "DELETED", "UNKNOWN"]


class Member(View):
    grantee_id: UUID
    employee_id: str
    name: str
    role: UserRole
    status: MemberStatus
    actions: list[Literal["view", "add"]]
    system_managed: bool = False


class MemberOption(View):
    user_id: UUID
    employee_id: str
    name: str
    role: UserRole


class MemberOptions(View):
    items: list[MemberOption]


class Document(View):
    kb_document_id: UUID
    kb_id: UUID
    asset_id: UUID | None = None
    name: str
    file_type: str
    size_bytes: int = Field(ge=0)
    confidential: bool
    overrides: Options | None
    state: str
    rev: int
    creator_display: str | None = None


class Receipt(View):
    batch_id: UUID
    kb_document_id: UUID
