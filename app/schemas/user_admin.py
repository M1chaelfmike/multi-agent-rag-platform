"""Strict user-management contracts. Secrets are never echoed in validation errors."""
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StrictBool,
    field_validator,
    model_validator,
)

Role = Literal["USER", "ADMIN"]
AccountStatus = Literal["ACTIVE", "DISABLED", "DELETED"]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


def _name(value: str):
    if not value or len(value) > 120 or any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Invalid name")
    return value


def _password(value: SecretStr):
    raw = value.get_secret_value()
    if not 12 <= len(raw) <= 256 or not raw.strip():
        raise ValueError("Invalid password")
    return value


class CreateUser(Input):
    employee_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,80}$")
    name: str
    role: Role
    password: SecretStr
    password_confirm: SecretStr

    @field_validator("name")
    @classmethod
    def valid_name(cls, value: str):
        return _name(value)

    @field_validator("password", "password_confirm")
    @classmethod
    def valid_password(cls, value: SecretStr):
        return _password(value)

    @model_validator(mode="after")
    def matching_passwords(self):
        if self.password != self.password_confirm:
            raise ValueError("Passwords do not match")
        return self


class UpdateUser(Input):
    name: str | None = None
    role: Role | None = None

    @field_validator("name")
    @classmethod
    def valid_name(cls, value: str | None):
        return value if value is None else _name(value)

    @model_validator(mode="after")
    def require_change(self):
        if self.name is None and self.role is None:
            raise ValueError("At least one field is required")
        return self


class ConfidentialPermissionChange(Input):
    expected_can_view_confidential: StrictBool


class ConfidentialPermissionView(BaseModel):
    user_id: UUID
    can_view_confidential: bool


class UpdateStatus(Input):
    status: Literal["ACTIVE", "DISABLED"]


class ResetPassword(Input):
    new_password: SecretStr
    new_password_confirm: SecretStr

    @field_validator("new_password", "new_password_confirm")
    @classmethod
    def valid_password(cls, value: SecretStr):
        return _password(value)

    @model_validator(mode="after")
    def matching_passwords(self):
        if self.new_password != self.new_password_confirm:
            raise ValueError("Passwords do not match")
        return self


class ChangePassword(Input):
    current_password: SecretStr
    new_password: SecretStr
    new_password_confirm: SecretStr

    @field_validator("new_password", "new_password_confirm")
    @classmethod
    def valid_new_password(cls, value: SecretStr):
        return _password(value)

    @field_validator("current_password")
    @classmethod
    def current_not_empty(cls, value: SecretStr):
        if not 1 <= len(value.get_secret_value()) <= 256:
            raise ValueError("Invalid current password")
        return value

    @model_validator(mode="after")
    def matching_passwords(self):
        if self.new_password != self.new_password_confirm:
            raise ValueError("Passwords do not match")
        return self


class UserView(BaseModel):
    user_id: UUID
    employee_id: str
    name: str
    role: Literal["USER", "ADMIN", "SUPER_ADMIN"]
    status: AccountStatus
    can_view_confidential: bool
    created_at: datetime
    updated_at: datetime
    last_login_at: datetime | None = None


class UserPage(BaseModel):
    items: list[UserView]
    total: int
    offset: int
    limit: int


class SessionView(BaseModel):
    principal_id: UUID
    employee_id: str
    name: str
    role: Literal["USER", "ADMIN", "SUPER_ADMIN"]
    can_view_confidential: bool
    password_change_required: bool = False
