from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class RegisterRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=3, max_length=32)
    display_name: str = Field(min_length=2, max_length=80)
    password: str = Field(min_length=12, max_length=128)


class LoginRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=1, max_length=128)


class UserResponse(BaseModel):

    id: int
    username: str
    display_name: str
    role: Literal["USER", "ADMIN"]
    is_active: bool
    created_at: str


class LoginResponse(BaseModel):

    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserResponse
