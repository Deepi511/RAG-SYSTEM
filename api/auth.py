"""Supabase email/password authentication with backend-only cookie tokens."""
from __future__ import annotations

import os
import re
import string
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, SecretStr, field_validator
from utils.supabase_auth import auth_request

ACCESS_COOKIE = "atlas_access_token"
REFRESH_COOKIE = "atlas_refresh_token"
PASSWORD_RULES = "Use 8–128 characters with uppercase and lowercase letters, a number, and a special character; no spaces."
router = APIRouter(prefix="/auth", tags=["Authentication"])


class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: SecretStr = Field(min_length=1, max_length=128)

    @field_validator("email")
    @classmethod
    def valid_email(cls, value):
        value = value.strip().lower()
        local, separator, domain = value.partition("@")
        if (not separator or len(local) > 64 or not local or local.startswith(".")
                or local.endswith(".") or ".." in local
                or not re.fullmatch(r"[A-Za-z0-9.!#$%&'*+/=?^_\x60{|}~-]+", local)
                or len(domain.split(".")) < 2
                or any(not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                       for label in domain.split("."))):
            raise ValueError("Enter a valid email address.")
        return value


def validate_password(password):
    if not (8 <= len(password) <= 128 and re.search(r"[A-Z]", password)
            and re.search(r"[a-z]", password) and re.search(r"[0-9]", password)
            and any(char in string.punctuation for char in password)
            and not any(char.isspace() for char in password)):
        raise HTTPException(422, PASSWORD_RULES)


def check_origin(request: Request):
    if request.method in {"GET", "HEAD", "OPTIONS"}:
        return
    origin = request.headers.get("origin")
    allowed = {str(request.base_url).rstrip("/")}
    allowed.update(value.strip().rstrip("/") for value in os.getenv(
        "AUTH_ALLOWED_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173"
    ).split(",") if value.strip())
    if request.headers.get("sec-fetch-site") == "cross-site" or (origin and origin not in allowed):
        raise HTTPException(403, "Request origin is not allowed.")


def public_user(user):
    if not isinstance(user, dict) or not user.get("id") or not user.get("email"):
        raise HTTPException(503, "Supabase returned an incomplete user. Please try again.")
    return {"id": user["id"], "email": user["email"]}


def cookie_options():
    return {"httponly": True, "secure": os.getenv("AUTH_COOKIE_SECURE", "false").lower() == "true",
            "samesite": "strict", "path": "/"}


def clear_cookies(response):
    for name in (ACCESS_COOKIE, REFRESH_COOKIE, "atlas_session"):
        response.delete_cookie(name, **cookie_options())
    response.headers["Cache-Control"] = "no-store"


def start_session(response, data):
    user = public_user(data.get("user"))
    access, refresh = data.get("access_token"), data.get("refresh_token")
    if not isinstance(access, str) or not access or not isinstance(refresh, str) or not refresh:
        raise HTTPException(503, "Supabase did not return a login session. Please log in again.")
    try:
        expires = int(data.get("expires_in", 3600))
    except (TypeError, ValueError):
        raise HTTPException(503, "Supabase returned an invalid session expiry.") from None
    if expires <= 0:
        raise HTTPException(503, "Supabase returned an expired session.")
    response.set_cookie(ACCESS_COOKIE, access, max_age=expires, **cookie_options())
    response.set_cookie(REFRESH_COOKIE, refresh, max_age=30 * 24 * 60 * 60, **cookie_options())
    response.delete_cookie("atlas_session", **cookie_options())
    response.headers["Cache-Control"] = "no-store"
    return {"user": user}


def resolve_session(request, response):
    access, refresh = request.cookies.get(ACCESS_COOKIE), request.cookies.get(REFRESH_COOKIE)
    if access and len(access) <= 4096:
        try:
            return public_user(auth_request("GET", "user", access_token=access)), access
        except HTTPException as exc:
            if exc.status_code != 401:
                raise
    if refresh and len(refresh) <= 4096:
        data = auth_request("POST", "token", payload={"refresh_token": refresh},
                            params={"grant_type": "refresh_token"})
        if not data.get("access_token"):
            raise HTTPException(503, "Supabase did not return a login session.")
        # Verify identity with the Auth server, never from a decoded JWT alone.
        user = public_user(auth_request("GET", "user", access_token=data["access_token"]))
        if public_user(data.get("user")) != user:
            raise HTTPException(503, "Supabase returned an inconsistent session.")
        start_session(response, data)
        return user, data["access_token"]
    raise HTTPException(401, "Please log in to continue.")


def require_user(request: Request, response: Response):
    check_origin(request)
    user, access = resolve_session(request, response)
    request.state.supabase_access_token = access
    response.headers["Cache-Control"] = "no-store"
    return user


@router.post("/register", status_code=201, dependencies=[Depends(check_origin)])
def register(payload: Credentials, response: Response):
    password = payload.password.get_secret_value()
    validate_password(password)
    data = auth_request("POST", "signup", payload={"email": payload.email, "password": password})
    if data.get("access_token"):
        return start_session(response, data)
    clear_cookies(response)
    return {"user": None, "confirmation_required": True,
            "message": "Check your inbox for a confirmation link. Confirm your email, then log in."}


@router.post("/login", dependencies=[Depends(check_origin)])
def login(payload: Credentials, response: Response):
    data = auth_request("POST", "token", payload={"email": payload.email,
                        "password": payload.password.get_secret_value()}, params={"grant_type": "password"})
    return start_session(response, data)


@router.get("/me")
def me(response: Response, user=Depends(require_user)):
    response.headers["Cache-Control"] = "no-store"
    return {"user": user}


@router.post("/logout", dependencies=[Depends(check_origin)])
def logout(request: Request, response: Response):
    if request.cookies.get(ACCESS_COOKIE) or request.cookies.get(REFRESH_COOKIE):
        try:
            _, access = resolve_session(request, response)
            auth_request("POST", "logout", access_token=access, params={"scope": "local"})
        except HTTPException as exc:
            if exc.status_code != 401:
                raise
    clear_cookies(response)
    return {"message": "Logged out."}
