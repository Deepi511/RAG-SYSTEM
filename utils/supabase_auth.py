"""Supabase Auth REST adapter; each request uses its own user's token."""

from urllib.parse import urlparse

import requests
from fastapi import HTTPException

from config import SUPABASE_URL, SUPABASE_PUBLISHABLE_KEY


def auth_request(method, path, *, payload=None, access_token=None, params=None):
    if not SUPABASE_URL or not SUPABASE_PUBLISHABLE_KEY:
        raise HTTPException(503, "Set SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY in the backend .env, then restart the API.")
    parsed = urlparse(SUPABASE_URL)
    if parsed.scheme != "https" and not (parsed.scheme == "http" and parsed.hostname in {"localhost", "127.0.0.1", "::1"}):
        raise HTTPException(503, "SUPABASE_URL must use HTTPS (local Supabase may use HTTP).")
    if SUPABASE_PUBLISHABLE_KEY.startswith("sb_secret_"):
        raise HTTPException(503, "Use a Supabase publishable or anon key for authentication, not a secret key.")
    headers = {"apikey": SUPABASE_PUBLISHABLE_KEY, "Content-Type": "application/json"}
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    try:
        with requests.request(method, f"{SUPABASE_URL}/auth/v1/{path}", headers=headers,
                              json=payload, params=params, timeout=15, allow_redirects=False) as response:
            if response.status_code == 204:
                return {}
            try:
                data = response.json()
            except ValueError:
                raise HTTPException(503, "Supabase returned an unexpected response.") from None
            if not isinstance(data, dict):
                raise HTTPException(503, "Supabase returned an unexpected response.")
            if 200 <= response.status_code < 300:
                return data
            code = data.get("error_code") or data.get("code") or data.get("error")
            # Fixed messages avoid exposing upstream passwords, keys, or tokens.
            if response.status_code == 429:
                raise HTTPException(429, "Too many authentication attempts. Please try again later.",
                                    headers={"Retry-After": response.headers.get("Retry-After", "60")})
            if code in {"email_not_confirmed", "email_not_verified"}:
                raise HTTPException(403, "Confirm your email using the link from Supabase, then log in.")
            if code in {"user_already_exists", "email_exists"}:
                raise HTTPException(409, "An account with this email already exists. Please log in.")
            if code == "weak_password":
                raise HTTPException(422, "Supabase rejected this password. Choose a stronger password.")
            if code in {"invalid_credentials", "invalid_grant"}:
                raise HTTPException(401, "Email or password is incorrect.")
            if path in {"user", "logout"} and response.status_code in {401, 403}:
                raise HTTPException(401, "Your session has expired. Please log in again.")
            if params and params.get("grant_type") == "refresh_token" and response.status_code in {400, 401, 403}:
                raise HTTPException(401, "Your session has expired. Please log in again.")
            if response.status_code >= 500:
                raise HTTPException(503, "Supabase authentication is temporarily unavailable.")
            raise HTTPException(503, "Supabase authentication failed. Check the project URL, API key, and email provider settings.")
    except requests.RequestException:
        raise HTTPException(503, "Cannot reach Supabase authentication. Please try again.") from None
