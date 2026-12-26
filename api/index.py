"""Serve Folio as a single Streamlit ASGI app, including its WebSocket routes."""
from pathlib import Path
import re
import secrets

import streamlit as st
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware


class BrowserWorkspace(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        response = await call_next(request)
        if request.method == "GET" and response.headers.get("content-type", "").startswith("text/html"):
            response.headers["Cache-Control"] = "private, no-store"
            if not re.fullmatch("[0-9a-f]{64}", request.cookies.get("__Host-folio", "")):
                response.set_cookie("__Host-folio", secrets.token_hex(32), max_age=30 * 86400,
                                    secure=True, httponly=True, samesite="lax", path="/")
        return response


app = st.App(Path(__file__).resolve().parents[1] / "app.py",
             middleware=[Middleware(BrowserWorkspace)])
