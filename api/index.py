"""Serve Folio as a single Streamlit ASGI app, including its WebSocket routes."""
from pathlib import Path

import streamlit as st


app = st.App(Path(__file__).resolve().parents[1] / "app.py")
