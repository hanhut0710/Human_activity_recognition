"""
app/ui/api_client.py

Persistent HTTP client (TCP Keep-Alive via requests.Session) for FastAPI endpoints.
Avoids Windows loopback handshake overhead on repeated telemetry polling.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import requests
import streamlit as st

from config.Config import DEMO_CONFIG

API_BASE_URL = os.environ.get(
    "HAR_API_URL", f"http://localhost:{DEMO_CONFIG['fastapi_port']}"
).rstrip("/")


@st.cache_resource
def get_http_session() -> requests.Session:
    session = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=4, pool_maxsize=8)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


@st.cache_data(ttl=15.0)
def fetch_catalog_summary(api_url: str = API_BASE_URL) -> Optional[Dict[str, Any]]:
    try:
        resp = get_http_session().get(f"{api_url}/api/catalog/summary", timeout=2.0)
        return resp.json() if resp.status_code == 200 else None
    except requests.RequestException:
        return None


@st.cache_data(ttl=15.0)
def fetch_trials(
    model_type: str,
    split: str,
    class_name: Optional[str] = None,
    api_url: str = API_BASE_URL,
) -> List[Dict[str, Any]]:
    params: Dict[str, Any] = {"model_type": model_type, "split": split}
    if class_name and class_name != "all":
        params["class_name"] = class_name
    try:
        resp = get_http_session().get(f"{api_url}/api/catalog/trials", params=params, timeout=2.0)
        if resp.status_code == 200:
            return resp.json().get("trials", [])
    except requests.RequestException:
        pass
    return []


def fetch_telemetry(api_url: str = API_BASE_URL) -> Optional[Dict[str, Any]]:
    try:
        resp = get_http_session().get(f"{api_url}/api/stream/telemetry", timeout=1.0)
        return resp.json() if resp.status_code == 200 else None
    except requests.RequestException:
        return None


def post_stream_action(
    action: str,
    payload: Optional[Dict[str, Any]] = None,
    api_url: str = API_BASE_URL,
) -> Tuple[bool, Any]:
    """Call POST /api/stream/{action} (start | stop | reset-alert | clear-logs)."""
    try:
        resp = get_http_session().post(f"{api_url}/api/stream/{action}", json=payload, timeout=5.0)
        if resp.status_code == 200:
            return True, resp.json()
        return False, resp.text
    except requests.RequestException as exc:
        return False, str(exc)


def upload_video_file(
    filename: str,
    file_bytes: bytes,
    api_url: str = API_BASE_URL,
) -> Tuple[bool, Any]:
    try:
        resp = get_http_session().post(
            f"{api_url}/api/media/upload",
            files={"file": (filename, file_bytes)},
            timeout=15.0,
        )
        if resp.status_code == 200:
            return True, resp.json()
        return False, resp.text
    except requests.RequestException as exc:
        return False, str(exc)


@st.cache_data(ttl=60.0)
def fetch_evaluation(api_url: str = API_BASE_URL) -> Optional[Dict[str, Any]]:
    try:
        resp = get_http_session().get(f"{api_url}/api/experiments/evaluation", timeout=3.0)
        return resp.json() if resp.status_code == 200 else None
    except requests.RequestException:
        return None


@st.cache_data(ttl=60.0)
def fetch_training(api_url: str = API_BASE_URL) -> Optional[Dict[str, Any]]:
    try:
        resp = get_http_session().get(f"{api_url}/api/experiments/training", timeout=3.0)
        return resp.json() if resp.status_code == 200 else None
    except requests.RequestException:
        return None


@st.cache_data(ttl=60.0)
def fetch_tuning(api_url: str = API_BASE_URL) -> Optional[Dict[str, Any]]:
    try:
        resp = get_http_session().get(f"{api_url}/api/experiments/tuning", timeout=3.0)
        return resp.json() if resp.status_code == 200 else None
    except requests.RequestException:
        return None


@st.cache_data(ttl=120.0)
def fetch_figure_bytes(figure_name: str, api_url: str = API_BASE_URL) -> Optional[bytes]:
    try:
        resp = get_http_session().get(f"{api_url}/api/experiments/figures/{figure_name}", timeout=5.0)
        return resp.content if resp.status_code == 200 else None
    except requests.RequestException:
        return None
