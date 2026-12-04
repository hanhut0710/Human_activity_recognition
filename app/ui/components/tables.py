"""
app/ui/components/tables.py

Reusable DataFrame table renderer with safe HTML fallback when pyarrow
conflicts with NumPy 1.26.x.
"""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st


@st.cache_resource
def _can_use_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except Exception:
        return False


def render_table(df: pd.DataFrame, height: Optional[int] = None) -> None:
    if _can_use_pyarrow():
        kwargs: Dict[str, Any] = {"width": "stretch", "hide_index": True}
        if height is not None:
            kwargs["height"] = height
        try:
            st.dataframe(df, **kwargs)
            return
        except TypeError:
            kwargs.pop("width", None)
            kwargs["use_container_width"] = True
            st.dataframe(df, **kwargs)
            return

    headers_html = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    rows_html: List[str] = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            val = row[col]
            if isinstance(val, float) and not pd.isna(val):
                cell_str = f"{val:.4g}" if abs(val) < 1e-2 else f"{val:.4f}".rstrip("0").rstrip(".")
            elif pd.isna(val):
                cell_str = ""
            else:
                cell_str = str(val)
            cells.append(f"<td>{html.escape(cell_str)}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    max_h_style = f"max-height: {int(height)}px;" if height is not None else ""
    table_html = (
        f'<div class="har-table-wrap" style="{max_h_style}">'
        f'<table class="har-table"><thead><tr>{headers_html}</tr></thead>'
        f'<tbody>{"".join(rows_html)}</tbody></table></div>'
    )
    st.markdown(table_html, unsafe_allow_html=True)
