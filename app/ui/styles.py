"""
app/ui/styles.py

Custom CSS styling for the HAR & Fall Detection Streamlit dashboard.
"""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @keyframes pulse-red {
            0%   { background-color: #b91c1c; box-shadow: 0 0 8px rgba(239, 68, 68, 0.7); }
            50%  { background-color: #ef4444; box-shadow: 0 0 24px rgba(239, 68, 68, 1.0); }
            100% { background-color: #b91c1c; box-shadow: 0 0 8px rgba(239, 68, 68, 0.7); }
        }
        .fall-alert-banner {
            animation: pulse-red 0.75s infinite;
            color: #ffffff;
            padding: 14px 18px;
            border-radius: 10px;
            border: 2px solid #fecaca;
            font-size: 1.12rem;
            font-weight: 700;
            text-align: center;
            margin-bottom: 10px;
            letter-spacing: 0.3px;
        }
        .safe-status-banner {
            background-color: #0f291e;
            color: #86efac;
            padding: 12px 18px;
            border-radius: 10px;
            border: 1px solid #166534;
            font-size: 1.0rem;
            font-weight: 600;
            text-align: center;
            margin-bottom: 10px;
        }
        .idle-status-banner {
            background-color: #1e293b;
            color: #cbd5e1;
            padding: 12px 18px;
            border-radius: 10px;
            border: 1px solid #334155;
            font-size: 1.0rem;
            font-weight: 600;
            text-align: center;
            margin-bottom: 10px;
        }
        .video-frame-wrapper {
            border-radius: 10px;
            overflow: hidden;
            border: 1px solid #334155;
            background-color: #0f172a;
        }
        .benchmark-card {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 10px 12px;
            font-size: 0.85rem;
            line-height: 1.5;
            margin-bottom: 8px;
        }
        .har-table-wrap {
            width: 100%;
            overflow-x: auto;
            overflow-y: auto;
            border: 1px solid #334155;
            border-radius: 8px;
            background-color: #0f172a;
            margin-bottom: 12px;
        }
        .har-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 0.84rem;
            color: #e2e8f0;
        }
        .har-table th {
            position: sticky;
            top: 0;
            background-color: #1e293b;
            color: #f8fafc;
            text-align: left;
            padding: 8px 10px;
            border-bottom: 1px solid #334155;
            white-space: nowrap;
        }
        .har-table td {
            padding: 7px 10px;
            border-bottom: 1px solid rgba(51, 65, 85, 0.55);
            white-space: nowrap;
        }
        .har-table tr:nth-child(even) td {
            background-color: rgba(30, 41, 59, 0.35);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
