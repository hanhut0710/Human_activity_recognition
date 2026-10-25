#!/usr/bin/env python3
"""
Auto-retry wrapper for cameraDownloader_pydrive.py.

Purpose:
  - Runs the main downloader script in a subprocess.
  - When the main script exits non-zero (crash, network error, Ctrl+C, etc.),
    the wrapper:
      1. Parses the last "download_start" entry in debug-46dfb3.log to find
         the (sub, act, trl, cam) that was in progress.
      2. Edits cameraDownloader_pydrive.py to update the hard-coded
         n_sub / n_act in cameraDownload() so the next run resumes from
         that point.
      3. Optionally deletes credentials.json (to force a fresh interactive
         re-auth, since PyDrive's refresh_token handling is unreliable).
      4. Waits 30 seconds, then re-runs the main script.
  - Loop is unlimited; the user can press Ctrl+C in the wrapper terminal
    to stop the whole chain.

Why this exists:
  The user wants to leave the machine unattended for an extended period.
  The main script occasionally crashes due to network/Google auth issues.
  This wrapper automates recovery so the user does not have to be present.

  Important (Oct 2026): The user's client_secrets.json is a "Web"
  application, so CommandLineAuth (oob redirect) does NOT work -- Google
  rejects it. LocalWebserverAuth is the only browser-based option, and
  it only works on the FIRST auth (when credentials.json does not exist).
  Subsequent runs use Refresh() with the existing refresh_token, which
  does NOT require browser interaction.
  Therefore the wrapper:
    - Does NOT delete credentials.json (that would force a re-auth which
      is not unattended-friendly in this setup).
    - Trusts the main script's own Refresh() logic to handle expired
      access tokens.

Usage:
  python run_with_retry.py
"""

import json
import os
import re
import subprocess
import sys
import time

WORKDIR = os.path.dirname(os.path.abspath(__file__))
MAIN_SCRIPT = os.path.join(WORKDIR, "cameraDownloader_pydrive.py")
LOG_FILE = os.path.join(WORKDIR, "debug-46dfb3.log")
CREDENTIALS_FILE = os.path.join(WORKDIR, "credentials.json")
MAIN_SCRIPT_REL = "cameraDownloader_pydrive.py"

# How long to wait between retry attempts (seconds).
RETRY_DELAY = 30

# Regex used to extract the (sub, act, trl, cam) tuple from a
# "download_start" log line. Example payload:
#   "data": {"sub": 8, "act": 5, "trl": 1, "cam": 1, "f_name": "..."}
DOWNLOAD_START_RE = re.compile(
    r'"event"\s*:\s*"download_start"\s*,'  # not strictly used; we rely on message
    r'.*"sub"\s*:\s*(\d+)\s*,\s*'
    r'"act"\s*:\s*(\d+)\s*,\s*'
    r'"trl"\s*:\s*(\d+)\s*,\s*'
    r'"cam"\s*:\s*(\d+)',
    re.DOTALL,
)

# Fallback pattern: match by message key + data block containing the
# subject/activity numbers, without requiring an explicit "event" key.
DOWNLOAD_START_FALLBACK_RE = re.compile(
    r'"message"\s*:\s*"download_start"\s*,\s*'
    r'"data"\s*:\s*\{[^}]*?"sub"\s*:\s*(\d+)\s*,\s*'
    r'"act"\s*:\s*(\d+)\s*,\s*'
    r'"trl"\s*:\s*(\d+)\s*,\s*'
    r'"cam"\s*:\s*(\d+)',
    re.DOTALL,
)


def read_last_download_start():
    """Return (sub, act, trl, cam) from the most recent download_start log entry,
    or None if no such entry exists."""
    if not os.path.exists(LOG_FILE):
        return None
    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except OSError:
        return None
    # Iterate in reverse to find the latest download_start.
    for line in reversed(lines):
        m = DOWNLOAD_START_FALLBACK_RE.search(line)
        if m:
            return tuple(int(x) for x in m.groups())
    return None


def update_hardcoded_range(sub, act):
    """Edit cameraDownloader_pydrive.py to set:
        n_sub = [sub, 17]
        n_act = [act, 11]
    in the cameraDownload() function signature.
    """
    if not os.path.exists(MAIN_SCRIPT):
        print("[wrapper] ERROR: cannot find main script at " + MAIN_SCRIPT)
        return False
    with open(MAIN_SCRIPT, "r", encoding="utf-8") as f:
        src = f.read()
    new_sub = "n_sub=[" + str(sub) + ", 17]"
    new_act = "n_act=[" + str(act) + ", 11]"
    new_src, n_sub_replaced = re.subn(
        r"n_sub\s*=\s*\[\s*\d+\s*,\s*\d+\s*\]",
        new_sub,
        src,
        count=1,
    )
    new_src, n_act_replaced = re.subn(
        r"n_act\s*=\s*\[\s*\d+\s*,\s*\d+\s*\]",
        new_act,
        new_src,
        count=1,
    )
    if n_sub_replaced != 1 or n_act_replaced != 1:
        print(
            "[wrapper] ERROR: failed to update hardcoded range "
            "(n_sub replaced " + str(n_sub_replaced) +
            " times, n_act replaced " + str(n_act_replaced) + " times)"
        )
        return False
    with open(MAIN_SCRIPT, "w", encoding="utf-8") as f:
        f.write(new_src)
    print(
        "[wrapper] Hardcoded range updated: n_sub=" + new_sub +
        ", n_act=" + new_act
    )
    return True


def delete_credentials():
    """No-op: we keep credentials.json so the main script can Refresh()
    using the existing refresh_token without browser interaction.
    Deleting it would force a re-auth (only possible via LocalWebserverAuth
    the first time, or CommandLineAuth which is rejected for Web clients).
    See the module docstring for details.
    """
    print(
        "[wrapper] Keeping credentials.json (no re-auth forced). "
        "Main script's Refresh() will handle token refresh."
    )


def run_once():
    """Run the main downloader script. Returns its exit code."""
    print("[wrapper] launching: python " + MAIN_SCRIPT_REL)
    try:
        proc = subprocess.Popen(
            [sys.executable, MAIN_SCRIPT_REL],
            cwd=WORKDIR,
        )
        return proc.wait()
    except KeyboardInterrupt:
        print("[wrapper] KeyboardInterrupt received; terminating child.")
        try:
            proc.terminate()
        except Exception:
            pass
        return 130  # Standard exit code for SIGINT
    except Exception as e:
        print("[wrapper] ERROR spawning child: " + str(e))
        return 1


def main():
    print("[wrapper] run_with_retry.py started. Press Ctrl+C to stop.")
    attempt = 0
    while True:
        attempt += 1
        print("[wrapper] === attempt #" + str(attempt) + " ===")
        exit_code = run_once()
        print("[wrapper] main script exited with code " + str(exit_code))
        if exit_code == 0:
            print("[wrapper] main script finished successfully. Exiting.")
            return
        # Crash / non-zero exit: try to resume.
        last = read_last_download_start()
        if last is None:
            print(
                "[wrapper] No download_start entry found in log. "
                "Cannot determine resume point. Will retry from the current "
                "hardcoded n_sub/n_act after " + str(RETRY_DELAY) + "s."
            )
        else:
            sub, act, trl, cam = last
            print(
                "[wrapper] Last download_start: sub=" + str(sub) +
                " act=" + str(act) + " trl=" + str(trl) +
                " cam=" + str(cam)
            )
            ok = update_hardcoded_range(sub, act)
            if not ok:
                print(
                    "[wrapper] Could not update hardcoded range; "
                    "will still retry without it."
                )
        delete_credentials()
        print(
            "[wrapper] Sleeping " + str(RETRY_DELAY) +
            "s before next attempt..."
        )
        try:
            time.sleep(RETRY_DELAY)
        except KeyboardInterrupt:
            print("[wrapper] KeyboardInterrupt during sleep; exiting.")
            return


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("[wrapper] Stopped by user.")
        sys.exit(0)
