# -*- coding: utf-8 -*-
"""
Created on Thu Aug 22 18:39:11 2019
@author: José Pablo
"""

#Requires
#pip install PyDrive
#Having the pDrive_functions.py file nearby

from pydrive.auth import GoogleAuth
from pydrive.drive import GoogleDrive
import os

# #region agent log
import json as _AGENT_JSON
import time as _AGENT_TIME
_AGENT_LOG_PATH = "debug-46dfb3.log"
_AGENT_SESSION = "46dfb3"

def _agent_log(location, message, data, hypothesis_id, run_id):
    """Write a single log line and FLUSH to disk immediately so that
    Ctrl+C cannot destroy the evidence."""
    try:
        _entry = {
            "sessionId": _AGENT_SESSION,
            "id": "log_" + str(int(_AGENT_TIME.time()*1000)),
            "timestamp": int(_AGENT_TIME.time()*1000),
            "location": location,
            "message": message,
            "data": data,
            "runId": run_id,
            "hypothesisId": hypothesis_id,
        }
        # 'a' = append, buffering=1 = line-buffered, then flush + close
        with open(_AGENT_LOG_PATH, "a", encoding="utf-8") as _f:
            _f.write(_AGENT_JSON.dumps(_entry) + "\n")
            _f.flush()
            try:
                os.fsync(_f.fileno())
            except Exception:
                pass
    except Exception as _le:
        try:
            print("AGENT_LOG_ERROR: " + str(_le))
        except Exception:
            pass
# #endregion


"""
*******************************************************************************
Functions
*******************************************************************************
"""

def createFolder(directory):
    try:
        if not os.path.exists(directory):
            os.makedirs(directory)
    except OSError:
        print ('An error ocurred while creating direcory: "' +  directory +'"')


#A function that gets a document's (or folder's) drive id
#f_name : file name, p_id : parent id, drive : drive object being used
def fileFinder(f_name, p_id, drive):
    f_id = ''
    file_list = drive.ListFile({'q': "'" + p_id +"' in parents and trashed=false"}).GetList()
    for file in file_list:
        if file['title'] == f_name:
            f_id = file['id']
            break
    return f_id
#end of fileFinder

#A function that Downloads files from Google Drive
#f_name : file name, f_id : file id, path : directory in which to save the file, drive : the drive object being used
def fileDownloader(f_name, f_id, path, drive):
    file_d = drive.CreateFile({'id': f_id})
    file_d.GetContentFile(path + f_name)    
#end of fileDownloader

def force_ipv4():
    import socket

    original_getaddrinfo = socket.getaddrinfo

    def ipv4_only_getaddrinfo(
        host, port, family=0, type=0, proto=0, flags=0
    ):
        return original_getaddrinfo(
            host,
            port,
            socket.AF_INET,
            type,
            proto,
            flags
        )

    socket.getaddrinfo = ipv4_only_getaddrinfo

#A function to connect with Google Drive
def connect():
    force_ipv4()

    gauth = GoogleAuth()

    if os.path.exists("credentials.json"):
        gauth.LoadCredentialsFile("credentials.json")

    # #region agent log
    _dbg_has_refresh = bool(getattr(gauth.credentials, "refresh_token", None)) if gauth.credentials is not None else False
    _dbg_loaded = gauth.credentials is not None
    _agent_log(
        location="cameraDownloader_pydrive.py:connect:72",
        message="auth state before authorize",
        data={
            "credentials_loaded": _dbg_loaded,
            "refresh_token_present": _dbg_has_refresh,
            "access_token_expired": bool(getattr(gauth, "access_token_expired", None)),
        },
        hypothesis_id="A",
        run_id="fix4",
    )
    # #endregion

    # FIX (A): If loaded credentials lack refresh_token, force a fresh
    # interactive auth so Google issues a new refresh_token. PyDrive
    # only triggers LocalWebserverAuth() when credentials is None.
    if gauth.credentials is not None and not _dbg_has_refresh:
        print('No refresh_token in credentials.json - forcing re-authentication to obtain one.')
        try:
            os.remove("credentials.json")
        except OSError:
            pass
        gauth.credentials = None

    # FIX (N): Back up the existing refresh_token (if any) BEFORE Refresh()
    # so we can restore it after Google strips it from the new token response.
    # PyDrive overwrites the file with new credentials that omit refresh_token
    # on subsequent Refresh() calls. See PyDrive issue #64.
    _backup_refresh = None
    if gauth.credentials is not None:
        _backup_refresh = getattr(gauth.credentials, "refresh_token", None)
    if not _backup_refresh and _dbg_loaded:
        try:
            with open("credentials.json", "r", encoding="utf-8") as _fprev:
                import json as _jprev
                _prev = _jprev.load(_fprev)
                _backup_refresh = _prev.get("refresh_token") or None
        except Exception:
            pass

    def _do_auth(_gauth):
        # Use LocalWebserverAuth (only valid for Web/Desktop client types).
        # CommandLineAuth requires the "Desktop app" client type and is
        # rejected for Web clients (urn:ietf:wg:oauth:2.0:oob not allowed).
        _gauth.LocalWebserverAuth()
        return ("LocalWebserverAuth", None)

    if gauth.credentials is None:
        _auth_method, _ = _do_auth(gauth)
        print('Authentication via ' + _auth_method + ' completed.')
    elif gauth.access_token_expired:
        try:
            gauth.Refresh()
        except Exception as _re:
            print('Refresh failed: ' + str(_re) + ' - re-authenticating.')
            gauth.credentials = None
            _do_auth(gauth)
    else:
        gauth.Authorize()

    # FIX (N): Restore the refresh_token if Refresh() stripped it.
    if gauth.credentials is not None:
        _cur_refresh = getattr(gauth.credentials, "refresh_token", None)
        if not _cur_refresh and _backup_refresh:
            gauth.credentials.refresh_token = _backup_refresh
            print('Restored missing refresh_token from previous credentials.json.')

    gauth.SaveCredentialsFile("credentials.json")

    # #region agent log
    _final_refresh_present = bool(getattr(gauth.credentials, "refresh_token", None)) if gauth.credentials is not None else False
    _agent_log(
        location="cameraDownloader_pydrive.py:connect:after_save",
        message="after SaveCredentialsFile",
        data={
            "final_refresh_token_present": _final_refresh_present,
            "had_backup_refresh": bool(_backup_refresh),
            "restored_from_backup": (not _cur_refresh if gauth.credentials is not None else False) and bool(_backup_refresh),
        },
        hypothesis_id="N",
        run_id="fix5",
    )
    # #endregion

    drive = GoogleDrive(gauth)

    return gauth, drive

def refresh_gauth(gauth, drive):
    flg = False
    try:
        if gauth.credentials is None:
            gauth.LocalWebserverAuth()
        elif gauth.access_token_expired:
            gauth.Refresh()
        else:
            gauth.Authorize()

        gauth.SaveCredentialsFile("credentials.json")
        drive = GoogleDrive(gauth)

    except Exception as e:
        print('An error ocurred: ' + str(e))
        flg = True

    return gauth, drive, flg

#A function that handles downloads
def download(path, f_name, p_id, gauth, drive):
    gauth, drive, v_flg = refresh_gauth(gauth, drive)

    if v_flg:
        return gauth, drive, True

    f_id = fileFinder(f_name, p_id, drive)

    gauth, drive, v_flg = refresh_gauth(gauth, drive)

    if v_flg:
        return gauth, drive, True

    print('--------Downloading:' + f_name)
    # FIX (Q): skip download if the file already exists on disk and has
    # nonzero size. This avoids wasting bandwidth re-downloading files
    # that completed in a previous run. (Used to silently overwrite.)
    full_zip_path = os.path.join(path, f_name)
    if os.path.exists(full_zip_path) and os.path.getsize(full_zip_path) > 0:
        print('----------File already exists locally, skipping download.')
        return gauth, drive, False
    fileDownloader(f_name, f_id, path, drive)
    print('----------Download complete')

    return gauth, drive, False


def cameraDownload(gral = '',
                    n_sub=[16, 17],
                    n_act=[9, 11],
                    n_trl=[1, 3],
                    n_cam=[1, 2],):
    try:
        gauth, drive = connect()
    except Exception as _ce:
        _agent_log(
            location="cameraDownloader_pydrive.py:cameraDownload:175",
            message="connect() raised exception",
            data={"error_type": type(_ce).__name__, "error": str(_ce)},
            hypothesis_id="J",
            run_id="fix4",
        )
        print('FATAL: connect() failed: ' + str(_ce))
        return
    # #region agent log
    _agent_log(
        location="cameraDownloader_pydrive.py:cameraDownload:191",
        message="connect() returned successfully",
        data={
            "n_sub": n_sub,
            "n_act": n_act,
            "n_trl": n_trl,
            "n_cam": n_cam,
        },
        hypothesis_id="I",
        run_id="fix4",
    )
    # #endregion
    v_flg = False
    #parent folder´s id
    p_id = '1AItqj3Ue-iv7NSdR7Qta1Ez4spRjCo58'
    for i in range(n_sub[0],n_sub[1] + 1):
        sub = 'Subject' + str(i)
        print('--'+sub)
        # #region agent log
        if i == n_sub[0]:
            _act_dbg = (n_act[0], n_act[1])
        else:
            _act_dbg = (1, 11)
        _agent_log(
            location="cameraDownloader_pydrive.py:cameraDownload:loop_subject",
            message="subject loop start",
            data={
                "subject": i,
                "activity_range_for_this_subject": list(range(_act_dbg[0], _act_dbg[1] + 1)),
                "trial_range": list(range(n_trl[0], n_trl[1] + 1)),
                "camera_range": list(range(n_cam[0], n_cam[1] + 1)),
            },
            hypothesis_id="C",
            run_id="fix4",
        )
        # #endregion
        gauth, drive, v_flg = refresh_gauth(gauth,drive)
        if v_flg:
            break
        s_id = fileFinder(sub,p_id,drive)
        if s_id == '':
            print('The folder "' + sub +'" could not be found!')
            v_flg = True
            break
        # FIX (C): first subject uses the (possibly partial) n_act range to
        # resume from where a previous run stopped; subsequent subjects scan
        # the full activity range [1, 11].
        if i == n_sub[0]:
            act_range = (n_act[0], n_act[1])
        else:
            act_range = (1, 11)
        for j in range(act_range[0], act_range[1] + 1):
            act = 'Activity' + str(j)
            print('S'+str(i)+'--'+act)
            gauth, drive, v_flg = refresh_gauth(gauth,drive)
            if v_flg:
                break
            a_id = fileFinder(act,s_id,drive)
            for k in range(n_trl[0],n_trl[1] + 1):
                if v_flg:
                    break
                trl = 'Trial' + str(k)
                print('S'+str(i)+'-A'+str(j)+'--'+trl)
                path = gral + sub + '/' + act + '/' + trl + '/'
                createFolder(path)
                gauth, drive, v_flg = refresh_gauth(gauth,drive)
                t_id = fileFinder(trl,a_id,drive)
                for l in range(n_cam[0],n_cam[1] + 1):
                    if v_flg:
                        break
                    cam = 'Camera' + str(l)
                    f_name = sub+act+trl+cam+'.zip'
                    # #region agent log
                    _agent_log(
                        location="cameraDownloader_pydrive.py:cameraDownload:download_start",
                        message="download_start",
                        data={
                            "sub": i,
                            "act": j,
                            "trl": k,
                            "cam": l,
                            "f_name": f_name,
                        },
                        hypothesis_id="P",
                        run_id="fix6",
                    )
                    # #endregion
                    gauth, drive, v_flg = download(path,f_name,t_id,gauth, drive)
    if v_flg:
        print('An error ocurred while connecting to Google Drive')

"""
*******************************************************************************
End of functions
*******************************************************************************
"""

def main():
    # #region agent log
    _agent_log(
        location="cameraDownloader_pydrive.py:main:248",
        message="main() entered",
        data={"cwd_marker": "main_called"},
        hypothesis_id="I",
        run_id="fix4",
    )
    # #endregion
    parent_dir = 'HAR_UP_images/'
    cameraDownload(parent_dir)
    
if __name__=="__main__":
    main()