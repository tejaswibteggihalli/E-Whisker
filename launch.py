"""Start or restore the one live dashboard from any working directory."""
import ctypes
from ctypes import wintypes
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).parent.resolve()
DATA=ROOT/"data_idle_candidate_02"
TITLE="E-Whisker | Live Signal Lab"


def main():
    if "--check" in sys.argv:
        import dashboard
        from core import load_latest
        bundle=load_latest(DATA)
        if bundle is None:
            raise RuntimeError("No saved model in the current dataset")
        print("Ready: Python dependencies, dashboard and frozen model load successfully.")
        return 0
    user32=ctypes.WinDLL("user32",use_last_error=True)
    user32.FindWindowW.argtypes=[wintypes.LPCWSTR,wintypes.LPCWSTR]
    user32.FindWindowW.restype=wintypes.HWND
    user32.ShowWindow.argtypes=[wintypes.HWND,ctypes.c_int]
    user32.SetForegroundWindow.argtypes=[wintypes.HWND]
    window=user32.FindWindowW(None,TITLE)
    if window:
        user32.ShowWindow(window,9)
        user32.SetForegroundWindow(window)
        print("E-Whisker is already open; brought its window forward.")
        return 0
    kernel32=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel32.CreateMutexW.argtypes=[ctypes.c_void_p,wintypes.BOOL,wintypes.LPCWSTR]
    kernel32.CreateMutexW.restype=wintypes.HANDLE
    kernel32.CloseHandle.argtypes=[wintypes.HANDLE]
    kernel32.ReleaseMutex.argtypes=[wintypes.HANDLE]
    mutex=kernel32.CreateMutexW(None,True,"Local\\EWhiskerLiveSignalLab")
    if not mutex:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error()==183:
        kernel32.CloseHandle(mutex)
        print("E-Whisker is starting. Please wait for its window.")
        return 0
    try:
        return subprocess.run([sys.executable,str(ROOT/"dashboard.py"),"--data",str(DATA),"--port","COM3"],cwd=ROOT).returncode
    finally:
        kernel32.ReleaseMutex(mutex)
        kernel32.CloseHandle(mutex)


if __name__=="__main__":
    raise SystemExit(main())
