"""Windows entry point. Launch relative to the Studio folder without a server."""
import ctypes
import sys
import os
from pathlib import Path
from localdata import DATA
sys.dont_write_bytecode=True

def start():
    if sys.platform=="win32":
        ctypes.windll.user32.SetProcessDPIAware()
    import studio
    from studio import Studio,tk
    window=tk.Tk()
    if sys.argv[1:] in (["--check"],["--check-gpu"]):
        window.withdraw()
        from diagnostic import check
        check(studio,window,sys.argv[1]=="--check-gpu")
        return
    Studio(window)
    window.mainloop()

if __name__=="__main__":
    try:
        start()
    except Exception as exc:
        import traceback
        try:
            DATA.mkdir(parents=True,exist_ok=True)
            (DATA/"startup-error.log").write_text(traceback.format_exc(),encoding="utf-8")
        except OSError:pass
        if len(sys.argv)>1:sys.exit(1)
        ctypes.windll.user32.MessageBoxW(None,"Voice Studio could not start.\n\n"+str(exc),
                                         "Mercenary Voice Studio",0x10)
        sys.exit(1)
