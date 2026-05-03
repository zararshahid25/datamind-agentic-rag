"""
start_all.py
============
One command to launch the entire DataMind Platform.

Usage (from backend/ directory):
    python start_all.py

Starts three independent backends:
    Real Estate USA      →  http://localhost:8000
    Pakistan E-Commerce  →  http://localhost:8001
    arXiv Research       →  http://localhost:8002

Then open:  frontend/index.html  in your browser.
Press Ctrl+C once to stop everything cleanly.
"""

import subprocess, sys, os, time, threading, signal

BACKENDS = [
    ("config/realestate.yaml", "Real Estate  ", 8000, "94;1"),
    ("config/ecommerce.yaml",  "E-Commerce   ", 8001, "92;1"),
    ("config/arxiv.yaml",      "arXiv Papers ", 8002, "95;1"),
]

_procs   = []
_stopped = threading.Event()

def _stream(proc, label, color):
    prefix = f"\033[{color}m[{label}]\033[0m"
    for raw in iter(proc.stdout.readline, b""):
        line = raw.decode("utf-8", errors="replace").rstrip()
        if line and not line.startswith("Loading weights"):
            print(f"{prefix} {line}", flush=True)

def _stop(sig=None, frame=None):
    print("\n\n  \033[33mStopping DataMind Platform...\033[0m")
    _stopped.set()
    for p, name in _procs:
        try: p.terminate(); print(f"  \033[90m✓ {name.strip()} stopped\033[0m")
        except: pass
    print("  \033[32mAll backends stopped.\033[0m\n")
    sys.exit(0)

signal.signal(signal.SIGINT,  _stop)
signal.signal(signal.SIGTERM, _stop)

def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    print("\n\033[1m" + "═"*56 + "\033[0m")
    print("\033[1m   DataMind — Starting All Backends\033[0m")
    print("\033[1m" + "═"*56 + "\033[0m\n")

    for config, name, port, color in BACKENDS:
        if not os.path.exists(config):
            print(f"  \033[31m✗  Missing: {config}\033[0m"); continue
        try:
            p = subprocess.Popen(
                [sys.executable, "main.py", "--config", config],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1
            )
            _procs.append((p, name))
            threading.Thread(target=_stream, args=(p, name, color), daemon=True).start()
            print(f"  \033[{color}m✓\033[0m  {name}  →  http://localhost:{port}")
            time.sleep(2)
        except Exception as e:
            print(f"  \033[31m✗  {name}: {e}\033[0m")

    if not _procs:
        print("\n  \033[31mNo backends started.\033[0m\n"); sys.exit(1)

    print(f"\n  \033[1m{len(_procs)}/{len(BACKENDS)} backends running\033[0m")
    print("  Open  \033[1mfrontend/index.html\033[0m  in your browser")
    print("  Press \033[33mCtrl+C\033[0m to stop all\n" + "─"*56 + "\n")

    while not _stopped.is_set():
        for p, name in list(_procs):
            if p.poll() is not None:
                print(f"  \033[31m⚠  {name.strip()} exited unexpectedly\033[0m")
                _procs.remove((p, name))
        time.sleep(5)

if __name__ == "__main__":
    main()