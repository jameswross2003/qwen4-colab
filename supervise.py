#!/usr/bin/env python3
"""Mac-side supervisor for a detached remote_serve.py on a Colab VM.

A single long `colab exec` websocket drops ("Connection was lost"), so instead:
  1. one short exec starts remote_serve.py in the background on the VM (own session, survives the exec);
  2. every POLL seconds a short exec returns new log lines + whether the server process is alive.
     These execs are also kernel activity, which keeps Colab from reclaiming the VM as idle.
  3. when the remote log says STOP/FAIL, or the process is gone, run `colab stop` and clean up.
If the Mac sleeps, polling stops; the remote script still stops the engine on idle, and Colab reclaims the
idle VM on its own.
Usage: supervise.py SESSION LOCAL_LOG RUN_DIR
"""
import json, os, subprocess, sys, time

SESSION, LOG, RUN = sys.argv[1], sys.argv[2], sys.argv[3]
POLL = 30
REMOTE_LOG = "/content/qwen4/serve.log"

START = r'''
import subprocess, os
p = subprocess.Popen(["python3", "-u", "/content/qwen4/remote_serve.py"], cwd="/content/qwen4",
                     stdout=open("/content/qwen4/serve.log", "ab"), stderr=subprocess.STDOUT,
                     stdin=subprocess.DEVNULL, start_new_session=True)
open("/content/qwen4/serve.pid", "w").write(str(p.pid))
print("STARTED", p.pid)
'''

POLL_CODE = r'''
import os, json
off = {off}
pid = int(open("/content/qwen4/serve.pid").read())
alive = os.path.exists(f"/proc/{{pid}}") and open(f"/proc/{{pid}}/stat").read().split()[2] != "Z"
with open("/content/qwen4/serve.log", "rb") as f:
    f.seek(off); data = f.read(200000); off = f.tell()
print("@@" + json.dumps({{"off": off, "alive": alive}}))
print(data.decode("utf-8", "replace"), end="")
'''

def colab_exec(code, timeout=120):
    try:
        r = subprocess.run(["colab", "exec", "-s", SESSION], input=code, text=True,
                           capture_output=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"

def session_gone():
    """True only when `colab sessions` ran fine and does not list SESSION."""
    try:
        r = subprocess.run(["colab", "sessions"], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return False
    txt = r.stdout + r.stderr
    if r.returncode != 0 or ("No active sessions" not in txt and "qwen4-" not in txt):
        return False  # could not tell
    return SESSION not in txt

def out(line):
    with open(LOG, "a") as f:
        f.write(line if line.endswith("\n") else line + "\n")

def stop(reason):
    out(f"[supervisor] {reason}: stopping session")
    r = subprocess.run(["colab", "stop", "-s", SESSION], capture_output=True, text=True)
    msg = (r.stdout + r.stderr).strip().splitlines()
    out("[supervisor] " + (msg[-1] if msg else "stopped"))
    for f in ("supervisor.pid", "started_at", "active"):
        try: os.remove(os.path.join(RUN, f))
        except FileNotFoundError: pass
    sys.exit(0)

for attempt in range(5):  # the exec websocket drops now and then
    code, so, se = colab_exec(START)
    if "STARTED" in so:
        break
    out(f"[supervisor] start attempt {attempt+1} failed (exit {code}), retrying")
    time.sleep(5)
if "STARTED" not in so:
    out(f"[supervisor] could not start the server (exit {code}): {(so + se)[-1500:]}")
    stop("start failed")
out(f"[supervisor] remote server started: {so.strip()}")

off, fails = 0, 0
while True:
    time.sleep(POLL)
    code, so, se = colab_exec(POLL_CODE.format(off=off))
    if "@@" not in so:
        fails += 1
        if fails in (1, 5) or fails % 20 == 0:
            out(f"[supervisor] poll failed x{fails} (exit {code}): {(se or so)[-300:].strip()}")
        # A failed poll is usually a dropped websocket or read timeout, NOT a dead VM (an error text mentioning
        # "session ... not found" once killed a healthy server). Only give up when `colab sessions`
        # successfully lists sessions and ours is missing, twice in a row.
        if fails >= 3 or ("not found" in (so + se).lower()):
            if session_gone() and (time.sleep(20) or session_gone()):
                stop("session no longer listed by Colab")
        if fails >= 60:  # ~30+ min without a single successful poll
            stop("no successful poll for 30 min")
        continue
    fails = 0
    head, _, data = so[so.index("@@") + 2:].partition("\n")
    st = json.loads(head)
    off = st["off"]
    if data:
        with open(LOG, "a") as f:
            f.write(data)
    if " STOP (" in data or " FAIL " in data:
        stop("server stopped itself")
    if not st["alive"]:
        stop("server process exited")
