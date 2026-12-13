# Runs INSIDE the Colab VM (sent by colab-up via `colab exec --timeout 0`).
# Sets up the engine (Basalt / Basalt-Ada / llama.cpp), pulls the model, starts the Cloudflare tunnel,
# serves on 127.0.0.1:<port> until idle / max hours, then stops itself.
# Inputs uploaded to /content/qwen4/: cfg.json, tunnel.token, api.key
import glob, hashlib, json, os, re, shutil, subprocess, tarfile, threading, time, urllib.request, zipfile

W = "/content/qwen4"
cfg = json.load(open(f"{W}/cfg.json"))
T0 = time.time()
TAG = cfg["profile"].upper()

def log(msg):
    print(f"[{cfg['profile']} {time.strftime('%H:%M:%S')} +{int(time.time()-T0)}s] {msg}", flush=True)

def sh(cmd, **kw):
    log("$ " + (cmd if isinstance(cmd, str) else " ".join(cmd)))
    return subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)

def fail(msg):
    log(f"{TAG} FAIL {msg}")
    raise RuntimeError(msg)

# ---- 1. Machine check ------------------------------------------------------
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip()
glibc = os.confstr("CS_GNU_LIBC_VERSION")
ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**30
log(f"GPU: {smi} | {glibc} | RAM {ram} GiB | disk free {shutil.disk_usage('/content').free//2**30} GiB")
if cfg["gpu_match"] not in smi:
    fail(f"expected a {cfg['gpu_match']} GPU, got {smi!r}")

sh("pip install -q uv 'huggingface_hub[hf_xet]>=0.36'")
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
if os.path.exists(f"{W}/hf.token"):  # optional: a free HF token raises the download rate limit
    os.environ["HF_TOKEN"] = open(f"{W}/hf.token").read().strip()
import huggingface_hub.constants as hfc
from huggingface_hub import hf_hub_download as _hf_hub_download, snapshot_download as _snapshot_download

def _with_retries(fn, *a, **kw):
    """HF rate-limits anonymous downloads (HTTP 429). Retry with backoff; partial files resume.
    From the 3rd attempt use plain HTTPS instead of the Xet CDN."""
    for attempt in range(1, 8):
        try:
            return fn(*a, **kw)
        except Exception as e:
            if attempt == 7:
                raise
            wait = min(30 * 2 ** (attempt - 1), 300)
            if attempt >= 2:
                hfc.HF_HUB_DISABLE_XET = True
            log(f"download attempt {attempt} failed ({str(e)[-160:]}); retry in {wait}s"
                + (" via plain HTTPS" if hfc.HF_HUB_DISABLE_XET else ""))
            time.sleep(wait)

def hf_hub_download(*a, **kw): return _with_retries(_hf_hub_download, *a, **kw)
def snapshot_download(*a, **kw): return _with_retries(_snapshot_download, *a, **kw)
KEYFILE = f"{W}/api.key"
env = dict(os.environ)

# ---- 2. Engine + model -----------------------------------------------------
def setup_basalt():
    """Upstream Basalt (Blackwell) or a Basalt-Ada fork: prebuilt linux-x64 release + .basalt pack."""
    if tuple(int(x) for x in glibc.split()[1].split(".")[:2]) < (2, 38):
        fail(f"{glibc} < 2.38: prebuilt Basalt needs Ubuntu 24.04+")
    repo, ver = cfg["engine_repo"], cfg["engine_version"]
    rel = "latest" if ver == "latest" else f"tags/{ver}"
    meta = json.load(urllib.request.urlopen(f"https://api.github.com/repos/{repo}/releases/{rel}"))
    names = [a["name"] for a in meta["assets"]]
    asset = next((a for a in meta["assets"]
                  if re.search(r"linux", a["name"], re.I) and re.search(r"x64|x86_64|amd64", a["name"], re.I)
                  and re.search(r"\.(tar\.gz|tgz|zip)$", a["name"]) and not re.search(r"arm|aarch", a["name"], re.I)), None)
    if not asset:
        fail(f"no linux x64 archive in {repo} {meta.get('tag_name')}: {names}")
    log(f"{repo} {meta['tag_name']} -> {asset['name']}")
    dst = f"/content/engine.{'zip' if asset['name'].endswith('.zip') else 'tgz'}"
    sh(f"curl -fsSL -o {dst} '{asset['browser_download_url']}'")
    os.makedirs("/content/engine", exist_ok=True)
    if dst.endswith(".zip"):
        zipfile.ZipFile(dst).extractall("/content/engine")
    else:
        with tarfile.open(dst) as t:
            t.extractall("/content/engine")
    found = glob.glob("/content/engine/**/bin/basalt", recursive=True)
    if not found:
        fail("bin/basalt not found in the release archive")
    home = os.path.dirname(os.path.dirname(found[0]))
    os.chmod(found[0], 0o755)
    # CUDA 13 cuBLAS/runtime in a private venv (Colab's own torch untouched)
    sh("uv venv -q /content/cu13 && uv pip install -q --python /content/cu13 'nvidia-cublas>=13' 'nvidia-cuda-runtime>=13'")
    libdirs = sorted({os.path.dirname(p) for p in glob.glob("/content/cu13/lib/python3*/site-packages/nvidia/**/lib*.so*", recursive=True)})
    env["LD_LIBRARY_PATH"] = ":".join(libdirs + [os.environ.get("LD_LIBRARY_PATH", "")])
    if os.path.exists(f"{home}/pyproject.toml"):
        sh("uv sync -q", cwd=home, env=env)
    doc = subprocess.run(["bin/basalt", "doctor"], cwd=home, env=env, capture_output=True, text=True)
    log(f"basalt doctor (exit {doc.returncode}):\n" + (doc.stdout + doc.stderr)[-3000:])

    t = time.time()
    model = hf_hub_download(cfg["model_repo"], cfg["model_file"], local_dir="/content/models")
    log(f"model ready {model} ({os.path.getsize(model)/1e9:.1f} GB in {int(time.time()-t)}s)")
    conf = {"version": 2,
            "models": [{"model": model, "alias": cfg["alias"], "gpu": 0,
                        "kv": cfg["kv"], "max-context": cfg["max_context"]}],
            "server": {"host": "127.0.0.1", "port": cfg["port"]}}
    if cfg["engine_config"]:
        conf["engine"] = cfg["engine_config"]
    json.dump(conf, open(f"{W}/basalt_config.json", "w"), indent=2)
    cmd = ["bin/basalt", "serve", "--config", f"{W}/basalt_config.json", "--api-key-file", KEYFILE,
           "--max-running", str(cfg["max_running"]), "--health-loading", "503"] + cfg["engine_args"].split()
    return cmd, home

def setup_llamacpp():
    """llama.cpp master built for this GPU + Unsloth GGUF with the engram (PLE) table kept in host RAM."""
    if not os.path.exists("/content/llama.cpp/build/bin/llama-server"):
        sh("git clone -q --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp")
        cc = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                            capture_output=True, text=True).stdout.strip().replace(".", "")
        sh(f"cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={cc} "
           "-DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /content/qwen4/cmake.log 2>&1")
        sh(f"cmake --build /content/llama.cpp/build --target llama-server -j{os.cpu_count()} > /content/qwen4/build.log 2>&1")
    t = time.time()
    root = snapshot_download(cfg["llama_repo"], local_dir="/content/models",
                             allow_patterns=[f"{cfg['llama_quant']}/*", cfg["llama_engram_glob"]])
    shards = sorted(glob.glob(f"{root}/{cfg['llama_quant']}/*.gguf"))
    engram = sorted(glob.glob(f"{root}/{cfg['llama_engram_glob']}"))
    if not shards:
        fail(f"no GGUF files for {cfg['llama_quant']} in {cfg['llama_repo']}")
    log(f"model ready: {[os.path.basename(s) for s in shards]} engram={[os.path.basename(e) for e in engram]} ({int(time.time()-t)}s)")
    cmd = ["/content/llama.cpp/build/bin/llama-server", "-m", shards[0], "--jinja",
           "-ot", "per_layer_token_embd=CPU", "--host", "127.0.0.1", "--port", str(cfg["port"]),
           "--api-key-file", KEYFILE, "--alias", cfg["alias"], "--metrics"]
    if engram:
        cmd += ["--ple", engram[0]]
    return cmd + cfg["llama_args"].split(), "/content"

cmd, cwd = setup_basalt() if cfg["engine"] == "basalt" else setup_llamacpp()

# ---- 3. Cloudflare tunnel (http2: Colab may block QUIC/UDP) ---------------
sh("curl -fsSL -o /content/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /content/cloudflared")
cfd = subprocess.Popen(["/content/cloudflared", "tunnel", "--no-autoupdate", "--protocol", "http2", "run"],
                       env=dict(os.environ, TUNNEL_TOKEN=open(f"{W}/tunnel.token").read().strip()),
                       stdout=open(f"{W}/cloudflared.log", "w"), stderr=subprocess.STDOUT)
log(f"cloudflared pid {cfd.pid}")

# ---- 4. Serve ----------------------------------------------------------------
log("$ " + " ".join(cmd))
srv = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

last_activity = time.time()
def pump():
    global last_activity
    for line in srv.stdout:
        print("  engine| " + line.rstrip(), flush=True)
        # our own /health and /metrics polls must not count as activity
        # Basalt logs requests as "live | sN tg=..", "sN done pp=..", "thinking budget"; llama.cpp as POST /v1/...
        if (re.search(r"/v1/|POST|completion|live \||\bs\d+ done\b|thinking budget|\bpp=\d", line, re.I)
                and not re.search(r"/health|/metrics", line)):
            last_activity = time.time()
threading.Thread(target=pump, daemon=True).start()

KEY = open(KEYFILE).read().strip()
def get(path):
    req = urllib.request.Request(f"http://127.0.0.1:{cfg['port']}{path}", headers={"Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.status, r.read().decode()

def is_ready():
    try:
        code, body = get("/health")
        h = json.loads(body) if body.strip().startswith("{") else {}
        return code == 200 and (h.get("loaded") is True or h.get("status") == "ok")
    except Exception:
        return False

def metrics_sig():
    """Fingerprint of token/generation counters; changes whenever the server does real work."""
    try:
        lines = [l for l in get("/metrics")[1].splitlines()
                 if not l.startswith("#") and re.search(r"token|generat|prompt|completion", l.split(" ")[0], re.I)
                 and "/metrics" not in l and "/health" not in l]
        return hashlib.md5("\n".join(lines).encode()).hexdigest() if lines else None
    except Exception:
        return None

def shutdown(reason):
    log(f"{TAG} STOP ({reason}): stopping engine + tunnel")
    for p in (srv, cfd):
        p.terminate()
    for p in (srv, cfd):
        try: p.wait(30)
        except Exception: p.kill()
    try:  # release the VM so billing stops even if the Mac side is asleep
        from google.colab import runtime
        runtime.unassign()
    except Exception as e:
        log(f"runtime.unassign unavailable ({e}); the Mac-side supervisor runs `colab stop`")

ready, sig = False, None
idle_s, max_s = cfg["idle_minutes"] * 60, cfg["max_hours"] * 3600
try:
    while True:
        time.sleep(15)
        if srv.poll() is not None:
            fail(f"engine exited with code {srv.returncode}")
        if cfd.poll() is not None:
            fail(f"cloudflared exited with code {cfd.returncode}; see {W}/cloudflared.log")
        if not ready:
            if is_ready():
                ready, last_activity = True, time.time()
                log(f"{TAG} READY https://{cfg['public_host']}/v1  model={cfg['alias']}  boot {int(time.time()-T0)}s")
            continue
        s = metrics_sig()
        if s and s != sig:
            if sig is not None:
                last_activity = time.time()
            sig = s
        idle = time.time() - last_activity
        if idle > idle_s:
            shutdown(f"idle {int(idle/60)} min"); break
        if time.time() - T0 > max_s:
            shutdown(f"max {cfg['max_hours']} h reached"); break
except KeyboardInterrupt:
    shutdown("interrupted")
