# qwen4-colab

Run an uncensored **Qwen4-35B-A3B** on a Google Colab GPU (L4 or G4), reachable at a stable HTTPS URL of your own through a Cloudflare Tunnel, and use it as the model behind a coding agent such as [pi](https://www.npmjs.com/package/@earendil-works/pi-coding-agent).

- `./l4-up` / `./l4-down`: start or stop it on a Colab L4 (24 GB). About 7 minutes to ready.
- `./g4-up` / `./g4-down`: the same on a G4 (RTX PRO 6000 Blackwell, 96 GB), when Colab has capacity.
- Stops itself after 20 idle minutes or 8 hours. Nothing bills until Colab actually assigns a GPU.

Full write-up, measurements and the story of what broke: **https://jameswross.com/writing/colab-qwen4-l4-g4-h100/**

> **Read this first.** Colab's terms restrict web services and remote proxies. Serving a model through a tunnel to your own agent is a grey area. Keep it on demand, for yourself, and don't serve other people from it: the account at risk is the Google account that pays for your plan.

## What you need

1. A Google plan with Colab compute units (AI Ultra, Colab Pro+). Check with `colab usage`.
2. The Colab CLI: `uv tool install google-colab-cli`, then log in once with `colab sessions` in your own terminal (it asks you to paste a code).
3. A domain on Cloudflare, your account ID, and an API token with **Cloudflare Tunnel: Edit**, **Zone: Read** and **DNS: Edit**.
4. `python3`, `curl`, `perl` (used for timeouts on macOS).
5. A machine that stays awake while the GPU runs (it supervises the VM).
6. Optional: a free Hugging Face read token at `~/.config/qwen4/hf.token` (avoids HTTP 429 on the 34 GB download).

## Setup

```bash
git clone https://github.com/jameswross2003/qwen4-colab && cd qwen4-colab
cp config.env.example config.env        # set PUBLIC_HOST and CF_ACCOUNT_ID
export CLOUDFLARE_API_TOKEN=...          # never commit this
./tunnel-setup.sh                        # once: tunnel, DNS record, ~/.config/qwen4/{tunnel.token,api.key}
./l4-up                                  # or ./l4-up --fg to watch the boot log
```

Then point your client at `https://<PUBLIC_HOST>/v1` with model `qwen4` and the key from `~/.config/qwen4/api.key`. For pi, merge [`examples/pi-models.json`](examples/pi-models.json) into `~/.pi/agent/models.json` and run `pi --model colab/qwen4`.

Day to day:

```bash
./l4-up          # allocate (retries every minute up to 20 min), upload, boot, wait for /v1/models
./l4-status      # what's running, for how long, estimated compute units, endpoint status
./l4-down        # stop now; prints the compute units used
colab usage      # balance and burn rate
ALLOC_WAIT_MIN=60 ./g4-up   # keep asking for a G4 for an hour
```

## How it works

| Piece | Runs on | Job |
|---|---|---|
| `colab-up <profile>` | your machine | asks Colab for a GPU and checks `colab sessions` (a 503 still exits 0), uploads config and secrets, starts the server detached |
| `supervise.py` | your machine | polls the VM every 30 s with short `colab exec` calls, copies the log to `logs/serve.log`, ends the session when the server stops |
| `remote_serve.py` | the Colab VM | installs the engine release, downloads the model, starts Basalt on port 18080 and `cloudflared`, stops on idle or max hours |
| `colab-down` | your machine | stops every `qwen4-*` session and cleans up |
| `profiles/*.env` | | per-GPU engine, model and limits |
| `common.env` + `config.env` | | hostname, port, idle and hour limits |

Engine: [Basalt](https://github.com/jesdga95/basalt) on Blackwell (G4); the community Ada fork [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) on the L4. Model: [SC117/Qwen4-35B-A3B-abliterated-Basalt](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Basalt) (NVFP4, 34.4 GB). The official pack is one line away in each profile.

## Measured on an L4 (Dec 2026)

- 2.73 compute units an hour (`colab usage`)
- ~150-158 tok/s writing short code; 96-131 tok/s in a real agent session
- ~4,000-4,450 tok/s reading a fresh prompt; 0.1-0.8 s to first token with a warm cache
- 19.1 GiB weights on the GPU, 10.7 GiB n-gram table in RAM, 4 slots, 204,800-token context
- 200-458 s from request to ready

## Known gotchas (all handled in the scripts)

- `colab new` exits 0 on HTTP 503. The scripts trust `colab sessions` instead.
- Long `colab exec` connections drop. The server runs detached; the supervisor polls.
- Colab already uses port 8080 on the VM. The model listens on 18080.
- Cloudflare blocks Python's default `urllib` User-Agent (error 1010). Send your own.
- Basalt logs requests in its own format; the idle detector matches it.
- Above roughly 123K-155K tokens of context the prompt cache stops reusing the prompt. Keep your client's context window at 150K (the pi example does).
- Pin `ENGINE_VERSION`. `latest` changed mid-day while this was being built.

## Status

The L4 path is tested end to end. The G4 path uses the same scripts but hasn't been booted: Colab returned 503 for every G4 request while this was written.

## Author

Built and maintained by **James Ross**. More of what I build, and write-ups on how I build it: [jameswross.com](https://jameswross.com) · [GitHub](https://github.com/jameswross2003)

## License

MIT. See [LICENSE](LICENSE).
