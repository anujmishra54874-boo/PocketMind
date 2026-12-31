<p align="center">
  <img src="assets/pocketmind-hero.jpg" alt="PocketMind — Offline-first personal AI on a memory card" width="100%">
</p>

# PocketMind — Public User Edition

[![CI](https://github.com/anujmishra54874-boo/PocketMind/actions/workflows/ci.yml/badge.svg)](https://github.com/anujmishra54874-boo/PocketMind/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**A lightweight, 100% offline personal AI built from scratch in pure Python + NumPy — zero required cloud, zero subscriptions, zero API keys.**

## Why PocketMind?
- **100% Private & Offline by Default:** Every chat, fact, note, task, and uploaded file stays on your own computer. Nothing leaves your device unless you explicitly opt in.
- **Zero Cost, Zero API Keys:** Runs on standard laptops without a GPU or paid API.
- **Portable:** Fits in ~8.5 MB alongside Python (`numpy`, `pypdf`) — ideal for USB drives and SD memory cards.
- **Built From Scratch & Inspectable:** Custom decoder-only transformer (`GPT` with RoPE, RMSNorm, SwiGLU, KV-cache, and Byte-BPE tokenizer) written in readable NumPy.
- **Local RAG + Safe Tools:** Upload PDF/TXT/MD/CSV files and search them offline with BM25, plus exact math, unit conversion, notes, tasks, and local memory.

## Models in the PocketMind Family
| Model | Size | Status in This Repo | Notes |
| :--- | :--- | :--- | :--- |
| **PocketMind 1** | `2,164,416` weights (`pro`, `4L/160ctx`) | **Included** (`brain/starter/`) | Compact general offline assistant |
| **PocketMind 2** | `13,226,560` weights (`xl`, `10L/256ctx`) | **Training in progress** | Next-gen unified brain (added once training finishes) |

> **What stays strictly private (never published here):** Owner Dashboard, admin routes, custom brain training controls, PC-control tools, MCP/connector admin, `PocketDev 1`, personal data/chats, and all API keys.

## Quick Start

```bash
git clone https://github.com/anujmishra54874-boo/PocketMind.git
cd PocketMind
pip install -r requirements.txt
python app/run.py
```

Your browser opens at `http://127.0.0.1:8765/`.

Run automated checks anytime:
```bash
python -m unittest discover -s tests -v
```

<details>
<summary><strong>Optional FreeLLMAPI Fallback (Off by Default)</strong></summary>

PocketMind stays **100% offline with zero API keys** unless you choose to turn on the optional gateway fallback.

**Gateway website:** [freellmapi-889981044895.asia-south1.run.app](https://freellmapi-889981044895.asia-south1.run.app)

**Steps to enable (optional):**
1. Open the gateway website above (or your own self-hosted OpenAI-compatible gateway) and create/obtain your own `freellmapi-...` unified API key from its key/dashboard setup.
2. Set the environment variables locally in your terminal (never commit your key or paste it into issues/chats):
   - **Linux / macOS:**
     ```bash
     export FREELLMAPI_URL="https://freellmapi-889981044895.asia-south1.run.app"
     export FREELLMAPI_API_KEY="freellmapi-replace-with-your-key"
     export FREELLMAPI_MODEL="auto"
     python app/run.py
     ```
   - **Windows PowerShell:**
     ```powershell
     setx FREELLMAPI_URL "https://freellmapi-889981044895.asia-south1.run.app"
     setx FREELLMAPI_API_KEY "freellmapi-replace-with-your-key"
     setx FREELLMAPI_MODEL "auto"
     # Reopen terminal, then:
     python app/run.py
     ```
3. To return to **100% offline mode**, simply unset `FREELLMAPI_API_KEY`. See `.env.example` for template values only.

</details>

## Security
See [SECURITY.md](SECURITY.md). PocketMind:
- Binds strictly to `127.0.0.1` only (never exposed to LAN/internet).
- Validates `Host` and `Origin`, enforcing a per-launch random CSRF token checked in constant time (`hmac.compare_digest`).
- Applies strict CSP (`default-src 'self'`, `frame-ancestors 'none'`), `X-Frame-Options: DENY`, `nosniff`, `COOP`/`CORP`, and renders all output via text nodes (zero `innerHTML`/`eval`).
- Writes files atomically (`fsync` + `os.replace`) and contains **zero** hardcoded keys, admin backdoors, Owner Dashboard code, or personal data.

## License
MIT License — see [LICENSE](LICENSE).
