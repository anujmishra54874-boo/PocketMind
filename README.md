# PocketMind — Public User Edition (`PocketMind 1`)

**A lightweight, 100% offline personal AI built from scratch in pure Python + NumPy — zero cloud, zero subscriptions, zero API keys.**

## Why PocketMind?
- **100% Private & Offline:** Every chat, fact, note, task, and uploaded file stays on your own computer. Nothing is ever sent to any server.
- **Zero Cost, Zero API Keys:** Runs on standard laptops without a GPU or paid API.
- **Portable:** Fits in a few megabytes alongside Python (`numpy`, `pypdf`) — ideal for USB drives and memory cards.
- **Built From Scratch & Inspectable:** Uses a real custom decoder-only transformer (`GPT` with RoPE, RMSNorm, SwiGLU, KV-cache, and Byte-BPE tokenizer) written in readable NumPy — no black-box bloat.
- **Local RAG + Safe Tools:** Upload PDF/TXT/MD/CSV files and search them offline with BM25, plus exact math, unit conversion, notes, tasks, and local memory.

## Editions
- **Public User Edition (this repository):** Includes **PocketMind 1** (`brain/starter/`), Chat, Memory, Files/RAG, safe calculator/converter tools, and strict localhost security.
- **Private Owner Edition (not published here):** Admin controls, Owner Dashboard, MCP/Connectors management, custom brain training, and private coding models are kept strictly out of the public repository.

## Quick Start
```bash
pip install -r requirements.txt
python app/run.py
```
Your browser opens at `http://127.0.0.1:8765/`.

## Optional FreeLLMAPI Fallback (Off by Default)
PocketMind stays 100% offline with zero API keys unless you explicitly export `FREELLMAPI_API_KEY` (and optional `FREELLMAPI_URL`, default `https://freellmapi-889981044895.asia-south1.run.app`, plus optional `FREELLMAPI_MODEL`, default `auto`):
```bash
export FREELLMAPI_URL="https://freellmapi-889981044895.asia-south1.run.app"
export FREELLMAPI_API_KEY="freellmapi-your-unified-key"
python app/run.py
```
See `.env.example`. Never commit real keys.

## Security
See [SECURITY.md](SECURITY.md). PocketMind binds only to `127.0.0.1`, validates `Host` & `Origin`, enforces a per-run random CSRF token checked in constant time, applies strict CSP & framing headers, renders all data via text nodes (no `innerHTML`), and stores files atomically.

## License
MIT License — see [LICENSE](LICENSE).
