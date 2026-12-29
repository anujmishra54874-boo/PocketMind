# Security Policy

## Scope
This repository contains **only** the sanitized Public User Edition of PocketMind (`PocketMind 1`). No Owner Edition code, credentials, password hashes, API keys, usage logs, personal data, or private model weights are stored here.

## Built-in Protections
- Localhost-only binding (`127.0.0.1`)
- `Host` and `Origin` checks against DNS rebinding and cross-site requests
- Per-launch random `X-PocketMind-Token` verified with `hmac.compare_digest`
- Strict HTTP headers: `CSP`, `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `COOP`, `CORP`, `Permissions-Policy`
- Zero `innerHTML` rendering in the frontend (safe `textContent` / DOM nodes only)
- Path validation preventing file traversal outside `knowledge/` and `inbox/`
- Atomic temp-file + `fsync` + `os.replace` writes

## Note on Local Source Code
Because open-source users run code on their own machines, keep personal data, `.env` files, API keys, and `data/` folders out of version control (enforced by `.gitignore`).

## Reporting Vulnerabilities
Please open a private security advisory on GitHub instead of posting exploit details publicly.
