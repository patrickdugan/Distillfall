# Distillfall Conveyor GDK App

Zero-dependency Goose GDK app & MCP console that targets **Prime INTELLECT-4**, **Tinker InkyMini (DataOgre v3)**, **local AMD XDNA2 NPU runners** (`dory-1.0-4b-npu`, `nanbeige-4.2-3b-npu`, `basil-1b-npu`, `aleph-a-1b-npu`), and **custom OpenAI-compatible APIs** to conveyor-belt verified traces into student-ready ChatML packs.

## Run

```powershell
# Standalone Web UI (loopback-only)
python -u -m gdk_app.server --port 18740
# Open http://127.0.0.1:18740

# Stdio MCP App server (Goose / Antigravity)
python -u -m gdk_app.mcp_server
```

## Security Guarantees
- Strictly binds to `127.0.0.1`.
- Never prints, logs, returns, or stores raw API keys (key file path + presence/byte-length only).
- Free routes enforced by default; paid routes require explicit `allow_paid=true` opt-in.
- Non-ZDR safety gate (`prompt_corpus.safety`) blocks secrets/PII/exploits and redacts local paths before every outbound call.
