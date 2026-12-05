# J.A.R.V.I.S.

A browser voice assistant with an Iron Man holographic interface. Say **"Hey Jarvis"**, he wakes, listens, and does real things — searches the web, reads a page, puts it on a blade, retints the room. The face is a web page (React + Vite + Three.js + custom GLSL). The brain is a local Ollama model, run by a small Node bridge.

No account, no API key, no cloud bill. The model runs on your machine; the only network traffic is what JARVIS deliberately fetches when you ask it to look something up. **ElevenLabs is an optional add-on** that gives JARVIS a better voice and sharper hearing; without it he speaks and listens through the browser's own speech, and everything still works.

> This is the **Ollama edition** of [adewaskar/jarvis](https://github.com/adewaskar/jarvis), forked at [whyabsam/jarvis](https://github.com/whyabsam/jarvis). The original runs Claude Code headless through the Claude Agent SDK. This fork replaces that brain with `bridge/ollama.mjs`, which speaks Ollama's `/api/chat` and runs its own tool loop. The face, voice pipeline, HUD and security model are unchanged. See [What changed](#what-changed-from-upstream).

---

## Requirements

**In one line:** Ollama with a tool-capable model, plus two free things every computer can have — Node.js and Chrome.

- **Ollama**, installed and running — [https://ollama.com/download](https://ollama.com/download). This is the brain. `npm run setup` checks it and tells you what to pull.

- **A tool-capable model.** `qwen3.5:4b` is the default and fits a 4 GB card:

  ```
  ollama pull qwen3.5:4b
  ```

  `qwen2.5:7b`, `llama3.1:8b` and `devstral` all work if you have the VRAM. Check any model with `ollama show <name>` — the **Capabilities** list must include `tools`.

- **Node.js 20 or newer** — one installer from [https://nodejs.org](https://nodejs.org). This is a Node web app, so it is the one unavoidable tool.

- **Google Chrome or Microsoft Edge**, in a **real browser window** — not an embedded preview pane. Preview panes (including the one inside editors) block microphone access, so the page loads and looks right but never hears you. JARVIS also needs WebGL, which these browsers provide.

- **Optional: an ElevenLabs API key** — a good add-on, not a requirement. It gives a better voice and sharper transcription; the free tier is plenty for a demo. Without it, everything runs on the browser's own speech.

Run `npm run setup` after cloning and it checks all of this for you, in plain language.

---

## Quick start

```
ollama serve            # if the Ollama app is not already running
ollama pull qwen3.5:4b
npm install
npm start               # runs the brain and the face together
```

Then open the URL it prints ([http://localhost:5173](http://localhost:5173)) in **Chrome**, click **INITIALISE**, and say **"Hey Jarvis"**.

Want the shell and file writes? Run `npm run start:full` instead. Destructive actions still ask for confirmation in the HUD.

Prefer two terminals? Run them separately instead:

```
npm install
```

Terminal 1 — the brain:

```
npm run bridge
```

Terminal 2 — the face:

```
npm run dev
```

> It has to be a real browser window. Embedded preview panes block the microphone, so JARVIS will look perfectly alive and simply never respond.

---

## How it works

JARVIS is two processes. The browser is the face and the voice; the bridge is the brain and the hands.

```
  ┌─ browser (the face) ───────────────┐        ┌─ bridge (the brain) ─────────────┐
  │  "Hey Jarvis" wake word            │        │  Node · bridge/server.mjs        │
  │  local VAD  →  speech to text      │   ws   │  bridge/ollama.mjs               │
  │  reactor UI (Three.js + GLSL)      │◄─────► │   → Ollama /api/chat (loopback)  │
  │  text to speech                    │  8787  │   → tool loop (+ optional shell) │
  │  heads-up display                  │        │   → HUD + ui_* frames            │
  └────────────────────────────────────┘        └──────────────────────────────────┘
```

Everything you see and hear happens in the browser. The bridge is a single Node process that:

1. takes one asked turn from the socket,
2. POSTs the conversation and the tool schemas to Ollama's `/api/chat`,
3. streams the reply back as text frames — so speech starts on the first sentence,
4. if the model asked for tools, executes them, appends the results, and calls Ollama again,
5. ends with a `done` frame carrying the whole answer.

Ollama has no agent framework. The loop is the framework, and it lives in `bridge/ollama.mjs`.

### The model, and why the settings look like that

- **`think: false`.** Every tool-capable Ollama model here is a thinking model, and its reasoning is generated before the first visible token. On a 4 GB card one measured weather question took 94 seconds with thinking on, and a few seconds with it off. A voice assistant cannot spend that on a sentence.
- **`num_ctx: 8192`.** The persona plus the fourteen tool schemas is about 4,000 tokens before a word is spoken. Raise it only if the card has room; on a 4 GB card the model already spills onto the CPU, and a larger context makes that worse.
- **Tool descriptions are shortened.** The prose in `panels.mjs` and `ui.mjs` was written for a frontier model that can afford 7,000 tokens of definitions. Here each description is cut to its first sentence and each parameter note to 140 characters — the full set is now ~3,200 tokens, and small models choose *better* from terse schemas.
- **`display` is not offered.** It composes markup into a blade, and `blade` already takes `kind: "markup"` — the same result by the same path. One tool instead of two is 10,000 characters saved and one less coin-flip.

Measured on an RTX 2050 (4 GB), i5-12450H, 16 GB RAM, `qwen3.5:4b`:

```
4.3 GB model → 52% CPU / 48% GPU
~2,000 tok/s prompt (warm) · ~8.5 tok/s generation
cold load ~33 s, first turn ~20 s, later turns a few seconds
```

If that is too slow, pull a smaller model (`qwen3.5:2b`, `llama3.2:3b`) and set `JARVIS_OLLAMA_MODEL`. Nothing else changes.

### The voice pipeline

The loop is designed so that nothing silently dies and barge-in feels natural.

- **Detection is local.** An energy-based voice-activity detector (`src/lib/vad.ts`) decides when you are speaking. It is instant, cannot quietly fail, and is what makes **barge-in** work — speak while JARVIS is talking and he stops.

- **Transcription has two tiers, chosen automatically at boot.** The browser asks the bridge `/health` and picks the best available:

  - **ElevenLabs key present** → ElevenLabs Scribe, via the bridge `/stt` endpoint.

  - **Nothing configured** → the browser's own `SpeechRecognition` (Chrome/Edge), guarded by a heartbeat so it recovers when Chrome throttles it.

- **Speaking** uses the **ElevenLabs voice when a key is present**, and the browser's `speechSynthesis` otherwise. If a cloud call fails it falls back to the browser voice, and if the OS voice itself is broken it latches over to the cloud voice.

Capability detection lives in `src/lib/capabilities.ts`, which probes the bridge's `GET /health` (returning `{ ok, tts, stt }`) once at boot and picks the engines.

---

## What JARVIS can do

By default the local brain has fourteen read-only tools: nothing writes, nothing shells out, nothing sends. Start it with `npm run start:full` (or set `JARVIS_FULL_ACCESS=1`) and it also gets a shell and file writes across every drive — but every destructive action is held behind a confirmation dialog in the HUD before it runs.

### The interface

- `blade` — the big surface: an article (reader or live), an image, a gallery, a video, an embed, or your own markup. Blades stack, newest in front, and can be dragged, resized or thrown full screen.
- `probe_url` — find out what is actually at a URL before showing it, so a blade never opens onto a blank rectangle.
- `ui_theme` — accent, background, per-phase colours.
- `ui_reactor` — colour, scale, intensity, spin, and style (`ring` | `sphere` | `wire`), visibility.
- `ui_orbit` — put images in orbit around the reactor.
- `ui_chrome` — show or hide rails, transcript, badges.
- `ui_effect` — `glitch` | `pulse` | `scan` | `shake` | `flash`.
- `ui_screen` — clear.
- `ui_reset` — back to defaults.

So *"make it red, hide the systems list, put that render in orbit"* is a spoken command.

### Files

- `read_file`, `list_files`, `search_files` — confined to `~/.jarvis/workspace`, the temp directory and `JARVIS_FILE_ROOTS`. Paths that hold credentials (`~/.ssh`, `~/.claude`, `.env` files) are refused even inside those folders.

### Full access (opt-in)

Started with `npm run start:full`, or `JARVIS_FULL_ACCESS=1`, the brain also gets:

- `run_command` — a shell (PowerShell on Windows, `sh` elsewhere) for opening apps, checking the system, running git, or anything the file tools cannot do.
- `write_file` — create a file, or overwrite one after the user confirms.
- `edit_file` — replace an exact string, after confirmation.
- `delete_file` — remove a file or folder, always after confirmation.

File tools reach every fixed drive in this mode. The confirmation dialog shows the exact command or path; Escape, the backdrop, or closing the page refuses. A confirmation that is never answered expires to "no" after ninety seconds.

This is deliberately a real capability, not a sandboxed demo. The local model can be prompt-injected by a page it reads, so the gate is the thing that stands between a bad instruction and your files. Do not leave full access on when you are not at the machine.

### The web

- `web_search` — DuckDuckGo's no-JavaScript endpoint. No key, no account.
- `web_fetch` — fetch a page and return its readable text, extracted the same way the reader view renders it, so what JARVIS summarises and what the blade shows cannot disagree.

Every outbound fetch is SSRF-guarded: private, loopback, link-local and cloud-metadata addresses are refused after DNS resolution, not just by hostname.

### The heads-up display

JARVIS authors markup against a fixed `.hud-*` design system. The browser sanitises it (DOMPurify, a class allowlist and a strict CSP) before rendering. Remote images and video are fetched **server-side** through the bridge (`/img` and `/media`, both SSRF-guarded), so hotlink-blocked news thumbnails still appear and the page never beacons your IP to a host the model chose.

---

## Controls

| Key / phrase | Does |
| --- | --- |
| **"Hey Jarvis"** | Wake him |
| **Space** | Talk without the wake word |
| Just speak | Interrupt him mid-sentence (barge-in) |
| **V** | Cycle the browser voice |
| **Escape** | Stand down |
| **D** | Live diagnostics panel |
| **T** | One-line audio self-test |

## The boot sequence

Power-up plays a four-beat Iron Man start-up (`src/ui/Boot.tsx`): an "INITIATING SYSTEM" status bar with a segmented progress bar and boot log; then concentric reticle rings resolving into "J.A.R.V.I.S"; then a suit schematic; then the triangular arc reactor lighting up — with a start-up sound under it (`public/audio/boot-music.mp3`).

---

## Configuration

Everything is optional. Frontend settings live in `.env.local` (copy `.env.example`); bridge settings are environment variables.

### Bridge

| Variable | Default | Effect |
| --- | --- | --- |
| `JARVIS_BRIDGE_PORT` | `8787` | Port for the WebSocket + HTTP endpoints |
| `JARVIS_BRIDGE_HOST` | `127.0.0.1` | Interface to listen on. Any other address puts the agent on your network |
| `JARVIS_ALLOWED_HOSTS` | none | Extra hostnames the bridge answers to; a request for any other name gets a 403 |
| `JARVIS_OLLAMA_HOST` | `http://127.0.0.1:11434` | Where Ollama listens |
| `JARVIS_OLLAMA_MODEL` | `qwen3.5:4b` | Model to run. Must support tools |
| `JARVIS_OLLAMA_CTX` | `8192` | Context window in tokens |
| `JARVIS_OLLAMA_TOKENS` | `900` | Cap on one reply |
| `JARVIS_OLLAMA_STEPS` | `8` | Tool round-trips per question |
| `JARVIS_OLLAMA_HISTORY` | `6000` | Characters of conversation kept in the prompt |
| `JARVIS_DISABLE` | none | `interface` leaves the `ui_*` tools out entirely |
| `JARVIS_ALLOWED_ORIGINS` | local dev | Extra WebSocket origins to accept |
| `JARVIS_ALLOW_NO_ORIGIN` | off | Accept connections with no `Origin` header |
| `JARVIS_WORKSPACE` | `~/.jarvis/workspace` | The agent's working directory; file tools are confined to it unless full access is on |
| `JARVIS_FILE_ROOTS` | none | Extra folders the file tools and the `/file` endpoint may use |
| `JARVIS_FULL_ACCESS` | off | `1` adds the shell and file-write tools; destructive actions still ask first |
| `JARVIS_DEBUG` | off | `1` logs every tool call and agent message to the terminal |
| `JARVIS_VOICE_ID` | none | ElevenLabs voice id |
| `ELEVENLABS_API_KEY` | none | Optional; enables the ElevenLabs voice + Scribe |

### Frontend (`.env.local`)

| Variable | Effect |
| --- | --- |
| `VITE_BRIDGE_URL` | Where to reach the bridge |
| `VITE_TTS_ENGINE` | `system` or `kokoro` |
| `VITE_KOKORO_VOICE` | Voice for the Kokoro engine |
| `VITE_USE_ELEVENLABS` | Force the ElevenLabs voice on (needs the key on the bridge) |

### Adding an ElevenLabs key

Set `ELEVENLABS_API_KEY` in the shell that runs the bridge. `/health` starts reporting the capability, the browser picks it up on the next boot, and both the voice and transcription upgrade automatically. There is no flag to set.

---

## Troubleshooting

**"The local model is not answering. Is Ollama running?"** Start it: `ollama serve`, or open the Ollama app. Check `curl http://127.0.0.1:11434/api/tags`.

**"The model … is not installed."** `ollama pull qwen3.5:4b`, or set `JARVIS_OLLAMA_MODEL` to one you have. The bridge's boot banner tells you which of the two it found.

**It answers, but slowly.** Expected on a 4 GB card: part of the model is on the CPU. Watch `ollama ps` — `52%/48% CPU/GPU` is what this machine looks like. Pull a 2–3B model, or lower `JARVIS_OLLAMA_CTX` to 4096.

**It never calls tools.** Check the model's capabilities with `ollama show <model>`. A model without `tools` will chat happily and never reach for the interface. `qwen3.5`, `qwen2.5`, `llama3.1` and `devstral` all have it.

**It calls the wrong tool, or ignores the HUD.** Small models are literal. Ask directly ("put that on a blade", "make the interface red") and keep turns short. Raising `JARVIS_OLLAMA_STEPS` does not help accuracy; a bigger model does.

**I can't hear him, or he can't hear me.** Press **D** for the diagnostics panel — it states plainly whether he is hearing you and whether he is producing sound. Press **T** for a one-line audio self-test.

**No voice at all.** You must be in **Chrome or Edge**, in a **real browser window** (not an embedded preview), and you must have **allowed the microphone**.

**Bridge not reachable.** Check that `npm run bridge` is still running in its terminal, and that nothing else is holding port `8787`. If the port is taken, the bridge says so in one line at startup and exits. It listens on `127.0.0.1` only.

---

## Tests

`npm test` runs the bridge's tests with Node's built-in runner. They cover the network binding, the file confinement, the web guards, and the Ollama brain itself - the tool loop, frame tagging, barge-in and the unreachable-model path are tested against a fake `/api/chat` on loopback, so no model is needed. None of the tests opens a real agent session.

---

## Security

The bridge's defences live in `bridge/server.mjs`, `bridge/ollama.mjs` and `bridge/policy.mjs`:

- It listens on `127.0.0.1` and answers only requests addressed to `localhost`, `127.0.0.1` or `[::1]`, which blocks DNS rebinding.
- The WebSocket accepts only local dev origins (add more with `JARVIS_ALLOWED_ORIGINS`). Without that check, any tab you have open could drive every tool on the machine.
- By default the tool set is **read-only by construction**: there is no shell, no write tool and no MCP client in the Ollama brain. `JARVIS_FULL_ACCESS=1` is the only way to change that, and it is off unless asked for.
- In full-access mode, destructive shell commands and every file write or delete are held behind an in-page confirmation dialog. Escape, the backdrop, closing the page, or ninety seconds of silence all refuse.
- File tools resolve symlinks, stay inside the workspace, temp and `JARVIS_FILE_ROOTS` (or every fixed drive in full access), and refuse credential paths even inside those.
- `/file`, `/img`, `/media`, `/page` and `web_fetch` validate the scheme, resolve DNS and refuse private and loopback addresses.
- A strict CSP in `index.html`; model-authored panel markup is sanitised against a class allowlist.

---

## What changed from upstream

- `bridge/ollama.mjs` is new: the brain, the NDJSON client, the tool loop and the local tool registry.
- `bridge/server.mjs` no longer imports the Claude Agent SDK, MCP discovery, the Chrome relay or the camera. The HTTP surface (health, speech, transcription, file/media/page proxies) and the persona prompt are unchanged.
- `bridge/ui.mjs` and `bridge/panels.mjs` export plain tool definitions (`uiTools`, `displayTools`) with a local `tool()` helper, so the Ollama registry reads the same schemas the interface uses. The old SDK MCP wrappers are gone, along with `bridge/chrome.mjs`, `bridge/vision.mjs` and the `@anthropic-ai/claude-agent-sdk` dependency.
- The browser-direct Anthropic path is gone: `src/lib/anthropic.ts`, `VITE_BACKEND`, `VITE_ANTHROPIC_API_KEY`, the `VITE_*_MCP_URL`/token block and the `@anthropic-ai/sdk` dependency were removed. The bridge is the only brain, so there is no second code path to keep working.
- `test/mcp-allowlist.test.mjs` is gone with the MCP feature; `test/ollama.test.mjs` replaces it.
- `scripts/setup.mjs` checks Ollama and the model instead of the `claude` CLI.

---

## Credits & licence

MIT. Original project by [adewaskar](https://github.com/adewaskar/jarvis); this fork ([whyabsam/jarvis](https://github.com/whyabsam/jarvis)) swaps the brain.

The boot sound and any tracks in `public/audio/` ship with the project for the demo. If you go on to monetise something built on this, clearing the rights to that audio is your responsibility.
