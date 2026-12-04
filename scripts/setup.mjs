#!/usr/bin/env node
// JARVIS preflight — a friendly, advisory check you run with `npm run setup`.
//
// It changes nothing and installs nothing. It looks at your machine, tells you
// what is ready and what is missing, and prints the commands that start JARVIS.
// Every check degrades to a single friendly line if something is not there, and
// the script always exits 0 — it is advice, not a gate.

import { spawnSync } from 'node:child_process'
import { totalmem } from 'node:os'

const tick = '  ok  '
const warn = ' note '
const info = '  ·   '

function line(tag, msg) {
  console.log(`[${tag}] ${msg}`)
}

console.log('')
console.log('JARVIS preflight — checking your machine (nothing is changed)')
console.log('------------------------------------------------------------')

// --- Node version --------------------------------------------------------
try {
  const [major, minor] = process.versions.node.split('.').map(Number)
  // Vite 8 requires ^20.19.0 || >=22.12.0. Checking only "major >= 20" passed
  // Node 20.11 and 21.x, which then die inside Vite with its own version error.
  const ok =
    major >= 23 || (major === 22 && minor >= 12) || (major === 20 && minor >= 19)
  if (ok) {
    line(tick, `Node.js ${process.versions.node} (20.19+ or 22.12+ required).`)
  } else {
    line(
      warn,
      `Node.js ${process.versions.node} is not supported. Install Node 20.19+ or 22.12+ — Vite needs it.`,
    )
  }
} catch {
  line(warn, 'Could not read the Node.js version. JARVIS needs Node 20.19+ or 22.12+.')
}

// --- Ollama --------------------------------------------------------------
const host = (
  process.env.JARVIS_OLLAMA_HOST?.trim() ||
  process.env.OLLAMA_HOST?.trim() ||
  'http://127.0.0.1:11434'
).replace(/\/+$/, '')
const wanted = process.env.JARVIS_OLLAMA_MODEL?.trim() || 'qwen3.5:4b'

const installed = spawnSync('ollama', ['--version'], { encoding: 'utf8', timeout: 8000 })
if (installed.error) {
  line(warn, 'Ollama is not on your PATH.')
  line(info, 'Install it from https://ollama.com/download — it is the brain, and it is free.')
  line(info, 'Then run: ollama pull ' + wanted)
} else {
  line(tick, `Ollama ${String(installed.stdout ?? '').trim() || 'installed'}.`)
}

let listed = null
try {
  const res = await fetch(`${host}/api/tags`, { signal: AbortSignal.timeout(4000) })
  if (res.ok) {
    const body = await res.json()
    listed = (body.models ?? []).map((m) => String(m.name ?? ''))
  }
} catch {
  // handled below
}

if (!listed) {
  line(warn, `Ollama is not answering at ${host}.`)
  line(info, 'Start it with `ollama serve` (or open the Ollama app), then run this again.')
} else {
  const has = listed.some((name) => name === wanted || name.startsWith(`${wanted}:`))
  if (has) {
    line(tick, `Model ${wanted} is installed.`)
  } else {
    line(warn, `Model ${wanted} is not installed.`)
    line(info, `Run: ollama pull ${wanted}`)
    if (listed.length) line(info, `Already here: ${listed.join(', ')}`)
  }
}

// --- Hardware, in one line ----------------------------------------------
// A 4B model at Q4 needs a little over 3 GB. Saying so here saves the user
// concluding "it is broken" when the model is simply spilling onto the CPU.
const gb = totalmem() / 1024 ** 3
if (gb < 8) {
  line(warn, `Only ${gb.toFixed(1)} GB of RAM — a 4B model will run, but slowly. Try qwen3.5:2b or llama3.2:3b.`)
} else {
  line(tick, `${gb.toFixed(1)} GB of RAM.`)
}

// --- ElevenLabs key (optional) ------------------------------------------
if (process.env.ELEVENLABS_API_KEY?.trim()) {
  line(tick, 'Premium voice available — ELEVENLABS_API_KEY is set.')
} else {
  line(info, 'No ElevenLabs key — JARVIS will use browser speech (that is completely fine).')
  line(info, '  Optional: add ELEVENLABS_API_KEY for a better voice and Scribe transcription.')
}

// --- How to run ---------------------------------------------------------
console.log('')
console.log('To run JARVIS, open two terminals:')
console.log('  1)  npm run bridge      # the brain (Ollama over loopback)')
console.log('  2)  npm run dev         # the face (open http://localhost:5173 in Chrome)')
console.log('')
console.log('Or run both with `npm start`.')
console.log('Then click INITIALISE and say "Hey Jarvis".')
console.log('')
console.log('JARVIS is read-only by design: it can look things up and drive its own')
console.log('interface, but it cannot write files, run a shell or send anything.')
console.log('')

process.exit(0)
