/**
 * The Ollama brain.
 *
 * This replaces the Claude Agent SDK as the thing that thinks. It speaks
 * Ollama's `/api/chat` directly — NDJSON over HTTP on loopback — and runs the
 * tool loop itself, because Ollama has no agent framework: it returns
 * `tool_calls`, you execute them, you append `role: "tool"` messages, you call
 * it again.
 *
 * Three things are deliberate.
 *
 * `think: false`. Every tool-capable Ollama model here is a thinking model, and
 * its reasoning is generated before the first visible token. On a 4 GB card one
 * measured weather question took 94 seconds with thinking on and a few seconds
 * with it off. A voice assistant cannot spend that on a sentence.
 *
 * The tool loop is bounded and every tool is read-only. There is no shell and
 * no write path at all in this file: the model can look, and it can drive the
 * interface, and that is the whole surface. `--writes` deliberately does
 * nothing here.
 *
 * Frames are tagged with the ask id, exactly as the Claude brain tags them, so
 * `src/lib/bridge.ts` needs no change: a superseded turn's tail is ignored by
 * the client rather than being read as the start of the next answer.
 */

import { readFile, readdir, stat, glob } from 'node:fs/promises'
import { isAbsolute, relative, resolve as resolvePath } from 'node:path'
import { z } from 'zod'
import { displayTools } from './panels.mjs'
import { uiTools } from './ui.mjs'
import { articleText } from './page.mjs'
import { fetchText } from './net.mjs'
import { fileRoots, pathProblem } from './policy.mjs'

export const OLLAMA_HOST = (
  process.env.JARVIS_OLLAMA_HOST?.trim() ||
  process.env.OLLAMA_HOST?.trim() ||
  'http://127.0.0.1:11434'
).replace(/\/+$/, '')

export const OLLAMA_MODEL =
  process.env.JARVIS_OLLAMA_MODEL?.trim() || 'qwen3.5:4b'

/**
 * A bounded integer from the environment.
 *
 * `Number(x) || default` only guards NaN and 0, so `JARVIS_OLLAMA_STEPS=-1`
 * silently skipped the whole model loop and `JARVIS_OLLAMA_TOKENS=-1` asked
 * Ollama to generate until stopped. Anything out of range now falls back to
 * the documented default instead of producing a brain that cannot answer.
 */
function envInt(name, fallback, min, max) {
  const raw = process.env[name]
  if (raw === undefined || raw === '') return fallback
  const n = Number(raw)
  return Number.isInteger(n) && n >= min && n <= max ? n : fallback
}

const NUM_CTX = envInt('JARVIS_OLLAMA_CTX', 8192, 2048, 131072)
const NUM_PREDICT = envInt('JARVIS_OLLAMA_TOKENS', 900, 64, 8192)
const MAX_STEPS = envInt('JARVIS_OLLAMA_STEPS', 8, 1, 32)
const TOOL_TIMEOUT_MS = 20_000
const TOOL_TEXT_CAP = 8_000
const HISTORY_CHARS = envInt('JARVIS_OLLAMA_HISTORY', 6000, 1000, 200000)
const CHAT_TIMEOUT_MS = 180_000
const TOOL_DESC_CHARS = 420
const PARAM_DESC_CHARS = 140
const DEBUG = process.env.JARVIS_DEBUG === '1'

// ---------------------------------------------------------------------------
// The wire format
// ---------------------------------------------------------------------------

/**
 * The SDK's tool factory takes a *shape* — a record of zod fields — and this
 * project already owns fifteen of them in panels.mjs and ui.mjs. Converting
 * that shape rather than rewriting the tools means the Ollama brain and the
 * browser sanitizer cannot drift apart about what `ui_theme` accepts.
 */
function parametersFor(shape) {
  const doc = z.toJSONSchema(z.object(shape ?? {}), { io: 'input' })
  // Ollama's template hands this straight to the model; the dialect URL is
  // noise it was never trained to read.
  delete doc.$schema
  return doc
}

/**
 * Shorten a description without cutting a sentence in half.
 *
 * The prose in panels.mjs and ui.mjs was written for a frontier model that can
 * afford several thousand tokens of tool definitions. A 4B model on a 4 GB card
 * cannot: the full set is roughly 6,900 tokens, which is most of an 8k context
 * before a word has been spoken, and long parameter prose makes small models
 * *worse* at choosing, not better. The first sentence carries the instruction;
 * the rest is the rationale.
 */
function shorten(text, cap) {
  const body = String(text ?? '').replace(/\s+/g, ' ').trim()
  if (body.length <= cap) return body
  const cut = body.slice(0, cap)
  const stop = Math.max(
    cut.lastIndexOf('. '),
    cut.lastIndexOf('; '),
    cut.lastIndexOf(', '),
  )
  if (stop > cap * 0.45) return `${cut.slice(0, stop).trimEnd()}…`
  // No sentence break to cut on. Reserve one character for the ellipsis so the
  // result never exceeds the cap — the schema test asserts on the exact limit.
  return `${cut.slice(0, cap - 1).trimEnd()}…`
}

function compactSchema(node) {
  if (Array.isArray(node)) return node.map(compactSchema)
  if (!node || typeof node !== 'object') return node
  const out = {}
  for (const [key, value] of Object.entries(node)) {
    out[key] =
      key === 'description' && typeof value === 'string'
        ? shorten(value, PARAM_DESC_CHARS)
        : compactSchema(value)
  }
  return out
}

/** One tool definition, in the shape `/api/chat` expects. */
export function toOllamaTool(def) {
  return {
    type: 'function',
    function: {
      name: def.name,
      description: shorten(def.description, TOOL_DESC_CHARS),
      parameters: compactSchema(parametersFor(def.inputSchema)),
    },
  }
}

/** MCP result -> the string the model reads back. */
function resultToText(res) {
  const texts = (res?.content ?? [])
    .filter((c) => c?.type === 'text' && typeof c.text === 'string')
    .map((c) => c.text)
  const body = texts.join('\n').trim()
  if (!body) return res?.isError ? 'Error: the tool refused the request.' : 'Done.'
  return res?.isError ? `Error: ${body}` : body
}

const ok = (text) => ({ content: [{ type: 'text', text }] })

class ToolError extends Error {}

function withTimeout(promise, ms) {
  let timer
  const timeout = new Promise((_, reject) => {
    timer = setTimeout(() => reject(new ToolError('the tool took too long')), ms)
  })
  return Promise.race([promise, timeout]).finally(() => clearTimeout(timer))
}

// ---------------------------------------------------------------------------
// Read-only file tools
// ---------------------------------------------------------------------------

function byteSize(n) {
  return n < 1024 ? `${n} B` : `${(n / 1024).toFixed(1)} KB`
}

function fileTools(workspace, roots) {
  /** Resolve, then apply the same confinement and credential rules the bridge
   *  has always used for file access. */
  const confine = (p) => {
    const raw = String(p ?? '.').trim() || '.'
    const target = isAbsolute(raw) ? raw : resolvePath(workspace, raw)
    const problem = pathProblem(target, { cwd: workspace, roots })
    if (problem) throw new ToolError(problem)
    return target
  }

  const label = (p) => {
    const rel = relative(workspace, p)
    return rel && !rel.startsWith('..') ? rel : p
  }

  return [
    {
      name: 'read_file',
      description:
        'Read a text file on this machine. Only files inside the JARVIS ' +
        'workspace, the temp folder or folders the user opened are reachable. ' +
        'Returns numbered lines.',
      inputSchema: {
        path: z.string().describe('Path, absolute or relative to the workspace.'),
        offset: z.number().int().min(1).optional().describe('First line, 1-based.'),
        limit: z.number().int().min(1).max(400).optional().describe('How many lines. Default 200.'),
      },
      handler: async (args) => {
        const target = confine(args.path)
        const info = await stat(target)
        if (!info.isFile()) throw new ToolError('that path is not a file')
        if (info.size > 2_000_000) throw new ToolError(`that file is ${byteSize(info.size)}, too large to read`)
        const raw = await readFile(target, 'utf8')
        const lines = raw.split(/\r?\n/)
        const first = Math.min(Math.max(args.offset ?? 1, 1), lines.length)
        const count = Math.min(Math.max(args.limit ?? 200, 1), 400)
        const slice = lines.slice(first - 1, first - 1 + count)
        const out = slice.map((line, i) => `${first + i}: ${line}`).join('\n')
        return ok(`${label(target)} (${lines.length} lines, ${byteSize(info.size)})\n${out}`)
      },
    },

    {
      name: 'list_files',
      description:
        'List files under a folder, optionally filtered by a glob pattern. ' +
        'Use it to find out what is actually there before reading anything.',
      inputSchema: {
        path: z.string().optional().describe('Folder, default the workspace itself.'),
        pattern: z.string().optional().describe('Glob, default "*". Examples: "*.md", "**/*.png".'),
      },
      handler: async (args) => {
        const dir = confine(args.path ?? '.')
        const pattern = String(args.pattern ?? '*').slice(0, 120) || '*'
        // Node's glob honours `..` and absolute patterns and ignores `cwd`, so
        // either one turns a read-only listing into an escape from the folder
        // the model was confined to.
        if (isAbsolute(pattern) || pattern.split(/[\\/]/).includes('..')) {
          throw new ToolError('that pattern must stay inside the folder')
        }
        const found = []
        try {
          for await (const f of glob(pattern, { cwd: dir })) {
            if (String(f).includes('node_modules')) continue
            // A symlink inside the folder can still point outside it; judge
            // each result rather than trusting the pattern alone.
            if (pathProblem(resolvePath(dir, String(f)), { cwd: workspace, roots })) continue
            found.push(String(f))
            if (found.length >= 200) break
          }
        } catch (err) {
          throw new ToolError(`that pattern is not usable: ${err.message}`)
        }
        if (!found.length) return ok(`Nothing matching ${pattern} in ${label(dir)}.`)
        found.sort()
        return ok(found.join('\n'))
      },
    },

    {
      name: 'search_files',
      description:
        'Search the text of files for a regular expression and return the ' +
        'matching lines with their file and line number.',
      inputSchema: {
        pattern: z.string().describe('A regular expression.'),
        path: z.string().optional().describe('Folder to search, default the workspace.'),
      },
      handler: async (args) => {
        const dir = confine(args.path ?? '.')
        const source = String(args.pattern ?? '')
        if (!source || source.length > 200) throw new ToolError('that pattern is empty or too long')
        // A quantified group whose body is itself quantified — (a+)+, (.*)*,
        // (?:x+)* — is the classic catastrophic-backtracking shape. The match
        // runs synchronously on every line of every file, so one bad pattern
        // freezes the whole bridge (and barge-in with it) and the tool timeout
        // cannot interrupt it.
        if (/\((?:[^()]*[*+][^()]*)\)\s*[*+{]/.test(source)) {
          throw new ToolError('that pattern is too expensive to run')
        }
        let re
        try {
          re = new RegExp(source, 'i')
        } catch (err) {
          throw new ToolError(`that pattern is not a valid regular expression: ${err.message}`)
        }
        const hits = []
        let scanned = 0
        const walk = async (current) => {
          let entries
          try {
            entries = await readdir(current, { withFileTypes: true })
          } catch {
            return
          }
          for (const entry of entries) {
            if (hits.length >= 40 || scanned >= 400) return
            if (entry.name === 'node_modules' || entry.name === '.git') continue
            const full = resolvePath(current, entry.name)
            if (entry.isDirectory()) {
              await walk(full)
              continue
            }
            if (!entry.isFile()) continue
            // The same confinement and credential rules read_file applies.
            // Without this, a search inside an allowed root returned the lines
            // of .env, .npmrc and private keys that read_file refuses outright.
            if (pathProblem(full, { cwd: workspace, roots })) continue
            scanned += 1
            const info = await stat(full).catch(() => null)
            if (!info || info.size > 512_000) continue
            const text = await readFile(full, 'utf8').catch(() => '')
            if (!text || text.includes('\u0000')) continue
            text.split(/\r?\n/).forEach((line, i) => {
              if (hits.length < 40 && re.test(line)) {
                hits.push(`${label(full)}:${i + 1}: ${line.trim().slice(0, 200)}`)
              }
            })
          }
        }
        await walk(dir)
        if (!hits.length) return ok(`No matches for ${source} in ${label(dir)}.`)
        return ok(hits.join('\n'))
      },
    },
  ]
}

// ---------------------------------------------------------------------------
// Read-only web tools
// ---------------------------------------------------------------------------

const ENTITIES = {
  amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ',
  '#39': "'", '#x27': "'", '#x2F': '/',
}

function decodeEntities(text) {
  const cp = (n) => (n >= 0 && n <= 0x10ffff ? String.fromCodePoint(n) : null)
  return String(text)
    .replace(/&#(\d+);/g, (m, n) => cp(Number(n)) ?? m)
    .replace(/&#x([0-9a-f]+);/gi, (m, n) => cp(parseInt(n, 16)) ?? m)
    .replace(/&([a-z#0-9]+);/gi, (m, name) => ENTITIES[name.toLowerCase()] ?? m)
}

function stripTags(html) {
  return decodeEntities(
    String(html)
      .replace(/<script\b[\s\S]*?<\/script>/gi, ' ')
      .replace(/<style\b[\s\S]*?<\/style>/gi, ' ')
      .replace(/<[^>]*>/g, ' '),
  )
    .replace(/\s+/g, ' ')
    .trim()
}

/** DuckDuckGo's no-JavaScript endpoints, parsed. No API key, no account. */
function parseResults(html) {
  const source = String(html)
  const links = [
    ...source.matchAll(
      /<a[^>]+href="([^"]+)"[^>]*class=['"]result-link['"][^>]*>([\s\S]*?)<\/a>/gi,
    ),
    ...source.matchAll(
      /<a[^>]+class=['"]result__a['"][^>]*href="([^"]+)"[^>]*>([\s\S]*?)<\/a>/gi,
    ),
    ...source.matchAll(
      /<a[^>]+href="([^"]+)"[^>]*class=['"]result__a['"][^>]*>([\s\S]*?)<\/a>/gi,
    ),
  ]
  const snippets = [
    ...source.matchAll(/<td class=['"]result-snippet['"]>([\s\S]*?)<\/td>/gi),
    ...source.matchAll(/<a[^>]+class=['"]result__snippet['"][^>]*>([\s\S]*?)<\/a>/gi),
    ...source.matchAll(/<div[^>]+class=['"]result__snippet['"][^>]*>([\s\S]*?)<\/div>/gi),
  ]

  const seen = new Set()
  const out = []
  for (const m of links) {
    let url = decodeEntities(m[1])
    const redirect = /duckduckgo\.com\/l\/\?/i.test(url)
    if (redirect) {
      try {
        url = new URL(url.startsWith('//') ? `https:${url}` : url).searchParams.get('uddg') ?? url
      } catch {
        /* leave it as the redirect */
      }
    }
    if (!/^https?:\/\//i.test(url) || seen.has(url)) continue
    seen.add(url)
    out.push({
      title: stripTags(m[2]),
      url,
      snippet: stripTags(snippets[out.length]?.[1] ?? '').slice(0, 180),
    })
    if (out.length === 4) break
  }
  return out
}

/**
 * Search without a key.
 *
 * This does not go through `fetchText`, and deliberately: the URL is fixed, so
 * there is no SSRF surface to guard, and DuckDuckGo answers the bridge's
 * generic proxy headers with a 202 and an empty body while it answers an
 * ordinary browser with results. The fallback endpoint is there because the
 * first one rate-limits first.
 */
const SEARCH_UA =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 ' +
  '(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36'

async function searchWeb(query) {
  const endpoints = [
    'https://lite.duckduckgo.com/lite/?q=',
    'https://html.duckduckgo.com/html/?q=',
  ]
  let lastError = null
  for (const base of endpoints) {
    try {
      const res = await fetch(`${base}${encodeURIComponent(query)}`, {
        headers: {
          'user-agent': SEARCH_UA,
          'accept-language': 'en-GB,en;q=0.9',
          accept: 'text/html,application/xhtml+xml',
        },
        signal: AbortSignal.timeout(15_000),
      })
      if (!res.ok) {
        lastError = `upstream said ${res.status}`
        continue
      }
      const results = parseResults(await res.text())
      if (results.length) return results
      lastError = 'no results in the response'
    } catch (err) {
      lastError = String(err?.message ?? err)
    }
  }
  throw new ToolError(`the search failed (${lastError})`)
}

function webTools() {
  return [
    {
      name: 'web_search',
      description:
        'Search the web and return the top results as title, URL and snippet. ' +
        'Use web_fetch on a result to read it properly.',
      inputSchema: {
        query: z.string().describe('What to search for.'),
      },
      handler: async (args) => {
        const q = String(args.query ?? '').trim()
        if (!q) throw new ToolError('a search needs a query')
        const results = await searchWeb(q)
        return ok(
          results
            .map((r, i) => `${i + 1}. ${r.title}\n   ${r.url}\n   ${r.snippet}`)
            .join('\n'),
        )
      },
    },

    {
      name: 'web_fetch',
      description:
        'Fetch a web page or file and return its readable text. Use this to ' +
        'read an article rather than guessing what it says.',
      inputSchema: {
        url: z.string().describe('The absolute http or https URL.'),
      },
      handler: async (args) => {
        const url = String(args.url ?? '').trim()
        if (!/^https?:\/\//i.test(url)) throw new ToolError('that is not an http or https URL')
        const { text, type, url: finalUrl } = await fetchText(url, {
          maxBytes: 4_000_000,
          timeoutMs: 15_000,
          accept: 'text/html,application/xhtml+xml,text/plain,*/*;q=0.8',
        })
        const body = /html/i.test(type) ? articleText(text) || stripTags(text) : text
        const trimmed = body.trim()
        if (!trimmed) return ok(`Nothing readable at ${finalUrl}.`)
        return ok(
          `${finalUrl}\n\n${trimmed.slice(0, TOOL_TEXT_CAP)}` +
            (trimmed.length > TOOL_TEXT_CAP ? '\n…[truncated]' : ''),
        )
      },
    },
  ]
}

// ---------------------------------------------------------------------------
// The registry
// ---------------------------------------------------------------------------

/**
 * Every tool the local brain gets: the interface (display/blades and the ui_*
 * controls), the workspace, and the open web. Nothing that writes.
 */
export function buildOllamaTools({
  workspace,
  roots = fileRoots({ workspace }),
  emitUi = () => {},
  emitPanel = () => {},
  emitBlade = () => {},
  interface: withInterface = true,
} = {}) {
  if (!workspace) throw new Error('buildOllamaTools needs a workspace')
  // `display` is dropped here on purpose. It composes markup into a blade, and
  // `blade` already takes `kind: "markup"` — the same result by the same path.
  // Two tools that do one thing cost 10k characters of schema and give a small
  // model a coin-flip every time it wants to show something.
  const display = displayTools(emitPanel, emitBlade, { camera: false }).filter(
    (t) => t.name !== 'display',
  )
  const controls = withInterface ? uiTools(emitUi) : []
  return [...display, ...controls, ...fileTools(workspace, roots), ...webTools()]
}

// ---------------------------------------------------------------------------
// The brain
// ---------------------------------------------------------------------------

/** Trim oldest exchanges until the prompt fits the context we asked for. */
function trimHistory(history, budget = HISTORY_CHARS) {
  const size = (m) => JSON.stringify(m).length
  let total = history.reduce((n, m) => n + size(m), 0)
  while (total > budget) {
    // Whole earlier turns first.
    const nextUser = history.findIndex((m, i) => i > 0 && m.role === 'user')
    if (nextUser !== -1) {
      total -= history.slice(0, nextUser).reduce((n, m) => n + size(m), 0)
      history.splice(0, nextUser)
      continue
    }
    // A single turn can exceed the budget on its own once tool results pile
    // up. Drop the oldest assistant+tool group — never a lone tool message, so
    // the tool_call/tool pairing stays valid — and keep the latest results.
    const start = history.findIndex((m, i) => i > 0 && m.role === 'assistant')
    if (start === -1) break
    let end = start + 1
    while (end < history.length && history[end].role === 'tool') end += 1
    total -= history.slice(start, end).reduce((n, m) => n + size(m), 0)
    history.splice(start, end - start)
  }
  return history
}

function normaliseCall(call) {
  const fn = call?.function ?? call ?? {}
  let args = fn.arguments ?? {}
  if (typeof args === 'string') {
    try {
      args = JSON.parse(args)
    } catch {
      args = {}
    }
  }
  return { function: { name: String(fn.name ?? ''), arguments: args ?? {} } }
}

/**
 * @param {object} options
 * @param {(msg: object) => void} options.send - pushes one frame to the browser
 * @param {string} options.systemPrompt
 * @param {object[]} options.tools - from buildOllamaTools
 */
export function createOllamaBrain({
  send,
  systemPrompt,
  tools,
  model = OLLAMA_MODEL,
  host = OLLAMA_HOST,
  maxSteps = MAX_STEPS,
  debug = DEBUG,
}) {
  const history = []
  const wireTools = tools
    .map((t) => {
      try {
        return toOllamaTool(t)
      } catch (err) {
        // One unsupported schema (z.date, z.custom, a bare ZodObject) used to
        // take the whole brain down at construction. Drop the tool and keep the
        // rest answering.
        console.error(`[jarvis] dropping tool ${t.name}: ${err?.message ?? err}`)
        return null
      }
    })
    .filter(Boolean)
  let current = null
  let closed = false

  const emit = (id, msg) => send({ ...msg, ask: id })

  async function chat({ messages, signal, onDelta, useTools = true }) {
    const body = {
      model,
      messages,
      stream: true,
      think: false,
      keep_alive: '10m',
      options: {
        num_ctx: NUM_CTX,
        num_predict: NUM_PREDICT,
        temperature: 0.4,
        top_p: 0.9,
      },
      ...(useTools && wireTools.length ? { tools: wireTools } : {}),
    }

    // A stalled server or a runaway generation must not hold the turn — and the
    // interface — open indefinitely. The barge-in controller still aborts
    // sooner; this is the backstop for a server that simply stops talking.
    const deadline = AbortSignal.timeout(CHAT_TIMEOUT_MS)
    const res = await fetch(`${host}/api/chat`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(body),
      signal: signal ? AbortSignal.any([signal, deadline]) : deadline,
    })

    if (!res.ok) {
      const detail = await res.text().catch(() => '')
      throw new Error(`${res.status} ${detail.slice(0, 300)}`.trim())
    }

    const reader = res.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let content = ''
    const calls = []
    const seen = new Set()

    const consume = (line) => {
      const trimmed = line.trim()
      if (!trimmed) return
      let obj
      try {
        obj = JSON.parse(trimmed)
      } catch {
        return
      }
      if (obj.error) throw new Error(String(obj.error))
      const message = obj.message
      if (message?.content) {
        content += message.content
        onDelta(message.content)
      }
      // Index within this chunk, not just name+args: two identical calls the
      // model genuinely asked for are distinct, and collapsing them silently
      // dropped one of them.
      for (const [i, raw] of (message?.tool_calls ?? []).entries()) {
        const call = normaliseCall(raw)
        const key =
          raw?.id ?? `${i}:${call.function.name}:${JSON.stringify(call.function.arguments)}`
        if (seen.has(key)) continue
        seen.add(key)
        calls.push(call)
      }
    }

    try {
      for (;;) {
        const { value, done } = await reader.read()
        if (done) break
        buffer += decoder.decode(value, { stream: true })
        let nl
        while ((nl = buffer.indexOf('\n')) !== -1) {
          consume(buffer.slice(0, nl))
          buffer = buffer.slice(nl + 1)
        }
      }
      // A stream truncated without a trailing newline still has a final object
      // worth keeping; discarding it lost the last content or tool call.
      consume(buffer)
    } finally {
      reader.cancel().catch(() => {})
    }

    return { content, toolCalls: calls }
  }

  async function runTool(name, args) {
    const def = tools.find((t) => t.name === name)
    if (!def) return `Error: there is no tool named "${name}".`
    try {
      const res = await withTimeout(def.handler(args ?? {}, {}), TOOL_TIMEOUT_MS)
      const text = resultToText(res)
      return text.length > TOOL_TEXT_CAP
        ? `${text.slice(0, TOOL_TEXT_CAP)}\n…[truncated]`
        : text
    } catch (err) {
      return `Error: ${err?.message ?? err}`
    }
  }

  function friendly(err) {
    const m = String(err?.message ?? err)
    if (/ECONNREFUSED|fetch failed|connect/i.test(m)) {
      return 'The local model is not answering. Is Ollama running?'
    }
    if (/not found|pull/i.test(m)) {
      return `The model ${model} is not installed. Run ollama pull ${model}.`
    }
    return 'The local model failed to answer.'
  }

  async function turn({ text, id }) {
    if (debug) console.log('[jarvis] ask', JSON.stringify(text))
    history.push({ role: 'user', content: text })

    const controller = new AbortController()
    let settle
    const settled = new Promise((resolve) => {
      settle = resolve
    })
    current = { controller, settled }

    let answer = ''
    const stream = (delta) => {
      answer += delta
      emit(id, { type: 'text', delta })
    }
    try {
      let answered = false
      for (let step = 0; step < maxSteps; step += 1) {
        if (controller.signal.aborted) return
        const messages = [
          { role: 'system', content: systemPrompt },
          ...trimHistory(history),
        ]
        const reply = await chat({ messages, signal: controller.signal, onDelta: stream })

        if (!reply.toolCalls.length) {
          answered = true
          break
        }

        history.push({
          role: 'assistant',
          content: reply.content,
          tool_calls: reply.toolCalls,
        })

        for (const call of reply.toolCalls) {
          if (controller.signal.aborted) return
          const name = call.function.name
          emit(id, { type: 'tool', name })
          const result = await runTool(name, call.function.arguments)
          if (debug) console.log(`[jarvis] tool ${name} ->`, result.slice(0, 200))
          history.push({ role: 'tool', tool_name: name, content: result })
        }
      }

      // The step budget can run out on a tool round: the tool ran and its
      // result is in history, but the model has never seen it, so without this
      // final pass the turn ends with an empty `done` and no answer.
      if (!answered && !controller.signal.aborted) {
        const messages = [
          { role: 'system', content: systemPrompt },
          ...trimHistory(history),
        ]
        await chat({ messages, signal: controller.signal, onDelta: stream, useTools: false })
      }

      // An interrupt during the final tool must not report done: the client
      // reads `done` as "this turn finished".
      if (controller.signal.aborted) return
      emit(id, { type: 'done', text: answer.trim(), costUsd: null })
    } catch (err) {
      if (err?.name === 'AbortError' || controller.signal.aborted) {
        if (debug) console.log('[jarvis] turn interrupted')
      } else {
        console.error('[jarvis] ollama error:', err)
        emit(id, { type: 'error', message: friendly(err) })
      }
    } finally {
      settle()
      if (current?.controller === controller) current = null
    }
  }

  return {
    /** Consume asked turns for as long as the socket lives. */
    async run(turns) {
      for await (const asked of turns) {
        if (closed) break
        await turn(asked)
      }
    },

    /** Barge-in: stop the generation in flight, and resolve when it has. */
    interrupt() {
      if (!current) return Promise.resolve()
      current.controller.abort()
      return current.settled
    },

    close() {
      closed = true
      current?.controller.abort()
    },

    /** Exposed for tests and for the boot banner. */
    get tools() {
      return tools
    },
    get history() {
      return history
    },
  }
}

/** Is Ollama up, and is the configured model actually pulled? */
export async function probeOllama(host = OLLAMA_HOST) {
  try {
    const res = await fetch(`${host}/api/tags`, { signal: AbortSignal.timeout(2500) })
    if (!res.ok) return { up: false, models: [], error: `HTTP ${res.status}` }
    const body = await res.json()
    return {
      up: true,
      models: (body.models ?? []).map((m) => String(m.name ?? '')),
      error: null,
    }
  } catch (err) {
    return { up: false, models: [], error: String(err?.message ?? err) }
  }
}
