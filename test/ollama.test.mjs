/**
 * The Ollama brain, tested without a model.
 *
 * A fake `/api/chat` on loopback scripts the wire — a tool call, then prose —
 * so the tool loop, the frame tagging and the abort path are exercised
 * deterministically. Nothing here needs Ollama installed, which is also why it
 * can run in CI.
 */

import { test } from 'node:test'
import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { once } from 'node:events'
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import { mkdtemp, readFile, writeFile, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import {
  buildOllamaTools,
  createOllamaBrain,
  isDestructiveCommand,
  toOllamaTool,
} from '../bridge/ollama.mjs'

const BRIDGE = fileURLToPath(new URL('../bridge/server.mjs', import.meta.url))

/** Serve scripted NDJSON replies, one per POST, in order. */
async function fakeOllama(scripts) {
  const requests = []
  const server = createServer(async (req, res) => {
    let body = ''
    for await (const chunk of req) body += chunk
    requests.push(JSON.parse(body || '{}'))
    const script = scripts.shift()
    if (!script) {
      res.writeHead(500)
      res.end('no script left')
      return
    }
    res.writeHead(200, { 'content-type': 'application/x-ndjson' })
    res.write(script)
    res.end()
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const { port } = server.address()
  return {
    host: `http://127.0.0.1:${port}`,
    requests,
    close: () => new Promise((r) => server.close(r)),
  }
}

const chunk = (message) => `${JSON.stringify({ message, done: false })}\n`
const last = (message) => `${JSON.stringify({ message, done: true })}\n`

function collector() {
  const frames = []
  return { frames, send: (msg) => frames.push(msg) }
}

function turns(...items) {
  return (async function* () {
    for (const item of items) yield item
  })()
}

test('tool definitions convert to the shape /api/chat expects', () => {
  const tools = buildOllamaTools({ workspace: process.cwd() })
  assert.ok(tools.length >= 10)
  assert.ok(!tools.some((t) => t.name === 'display'), 'display is folded into blade')
  const names = tools.map((t) => t.name)
  for (const expected of ['blade', 'ui_theme', 'read_file', 'web_search', 'web_fetch']) {
    assert.ok(names.includes(expected), `missing ${expected}`)
  }
  for (const def of tools) {
    const wire = toOllamaTool(def)
    assert.equal(wire.type, 'function')
    assert.equal(typeof wire.function.name, 'string')
    assert.equal(wire.function.parameters.type, 'object')
    assert.equal(wire.function.parameters.$schema, undefined)
    // Long prose is shortened: the schemas must fit a small model's context.
    assert.ok(
      wire.function.description.length <= 420,
      `${def.name} description is ${wire.function.description.length} chars`,
    )
  }
})

test('runs a tool call, feeds the result back, then speaks', async () => {
  const fake = await fakeOllama([
    last({
      role: 'assistant',
      content: '',
      tool_calls: [{ function: { name: 'ui_theme', arguments: { accent: '#ff0000' } } }],
    }),
    chunk({ role: 'assistant', content: 'Red' }) +
      chunk({ role: 'assistant', content: ', sir.' }) +
      last({ role: 'assistant', content: '' }),
  ])

  const ui = []
  const { frames, send } = collector()
  const tools = buildOllamaTools({
    workspace: process.cwd(),
    emitUi: (op, args) => ui.push({ op, args }),
  })
  const brain = createOllamaBrain({
    send,
    systemPrompt: 'You are JARVIS.',
    tools,
    model: 'test-model',
    host: fake.host,
  })

  await brain.run(turns({ text: 'make it red', id: 'ask-1' }))
  await fake.close()

  assert.deepEqual(ui, [{ op: 'patch', args: { accent: '#ff0000' } }])
  assert.equal(fake.requests.length, 2)
  // The second request must carry the assistant tool call and its result.
  const second = fake.requests[1].messages
  const call = second.find((m) => m.role === 'assistant' && m.tool_calls)
  const result = second.find((m) => m.role === 'tool')
  assert.equal(call.tool_calls[0].function.name, 'ui_theme')
  assert.equal(result.tool_name, 'ui_theme')
  assert.match(result.content, /retinted/i)

  const text = frames.filter((f) => f.type === 'text').map((f) => f.delta).join('')
  assert.equal(text, 'Red, sir.')
  const done = frames.find((f) => f.type === 'done')
  assert.equal(done.text, 'Red, sir.')
  assert.equal(done.ask, 'ask-1')
  assert.ok(frames.some((f) => f.type === 'tool' && f.name === 'ui_theme'))
  assert.ok(frames.every((f) => f.ask === 'ask-1'))
})

test('a barge-in stops the stream and never reports a failure', async () => {
  // A reply that arrives and then keeps the connection open, as a real
  // generation does while it is still producing tokens.
  const server = createServer(async (req, res) => {
    for await (const _ of req) void _
    res.writeHead(200, { 'content-type': 'application/x-ndjson' })
    res.write(chunk({ role: 'assistant', content: 'Once upon a time' }))
    // Deliberately never ends; the brain must abort the fetch, not wait.
  })
  server.listen(0, '127.0.0.1')
  await once(server, 'listening')
  const host = `http://127.0.0.1:${server.address().port}`

  const { frames, send } = collector()
  const brain = createOllamaBrain({
    send,
    systemPrompt: 'You are JARVIS.',
    tools: buildOllamaTools({ workspace: process.cwd() }),
    model: 'test-model',
    host,
  })

  const running = brain.run(turns({ text: 'tell me a story', id: 'ask-2' }))
  await new Promise((r) => setTimeout(r, 120))
  const stopped = Date.now()
  await brain.interrupt()
  const elapsed = Date.now() - stopped
  brain.close()
  await Promise.race([running, new Promise((r) => setTimeout(r, 2000))])
  server.closeAllConnections?.()
  await new Promise((r) => server.close(r))

  assert.ok(elapsed < 1000, `interrupt took ${elapsed}ms`)
  assert.equal(frames.filter((f) => f.type === 'done').length, 0)
  assert.equal(frames.filter((f) => f.type === 'error').length, 0)
})

test('an unreachable model becomes a spoken sentence, not a stack trace', async () => {
  const { frames, send } = collector()
  const brain = createOllamaBrain({
    send,
    systemPrompt: 'You are JARVIS.',
    tools: buildOllamaTools({ workspace: process.cwd() }),
    model: 'test-model',
    host: 'http://127.0.0.1:1',
  })

  await brain.run(turns({ text: 'hello', id: 'ask-3' }))
  const error = frames.find((f) => f.type === 'error')
  assert.ok(error)
  assert.match(error.message, /not answering/i)
  assert.equal(error.ask, 'ask-3')
})

test('the bridge banner names the configured model', async () => {
  const child = spawn(process.execPath, [BRIDGE], {
    env: {
      ...process.env,
      JARVIS_BRIDGE_PORT: '0',
      JARVIS_OLLAMA_MODEL: 'test-model:1b',
      JARVIS_OLLAMA_HOST: 'http://127.0.0.1:9',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
  })

  let log = ''
  try {
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error(`no banner: ${log}`)), 10_000)
      const onData = (d) => {
        log += d.toString()
        if (log.includes('brain ollama')) {
          clearTimeout(timer)
          resolve()
        }
      }
      child.stdout.on('data', onData)
      child.stderr.on('data', onData)
      child.on('exit', (code) => reject(new Error(`exited ${code}: ${log}`)))
    })
  } finally {
    child.kill()
  }

  assert.match(log, /brain ollama · test-model:1b · http:\/\/127\.0\.0\.1:9/)
})

test('running out of steps on a tool round still produces an answer', async () => {
  // maxSteps is 1: the only permitted step returns a tool call. The tool runs,
  // but the model has not seen its result — the brain must take one more pass
  // (without tools) so the turn does not end with an empty `done`.
  const fake = await fakeOllama([
    last({
      role: 'assistant',
      content: '',
      tool_calls: [{ function: { name: 'ui_theme', arguments: { accent: '#00ff00' } } }],
    }),
    last({ role: 'assistant', content: 'Done, sir.' }),
  ])

  const { frames, send } = collector()
  const brain = createOllamaBrain({
    send,
    systemPrompt: 'You are JARVIS.',
    tools: buildOllamaTools({ workspace: process.cwd() }),
    model: 'test-model',
    host: fake.host,
    maxSteps: 1,
  })

  await brain.run(turns({ text: 'go green', id: 'ask-4' }))
  await fake.close()

  assert.equal(fake.requests.length, 2)
  const done = frames.find((f) => f.type === 'done')
  assert.equal(done.text, 'Done, sir.')
  // The final pass must not advertise tools, or the model can loop again.
  assert.equal(fake.requests[1].tools, undefined)
})

test('two identical tool calls in one message both run', async () => {
  const fake = await fakeOllama([
    last({
      role: 'assistant',
      content: '',
      tool_calls: [
        { function: { name: 'ui_theme', arguments: { accent: '#ff0000' } } },
        { function: { name: 'ui_theme', arguments: { accent: '#ff0000' } } },
      ],
    }),
    last({ role: 'assistant', content: 'Twice.' }),
  ])

  const ui = []
  const { frames, send } = collector()
  const brain = createOllamaBrain({
    send,
    systemPrompt: 'You are JARVIS.',
    tools: buildOllamaTools({
      workspace: process.cwd(),
      emitUi: (op, args) => ui.push({ op, args }),
    }),
    model: 'test-model',
    host: fake.host,
  })

  await brain.run(turns({ text: 'twice', id: 'ask-5' }))
  await fake.close()

  assert.equal(frames.filter((f) => f.type === 'tool').length, 2)
  assert.equal(ui.length, 2)
})

test('search_files cannot read credential files that read_file refuses', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'jarvis-search-'))
  try {
    await writeFile(join(dir, 'note.txt'), 'SECRET_MARKER is in the open\n')
    await writeFile(join(dir, '.env'), 'SECRET_MARKER=super-secret\n')

    const tools = buildOllamaTools({ workspace: dir })
    const search = tools.find((t) => t.name === 'search_files')
    const res = await search.handler({ pattern: 'SECRET_MARKER', path: dir })
    const text = res.content.map((c) => c.text).join('\n')

    assert.match(text, /note\.txt/, 'the ordinary file should be found')
    assert.doesNotMatch(text, /\.env/, 'the credential file must be skipped')
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('list_files refuses a pattern that climbs out of the folder', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'jarvis-list-'))
  try {
    const tools = buildOllamaTools({ workspace: dir })
    const list = tools.find((t) => t.name === 'list_files')
    await assert.rejects(() => list.handler({ path: dir, pattern: '../*' }), /stay inside/)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('destructive commands are recognised, harmless ones are not', () => {
  for (const command of [
    'rm -rf ~',
    'del important.txt',
    'format C:',
    'shutdown /s /t 0',
    'git reset --hard HEAD',
    'Remove-Item -Recurse C:\\Users',
    'taskkill /IM chrome.exe',
  ]) {
    assert.equal(isDestructiveCommand(command), true, command)
  }
  for (const command of [
    'Get-Process | Format-Table',
    'ls -la',
    'git status',
    'npm run build',
    'echo hello',
  ]) {
    assert.equal(isDestructiveCommand(command), false, command)
  }
})

test('shell and write tools exist only when full access is granted', () => {
  const names = (opts) =>
    buildOllamaTools({ workspace: process.cwd(), ...opts }).map((t) => t.name)

  assert.ok(!names({}).includes('run_command'))
  assert.ok(!names({}).includes('write_file'))
  assert.ok(names({ writes: true }).includes('write_file'))
  assert.ok(names({ shell: true }).includes('run_command'))
})

test('a destructive command is refused when the user declines', async () => {
  const tools = buildOllamaTools({
    workspace: process.cwd(),
    shell: true,
    confirm: async () => false,
  })
  const run = tools.find((t) => t.name === 'run_command')
  await assert.rejects(() => run.handler({ command: 'rm -rf /tmp/jarvis-nope' }), /declined/)
})

test('a benign command runs without asking', async () => {
  let asked = 0
  const tools = buildOllamaTools({
    workspace: process.cwd(),
    shell: true,
    confirm: async () => {
      asked += 1
      return true
    },
  })
  const run = tools.find((t) => t.name === 'run_command')
  const res = await run.handler({
    command: process.platform === 'win32' ? 'Write-Output hello' : 'echo hello',
  })
  const text = res.content.map((c) => c.text).join('\n')
  assert.match(text, /hello/)
  assert.equal(asked, 0)
})

test('overwriting a file asks, and a refusal leaves it untouched', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'jarvis-write-'))
  try {
    await writeFile(join(dir, 'a.txt'), 'old', 'utf8')
    let asked = 0
    const tools = buildOllamaTools({
      workspace: dir,
      writes: true,
      confirm: async () => {
        asked += 1
        return false
      },
    })
    const write = tools.find((t) => t.name === 'write_file')
    await assert.rejects(
      () => write.handler({ path: join(dir, 'a.txt'), content: 'new' }),
      /declined/,
    )
    assert.equal(asked, 1)
    assert.equal(await readFile(join(dir, 'a.txt'), 'utf8'), 'old')
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test('creating a new file needs no confirmation', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'jarvis-write-'))
  try {
    let asked = 0
    const tools = buildOllamaTools({
      workspace: dir,
      writes: true,
      confirm: async () => {
        asked += 1
        return false
      },
    })
    const write = tools.find((t) => t.name === 'write_file')
    await write.handler({ path: join(dir, 'new.txt'), content: 'hello' })
    assert.equal(asked, 0)
    assert.equal(await readFile(join(dir, 'new.txt'), 'utf8'), 'hello')
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})
