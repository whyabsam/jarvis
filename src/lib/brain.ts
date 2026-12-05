import * as bridge from './bridge'
import type { Blade, ConfirmRequest, Panel } from '../store'

export type { AskHandlers, ConnectionState } from './bridge'

/**
 * The brain.
 *
 * There is one backend: the local bridge, a Node process that runs the Ollama
 * model and gives it the HUD, the workspace and the web. It needs no account
 * and no API key — the model runs on this machine.
 *
 * Everything below is a thin pass-through so the rest of the app imports one
 * module instead of reaching into the socket client directly. That was worth
 * keeping when there were two backends; it is still worth keeping because the
 * alternative is App.tsx knowing which frames arrive on which channel.
 */

/** Conversation state lives in the bridge session, so history is not threaded
 *  through here — the bridge keeps it. */
export async function ask(
  prompt: string,
  handlers: bridge.AskHandlers,
): Promise<{ text: string; tools: string[] }> {
  return bridge.ask(prompt, handlers)
}

export async function warm(): Promise<void> {
  await bridge.warmBridge()
}

/** The bridge reports its server list twice — once on connect, then again with
 *  live status — so the HUD subscribes. */
export function watchServers(fn: (servers: string[]) => void): void {
  bridge.watchServers(fn)
}

/** HUD panels are pushed mid-turn by the `blade` tool, not returned by ask(). */
export function watchPanels(fn: (panel: Panel) => void): void {
  bridge.watchPanels(fn)
}

/** Blades — the big surface — arrive the same way, from the `blade` tool. */
export function watchBlades(fn: (blade: Blade) => void): void {
  bridge.watchBlades(fn)
}

/**
 * Redressing the interface — theme, reactor, orbiting objects, effects — is a
 * bridge capability. The `ui_*` tools live in the bridge's own tool registry
 * and push straight down the open socket, mid-turn.
 */
export function watchUi(fn: (op: string, args: any) => void): void {
  bridge.watchUi(fn)
}

/**
 * The one thing the bridge asks US for.
 *
 * Every other channel here is the bridge volunteering something mid-turn. A
 * camera frame is the exception — the hardware is in the browser and the model
 * is in the bridge — so this handler answers a request rather than receiving a
 * push.
 */
export function watchCapture(
  fn: (req: bridge.CaptureRequest) => Promise<bridge.CaptureResult>,
): void {
  bridge.watchCapture(fn)
}

/** A destructive action the bridge is holding for the user's decision. */
export function watchConfirm(fn: (req: ConfirmRequest) => void): void {
  bridge.watchConfirm(fn)
}

/** Answer that confirmation. */
export function answerConfirm(id: string, allow: boolean): void {
  bridge.answerConfirm(id, allow)
}

/**
 * Barge-in. Stops the answer and settles whatever `ask()` call is outstanding,
 * so the caller's await always returns: the bridge interrupts the model and
 * resolves with the text so far.
 */
export function cancel(): void {
  bridge.cancel()
}

/** The older name for `cancel()`. */
export function interrupt(): void {
  cancel()
}

/** Whether the brain is reachable right now. */
export function isConnected(): boolean {
  return bridge.isConnected()
}

/**
 * Connection state, for the UI.
 *
 * Worth surfacing because the socket *is* the conversation: all of JARVIS's
 * memory of the exchange lives in the session behind it, so a drop wipes the
 * conversation while the transcript on screen still shows it.
 */
export function watchConnection(fn: (state: bridge.ConnectionState) => void): void {
  bridge.watchConnection(fn)
}

/** Labels for the HUD's SYSTEMS rail. */
export function connectedLabels(): string[] {
  return bridge.bridgeServers()
}
