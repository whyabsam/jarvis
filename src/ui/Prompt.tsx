import { useRef, useState } from 'react'
import { useStore } from '../store'

/**
 * The typing area.
 *
 * Voice is the point of JARVIS, but it is also the flakiest part of any
 * browser: a noisy room, an accent, or a browser whose speech backend is
 * blocked (Brave) leaves the whole interface mute. A text field is the
 * fallback that keeps the brain reachable — and, while developing, it is much
 * faster to type a tool request than to say it five times.
 *
 * It is the same turn either way: the caller runs the text through `respond`,
 * so the transcript, the HUD tools and the spoken answer are identical.
 */
export function Prompt({ onSubmit }: { onSubmit: (text: string) => void }) {
  const [text, setText] = useState('')
  const composing = useRef(false)
  const phase = useStore((s) => s.phase)
  const ready = phase !== 'offline' && phase !== 'boot'

  const submit = () => {
    // Enter to confirm a CJK/IME candidate must not send the half-composed
    // string as a turn.
    if (composing.current) return
    const said = text.trim()
    if (!said) return
    // Re-read the phase rather than trusting the render: if it flipped to
    // offline/boot in between, clearing the field would lose the text with no
    // turn to show for it.
    const now = useStore.getState().phase
    if (now === 'offline' || now === 'boot') return
    setText('')
    onSubmit(said)
  }

  return (
    <form
      className="prompt"
      onSubmit={(e) => {
        e.preventDefault()
        if ((e.nativeEvent as unknown as InputEvent)?.isComposing) return
        submit()
      }}
    >
      <span className="prompt-caret" aria-hidden="true">
        ›
      </span>
      <input
        className="prompt-input"
        value={text}
        onChange={(e) => setText(e.target.value)}
        onCompositionStart={() => {
          composing.current = true
        }}
        onCompositionEnd={() => {
          composing.current = false
        }}
        // Escape hands the keyboard back to the shortcut layer without
        // closing the field, so the next keypress is G, V or Space again.
        onKeyDown={(e) => {
          if (e.key === 'Escape') {
            e.preventDefault()
            e.currentTarget.blur()
          }
        }}
        placeholder={ready ? 'Type a message…' : 'Initialise to type'}
        aria-label="Message JARVIS"
        autoComplete="off"
        spellCheck={false}
        disabled={!ready}
      />
      <span className="prompt-hint" aria-hidden="true">
        ENTER
      </span>
    </form>
  )
}
