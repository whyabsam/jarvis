import { useState } from 'react'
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
  const phase = useStore((s) => s.phase)
  const ready = phase !== 'offline' && phase !== 'boot'

  const submit = () => {
    const said = text.trim()
    if (!said || !ready) return
    setText('')
    onSubmit(said)
  }

  return (
    <form
      className="prompt"
      onSubmit={(e) => {
        e.preventDefault()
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
