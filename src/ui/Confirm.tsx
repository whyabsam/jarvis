import { useEffect } from 'react'
import { useStore } from '../store'
import { answerConfirm } from '../lib/brain'

/**
 * The safety gate.
 *
 * The bridge pauses a destructive tool before it runs and sends the exact
 * command or path. Nothing has happened yet, so every way out of this dialog is
 * safe: Escape, the backdrop, or closing the page all refuse. Allow is a
 * deliberate click, never a stray Enter — the typing field is often focused
 * when a confirmation arrives, and a keystroke meant for a message must not
 * delete a folder.
 */
export function Confirm() {
  const req = useStore((s) => s.confirm)
  const setConfirm = useStore((s) => s.setConfirm)

  useEffect(() => {
    if (!req) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return
      e.preventDefault()
      setConfirm(null)
      answerConfirm(req.id, false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [req, setConfirm])

  if (!req) return null

  const answer = (allow: boolean) => {
    setConfirm(null)
    answerConfirm(req.id, allow)
  }

  return (
    <div
      className="confirm"
      role="dialog"
      aria-modal="true"
      aria-label="Confirmation required"
      onPointerDown={(e) => {
        // Only the backdrop itself; a press inside the card is not a refusal.
        if (e.target === e.currentTarget) answer(false)
      }}
    >
      <div className="confirm-card">
        <div className="confirm-kicker">
          <span className="spinner" />
          confirmation required
        </div>
        <div className="confirm-title">{req.title}</div>
        <pre className="confirm-detail">{req.detail}</pre>
        {req.risk && <p className="confirm-risk">{req.risk}</p>}
        <div className="confirm-actions">
          <button type="button" className="confirm-btn" onClick={() => answer(false)}>
            Cancel <kbd>Esc</kbd>
          </button>
          <button
            type="button"
            className="confirm-btn confirm-allow"
            onClick={() => answer(true)}
          >
            Allow
          </button>
        </div>
      </div>
    </div>
  )
}
