import { Component, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.tsx'

/**
 * The last line of defence.
 *
 * If anything in the tree throws while rendering, React unmounts the whole
 * application and leaves a black page — no message, no way back except a
 * reload the user has to guess at. That is exactly the failure this project
 * must not have: a voice assistant whose face disappears silently looks
 * dead even when the bridge is answering perfectly.
 *
 * The boundary renders a readable fault screen with a reload button instead,
 * and logs the error so the cause is not swallowed.
 */
class RootBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state: { error: Error | null } = { error: null }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error) {
    console.error('[jarvis] the interface crashed', error)
  }

  render() {
    if (!this.state.error) return this.props.children
    return (
      <div
        style={{
          position: 'fixed',
          inset: 0,
          display: 'grid',
          placeItems: 'center',
          background: '#01060c',
          color: '#8fd6d6',
          fontFamily: 'ui-monospace, monospace',
          textAlign: 'center',
          padding: 24,
        }}
      >
        <div style={{ maxWidth: 520 }}>
          <div style={{ letterSpacing: '0.32em', fontSize: 13, marginBottom: 14 }}>
            INTERFACE FAULT
          </div>
          <p style={{ opacity: 0.72, fontSize: 13, lineHeight: 1.6, margin: '0 0 20px' }}>
            The interface hit an error and stopped drawing. The bridge may still be
            running. Reload to bring it back.
          </p>
          <button
            type="button"
            onClick={() => location.reload()}
            style={{
              font: 'inherit',
              letterSpacing: '0.16em',
              padding: '9px 18px',
              color: 'inherit',
              background: 'transparent',
              border: '1px solid currentColor',
              cursor: 'pointer',
            }}
          >
            RELOAD
          </button>
        </div>
      </div>
    )
  }
}

// Deliberately no StrictMode: its double-invoked effects would open the
// microphone and arm the wake-word engine twice, and the second subscription
// steals the audio stream from the first.
createRoot(document.getElementById('root')!).render(
  <RootBoundary>
    <App />
  </RootBoundary>,
)
