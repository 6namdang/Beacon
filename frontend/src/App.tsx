import { Link, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import Explorer from './pages/Explorer'
import ProjectDetail from './pages/ProjectDetail'
import Projects from './pages/Projects'

function Header() {
  const { pathname } = useLocation()
  return (
    <header className="sticky top-0 z-30 bg-canvas/85 backdrop-blur border-b border-line">
      <div className="max-w-[1400px] mx-auto px-6 h-12 flex items-center gap-5">
        <Link to="/" className="flex items-center gap-2 font-semibold tracking-tight">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden>
            <circle cx="8" cy="8" r="3" fill="var(--color-consensus)" />
            <circle cx="8" cy="8" r="6.5" fill="none" stroke="var(--color-consensus)"
                    strokeOpacity=".35" />
          </svg>
          BEACON
        </Link>
        <nav className="flex items-center gap-4 text-[13px]">
          <Link to="/" className={pathname === '/' ? 'text-ink font-medium' : 'text-muted hover:text-ink'}>
            Projects
          </Link>
          <a href="/api/docs" target="_blank" rel="noreferrer" className="text-muted hover:text-ink">
            API
          </a>
        </nav>
        <span className="ml-auto text-[11px] text-faint hidden sm:inline">
          Base Editor Analysis and CONsensus
        </span>
      </div>
    </header>
  )
}

export default function App() {
  return (
    <div className="min-h-full">
      <Header />
      <main>
        <Routes>
          <Route path="/" element={<Projects />} />
          <Route path="/projects/:projectId" element={<ProjectDetail />} />
          <Route path="/runs/:runId" element={<Explorer />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  )
}
