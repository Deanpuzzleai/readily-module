import { useSyncExternalStore } from 'react'
import { createRoot } from 'react-dom/client'
import './style.css'
import './workspace.css'
import { Projects } from './ProjectBrowser'

function onNavigate(notify: () => void) {
  window.addEventListener('hashchange', notify)
  return () => window.removeEventListener('hashchange', notify)
}

function projectId() {
  return location.hash.match(/^#project\/([a-f0-9]{32})(?:\/|$)/)?.[1]
}

function App() {
  // Only a project change remounts the workspace. Item navigation keeps drafts in place.
  const id = useSyncExternalStore(onNavigate, projectId)
  return <Projects key={id ?? 'home'} id={id}/>
}

createRoot(document.getElementById('root')!).render(<App/>)
