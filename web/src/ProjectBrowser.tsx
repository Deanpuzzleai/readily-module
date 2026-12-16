import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { ArrowLeft, Check, CircleAlert, ExternalLink, LoaderCircle } from 'lucide-react'
import { EvidenceDesk } from './EvidenceDesk'
import { Brand } from './Brand'
import type { EvidenceData } from './evidence'
import { ProjectHome } from './ProjectHome'
import { ProjectFiles } from './ProjectFiles'
import type { Listing, Project } from './projects'
import { onSessionChange, projectFetch, resumeSession, sessionPaused } from './session'
import './progress.css'

type Results = Omit<EvidenceData, 'project'>
type Update = {
  project: Project, cursor:number, base?: Results,
  forms: EvidenceData['forms'], guideReviews: EvidenceData['guideReviews'],
}
type Review = {project:Project, data?:Results}

function Preparation({project:p, message}:{project?:Project, message:string}) {
  const failed = p?.status==='failed'
  const stages = ['Reading PDFs','Building index','Extracting items','Finding evidence']
  const current = stages.indexOf(p?.stage ?? '')
  return <div className="preparation">
    <header><div className="nav">
      <Brand/>
      <a href="#projects" className="link"><ArrowLeft size={15}/>Projects</a>
    </div></header>
    <section className="panel" aria-live="polite">
      <div className="prep-symbol">{failed || message ? <CircleAlert size={24}/> : <LoaderCircle size={24}/>}</div>
      <h1>{p?.name ?? 'Opening project'}</h1>
      {p && <ProjectFiles project={p}/>}
      <p>{message || p?.error || p?.detail || 'Checking progress…'}</p>
      {p && !failed && <>
        <ol>{stages.map((stage,i)=><li key={stage} className={i<current?'finished':i===current?'current':''}>
          <span>{i<current?<Check size={14}/>:i+1}</span>
          {stage}
          {i===current && !!p.total && <small>{p.done} / {p.total}</small>}
        </li>)}</ol>
        <progress aria-label={p.stage} max={p.total || 1} value={p.total ? p.done : undefined}/>
        <p className="muted">Review opens as soon as the first item is ready. You can return from Projects at any time.</p>
      </>}
      {p?.warnings.map(w=><p className="caution" key={w}>{w}</p>)}
      {failed && <a className="primary" href="#projects">Back to projects</a>}
    </section>
  </div>
}

function SessionNotice() {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(()=>{dialog.current?.showModal()},[])
  return <dialog ref={dialog} className="prep-login" aria-labelledby="session-heading" onCancel={e=>e.preventDefault()}>
    <h2 id="session-heading">Sign in to continue</h2>
    <p>Your session expired. Keep this tab open to preserve your work. The sign-in link opens a new tab. When you’re signed in, come back here and select Resume.</p>
    <div className="row">
      <a className="link" href="/" target="_blank" rel="noopener noreferrer">Sign in again<ExternalLink size={15}/></a>
      <button className="primary" onClick={resumeSession}>Resume</button>
    </div>
  </dialog>
}

type Props = {id?:string}
export function Projects(props:Props) {
  const paused = useSyncExternalStore(onSessionChange,sessionPaused)
  return <><ProjectView {...props}/>{paused && <SessionNotice/>}</>
}

function ProjectView({id}:Props) {
  const [listing, setListing] = useState<Listing>()
  const [review, setReview] = useState<Review>()
  const [message, warn] = useState('')
  useEffect(()=>{
    document.title = (id ? 'Opening project' : 'Projects') + ' · Readily'
    window.scrollTo(0,0)
    const ctrl = new AbortController()
    let timer:number, cursor=0, data:Results|undefined, stream:EventSource|undefined
    const path = '/api/projects' + (id ? '/'+id : '')
    function apply(change:Update) {
      const p = change.project
      if (p.id!==id || change.cursor!==cursor+change.forms.length+change.guideReviews.length) throw Error()
      const initial = data ?? change.base
      const pending = change.cursor < p.forms+p.guides
      const project:Project = pending ? {...p, status:'processing', stage:'Finding evidence',
        detail:'Receiving completed items',done:change.cursor} : p
      if (initial) data={
        ...initial,
        forms:change.forms.length ? initial.forms.concat(change.forms) : initial.forms,
        guideReviews:change.guideReviews.length ? initial.guideReviews.concat(change.guideReviews) : initial.guideReviews,
      }
      cursor=change.cursor
      setReview({project,data})
      warn('')
      return ['queued','processing','uploading'].includes(project.status)
    }
    function retry() {
      stream?.close()
      if (!ctrl.signal.aborted) {
        warn('Connection interrupted. Retrying…')
        window.clearTimeout(timer)
        timer=window.setTimeout(poll, 1800)
      }
    }
    async function poll() {
      try {
        const response = await projectFetch(path+(id ? '?after='+cursor : ''), {signal:ctrl.signal,cache:'no-store'})
        if (id && response.status===404) {
          warn('Project unavailable. Check the project list.')
          return
        }
        if (!response.ok) throw Error()
        if (!id) {
          const list:Listing = await response.json()
          setListing(list)
          warn('')
          timer=window.setTimeout(poll, list.projects.some(p=>['queued','processing'].includes(p.status))?2000:15000)
          return
        }
        if (!apply(await response.json()) || ctrl.signal.aborted) return
        stream=new EventSource(path+'/events?after='+cursor)
        stream.onmessage=event=>{
          try {
            if (!apply(JSON.parse(event.data))) stream?.close()
          } catch {retry()}
        }
        stream.onerror=retry
      } catch {retry()}
    }
    void poll()
    return ()=>{ctrl.abort();stream?.close();window.clearTimeout(timer)}
  },[id])
  if (!id && listing) return <>
    {message && <div role="alert" className="caution">{message}</div>}
    <ProjectHome {...listing}/>
  </>
  if (review?.data) {
    const {project, data} = review
    const scope = {id:project.id, name:project.name, partial:project.status !== 'complete'}
    return <EvidenceDesk data={{...data,project:scope}} project={project} reconnecting={!!message}/>
  }
  if (!id && !message) return <p className="notice">Opening projects…</p>
  return <Preparation project={review?.project} message={message}/>
}
