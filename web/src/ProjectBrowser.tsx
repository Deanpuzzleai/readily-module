import { useEffect, useReducer, useRef, useState, useSyncExternalStore, type ReactNode } from 'react'
import { ArrowLeft, Check, CircleAlert, CirclePause, CircleStop, ExternalLink, LoaderCircle } from 'lucide-react'
import { EvidenceDesk } from './EvidenceDesk'
import { Brand } from './Brand'
import type { EvidenceData } from './evidence'
import { ProjectHome } from './ProjectHome'
import { ProjectFiles } from './ProjectFiles'
import { isRunning, statusLabels, type Listing, type Project } from './projects'
import { RunControls } from './RunControls'
import { onSessionChange, projectFetch, resumeSession, sessionPaused } from './session'
import './progress.css'

type Results = Omit<EvidenceData, 'project'>
type Update = {
  project: Project, cursor:number, base?: Results,
  forms: EvidenceData['forms'], guideReviews: EvidenceData['guideReviews'],
}
type Review = {project:Project, data?:Results, cursor:number, receiving:boolean}

function Preparation({project:p, message, actions}:{project?:Project, message:string, actions:ReactNode}) {
  const failed = p?.status==='failed'
  const cancelled = p?.status==='cancelled'
  const paused = p?.status==='paused'
  const stopping = p?.status==='pausing' || p?.status==='cancelling'
  const Icon = failed || message ? CircleAlert : paused || p?.status==='pausing' ? CirclePause :
    cancelled || p?.status==='cancelling' ? CircleStop : LoaderCircle
  const stages = ['Reading PDFs','Building index','Extracting items','Finding evidence']
  const current = stages.indexOf(p?.stage ?? '')
  return <div className="preparation">
    <header><div className="nav">
      <Brand/>
      <a href="#projects" className="link"><ArrowLeft size={15}/>Projects</a>
    </div></header>
    <section className="panel" aria-live="polite">
      <div className="prep-head">
        <div className="prep-symbol"><Icon size={24}/></div>
        {actions}
      </div>
      <h1>{p?.name ?? (message ? 'Project unavailable' : 'Opening project')}</h1>
      {p && <ProjectFiles project={p}/>}
      {p && (paused || cancelled || stopping) &&
        <h2 className="prep-state">{statusLabels[p.status]}</h2>}
      <p>{message || p?.error || p?.detail || 'Checking progress…'}</p>
      {p && !failed && !cancelled && <>
        <ol>{stages.map((stage,i)=><li key={stage} className={i<current?'finished':i===current?'current':''}>
          <span>{i<current?<Check size={14}/>:i+1}</span>
          {stage}
          {i===current && !!p.total && <small>{p.done} / {p.total}</small>}
        </li>)}</ol>
        {(!paused && !stopping || !!p.total) &&
          <progress aria-label={p.stage} max={p.total || 1} value={p.total ? p.done : undefined}/>}
        {paused ? <p className="muted">{p.resumeNote}</p> :
          stopping ? <p className="muted">Waiting for current work to stop.</p> :
          <p className="muted">Review opens as soon as the first item is ready. You can return from Projects at any time.</p>}
      </>}
      {p?.warnings.map(w=><p className="caution" key={w}>{w}</p>)}
      {(failed || cancelled || (!p && message)) && <a className="primary" href="#projects">Back to projects</a>}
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
  const [attempt, refresh] = useReducer(n=>n+1,0)
  const latest = useRef<Review>(undefined)
  useEffect(()=>{
    if (!attempt) {
      document.title = (id ? 'Opening project' : 'Projects') + ' · Readily'
      window.scrollTo(0,0)
    }
    const ctrl = new AbortController()
    let timer:number, stream:EventSource|undefined
    // A control request refreshes the subscription, never the already edited rows.
    let cursor=latest.current?.cursor ?? 0, data=latest.current?.data
    const path = '/api/projects' + (id ? '/'+id : '')
    function apply(change:Update) {
      if (ctrl.signal.aborted) return false
      const p = change.project
      if (p.id!==id || change.cursor!==cursor+change.forms.length+change.guideReviews.length) throw Error()
      const initial = data ?? change.base
      const pending = change.cursor < p.forms+p.guides
      if (initial) data={
        ...initial,
        forms:change.forms.length ? initial.forms.concat(change.forms) : initial.forms,
        guideReviews:change.guideReviews.length ? initial.guideReviews.concat(change.guideReviews) : initial.guideReviews,
      }
      cursor=change.cursor
      latest.current={project:p,data,cursor,receiving:pending}
      setReview(latest.current)
      warn('')
      // Paused streams close. Check for a resume from another reviewer without
      // reopening a stream repeatedly or missing the last page of ready results.
      if (pending) return true
      if (p.status==='paused') timer=window.setTimeout(poll,8000)
      return isRunning(p.status) || p.status==='uploading'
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
        if (ctrl.signal.aborted) return
        if (id && response.status===404) {
          latest.current=undefined
          setReview(undefined)
          warn('This project may have been deleted. Check the project list.')
          return
        }
        if (!response.ok) throw Error()
        if (!id) {
          const list:Listing = await response.json()
          if (ctrl.signal.aborted) return
          setListing(list)
          warn('')
          timer=window.setTimeout(poll, list.projects.some(p=>isRunning(p.status))?2000:15000)
          return
        }
        if (!apply(await response.json()) || ctrl.signal.aborted) return
        stream=new EventSource(path+'/events?after='+cursor)
        const current = stream
        stream.onmessage=event=>{
          try {
            if (!apply(JSON.parse(event.data))) current.close()
          } catch {retry()}
        }
        stream.onerror=retry
      } catch {retry()}
    }
    void poll()
    return ()=>{ctrl.abort();stream?.close();window.clearTimeout(timer)}
  },[id,attempt])
  if (!id && listing) return <>
    {message && <div role="alert" className="caution">{message}</div>}
    <ProjectHome {...listing} onDeleted={key=>{
      setListing(current=>current && {...current,projects:current.projects.filter(p=>p.id!==key)})
      refresh()
    }}/>
  </>
  function onChange(updated?:Project) {
    // Show the acknowledged state even if reconnecting is slow. Don't roll back
    // a newer transition already delivered by the event stream.
    const current = latest.current
    if (updated && current && current.project.status===review?.project.status &&
        updated.forms+updated.guides>=current.cursor) {
      latest.current={...current,project:updated,receiving:updated.forms+updated.guides>current.cursor}
      setReview(latest.current)
    }
    refresh()
  }
  const actions = review && <RunControls project={review.project} refresh={onChange}/>
  if (review?.data) {
    const {project, data,receiving} = review
    const scope = {id:project.id, name:project.name, partial:receiving || project.status !== 'complete'}
    return <EvidenceDesk data={{...data,project:scope}} project={receiving && project.status==='complete' ? {...project,status:'processing',
      stage:'Receiving completed items',detail:'',done:review.cursor} : project} reconnecting={!!message} actions={actions}/>
  }
  if (!id && !message) return <p className="notice">Opening projects…</p>
  return <Preparation project={review?.project} message={message} actions={actions}/>
}
