import { useEffect, useRef, useState } from 'react'
import {
  ArrowRight, BookOpen, Check, ChevronDown, ChevronRight, ClipboardList,
  FileText, FolderOpen, FolderUp, Cloud, HardDrive, LoaderCircle, LogOut, Mail, Plus, Trash2, Users, X,
} from 'lucide-react'
import { canUseAI, canUseOpenAI, isRunning, statusLabels, type Listing, type Project, type Role } from './projects'
import { Brand } from './Brand'
import { DeleteProject } from './DeleteProject'
import { collectFiles, droppedFiles, emptyFiles, fileSummary, regulatory, sizeLabel, uploadProject, type DuplicatePrompt } from './intake'
import './projects.css'

const names = {policy:'Policies and procedures', form:'Review forms', guide:'Policy guides', apl:'All Plan Letters'}
const glyphs = {policy:FolderUp, form:ClipboardList, guide:BookOpen, apl:Mail}

function DropArea({role, files, disabled, update, reading, maxMiB}: {
  role:Role, maxMiB:number, files:File[], disabled:boolean, update:(files:File[])=>void, reading:(busy:boolean)=>void,
}) {
  const input = useRef<HTMLInputElement>(null)
  const folder = useRef<HTMLInputElement>(null)
  const [over, hover] = useState(false)
  const [busy, setBusy] = useState(false)
  const [notice, notify] = useState('')
  const policy = role === 'policy'
  const Glyph = glyphs[role]
  const title = names[role]
  const count = files.length
  const browse = () => input.current?.click()

  async function add(source:File[]|Promise<File[]>) {
    setBusy(true)
    reading(true)
    notify('')
    try {
      const result = await collectFiles(files, await source, maxMiB)
      update(result.files)
      notify(result.notice)
    } catch {
      notify('Could not read every entry. Nothing was added. Try choosing the folder or PDFs directly.')
    } finally {
      reading(false)
      setBusy(false)
    }
  }
  function select(e: React.ChangeEvent<HTMLInputElement>) {
    const list = Array.from(e.target.files ?? [])
    e.target.value = ''
    if (list.length) void add(list)
  }

  return <section className={'ph-area ph-' + role} aria-label={title}>
    <input type="file" hidden multiple ref={input} disabled={disabled||busy} accept=".pdf,application/pdf" aria-label={title} onChange={select}/>
    {policy && <input type="file" hidden ref={folder} disabled={disabled||busy} multiple {...{webkitdirectory:''}}
      aria-label="Policy folder" onChange={select}/>}
    <div className={'ph-drop' + (over ? ' over' : '') + (count ? ' picked' : '')}
      onDragOver={e=>{
        e.preventDefault()
        e.dataTransfer.dropEffect = disabled || busy ? 'none' : 'copy'
        hover(!disabled && !busy)
      }}
      onDragLeave={e=>{if (!e.currentTarget.contains(e.relatedTarget as Node|null)) hover(false)}}
      onDrop={e=>{
        e.preventDefault()
        hover(false)
        if (!disabled && !busy) void add(droppedFiles(e.dataTransfer))
      }}>
      {policy ? <>
        <span className="ph-folder"><FolderUp size={29}/></span>
        <div className="ph-library">
          <b>{busy ? 'Reading files…' : count ? count + (count===1 ? ' policy PDF' : ' policy PDFs') : 'Drop a folder or PDFs here'}</b>
          <span>Includes PDFs in subfolders</span>
        </div>
        <div className="ph-pickers">
          <button type="button" className="outline" disabled={disabled||busy} onClick={()=>folder.current?.click()}>
            <FolderOpen size={16}/>Choose folder
          </button>
          <button type="button" className="link" disabled={disabled||busy} onClick={browse}>Browse files</button>
        </div>
      </> : <button type="button" className="ph-add" onClick={browse} disabled={disabled||busy}>
        <span className="ph-glyph"><Glyph size={19}/></span>
        <b>{title}</b>
        <span>{busy ? 'Reading files…' : count ? count + (count===1?' PDF':' PDFs') + ' added' : 'Drop PDFs here'}</span>
        <span className="ph-add-label"><Plus size={14}/>{count ? 'Add more' : 'Add files'}</span>
      </button>}
    </div>
    {!!notice && <p role="status" className="ph-warning">{notice}</p>}
    {!!count && <details className="ph-files">
      <summary title={files[0].name}><FileText size={14}/><span>{count === 1 ? files[0].name : 'View ' + count + ' files'}</span><ChevronDown size={14}/></summary>
      <ul>{files.map((file,i)=><li key={i}>
        <span title={file.webkitRelativePath || file.name}>{file.webkitRelativePath || file.name}</span>
        <button type="button" disabled={disabled||busy} aria-label={'Remove '+file.name} onClick={()=>{
          notify('')
          update(files.filter((_,j)=>j!==i))
        }}><X size={15}/></button>
      </li>)}</ul>
      {count > 1 && <button type="button" className="link" disabled={disabled||busy}
        onClick={()=>{notify('');update([])}}>Remove all {count}</button>}
    </details>}
  </section>
}

type HomeProps = Listing & {onDeleted:(id:string)=>void}

function ProjectLinks({projects, shared, cloud, busy, onDeleted}:HomeProps & {busy:boolean}) {
  const [expanded, show] = useState(false)
  const [selected, select] = useState<Project>()
  // Keep live controls and unfinished deletions reachable before any items are ready.
  const priority = (p:Project)=>Number(isRunning(p.status) || p.status==='deleting')
  const available = projects.filter(p=>p.status!=='uploading').sort((a,b)=>
    priority(b)-priority(a) || b.created.localeCompare(a.created))
  if (!available.length) return null
  return <section className="ph-recent" aria-label="Projects" inert={busy}>
    <div className="row">
      <h2>{shared ? 'Shared projects' : 'Your projects'}</h2>
      {available.length>3 && <button className="link" aria-expanded={expanded} onClick={()=>show(!expanded)}>
        {expanded ? 'Show recent' : 'View all (' + available.length + ')'}<ChevronDown size={15}/>
      </button>}
    </div>
    <div className="ph-projects">
      {available.slice(0,expanded ? available.length : 3).map(p=>{
        const n = p.forms+p.guides
        const retry = p.status==='deleting'
        const label = (retry ? 'Retry deletion of ' : 'Delete project ')+p.name
        const info = <>
          <span className={'ph-dot '+p.status}/>
          <span><b>{p.name}</b>
            <small>{retry ? 'Retry deletion' : statusLabels[p.status]+' · '+n+(n===1?' item':' items')+' ready'}</small>
            {isRunning(p.status) && p.total>0 && <progress aria-label={p.stage} value={p.done} max={p.total}/>}
          </span>
        </>
        return <div key={p.id} className="panel ph-card">
          {retry ? <button className="ph-open ph-retry" aria-label={label} aria-haspopup="dialog" onClick={()=>select(p)}>
            {info}<Trash2 size={16}/>
          </button> : <>
            <a className="ph-open" title={p.name} href={'#project/'+p.id}>{info}<ChevronRight size={16}/></a>
            <button className="ph-delete" aria-label={label} title="Delete project"
              aria-haspopup="dialog" onClick={()=>select(p)}><Trash2 size={16}/></button>
          </>}
        </div>
      })}
    </div>
    {selected && <DeleteProject project={selected} cloud={cloud} shared={shared}
      close={()=>select(undefined)} onDeleted={onDeleted}/>}
  </section>
}

function DuplicateReview({name,error,choose}:DuplicatePrompt) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(()=>{dialog.current?.showModal()},[])
  return <dialog ref={dialog} className="ph-duplicate" aria-labelledby="duplicate-heading" aria-describedby="duplicate-info"
    onCancel={e=>{e.preventDefault();choose('cancel')}}>
    <h2 id="duplicate-heading">These files were already reviewed</h2>
    <p id="duplicate-info">Open <strong>{name}</strong> to see its results and saved work.
      A new review runs the analysis again and keeps decisions separate.</p>
    {error && <p className="error" role="alert">{error}</p>}
    <div className="row">
      <button type="button" className="primary" onClick={()=>choose('reuse')}>Open existing review</button>
      <button type="button" className="outline" onClick={()=>choose('fresh')}>Run new review</button>
      <button type="button" className="subtle" onClick={()=>choose('cancel')}>Cancel</button>
    </div>
  </dialog>
}

export function ProjectHome(listing:HomeProps) {
  const {cloud,shared,aiLimit=0} = listing
  const aiEnabled = listing.aiUncapped===true || aiLimit>0
  const aiAvailable = canUseAI(listing)
  const enableOpenAI = canUseOpenAI(listing)
  const maxMiB=cloud ? 30 : 50
  const [name, changeName] = useState('')
  // Polling can change availability. Only the reviewer can change the selected mode.
  const [mode, setMode] = useState<'text'|'gemini'|'openai'>(aiEnabled ? 'gemini' : 'text')
  const assisted = mode!=='text'
  const openai = mode==='openai'
  const [docs, setDocs] = useState(emptyFiles)
  const [pending, setPending] = useState(0)
  const [sent, setSent] = useState<number|null>(null)
  const [cancelling, setCancelling] = useState(false)
  const [duplicate, setDuplicate] = useState<DuplicatePrompt>()
  const [error, setError] = useState('')
  const controller = useRef<AbortController|null>(null)
  const busy = sent !== null
  const {count, sources, bytes, error:limit} = fileSummary(docs)
  const requirements = [
    {text:'Project name', ok:!!name.trim()},
    {text:'Policy PDFs', ok:!!docs.policy.length, n:docs.policy.length},
    {text:'Regulatory PDFs', ok:!!sources, n:sources},
  ]
  const ready = !limit && !pending && requirements.every(r=>r.ok)
    && (!assisted || aiAvailable) && (!openai || enableOpenAI)

  useEffect(()=>{
    document.title = 'Projects · Readily'
    const avoidNavigation = (e:DragEvent) => { if (e.dataTransfer?.types.includes('Files')) e.preventDefault() }
    window.addEventListener('dragover',avoidNavigation)
    window.addEventListener('drop',avoidNavigation)
    return ()=>{
      window.removeEventListener('dragover',avoidNavigation)
      window.removeEventListener('drop',avoidNavigation)
      controller.current?.abort()
    }
  },[])

  async function submit(e:React.FormEvent) {
    e.preventDefault()
    if (!ready || controller.current) return
    const ctrl = controller.current = new AbortController()
    setSent(0)
    setError('')
    try {
      const id = await uploadProject(name, docs, ctrl.signal, setSent, assisted, openai, setDuplicate)
      if (id && !ctrl.signal.aborted) location.hash = 'project/' + id
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not upload. Please try again.')
    } finally {
      setSent(null)
      setCancelling(false)
      controller.current = null
    }
  }
  const area=(role:Role)=><DropArea key={role} role={role} maxMiB={maxMiB} files={docs[role]} disabled={busy}
    reading={start=>setPending(n=>n+(start?1:-1))}
    update={files=>{setError('');setDocs(d=>({...d,[role]:files}))}}/>

  return <div className="ph">
    <header><div className="nav">
      <Brand home/>
      <span className="crumb">Projects</span>
      <span className="ph-local">{shared ? <><Users size={15}/>Shared workspace</> : cloud
        ? <><Cloud size={15}/>Private workspace</> : <><HardDrive size={15}/>Local workspace</>}</span>
      {shared && <form method="post" action="/auth/logout">
        <button type="submit" className="subtle" disabled={busy}><LogOut size={15}/>Sign out</button>
      </form>}
    </div></header>
    <main>
      {shared && <p className="ph-disclosure"><Users size={17}/><span>
        <strong>Shared workspace.</strong> Anyone with the password can open files, edit drafts and delete projects. Upload only documents cleared for this audience.
      </span></p>}
      <ProjectLinks {...listing} busy={busy}/>
      <div className="ph-heading">
        <h1>New review project</h1>
        <p>Find policy evidence for form questions and regulatory obligations.</p>
      </div>
      <form className="ph-create" onSubmit={submit}>
        <div className="panel ph-setup">
          <label htmlFor="project-name">Project name</label>
          <input id="project-name" type="text" required placeholder="e.g. Medi-Cal policy review 2026"
            maxLength={100} value={name} disabled={busy} onChange={e=>changeName(e.target.value)}/>
          <section className="ph-section">
            <h2>Policies and procedures</h2>
            <p>Choose which policies to search.</p>
            {area('policy')}
          </section>
          <section className="ph-section">
            <h2>Regulatory materials</h2>
            <p>Add a form, guide or All Plan Letter (APL).</p>
            <div className="ph-sources">{regulatory.map(area)}</div>
            <p className="ph-help">Cited APLs add context to form questions. Other APLs are reviewed like guides.</p>
          </section>
        </div>
        <aside>
          <section className="panel ph-summary">
            <h2>Review setup</h2>
            <ul>{requirements.map(r=><li key={r.text}>
              <span role="img" className={'ph-tick'+(r.ok?' ready':'')} aria-label={r.ok?'Added':'Required'}>{r.ok && <Check size={12}/>}</span>
              {r.text}<b>{r.n || ''}</b>
            </li>)}</ul>
            {busy ? <div className="ph-transfer" role="status">
              <span>{cancelling?'Removing uploaded files…':sent===count?'Checking project…':`Uploading ${sent} of ${count} PDFs`}</span>
              <progress value={sent} max={count} aria-label="PDFs uploaded"/>
            </div> : <p>{pending ? 'Checking your files…' :
              count ? count + (count===1?' PDF':' PDFs') + ' · ' + sizeLabel(bytes) : `Text-based PDFs · Up to ${maxMiB} MiB each`}</p>}
            {!busy && aiAvailable && <div className="ph-ai">
              <label>
                <input type="checkbox" checked={assisted} onChange={e=>setMode(e.target.checked?'gemini':'text')}
                  aria-describedby="ph-ai-info"/>AI-assisted review
              </label>
              <p id="ph-ai-info">{assisted
                ? <>Google Cloud (US) embeds PDF text and ranks policy excerpts for each search.
                  {!openai && ' Gemini 3.1 Flash-Lite reviews excerpts.'}</>
                : 'Text search only. No documents are sent to AI providers.'}</p>
              {assisted && (enableOpenAI || openai) && <>
                <label>
                  <input type="checkbox" autoComplete="off" checked={openai}
                    onChange={e=>setMode(e.target.checked?'openai':'gemini')}
                    aria-describedby="ph-openai-info"/>Use OpenAI for this project
                </label>
                <p id="ph-openai-info" role="status">{enableOpenAI
                  ? <>Send questions and PDF excerpts to OpenAI with response storage off.
                    GPT-6.2 Sol expands searches. GPT-6.3 Astra extracts obligations and reviews evidence.</>
                  : 'OpenAI is temporarily unavailable. Wait or deselect it to use Gemini.'}</p>
              </>}
            </div>}
            {!busy && !aiAvailable && (aiEnabled || assisted) && <div className="ph-ai">
              <p id="ph-text-info" role="status">AI-assisted review is temporarily unavailable.
                {assisted ? ' Wait or choose text search to continue.' : ' No documents will be sent to AI providers.'}</p>
              <label>
                <input type="checkbox" checked={!assisted} onChange={e=>setMode(e.target.checked?'text':'gemini')}
                  aria-describedby="ph-text-info"/>Use text search only
              </label>
            </div>}
            {(error || limit) && <div role="alert" className="ph-warning">{limit || error}</div>}
            <button type="submit" className="primary" disabled={!ready||busy}>
              {busy ? <><LoaderCircle size={17} className="ph-spin"/>{cancelling?'Cancelling upload':'Preparing project'}</> : <>Start review<ArrowRight size={17}/></>}
            </button>
            {busy && sent<count && !cancelling && <button type="button" className="subtle" onClick={()=>{
              setCancelling(true)
              controller.current?.abort()
            }}>Cancel upload</button>}
            <p className="ph-help">{!shared && (cloud
              ? 'Files and drafts are saved in Google Cloud. '
              : 'PDFs are searched locally. ')}Review results as they arrive.</p>
          </section>
        </aside>
      </form>
    </main>
    {duplicate && <DuplicateReview {...duplicate}/>}
  </div>
}
