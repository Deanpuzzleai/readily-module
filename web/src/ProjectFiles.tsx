import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { ExternalLink, FolderOpen, Search, X } from 'lucide-react'
import { regulatory, sizeLabel } from './intake'
import type { Project, Role } from './projects'
import { projectFetch } from './session'
import './files.css'

type Upload = {
  id:string, role:Role, name:string, size:number, uploadedAt:string|null, code:string|null,
  totalPages:number|null, eligible:boolean|null, restricted:boolean|null,
}
const order:Role[] = [...regulatory, 'policy']
const type = {policy:'P&P', form:'Review form', guide:'Policy guide', apl:'All Plan Letter'}
const date = new Intl.DateTimeFormat(undefined, {day:'numeric', month:'short', year:'numeric'})
const time = new Intl.DateTimeFormat(undefined, {hour:'numeric', minute:'2-digit', second:'2-digit', timeZoneName:'short'})
const names = new Intl.Collator(undefined,{numeric:true,sensitivity:'base'})

function FileRow({file:f, path, pending}:{file:Upload, path:string, pending:string}) {
  const uploaded = f.uploadedAt && new Date(f.uploadedAt)
  const code = f.code && !f.name.toLowerCase().includes(f.code.toLowerCase()) ? ' · '+f.code : ''
  return <li className="pf-row">
    <div className="pf-name">
      <b>{f.name}</b>
      <span>{type[f.role]}{code}{f.totalPages && ' · ' + f.totalPages + (f.totalPages===1?' page':' pages')}
        {f.eligible===false && <em>Outside review scope</em>}
        {f.restricted && <em>Original withheld</em>}
      </span>
    </div>
    <span className="pf-size">{f.size.toLocaleString()} B</span>
    {uploaded && Number.isFinite(uploaded.getTime()) ? <time dateTime={uploaded.toISOString()}>{date.format(uploaded)} <span>{time.format(uploaded)}</span></time>
      : <span>Upload time unavailable</span>}
    <div className="pf-view">
      {f.eligible===null ? pending :
        f.restricted && !f.eligible ? 'Withheld' :
        <a href={path+'/'+encodeURIComponent(f.id)} target="_blank" rel="noopener noreferrer"
          aria-label={'Open '+(f.restricted?'redacted text of ':'')+f.name+' in a new tab'}>
          {f.restricted ? 'Redacted text' : 'Open PDF'} <ExternalLink size={13}/>
        </a>}
    </div>
  </li>
}

function Inventory({project, close}:{project:Project, close:()=>void}) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [files, setFiles] = useState<Upload[]>()
  const [query, search] = useState('')
  const [filter, select] = useState('')
  const [error, warn] = useState(false)
  const [attempt, retry] = useState(0)
  const path = '/api/projects/'+encodeURIComponent(project.id)+'/files'
  useEffect(()=>{dialog.current?.showModal()},[])
  useEffect(()=>{
    const ctrl = new AbortController()
    warn(false)
    async function load() {
      const response = await projectFetch(path, {signal:ctrl.signal, cache:'no-store'})
      if (!response.ok) throw Error()
      const {files}:{files:Upload[]} = await response.json()
      setFiles(files.sort((a,b)=>order.indexOf(a.role)-order.indexOf(b.role) ||
        names.compare(a.name,b.name) || names.compare(a.code??'',b.code??'')))
    }
    void load().catch(()=>{if (!ctrl.signal.aborted) warn(true)})
    return ()=>ctrl.abort()
  },[path,attempt])
  const policies = files?.filter(f=>f.role==='policy') ?? []
  const pending = project.status==='paused' ? 'Paused' :
    project.status==='failed' || project.status==='cancelled' ? 'Unprocessed' : 'Processing…'
  const excluded = policies.filter(f=>f.eligible===false).length
  const term = query.trim().toLowerCase()
  const shown = files?.filter(f=>(!filter || (filter==='outside' ? f.eligible===false : f.role===filter)) &&
    (f.name+' '+(f.code??'')).toLowerCase().includes(term))
  return <dialog className="pf-dialog" ref={dialog} aria-label="Project files" onClose={close}>
    <div className="row">
      <h2>Project files</h2>
      <button className="icon" aria-label="Close project files" onClick={()=>dialog.current?.close()}><X/></button>
    </div>
    <p className="pf-project">{project.name}</p>
    {error ? <p role="alert">Couldn’t load files. <button className="link" onClick={()=>retry(n=>n+1)}>Retry</button></p>
      : !files ? <p role="status">Loading files…</p> : <>
      <div className="pf-tools">
        <label><Search size={16}/><input type="search" value={query} onChange={e=>search(e.target.value)}
          aria-label="Search filenames or policy codes" placeholder="Find a filename or code"/></label>
        <select aria-label="Filter files" value={filter} onChange={e=>select(e.target.value)}>
          <option value="">All files ({files.length})</option>
          {order.map(role=>{
            const count = files.filter(f=>f.role===role).length
            return count ? <option key={role} value={role}>{type[role]} ({count})</option> : null
          })}
          {!!excluded && <option value="outside">Outside scope ({excluded})</option>}
        </select>
      </div>
      <p role="status">{shown?.length} of {files.length} files · {sizeLabel(files.reduce((n,f)=>n+f.size,0))} total
        {!!excluded && ' · '+excluded+(excluded===1?' policy':' policies')+' outside the review program'}</p>
      <div className="pf-row pf-head" aria-hidden="true"><span>Filename</span><span>Size</span><span>Uploaded</span></div>
      {shown?.length ? <ul key={query+':'+filter} aria-label="Uploaded files">
        {shown.map(f=><FileRow file={f} path={path} key={f.id} pending={pending}/>)}
      </ul> : <p>No files match this search.</p>}
    </>}
  </dialog>
}

export function ProjectFiles({project}:{project:Project}) {
  const [open, show] = useState(false)
  return <>
    <button className="pf-button" aria-haspopup="dialog" onClick={()=>show(true)}>
      <FolderOpen size={15}/>Files <span>{project.documents}</span>
    </button>
    {open && createPortal(<Inventory project={project} close={()=>show(false)}/>, document.body)}
  </>
}
