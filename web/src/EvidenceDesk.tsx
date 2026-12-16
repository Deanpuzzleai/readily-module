import { useCallback, useEffect, useRef, useState, type ReactNode } from 'react'
import { ArrowLeft, ArrowRight, BookOpen, ChevronLeft, ChevronRight, CircleAlert, CircleCheck,
  CirclePause, CircleStop, ClipboardList, Cloud, Download, FileText, HardDrive, LoaderCircle, PanelLeft, Paperclip, WifiOff, X } from 'lucide-react'
import { Brand } from './Brand'
import { ProjectFiles } from './ProjectFiles'
import { downloadCsv } from './csv'
import { blank, choices, deskApi, deskHash, deskRoute, draftReview, exportName, exportRows, keyFor, pageUrl, restoreDraft, reviewed, tabCopy,
  type Draft, type EvidenceData, type Excerpt, serialize } from './evidence'
import { isRunning, projectMode, statusLabels, usageBreakdown, type Project } from './projects'
import { EvidenceList } from './EvidenceList'
import { comparisonTerm, reference } from './curation'
import { Ledger, Modal, Queue, SourceReader, useBlockNotes } from './DeskTools'
import { CloudDrafts, draftKey } from './drafts'
import { projectFetch } from './session'
import './evidence.css'

type RecordState = {draft: Draft, raw: string | null, local: boolean}
type Saved = Record<string, RecordState>
type Props = {data: EvidenceData, project: Project, reconnecting?: boolean, actions:ReactNode}
type Ready = {forms: number, guides: number}

async function load(data: EvidenceData, start: Ready, cloud?:CloudDrafts) {
  async function read(id: string, page: number) {
    const response = await projectFetch(pageUrl(deskApi(data),id,page))
    if (!response.ok) throw Error()
    return response.json()
  }
  const records: Saved = {}
  await Promise.all([data.forms.slice(start.forms), data.guideReviews.slice(start.guides)].flatMap((rows,tab) =>
    rows.map(async item => {
      const key = keyFor(data, !!tab, item.number)
      try {
        const raw = cloud ? cloud.get(draftKey(!!tab,item.number)) : localStorage.getItem(key)
        const draft = await restoreDraft(raw, item, !!tab, data.snapshot, read)
        records[key] = {draft, raw, local:true}
      } catch {
        records[key] = {draft:blank, raw:null, local:false}
      }
    })
  ))
  return records
}

function ProcessingCosts({project}:{project:Project}) {
  if (!project.ai) return null
  const {costs,hits}=usageBreakdown(project.ai)
  if (!costs.length && !hits && !project.reusedPolicyVectors) return null
  return <details className="ev-costs">
    <summary>Cost and reuse details</summary>
    {costs.map(([label,amount],i)=><div key={i}><span>{label}</span><b>{amount}</b></div>)}
    {!!project.reusedPolicyVectors && <p>Reused {project.reusedPolicyVectors.toLocaleString()} of {project.vectorCount?.toLocaleString()} policy embeddings.</p>}
    {!!hits && <p>Reused {hits} identical AI {hits===1?'response':'responses'} within this review.</p>}
    <small>Estimates include model usage only. Storage and hosting are billed separately.</small>
  </details>
}

export function EvidenceDesk(props: Props) {
  const {project, data} = props
  const Review = project.cloud ? CloudReview : ReviewState
  return <Review key={[project.id,data.snapshot,data.version].join(':')} {...props}/>
}

function CloudReview(props:Props) {
  const [,refresh] = useState(0)
  const [cloud] = useState(()=>new CloudDrafts(deskApi(props.data),()=>refresh(n=>n+1)))
  const [failed,warn] = useState(false)
  useEffect(()=>{
    let done=false, timer:number
    const stop=cloud.watch()
    async function restore() {
      try {
        await cloud.load()
        if (!done) refresh(n=>n+1)
      } catch {
        if (!done) {
          warn(true)
          timer=window.setTimeout(restore,4000)
        }
      }
    }
    void restore()
    return ()=>{done=true;window.clearTimeout(timer);stop()}
  },[cloud])
  if (!cloud.loaded) return <p className="notice" role="status">
    {failed ? 'Cannot load saved drafts. Retrying…' : 'Opening your project drafts…'}{' '}
    <a href="#projects">Back to projects</a>
  </p>
  return <ReviewState {...props} cloud={cloud}/>
}

function ReviewState({data,project,reconnecting,actions,cloud}: Props & {cloud?:CloudDrafts}) {
  const [saved, set] = useState<Saved>({})
  const [ready, mark] = useState<Ready>({forms:0,guides:0})
  const forms = data.forms.length, guides = data.guideReviews.length
  // The server only appends results. Never reload or replace edits on existing rows.
  // A late citation restore must not roll back a newer batch.
  useEffect(()=>{
    if (forms === ready.forms && guides === ready.guides) return
    load(data,ready,cloud).then(records=>{
      set(current=>({...records,...current}))
      mark(old=>({forms:Math.max(old.forms,forms),guides:Math.max(old.guides,guides)}))
    })
  },[forms,guides])
  if (!ready.forms && !ready.guides && (forms || guides))
    return <p className="notice" role="status">Restoring your citations…</p>
  const restoring = ready.forms<forms || ready.guides<guides
  const visible = {...data,forms:data.forms.slice(0,ready.forms),guideReviews:data.guideReviews.slice(0,ready.guides),
    project:restoring ? {...data.project,partial:true} : data.project}
  return <Desk data={visible} project={project} reconnecting={reconnecting} actions={actions} saved={saved} cloud={cloud}
    update={(key,state)=>set(s=>({...s,[key]:state}))}/>
}

function RunStatus({project,ready,reconnecting,details,actions}: {
  project:Project,ready:number,reconnecting?:boolean,details:()=>void,actions:ReactNode,
}) {
  const {status,stage,detail,done,total,warnings} = project
  const failed = status === 'failed'
  const pause = status==='paused' || status==='pausing'
  const cancel = status==='cancelled' || status==='cancelling'
  const active = status==='processing' || status==='queued'
  const attention = failed || warnings.length>0 || (project.ai?.capped && project.ai.limitUSD!==null)
  const Icon = cancel ? CircleStop : pause ? CirclePause : reconnecting ? WifiOff :
    active ? LoaderCircle : status==='complete' ? CircleCheck : CircleAlert
  const title = reconnecting && active ? 'Reconnecting' : failed ? 'Processing stopped' :
    status==='processing' ? stage : status==='complete' ? 'Processing complete' : statusLabels[status]
  const detailText = reconnecting ? 'Showing the last results received.' :
    failed ? project.error || detail : status==='cancelled' ? 'Files, completed items and saved drafts remain available.' :
    status==='complete' ? project.mode : detail
  return <div className={'ev-run' + (reconnecting || (!active && status!=='complete') ? ' ev-stale' : '')}>
    <div className="ev-run-content">
      <div className="ev-run-project">
        <strong className="ev-project-name" title={project.name}>{project.name}</strong>
        <ProjectFiles project={project}/>
      </div>
      <div className="ev-run-status" role="status" aria-atomic="true">
        <Icon className={Icon===LoaderCircle ? 'ev-spin' : undefined} size={17} aria-hidden="true"/>
        <strong title={title}>{title}</strong>
        {detailText && <span title={detailText}>{detailText}</span>}
      </div>
      <div className="ev-run-count">
        {(active || (status==='paused' && total > 0)) && !reconnecting && <>
          <progress aria-label={stage} value={total ? done : undefined} max={total || 1}/>
          {total > 0 && <span>{done} / {total}</span>}
        </>}
        <strong>{ready} ready</strong>
      </div>
      {actions}
      {(attention || project.ai || project.assisted || project.shared) &&
        <button className={attention ? 'ev-warnings' : 'ev-details'} onClick={details}>
          {attention && <CircleAlert size={14}/>}
          {warnings.length ? warnings.length + (warnings.length === 1 ? ' notice' : ' notices') : 'Details'}
        </button>}
    </div>
  </div>
}

function Desk({data,project,reconnecting,saved,update,cloud,actions}: Props & {
  cloud?:CloudDrafts,
  saved: Saved, update: (key:string, value:RecordState)=>void,
}) {
  const api = deskApi(data)
  const running = isRunning(project.status)
  const [route, setRoute] = useState(()=>deskRoute(data,location.hash))
  const showForms = !!data.forms.length || (running && project.formTotal !== 0)
  const showGuide = !showForms || !!data.guideReviews.length || !!data.guide.ledger.length ||
    (running && project.guideTotal !== 0)
  const guide = !showForms || (showGuide && route.guide)
  const rows = guide ? data.guideReviews : data.forms
  const number = (guide !== route.guide || (!running && route.number>rows.length)) ? 1 : route.number
  const [focus, setFocus] = useState<{passage:Excerpt, reason?:string}>()
  function select(passage?:Excerpt, reason?:string) {
    setFocus(passage && {passage,reason})
  }
  const [modal, show] = useState<'queue'|'scope'|'notices'|null>(null)
  const [message, notify] = useState('')
  const [exporting,setExporting] = useState(false)
  const [invalid,markInvalid] = useState(new Set<string>())
  const verify = useCallback((id:string,ok:boolean)=>markInvalid(old=>{
    if (old.has(id)===!ok) return old
    const next = new Set(old)
    if (ok) next.delete(id)
    else next.add(id)
    return next
  }),[])
  const ledger = useBlockNotes(data,cloud)
  const key = keyFor(data,guide,number)
  const record = saved[key]
  // Two user actions can fire before React commits the previous draft edit.
  const pending = useRef<{key:string,record:RecordState}|null>(null)
  function latest() {
    return pending.current?.key === key ? pending.current.record : record
  }
  const draft = record?.draft ?? blank
  const item = rows[number-1]
  const review = item && draftReview(item,draft,invalid)
  const notes = rows.map(row => saved[keyFor(data,guide,row.number)].draft)
  const count = notes.filter(reviewed).length
  const next = rows.slice(number).concat(rows.slice(0,number-1)).find(r=>!reviewed(notes[r.number-1]))
  const active = focus?.passage ?? draft.selected[0] ?? item?.evidence.find(p=>p.id===item.curation?.primary[0]) ??
    item?.evidence.find(p=>p.id===item.curation?.exceptions[0]) ??
    item?.evidence.find(p=>!item.curation?.references?.includes(p.id)) ?? item?.source[0]
  const local = rows.every(row=>saved[keyFor(data,guide,row.number)].local)
  const issue=cloud?.problem
  const scope = () => show('scope')
  const close = () => {if (modal==='scope') void cloud?.flush();show(null)}
  async function backToProjects(e:React.MouseEvent<HTMLAnchorElement>) {
    if (!cloud?.dirty || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return
    e.preventDefault()
    if (await cloud.flush() || window.confirm('Some changes are unsaved. Leave and discard them?'))
      location.hash='projects'
  }
  const heading = guide ? 'Obligation ' : 'Question '
  const queueHeading = guide ? 'Obligations' : 'Form questions'

  useEffect(()=>{
    document.title = project.name + (item ? ' · ' + heading + number : '') + ' · Readily'
  },[project.name,number,heading,!!item])
  useEffect(()=>{
    function sync() {
      setRoute(deskRoute(data,location.hash))
      notify('')
      show(null)
      select(undefined)
      window.scrollTo(0,0)
    }
    window.addEventListener('hashchange',sync)
    return ()=>window.removeEventListener('hashchange',sync)
  },[data.forms.length,data.guideReviews.length])
  useEffect(()=>{
    if (!message) return
    const timer = window.setTimeout(()=>notify(''),5500)
    return ()=>window.clearTimeout(timer)
  },[message])
  function jump(n:number, target=guide) {
    show(null)
    location.hash = deskHash(data,target,n)
  }
  function open(p:Excerpt, reason?:string) {
    select(p,reason)
    if (window.matchMedia('(max-width:880px)').matches) {
      requestAnimationFrame(()=>document.getElementById('reader')?.scrollIntoView({block:'start'}))
    }
  }
  function edit(change:Partial<Draft>) {
    const previous = latest()
    const value = {...previous.draft, ...change, updated:new Date().toISOString()}
    const raw = serialize(value,item)
    let ok = previous.local
    try {
      if (ok && cloud) cloud.set(draftKey(guide,number),raw)
      else if (ok && localStorage.getItem(key) === previous.raw) localStorage.setItem(key,raw)
      else ok = false
    } catch { ok = false }
    pending.current={key,record:{draft:value,raw,local:ok}}
    update(key,pending.current.record)
  }
  function toggle(p:Excerpt) {
    if (p.role === 'source') return
    const current = latest().draft.selected
    const selected = current.some(c=>c.id===p.id) ? current.filter(c=>c.id!==p.id) : [...current,p]
    edit({selected})
  }
  async function download() {
    setExporting(true)
    try {
      const completeQueue = data.project.partial ? undefined : guide ? 'guides' : 'forms'
      const synced = local && (!cloud || await cloud.verifyExport(rows.map(r=>draftKey(guide,r.number)),completeQueue))
      if (!cloud) for (const row of rows) {
        const k = keyFor(data,guide,row.number)
        if (saved[k].local && localStorage.getItem(k)!==saved[k].raw)
          return notify('A review changed in another tab. Reload before exporting.')
      }
      const sheet = exportRows(data,guide,notes,invalid)
      downloadCsv(exportName(data,guide ? 'Policy-actions' : 'Form-draft')+(synced?'':'-tab-copy'),
        synced ? sheet : tabCopy(sheet))
      if (!synced) return notify('Exported this tab’s copy. Could not confirm the latest items or edits. Save changes before reloading.')
      const needsCheck = rows.filter((r,i)=>draftReview(r,notes[i],invalid).status==='Check evidence').length
      notify((data.project.partial ? 'Partial export' : 'Draft exported') + ' · ' +
        count + ' decided · ' + (rows.length-count) + ' open' + (needsCheck ? ' · '+needsCheck+' need evidence review' : ''))
    } catch { notify('Couldn’t export. Check your browser settings and try again.') }
    finally {setExporting(false)}
  }
  const queue = item && <Queue key={String(guide)} rows={rows} active={number} notes={notes}
    heading={queueHeading} invalid={invalid}
    guide={guide ? data.guide : undefined} close={close} scope={scope} jump={jump}/>
  return <div className="desk ev-upload">
    <header><div className="nav">
      <Brand onClick={backToProjects}/>
      <a className="ev-home" href="#projects" onClick={backToProjects}><ArrowLeft size={15}/>Projects</a>
      <nav aria-label="Review workflow">
        {showForms && <button aria-pressed={!guide} onClick={()=>guide && jump(1,false)} disabled={!data.forms.length}>
          <ClipboardList size={16}/>Form review <span>{data.forms.length}</span>
        </button>}
        {showGuide && <button aria-pressed={guide} onClick={()=>!guide && jump(1,true)}
          disabled={!data.guideReviews.length && !data.guide.ledger.length}>
          <BookOpen size={16}/>Obligations <span>{data.guideReviews.length}</span>
        </button>}
      </nav>
      <div className="nav-actions">
        <span className="ev-storage tiny muted" role="status">{cloud ? <Cloud size={15}/> : <HardDrive size={15}/>}
          {!local ? 'Session only' : cloud ? cloud.label : 'Saved in this browser'}</span>
        <button className="outline" disabled={!item || exporting} onClick={download}><Download size={16}/>
          {exporting ? 'Exporting…' : data.project.partial ? 'Export partial draft' : guide ? 'Export actions' : 'Export draft'}
        </button>
      </div>
    </div></header>
    <RunStatus project={project} ready={data.forms.length+data.guideReviews.length}
      reconnecting={reconnecting} details={()=>show('notices')} actions={actions}/>
    {project.status==='paused' && project.resumeNote && <div className="caution ev-alert">{project.resumeNote}</div>}
    {issue && <div role="alert" className="caution ev-alert">
      {issue.key.replace('-', ' ')} · {issue.issue==='conflict'
        ? 'Another tab or reviewer saved a different version. Export your changes before reloading the project.'
        : issue.issue==='rejected'
          ? 'The project could not save this edit. Check your access or shorten the note.'
          : 'Changes are waiting to sync. Retrying automatically.'}
      {issue.issue!=='conflict' && <> <button className="link" onClick={()=>void cloud?.flush()}>Retry now</button></>}
    </div>}
    {!local && <div role="alert" className="caution ev-alert">
      Some saved records could not be verified or updated. Affected edits stay in this tab only. Export your draft before reloading.
    </div>}
    {!item ? <section className="notice ev-wait">
      <h2>{running ? heading + number + ' is pending' : 'No review items available'}</h2>
      {running && <p>Results appear here as they finish.</p>}
      {!!rows.length && <button className="link" onClick={()=>jump(1)}>View the first ready item</button>}
      {guide && !!data.guide.ledger.length && <button className="link" onClick={scope}>Inspect source coverage</button>}
    </section> :
    <main>
      <div className="left-rail">{queue}</div>
      <div className="compact-nav">
        <button className="subtle" onClick={()=>show('queue')}><PanelLeft size={16}/> {queueHeading}</button>
        {guide ? <button className="link" onClick={scope}>{data.guide.covered_pages.length} of {data.guide.pages} pages in scope</button> :
          <span className="muted tiny">{count} of {rows.length} decided</span>}
      </div>
      <div className="work">
        <div className="section-head">{heading}{number}
          <span className={'status ' + (reviewed(draft) ? 'done' : '')}>
            {draft.decision || 'Awaiting review'}
          </span>
          <div className="arrows">
            <button className="icon" aria-label="Previous item" disabled={number<=1} onClick={()=>jump(number-1)}><ChevronLeft/></button>
            <button className="icon" aria-label="Next item" disabled={number>=rows.length} onClick={()=>jump(number+1)}><ChevronRight/></button>
          </div>
        </div>
        <EvidenceList key={key} item={item} guide={guide} api={api}
          active={active?.id} activeReason={focus?.reason} selected={draft.selected} toggle={toggle} open={open} preview={select} invalid={invalid}/>
      </div>
      <div className="evidence">
        <div className="section-head"><FileText/>{active?.role === 'source' ? 'Original source' : 'Policy reader'}</div>
        {active && <SourceReader passage={active} key={key+active.id} snapshot={data.snapshot} api={api} onVerify={verify}
          emphasis={comparisonTerm(item,active,focus?.reason)}
          sourceDate={item.sourceDate}
          cite={p=>{
            if (!draft.selected.some(s=>s.id===p.id)) toggle(p)
            select(p)
            notify('Selection cited · ' + p.code + ' p. ' + p.page)
          }}
          chosen={draft.selected.some(p=>p.id===active.id)} toggle={()=>toggle(active)}/>}
        <section className="panel ev-decision" aria-label="Your review">
          <div className="row">
            <h2>Your {guide ? 'action' : 'response'}</h2>
            <select aria-label={guide ? 'Your policy action' : 'Your form response'}
              value={draft.decision} onChange={e=>edit({decision:e.target.value})}>
              <option value="">Choose {guide ? 'an action' : 'a response'}</option>
              {choices(guide).map(c=><option key={c}>{c}</option>)}
            </select>
          </div>
          {!!draft.selected.length && <div className="ev-selected">
            {draft.selected.map(p=><div key={p.id}>
              <button onClick={()=>open(p)} title={p.quote}>{reference(p,draft.selected)}</button>
              <button onClick={()=>toggle(p)} aria-label={'Remove selected citation '+reference(p,draft.selected)}><X size={12}/></button>
            </div>)}
          </div>}
          {reviewed(draft) && <p role="status" className={'ev-readiness'+(review.issues.length?' caution':'')}>
            <strong>{review.status}</strong>{review.issues.length>0 && ' · '+review.issues.join(' ')}
          </p>}
          <textarea rows={2} placeholder={guide ? 'Add a policy action or note…' : 'Add a review note…'}
            aria-label="Review notes" value={draft.note} onChange={e=>edit({note:e.target.value})}/>
          <div className="row">
            <span className="tiny muted" role="status">
              <Paperclip size={14}/>{draft.selected.length} {draft.selected.length===1 ? 'citation' : 'citations'}
              {(!record.local || cloud?.dirty || draft.updated) &&
                <> · {!record.local ? 'Session only' : cloud?.dirty ? cloud.label : 'Saved'}</>}
            </span>
            <button className="primary" disabled={!next} onClick={()=>next && jump(next.number)}>
              {next ? <>Next open <ArrowRight size={15}/></> : running ? 'Waiting for more' : 'No other open items'}
            </button>
          </div>
        </section>
      </div>
    </main>}
    {modal==='queue' && <Modal queue close={close} name="Review queue">{queue}</Modal>}
    {modal==='scope' && <Modal close={close} name="Source coverage">
      <Ledger data={data} jump={jump} canRefresh={Object.values(saved).every(s=>s.local)} {...ledger}/>
    </Modal>}
    {modal==='notices' && <Modal close={close} name="Processing details">
      <h3>{project.name}</h3>
      <p>{projectMode(project)} · {project.documents} documents</p>
      {project.shared && <p>Anyone with the workspace password can view files and edit drafts.</p>}
      {project.ai && <p>{project.openai==null
        ? 'Review the wording of any AI suggestions against the source documents.'
        : project.openai
        ? 'This project was configured to use OpenAI GPT-6.3 Astra for evidence review and GPT-6.2 Sol for search expansion.'
        : 'This project was configured to use Gemini 3.1 Flash-Lite for evidence review.'} You decide what to cite.</p>}
      {project.ai && <p>Estimated AI usage · {project.ai.estimatedUSD>0 && project.ai.estimatedUSD<0.01
        ? 'Under $0.01' : '$'+project.ai.estimatedUSD.toFixed(2)}
        {project.ai.limitUSD!=null && ' of $'+project.ai.limitUSD.toFixed(2)}
        {project.ai.capped && project.ai.limitUSD!==null && ' · An earlier request exceeded the remaining AI allowance.'}</p>}
      <ProcessingCosts project={project}/>
      {project.status==='failed' && <p className="error">{project.error || project.detail}</p>}
      {project.warnings.map((warning,i)=><p className="caution" key={i}>{warning}</p>)}
    </Modal>}
    {message && <div className="toast" role="status">{message}</div>}
  </div>
}
