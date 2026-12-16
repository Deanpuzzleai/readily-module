import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ArrowUpRight, Check, ChevronDown, ChevronLeft, ChevronRight, Copy, Download,
  ExternalLink, FileSearch, FileText, LocateFixed, Search, X } from 'lucide-react'
import { sections } from './curation'
import { Page } from './Reader'
import { followUp, reviewed, blockKey, blockRows, deskApi, deskHash, draftReview, exportName, pdfUrl, tabCopy,
  type BlockNote, type EvidenceData, type EvidenceItem, type Draft, type Excerpt } from './evidence'
import { downloadCsv } from './csv'
import type { CloudDrafts } from './drafts'
import { addObligation } from './projects'

export function Modal({children, name, close, queue}: {
  children: React.ReactNode, name: string, close: () => void, queue?: boolean,
}) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(()=>{dialog.current?.showModal()},[])
  return <dialog className={queue ? 'queue-dialog' : 'ev-coverage'} ref={dialog} onClose={close} aria-label={name}>
    {!queue && <div className="row"><h2>{name}</h2>
      <button className="icon" onClick={close} aria-label="Close"><X/></button></div>}
    {children}
  </dialog>
}

// Keep local edits alive across closing and reopening the dialog even if storage is disabled.
export function useBlockNotes(data: EvidenceData, cloud?:CloudDrafts) {
  const [saved, setNotes] = useState<BlockNote[]>([])
  const notes = useMemo(()=>{
    if (saved.length === data.guide.ledger.length) return saved
    return saved.concat(data.guide.ledger.slice(saved.length).map((_, i)=>{
      if (cloud) return {text:cloud.get(`block-${saved.length+i+1}`) ?? '',local:true}
      try { return {text:localStorage.getItem(blockKey(data,saved.length+i)) ?? '', local:true} }
      catch { return {text:'', local:false} }
    }))
  },[saved,data.guide.ledger.length,cloud])
  useEffect(()=>{ if (notes !== saved) setNotes(notes) },[notes,saved])
  function edit(i: number, text: string) {
    const key = blockKey(data,i)
    let local = notes[i].local
    try {
      if (cloud) cloud.set(`block-${i+1}`,text)
      else if (local && (localStorage.getItem(key) ?? '') === notes[i].text) {
        if (text) localStorage.setItem(key,text)
        else localStorage.removeItem(key)
      } else local = false
    } catch { local = false }
    setNotes(old=>(old.length===notes.length ? old : notes).map((n,j)=>j===i ? {text,local} : n))
  }
  return {notes, edit, cloud}
}

function TrackObligation({text,block,add}: {text:string,block:number,add:(i:number,t:string)=>Promise<void>}) {
  const [wording,edit] = useState<string>()
  const [busy,wait] = useState(false)
  const [error,warn] = useState('')
  if (wording===undefined) return <button className="chip" onClick={()=>edit(text)}>Track as obligation</button>
  const size=wording.trim().length
  return <form className="ev-track" onSubmit={async e=>{
    e.preventDefault()
    if (busy || !size || size>4000) return
    wait(true)
    warn('')
    try { await add(block,wording) }
    catch (e) {warn(e instanceof Error ? e.message : 'Could not add the obligation. Please try again.')}
    finally {wait(false)}
  }}>
    <label>Obligation to review
      <textarea disabled={busy} value={wording} onChange={e=>edit(e.target.value)}/>
    </label>
    <p>One entry per block. Readily will link this source and search the project’s policies.</p>
    {size>4000 && <p className="error">Shorten the obligation to 4,000 characters or fewer.</p>}
    {error && <p className="error" role="alert">{error}</p>}
    <button className="primary" disabled={busy || !size || size>4000}>{busy ? 'Opening…' : 'Add and review'}</button>
    <button type="button" className="subtle" disabled={busy} onClick={()=>{warn('');edit(undefined)}}>Cancel</button>
  </form>
}

export function Ledger({data, jump, notes, edit, cloud,canRefresh}: {
  data: EvidenceData, jump: (n:number)=>void, canRefresh:boolean
} & ReturnType<typeof useBlockNotes>) {
  const guide = data.guide
  const api = deskApi(data)
  const [text, change] = useState('')
  const [error, warn] = useState('')
  const [exporting,setExporting] = useState(false)
  const canAdd = !!cloud && !data.project.partial
  const mounted = useRef(true)
  useEffect(()=>{mounted.current=true;return ()=>{mounted.current=false}},[])
  async function add(i:number,wording:string) {
    if (!canRefresh || notes.some(n=>!n.local) || !cloud || !await cloud.flush())
      throw Error('Save your edits before opening a new obligation.')
    if (!mounted.current) return
    const n = await addObligation(api,i,wording)
    if (!mounted.current) return
    if (!await cloud.flush()) throw Error('Obligation added. Save any pending notes, then try again to open it.')
    if (mounted.current) {
      history.replaceState(null,'',deskHash(data,true,n))
      window.location.reload()
    }
  }
  const needle = text.toLowerCase().trim()
  const [mode, filter] = useState('all')
  const pages = new Set(guide.covered_pages)
  const pending = Array.from({length:guide.pages},(_,i)=>i+1).filter(n=>!pages.has(n))
  const noted = notes.filter(n=>n.text.trim()).length
  const blocks = guide.ledger.map((block, i)=>({block, i})).filter(({block:b, i}) =>
    (mode === 'all' || (mode === 'unresolved' && b.disposition === mode) ||
      (mode === 'unlinked' && !b.numbers.length) || (mode === 'notes' && notes[i].text)) &&
    (!needle || String(b.source_page ?? b.page) === needle || b.code?.toLowerCase().includes(needle) ||
      b.text.toLowerCase().includes(needle)))
  async function download() {
    setExporting(true)
    try {
      const saved = notes.every(n=>n.local) && (!cloud || await cloud.verifyExport(notes.map((_,i)=>`block-${i+1}` as const)))
      if (!cloud && saved && notes.some((n,i)=>(localStorage.getItem(blockKey(data,i)) ?? '') !== n.text))
        return warn('Notes changed in another tab. Reload to export the latest notes.')
      const rows = blockRows(data,notes)
      downloadCsv(exportName(data,'Guide-source-notes')+(saved?'':'-tab-copy'),saved ? rows : tabCopy(rows))
      warn(saved?'':'Exported this tab’s notes. The saved version could not be confirmed.')
    } catch { warn('Could not export. Check your browser settings and try again.') }
    finally {setExporting(false)}
  }
  return <>
    <h3>{guide.title}</h3>
    <p>{pages.size} of {guide.pages} pages have extracted text. Check for missed requirements, including within linked blocks.
      {canAdd && ' Open an unlinked block to track an obligation.'} Leave out personal information.</p>
    <div className="row">
      <span className="tiny muted" role="status">{cloud ? cloud.label : 'Notes stay in this browser.'}</span>
      <button className="outline" disabled={!noted || exporting} onClick={download}><Download size={14}/>Export all notes ({noted})</button>
    </div>
    {cloud?.problem?.key.startsWith('block-') && <p role="alert" className="caution">
      {cloud.problem.issue==='conflict' ? 'A newer version of this note is saved in the project. Export your notes before reloading.'
        : <>Some notes have not synced. <button className="link" onClick={()=>void cloud.flush()}>Retry now</button></>}
    </p>}
    {notes.some(n=>!n.local) && <p role="alert" className="caution">Some notes could not be saved. Export before leaving this tab.</p>}
    {error && <p role="alert" className="error">{error}</p>}
    {!!pending.length && <details><summary>Pages outside this review ({pending.length})<ChevronDown size={15}/></summary>
      <p>{pending.join(', ')}</p></details>}
    {!!guide.issues.length && <details className="caution">
      <summary>Extraction notes ({guide.issues.length})<ChevronDown size={15}/></summary>
      {guide.issues.map((issue,i)=><p key={i}>{issue}</p>)}
    </details>}
    <div className="search"><Search size={15}/><input placeholder="Search source text or page" type="search"
      aria-label="Search source text or page" value={text} onChange={e=>change(e.target.value)}/></div>
    <div className="row">
      <label className="filter">
        <select aria-label="Filter source text" value={mode} onChange={e=>filter(e.target.value)}>
          <option value="all">All source text</option>
          <option value="unresolved">Unresolved blocks</option>
          <option value="unlinked">No obligation linked ({guide.ledger.filter(b=>!b.numbers.length).length})</option>
          <option value="notes">My notes</option>
        </select><ChevronDown size={14}/>
      </label>
      <span className="tiny muted">{blocks.length} {blocks.length === 1 ? 'block' : 'blocks'}</span>
    </div>
    {blocks.map(({block:b,i})=><details className="lane" key={i}>
      <summary>{b.code && b.code + ' · '}p. {b.source_page ?? b.page} · {b.disposition} · {b.text.replace(/\s+/g,' ').slice(0,56)}{b.text.length > 56 && '…'}
        {!!notes[i].text.trim() && <span className="kind">Note</span>}
        <ChevronDown size={14}/></summary>
      <p>{b.text}</p>
      <textarea rows={2} aria-label={'Note for page ' + (b.source_page ?? b.page) + ' block ' + (i+1)}
        placeholder="Record a missed obligation or clarify the wording…" value={notes[i].text}
        onChange={e=>edit(i,e.target.value)}/>
      {b.numbers.map(n=><button className="chip" key={n} disabled={n>data.guideReviews.length}
        onClick={()=>jump(n)}>Obligation {n}{n>data.guideReviews.length ? ' · Pending' : <ArrowUpRight size={12}/>}</button>)}
      {b.document && <a className="link" href={pdfUrl(api,b.document,b.source_page ?? b.page)} target="_blank" rel="noreferrer">
        Open source p. {b.source_page ?? b.page}<ExternalLink size={13}/>
      </a>}
      {canAdd && !b.numbers.length && <TrackObligation text={b.text} block={i} add={add}/>}
    </details>)}
  </>
}

export function Queue({rows, guide, active, notes, jump, scope, close, heading,invalid}: {
  rows: EvidenceItem[], guide?: EvidenceData['guide'], active: number, notes: Draft[], jump: (n:number)=>void,
  invalid?:ReadonlySet<string>,
  scope: ()=>void, close: ()=>void, heading: string,
}) {
  const [query, search] = useState('')
  const [filter, change] = useState('All items')
  const [expanded, setExpanded] = useState<Record<string,boolean>>({})
  const count = notes.filter(reviewed).length
  const flagged = rows.filter(r=>r.analysis?.conflicts.length).length
  const activeButton = useRef<HTMLButtonElement>(null)
  const needle = query.toLowerCase().trim()
  const entries = rows.map((row,i)=>{
    const draft = notes[i]
    const gap = draftReview(row,draft,invalid).issues.length>0
    const text = needle && [row.question, row.section, row.curation?.title, ...row.checks.map(c => c.text),
      ...row.evidence.map(p => p.code), draft.note].join(' ')
    const match = filter === 'All items' || (filter === 'Open' && !reviewed(draft)) ||
      (filter === 'Flagged' && !!row.analysis?.conflicts.length) ||
      (filter === 'Evidence gaps' && gap) ||
      (filter === 'Reviewed' && reviewed(draft)) || filter === draft.decision ||
      (filter === 'Source notices' && row.warnings.length > 0) ||
      (filter === 'No excerpts' && !row.evidence.length)
    const found = /^[q#]?\d+$/.test(needle) ? Number(needle.replace(/\D/g,'')) === row.number :
      text.toLowerCase().includes(needle)
    return {row, draft, gap, visible: match && found}
  })
  const gaps = entries.filter(e=>e.gap).length
  const shown = entries.filter(e=>e.visible)
  const next = shown.find(e=>e.row.number>active) ?? shown.find(e=>e.row.number!==active)
  const pinned = !entries[active-1].visible
  const groups = guide && rows.some(row=>row.section) ? sections(entries) : []
  const current = groups.find(group=>group.rows.some(e=>e.row.number===active))?.id
  const groupKey = (id:number) => [id,filter,needle].join(':')
  const currentKey = current !== undefined ? groupKey(current) : ''
  useEffect(()=>{
    if (currentKey) setExpanded(old=>old[currentKey]===false ? {...old,[currentKey]:true} : old)
  },[currentKey])
  useEffect(() => {
    const button = activeButton.current
    const list = button?.closest('.queue-list')
    if (!list || !button) return
    // The mobile queue's dialog opens after its children mount. Measure once it is visible.
    const frame = requestAnimationFrame(()=>{
      const top = button.getBoundingClientRect().top - list.getBoundingClientRect().top
      const header = button.closest('.cur-section')?.querySelector('.cur-heading')?.getBoundingClientRect().height ?? 0
      if (top < header || top + button.offsetHeight > list.clientHeight)
        list.scrollTop += top - list.clientHeight / 3
    })
    return ()=>cancelAnimationFrame(frame)
  }, [active, query, filter, pinned, currentKey, expanded[currentKey]])

  function entry({row,draft,gap}:typeof entries[number]) {
    return <button className="queue-item" key={row.number} ref={row.number===active ? activeButton : undefined}
      title={row.question} aria-current={row.number===active ? 'true' : undefined} onClick={()=>jump(row.number)}>
      <span className="number">{guide ? '#' : 'Q'}{row.number}</span>
      <span className="queue-label">
        <span>{row.curation?.title || row.question}</span>
        <small className={reviewed(draft) ? 'supported' : ''}>
          {reviewed(draft) ? <Check size={12}/> : <i/>}
          {draft.decision || (draft.selected.length || draft.note.trim() ? 'In progress' : 'Open')}
          {gap && <span className="ev-gap-tag">Gap</span>}
          {!!row.analysis?.conflicts.length && <span className="ev-flag">Flagged</span>}
        </small>
      </span>
    </button>
  }
  return <aside className="queue panel" aria-label={guide ? 'Guide obligations' : 'Form questions'}>
    <div className="queue-top">
      <div className="row"><h2>{heading}</h2>
        <button className="icon mobile-only" aria-label="Close queue" onClick={close}><X/></button></div>
      <div className="progress">
        <progress aria-label="Decisions recorded" value={count} max={rows.length || 1}/>
        <span>{count} of {rows.length} decided</span>
      </div>
      {guide && <button className="scope-button" onClick={scope}>
        <FileSearch size={15}/> Check source coverage <ArrowUpRight size={14}/>
      </button>}
      {(gaps>0 || flagged>0) && <div className="ev-quick">
        {gaps>0 && <button aria-pressed={filter==='Evidence gaps'} title="Related wording only, missing passages or checks to review"
          onClick={()=>change(filter==='Evidence gaps' ? 'All items' : 'Evidence gaps')}>Gaps {gaps}</button>}
        {flagged>0 && <button aria-pressed={filter==='Flagged'} title="Possible differences to review"
          onClick={()=>change(filter==='Flagged' ? 'All items' : 'Flagged')}>Flagged {flagged}</button>}
      </div>}
      <div className="search">
        <Search size={15}/><input type="search" aria-label="Search queue"
          placeholder={guide ? 'Find obligation' : 'Find question'} value={query} onChange={e=>search(e.target.value)}/>
      </div>
      <div className="row">
        <label className="filter">
          <select aria-label="Filter queue" value={filter} onChange={e=>change(e.target.value)}>
            <option>All items</option>
            <option value="Evidence gaps">Evidence gaps ({gaps})</option>
            {flagged>0 && <option value="Flagged">Flagged ({flagged})</option>}
            {['Open','Reviewed',followUp,'No excerpts','Source notices',...(guide ? ['Update policy','Write new policy'] : [])]
              .map(key=><option key={key}>{key}</option>)}
          </select><ChevronDown size={14}/>
        </label>
        {next && filter!=='All items' ? <button className="link" onClick={()=>jump(next.row.number)}>
          Next<ChevronRight size={13}/></button> : <span className="tiny muted">{shown.length} {shown.length===1?'item':'items'}</span>}
      </div>
      {filter==='Evidence gaps' && <p className="ev-gap-info">Related wording only, missing passages, incomplete searches or citations to verify.</p>}
    </div>
    <div className="queue-list">
      {pinned && <><div className="pinned">Current item outside filter</div>{entry(entries[active-1])}</>}
      {groups.length ? groups.map(group=>{
        const id = groupKey(group.id)
        const open = expanded[id] ?? (group.id===current || !!needle || filter!=='All items')
        return <section key={group.id} className="cur-section">
          <button className="cur-heading" title={group.name} aria-expanded={open} onClick={()=>setExpanded(old=>({...old,[id]:!open}))}>
            <ChevronDown size={14}/><span>{group.name}</span><small>{group.rows.length}</small>
          </button>
          {open && group.rows.map(entry)}
        </section>
      }) : shown.map(entry)}
      {!shown.length && <p className="empty">No matches. <button className="subtle" onClick={()=>{search('');change('All items')}}>Clear filters</button></p>}
    </div>
  </aside>
}

function date(value: string) {
  return new Date(value).toLocaleDateString('en-US', {
    year: 'numeric', month: 'short', day: value.length === 7 ? undefined : 'numeric', timeZone: 'UTC',
  })
}

export function SourceReader({passage: p, snapshot, chosen, toggle, cite, sourceDate, api, onVerify, emphasis}: {
  emphasis?: string,
  api:string, onVerify:(id:string,ok:boolean)=>void,
  passage: Excerpt, snapshot: string, chosen: boolean, toggle: ()=>void, cite:(p:Excerpt)=>void, sourceDate?:string|null,
}) {
  const [page, changePage] = useState(p.page)
  const [selection, setSelection] = useState<Pick<Excerpt,'quote'|'start'|'end'>>()
  const [verified,confirm] = useState(false)
  const report = useCallback((ok:boolean)=>{confirm(ok);onVerify(p.id,ok)},[onVerify,p.id])
  function go(n:number) { if (n!==page) confirm(false); setSelection(undefined); changePage(n) }
  function addSelection() {
    if (!selection || p.role === 'source') return
    const id = [p.document,page,selection.start,selection.end].join('.')
    cite({...p,...selection,id,page,role:'lead',checks:[],directChecks:undefined,qualificationChecks:undefined})
    setSelection(undefined)
    window.getSelection()?.removeAllRanges()
  }
  const [copied, tell] = useState('')
  const [center, bump] = useState(0)
  const current = useMemo(()=>({document:p.document,page}), [p.document,page,center])
  const here = page === p.page
  const source = p.role === 'source'
  // A different comparison can point to another phrase on the same page.
  useEffect(()=>{go(p.page)},[emphasis,p.page])
  async function copy() {
    try {
      await navigator.clipboard.writeText(p.code + ', p. ' + page + '\n' + p.quote)
      tell('Copied')
    } catch { tell('Select text to copy') }
  }
  useEffect(()=>{
    if (!copied) return
    const timer = window.setTimeout(()=>tell(''),3000)
    return ()=>window.clearTimeout(timer)
  },[copied])
  return <section className="reader panel" id="reader" aria-label="Source reader">
    <div className="source-head">
      <span className="file"><FileText size={22}/></span>
      <div className="source-summary">
        <h2><span className="ev-source-code" title={p.code}>{p.code}</span>
          {!source && <span className="rev">{p.revised ? 'Revised ' + date(p.revised) : 'Revision date unknown'}</span>}</h2>
        {p.title !== p.code && <div className="policy-title" title={p.title}>{p.title}</div>}
      </div>
      <a className="link" href={pdfUrl(api,p.document,page)} target="_blank" rel="noreferrer">
        Open PDF <ExternalLink size={14}/>
      </a>
    </div>
    {!source && sourceDate && p.revised && p.revised < sourceDate && <div className="age">
      This policy predates the {date(sourceDate)} source. Check whether the wording still applies.
    </div>}
    {here && /[^\P{Cc}\r\n\t]/u.test(p.quote) && <div className="age">
      Check unusual characters against the original PDF before copying.
    </div>}
    <div className="reader-bar">
      <div className="pager">
        <button className="icon" aria-label="Previous page" disabled={page <= 1} onClick={()=>go(page - 1)}><ChevronLeft/></button>
        <span>Page <b>{page}</b> of {p.total_pages}</span>
        <button className="icon" aria-label="Next page" disabled={page >= p.total_pages} onClick={()=>go(page + 1)}><ChevronRight/></button>
      </div>
      <button className="subtle" onClick={()=>{go(p.page);bump(n=>n+1)}}>
        <LocateFixed size={15}/>{here ? 'Find excerpt' : 'Back to excerpt'}
      </button>
    </div>
    <Page key={page} current={current} snapshot={snapshot} api={api} citation={here ? p : undefined}
      emphasis={emphasis}
      onVerify={here ? report : undefined} onSelectText={source ? undefined : setSelection}/>
    <div className="reader-foot">
      {selection && !source ? <button className="subtle" onMouseDown={e=>e.preventDefault()} onClick={addSelection}>
        Cite selected text</button> : here && !source ? <button className="subtle" onClick={toggle} disabled={!chosen && !verified} aria-pressed={chosen}>
        {chosen && <Check size={15}/>}{chosen ? 'Cited in draft' : 'Add citation'}
      </button> : <span>{source ? 'Regulatory source' : 'Surrounding text'}</span>}
      {!selection && here && <button className="subtle" onClick={copy} disabled={!verified}>
        {copied === 'Copied' ? <Check size={15}/> : <Copy size={15}/>}
        <span aria-live="polite">{copied || 'Copy ' + (source ? 'source' : 'citation')}</span>
      </button>}
    </div>
  </section>
}
