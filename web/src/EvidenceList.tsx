import { useEffect, useRef, useState } from 'react'
import { ArrowLeft, ArrowUpRight, Check, ChevronDown, CircleAlert, Search, X } from 'lucide-react'
import { coverage, passageRelation, usesRelations, type EvidenceItem, type Excerpt } from './evidence'
import { comparisonReview, comparisonTerm, conditions, heading, passages, reference, wordingOnly, rankedHits } from './curation'
import { projectFetch } from './session'
import './curation.css'

type Props = {
  api: string
  guide: boolean
  item: EvidenceItem
  active?: string
  activeReason?: string
  selected: Excerpt[]
  invalid?: ReadonlySet<string>
  open: (p: Excerpt, reason?: string) => void
  toggle: (p: Excerpt) => void
}

const kinds = {difference:'Possible difference',exception:'Possible exception',scope:'Scope to check'}

function Comparison({pair,open,active,activeReason,item}: Pick<Props,'open'|'active'|'activeReason'|'item'> & {
  pair: ReturnType<typeof comparisonReview>['pairs'][number]
}) {
  const {policies,anchor,kind,reason} = pair
  function link(p:Excerpt) {
    return <button key={p.id} title={p.title} onClick={()=>open(p,reason)}
      aria-current={active===p.id && (!activeReason || activeReason===reason) ? 'true' : undefined}>
      {reference(p,p.role==='source' ? item.source : item.evidence)}<ArrowUpRight size={13}/>
    </button>
  }
  return <section className="cur-pair">
    <h3><CircleAlert size={15}/>{kinds[kind]}</h3>
    <p>{reason}</p>
    <div className="cur-links">Compare {policies.map(link)}<span>with {link(anchor)}</span></div>
  </section>
}

function Passage({p, item, active, selected, open, toggle, focus, focused, additional, invalid, results}: Props & {
  p: Excerpt, focus?:(checks:string[])=>void, focused?:string[], additional?:boolean, results?:Excerpt[],
}) {
  const picked = selected.some(c=>c.id===p.id)
  const blocked = !picked && invalid?.has(p.id)
  const linked = item.checks.filter(c=>p.checks.includes(c.id))
  const [expanded, expand] = useState(false)
  const list = results ?? (item.evidence.some(e=>e.id===p.id) ? item.evidence : [p])
  const ref = reference(p,list).replace(' · p. ', ', page ')
  const label = comparisonTerm(item,p) || item.curation?.labels[p.id] ||
    (p.role==='lead' ? p.quote.replace(/\s+/g,' ').trim() : p.title !== p.code ? p.title : 'Policy passage')
  const referenceOnly = item.curation?.references?.includes(p.id)
  const relation = usesRelations(item) && !referenceOnly ? passageRelation(p,focused) : undefined
  const limit = relation ? relation==='Qualification' : p.role==='qualification'
  return <div className={'cur-passage' + (active===p.id ? ' viewing' : '') + (limit ? ' cur-limit' : '')}>
    <button className="cur-inspect" onClick={()=>open(p)} aria-label={'Read ' + ref + ' in context'+(relation ? ' · '+relation : '')}
      title={p.title + ' · ' + label} aria-current={active===p.id ? 'true' : undefined}>
      <span className="cur-ref">
        {referenceOnly && <span>Reference list · </span>}
        {additional && !relation && limit && <span>{wordingOnly(item) ? 'Keyword match' : 'Possible exception'} · </span>}{reference(p,list)}
        <ArrowUpRight size={13}/>
        {relation && <small className="cur-relation">{relation}</small>}
      </span>
      <span className="cur-label">{label}</span>
    </button>
    {focus && item.checks.length>1 && !!linked.length &&
      <button className="cur-linked" onClick={()=>expand(!expanded)} aria-expanded={expanded}>
        {linked.length} {linked.length===1 ? 'condition' : 'conditions'}<ChevronDown size={13}/>
      </button>}
    <button className="ev-pick" aria-label={(picked ? 'Remove citation ' : 'Select citation ') + ref}
      aria-pressed={picked} disabled={blocked} title={blocked ? 'Could not verify this passage' : picked ? 'Remove from draft' : 'Cite in draft'} onClick={()=>toggle(p)}>
      <span>{picked && <Check size={14}/>}</span>
    </button>
    {focus && expanded && <div className="cur-drawer">
      {linked.map(c=><button key={c.id} onClick={()=>{expand(false);focus([c.id])}}>
        <span>{item.checks.indexOf(c)+1}</span>
        <div>{relation && <strong>{passageRelation(p,[c.id])} · </strong>}{c.text}</div><ArrowUpRight size={14}/>
      </button>)}
    </div>}
  </div>
}

function LibrarySearch(props: Props & {close: () => void,condition?:string}) {
  const {api,item} = props
  const [q, change] = useState('')
  const [result, show] = useState<Excerpt[] | 'loading' | 'error' | undefined>('loading')
  const cache = useRef<Excerpt[] | null>(null)
  const controller = useRef<AbortController | null>(null)
  const related = !q.trim()
  const hits = Array.isArray(result) ? result : undefined
  useEffect(()=>{
    void run('')
    return ()=>controller.current?.abort()
  },[])

  async function run(query:string) {
    const auto = !query
    if (!auto && query.length<2) return
    controller.current?.abort()
    if (auto && cache.current) return show(cache.current)
    const ctrl = controller.current = new AbortController()
    show('loading')
    try {
      const body = auto ? {q:(props.condition || item.question).slice(0,4000),exclude:item.evidence.map(e=>e.id).slice(0,50)} : {q:query}
      const response = await projectFetch(api+(auto ? '/related' : '/search'), {method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify(body),signal:ctrl.signal})
      if (!response.ok) throw Error()
      const {hits} = await response.json()
      if (ctrl.signal.aborted) return
      const matches = rankedHits(hits,auto ? item.evidence : undefined)
      if (auto) cache.current=matches
      show(matches)
    } catch {
      if (!ctrl.signal.aborted) show('error')
    }
  }
  function edit(value:string) {
    controller.current?.abort()
    change(value)
    if (!value.trim()) void run('')
    else show(undefined)
  }
  function status() {
    if (result==='loading') return related ? 'Finding additional policy passages…' : 'Searching policies…'
    if (result==='error') return related
      ? 'Related passages unavailable. Try a manual search.' : 'Search unavailable. Check the search terms and try again.'
    if (!hits) return 'Search the policy library. Leave out personal information.'
    if (!hits.length) return related
      ? 'No additional passages found. Try a term or policy code.' : 'No matches returned. Try another term or policy code.'
    if (related) return 'Ranked for this '+(props.condition ? 'check' : props.guide ? 'obligation' : 'question')+' · Not AI-reviewed. Verify before citing.'
    return 'Search results · Check the source before citing.'
  }
  return <section className="ev-search" aria-label="Search policies" onKeyDown={e=>{
    if (e.key!=='Escape') return
    e.preventDefault()
    if (q) edit('')
    else props.close()
  }}>
    <form onSubmit={e=>{e.preventDefault(); if (q.trim() && result!=='loading') void run(q.trim())}}>
      <label className="search"><Search size={15}/>
        <input autoFocus aria-label="Policy search terms" type="search" value={q} maxLength={250}
          placeholder="Term or policy code" onChange={e=>edit(e.target.value)}/>
      </label>
      <button className="primary" disabled={q.trim().length < 2 || result==='loading'}>Search</button>
      <button className="icon" type="button" onClick={props.close} aria-label="Close search"><X/></button>
    </form>
    <div className="cur-search-head row">
      {related ? <h3>Related passages{hits?.length ? ' ('+hits.length+')' : ''}</h3>
        : <button className="link" onClick={()=>edit('')}><ArrowLeft size={14}/>Back to related passages</button>}
      {related && result==='error' && <button className="link" onClick={()=>void run('')}>Retry</button>}
    </div>
    <p role="status">{status()}</p>
    {!!hits?.length && <div className="cur-hits">
      {hits.map(p=><Passage {...props} key={p.id} p={p} results={hits}/>)}
    </div>}
  </section>
}

export function EvidenceList(props: Props & {preview:(passage?:Excerpt)=>void}) {
  const {item,selected,open} = props
  const [searching, search] = useState(false)
  const [focused, setFocus] = useState<string[]>()
  const panel = useRef<HTMLElement>(null)
  const groups = conditions(item)
  const {pages,policies} = item.coverage
  const title = heading(item)
  const current = item.checks.filter(c=>focused?.includes(c.id))
  const groupIndex = groups.findIndex(g=>!!focused && focused.every(id=>g.checks.includes(id)))
  const {primary,exceptions,additional} = passages(item,focused)
  const {pairs,hidden,message} = comparisonReview(item,focused)
  const note = item.analysis?.note
  const manual = selected.filter(p=>!item.evidence.some(e=>e.id===p.id))
  const empty = !primary.length && !exceptions.length && !additional.length
  const {missing,linked,ids,direct,related,gaps} = coverage(item)
  const nextGap = gaps[gaps.findIndex(c=>c.id===current[0]?.id)+1] ?? gaps[0]
  function checkLabel(checks:string[]) {
    if (direct) {
      const n = checks.filter(id=>direct.has(id)).length
      if (checks.length>1) return n+'/'+checks.length+' direct'
      return n ? 'Direct wording' : ids.has(checks[0]) ? 'Related only' : 'No passage linked'
    }
    const n=checks.filter(id=>ids.has(id)).length
    return checks.length===1 ? (n ? 'Linked' : 'Missing') : n+'/'+checks.length+' linked'
  }

  function focus(ids?:string[]) {
    setFocus(ids)
    const list = passages(item,ids)
    const pages = item.checks.find(c=>ids?.includes(c.id))?.sourcePages
    const clause = item.source.find(p=>p.document.startsWith('apl_') && pages?.includes(p.page))
    props.preview(list.primary[0] ?? list.exceptions[0] ?? clause ?? item.source[0])
    if (panel.current && panel.current.getBoundingClientRect().top < 0)
      panel.current.scrollIntoView({block:'start'})
  }

  function cards(list:Excerpt[], more=false) {
    return list.map(p=><Passage {...props} key={p.id} p={p} focus={focus} focused={focused} additional={more}/>)
  }

  return <>
    <section className="panel ev-question cur-question" ref={panel}>
      <h1 className={title.length>160 ? 'cur-original' : undefined}>{title}</h1>
      <div className="cur-origin">
        <div className="ev-sources">
          {item.source.map(p=><button key={p.id} className="link" title={p.title} onClick={()=>open(p)}
            aria-current={p.id===props.active ? 'true' : undefined}>
            {reference(p,item.source)}
            <ArrowUpRight size={13}/>
          </button>)}
        </div>
        {item.checks.length===1 && <span className={'cur-single'+(gaps.length ? ' missing':'')}>
          {direct ? checkLabel([item.checks[0].id]) : missing.length ? 'No linked passage' : 'Passage linked'}
        </span>}
      </div>
      {item.checks.length>1 && <section className="cur-conditions" aria-label="Conditions">
        <div className="row">
          {direct ? <strong>
            {item.checks.length-gaps.length} direct
            {!!related.length && ' · '+related.length+' related only'}
            {!!missing.length && ' · '+missing.length+' without a passage'}
          </strong> : <strong>{linked} of {item.checks.length} checks linked</strong>}
          {nextGap && (focused?.length!==1 || focused[0]!==nextGap.id) &&
            <button className="link cur-gap" onClick={()=>focus([nextGap.id])}>
              {focused ? 'Next gap' : 'Review gaps ('+gaps.length+')'}<ArrowUpRight size={13}/>
            </button>}
          {focused && <button className="link" onClick={()=>focus()}>Show all <X size={13}/></button>}
        </div>
        {groups.length<=4 ? <div className="cur-chips">
          {groups.map((g,i)=><button key={g.checks[0]} title={g.label} aria-pressed={groupIndex===i}
            className={g.checks.every(id=>(direct ?? ids).has(id))?'':'missing'}
            onClick={()=>focus(groupIndex===i ? undefined : g.checks)}>
            {g.label}<small>{checkLabel(g.checks)}</small></button>)}
        </div> : <label className="cur-select">
          <select aria-label="Focus on a requirement" value={groupIndex}
            onChange={e=>focus(groups[Number(e.target.value)]?.checks)}>
            <option value="-1">All requirements ({groups.length})</option>
            {groups.map((g,i)=><option key={g.checks[0]} value={i}>
              {g.label} · {checkLabel(g.checks)}
            </option>)}
          </select><ChevronDown size={15}/>
        </label>}
        {current.length===1 && <p className="cur-condition"><strong>{checkLabel([current[0].id])} · </strong>{current[0].text}</p>}
        {current.length===1 && current[0].sourcePages && item.source.filter(p=>
          p.document.startsWith('apl_') && current[0].sourcePages?.includes(p.page)
        ).map(p=><button className="link" key={p.id} onClick={()=>open(p)}>
          View list on APL p. {p.page}<ArrowUpRight size={13}/>
        </button>)}
        {current.length>1 && <div className="cur-drawer">{current.map(c=><button key={c.id} onClick={()=>focus([c.id])}>
          <span>{item.checks.indexOf(c)+1}</span><div><strong>{checkLabel([c.id])} · </strong>{c.text}</div><ArrowUpRight size={14}/>
        </button>)}</div>}
      </section>}
      {!!item.warnings.length && <p className="caution">{item.warnings[0]}</p>}
      {item.warnings.length>1 && <details className="cur-notices">
        <summary>More source notices ({item.warnings.length-1})<ChevronDown size={14}/></summary>
        {item.warnings.slice(1).map((w,i)=><p className="caution" key={i}>{w}</p>)}
      </details>}
    </section>
    <section className="panel ev-evidence cur-evidence" aria-label="Policy evidence">
      <div className="row">
        <h2>{wordingOnly(item) ? 'Search matches' : 'Policy evidence'}</h2>
        <button className="link" onClick={()=>search(!searching)} aria-expanded={searching}>
          <Search size={15}/>Search policies
        </button>
      </div>
      {(!empty || note || item.analysis?.status!=='complete') &&
        <p className="ev-hint">{!!direct && !empty && 'AI suggests how each passage relates to a check. Verify the wording before citing. '}
          {message}{note && !item.warnings.includes(note) && ' ' + note}</p>}
      {searching && <LibrarySearch {...props} key={focused?.join(',') || 'all'}
        condition={current.map(c=>c.text).join(' ')} close={()=>search(false)}/>}
      {pairs.length>0 && <div className="cur-compare">
        <Comparison pair={pairs[0]} {...props}/>
        {pairs.length>1 && <details key={focused?.join(',') || 'all'}>
          <summary>More comparisons ({pairs.length-1})<ChevronDown size={15}/></summary>
          {pairs.slice(1).map((pair,i)=><Comparison key={i} pair={pair} {...props}/>)}
        </details>}
      </div>}
      {hidden>0 && <button className="cur-hidden" onClick={()=>focus()}>
        Show {hidden} {hidden===1 ? 'comparison' : 'comparisons'} outside this condition
      </button>}
      {empty && !searching && <p className="ev-empty">
        No passages linked to this {focused ? 'condition' : 'item'}. A relevant policy may still exist.
        {' '}Open <strong>Search policies</strong> to see related passages or try your own terms.
      </p>}
      {!empty && !primary.length && !exceptions.length && <p className="ev-empty">
        Only reference entries surfaced. Search the policies for the underlying requirement.
      </p>}
      {cards(primary)}
      {!!exceptions.length && <section className="cur-exceptions">
        <h3><CircleAlert size={15}/>{wordingOnly(item)
          ? 'Exception keywords · check in context' : focused && direct ? 'Qualifications to review' : 'Wording to compare'}</h3>
        {cards(exceptions)}
      </section>}
      {!!additional.length && <details className="cur-more" key={focused?.join(',') || 'all'}>
        <summary>Additional passages ({additional.length})<ChevronDown size={15}/></summary>
        {cards(additional,true)}
      </details>}
      {!!manual.length && <section className="cur-manual">
        <h3>Your additions</h3>
        {cards(manual)}
      </section>}
      <p className="cur-coverage">
        {item.analysis?.followUp && 'Follow-up search included. '}
        Excerpts searched across {pages} {pages===1 ? 'page' : 'pages'} in {policies} {policies===1 ? 'policy' : 'policies'}.
      </p>
    </section>
  </>
}
