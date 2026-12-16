export type Excerpt = {
  id: string
  document: string
  code: string
  title: string
  page: number
  start: number
  end: number
  quote: string
  role: 'source' | 'relevant' | 'qualification' | 'lead'
  checks: string[]
  directChecks?: string[]
  qualificationChecks?: string[]
  revised: string | null
  total_pages: number
}

export type EvidenceItem = {
  analysis?: {
    status: 'complete' | 'partial' | 'unavailable'
    relations?: 'v1'
    note?: string
    conflicts: {kind:'difference'|'exception'|'scope', reason:string, evidence:string[], compare?:string, sourceId?:string}[]
    followUp:boolean
  }
  section?: string
  curation?: {
    title:string
    groups:{label:string,checks:string[]}[]
    primary:string[]
    exceptions:string[]
    references?:string[]
    labels:Record<string,string>
  }
  sourceDate?: string | null
  number: number
  question: string
  source: Excerpt[]
  checks: {id: string, text: string, sourcePages?: number[]}[]
  evidence: Excerpt[]
  warnings: string[]
  coverage: {policies: number, pages: number}
}

export type EvidenceData = {
  schema: 'evidence-v1'
  project: {id: string, name: string, partial: boolean}
  snapshot: string
  version: string
  forms: EvidenceItem[]
  guideReviews: EvidenceItem[]
  guide: {
    title: string
    pages: number
    covered_pages: number[]
    issues: string[]
    ledger: {page: number, source_page?: number, document?: string, code?: string,
      text: string, disposition: string, numbers: number[]}[]
  }
}

export function deskApi(data: EvidenceData) {
  return '/api/projects/' + encodeURIComponent(data.project.id)
}
export function pageUrl(api: string, document: string, page: number) {
  return api + '/documents/' + encodeURIComponent(document) + '/pages/' + page
}
export function pdfUrl(api: string, document: string, page: number) {
  return api + '/documents/' + encodeURIComponent(document) + '/pdf#page=' + page
}
function projectHash(data: EvidenceData) {
  return '#project/' + encodeURIComponent(data.project.id) + '/'
}
export function deskHash(data: EvidenceData, guide: boolean, n: number) {
  return projectHash(data) + (guide ? 'guide/' : 'form/') + n
}
export function deskRoute(data: EvidenceData, hash: string) {
  const base = projectHash(data)
  const match = hash.startsWith(base) && /^(form|guide)\/(\d+)$/.exec(hash.slice(base.length))
  if (!match) return {guide: !data.forms.length, number: 1}
  const guide = match[1] === 'guide'
  const number = Number(match[2])
  return {guide, number: Number.isSafeInteger(number) && number > 0 ? number : 1}
}

export type Draft = { decision: string, note: string, selected: Excerpt[], updated: string }
export const blank: Draft = { decision: '', note: '', selected: [], updated: '' }
export const followUp = 'Needs review'
export function choices(guide: boolean) {
  return guide ? ['Covered', 'Update policy', 'Write new policy', followUp] : ['Yes', 'Partial', 'No', followUp]
}
export function reviewed(draft: Draft) {
  return !!draft.decision && draft.decision !== followUp
}

export function usesRelations(row: EvidenceItem) {
  return row.analysis?.relations==='v1' && row.analysis.status!=='unavailable'
}

// A single quotation can address one detail directly and give context for another.
// Keep the relation attached to the check, even when the user narrows the list.
export function passageRelation(p: Excerpt, checks?: string[]) {
  if (p.role==='lead' || p.role==='source') return
  const labels = new Set<string>()
  for (const id of p.checks) {
    if (checks && !checks.includes(id)) continue
    const direct = p.directChecks?.includes(id)
    const limit = p.qualificationChecks?.includes(id)
    if (direct) labels.add('Direct wording')
    if (limit) labels.add('Qualification')
    if (!direct && !limit) labels.add('Related')
  }
  return labels.size>1 ? 'Mixed links' : labels.values().next().value
}

// These counts describe the suggested reading list. The analyst owns the decision.
export function coverage(row:EvidenceItem) {
  const relations = usesRelations(row)
  const entries = row.evidence.filter(p=>!row.curation?.references?.includes(p.id) &&
    (!relations || p.role==='relevant' || p.role==='qualification'))
  const ids = new Set(entries.flatMap(p=>p.checks))
  const direct = relations ? new Set(entries.flatMap(p=>p.checks.filter(id=>p.directChecks?.includes(id)))) : undefined
  const missing = row.checks.filter(c=>!ids.has(c.id))
  const related = direct ? row.checks.filter(c=>ids.has(c.id) && !direct.has(c.id)) : []
  const gaps = direct ? row.checks.filter(c=>!direct.has(c.id)) : missing
  const incomplete = row.analysis?.status==='partial' || row.analysis?.status==='unavailable'
  return {ids,missing,incomplete,linked:row.checks.length-missing.length,direct,related,gaps}
}

export function draftReview(row:EvidenceItem,draft:Draft,invalid?:ReadonlySet<string>) {
  const {missing,incomplete,related,direct,gaps} = coverage(row)
  const positive = draft.decision==='Yes' || draft.decision==='Covered'
  const issues:string[]=[]
  if (positive && !draft.selected.length) issues.push('No citation selected.')
  if (draft.selected.some(p=>invalid?.has(p.id))) issues.push('A selected citation could not be verified. Check the PDF.')
  if (missing.length) issues.push(missing.length===1 ? 'One check has no linked passage.'
    : missing.length+' checks have no linked passage.')
  if (related.length) issues.push(related.length===1 ? 'One check has only related wording.'
    : related.length+' checks have only related wording.')
  if (incomplete) issues.push('The AI comparison is incomplete.')
  if (positive && draft.selected.length && (direct || row.checks.length>1) && !gaps.length) {
    const selected = new Set(draft.selected.map(p=>p.id))
    const cited = coverage({...row,evidence:row.evidence.filter(p=>selected.has(p.id))})
    if (cited.gaps.length) issues.push('Check that your citations address each condition.')
  }
  const status = !reviewed(draft) ? 'Decision pending' : issues.length ? 'Check evidence' : 'Draft prepared'
  return {positive,issues,status}
}

function comparisonNotices(row:EvidenceItem) {
  function locate(id:string) {
    const p = [...row.evidence,...row.source].find(e=>e.id===id)
    return p ? p.code+' p. '+p.page+' ['+p.start+'–'+p.end+']' : 'Missing reference'
  }
  return (row.analysis?.conflicts ?? []).map(flag=>{
    const other = flag.compare ? locate(flag.compare) : flag.sourceId ? locate(flag.sourceId) : 'regulatory requirement'
    return 'Possible '+flag.kind+' · '+flag.evidence.map(locate).join(', ')+' vs '+other+'\n'+flag.reason
  }).join('\n\n')
}
function draftScope(data: EvidenceData) {
  return [data.schema, data.snapshot, data.version, 'project', data.project.id]
}
export function keyFor(data: EvidenceData, guide: boolean, number: number) {
  return [...draftScope(data), guide ? 'guide' : 'form', number].join(':')
}

export type BlockNote = {text: string, local: boolean}
// The index is always from the original ledger, never the filtered display.
export function blockKey(data: EvidenceData, index: number) {
  return [...draftScope(data), 'guide-block', data.guide.ledger[index].page, index + 1].join(':')
}
export function exportName(data: EvidenceData, name: string) {
  const safe = data.project.name.replace(/[^\p{L}\p{N}_-]+/gu, '-').slice(0, 64)
  return safe + '-' + name + (data.project.partial ? '-partial' : '')
}
export function tabCopy(rows:(string|number)[][]) {
  return rows.map((r,i)=>[...r,i===0?'Save status':'Tab copy · saved version unverified'])
}
function exportTitle(data: EvidenceData, title: string) {
  return data.project.name + ' · ' + title + (data.project.partial ? ' · Partial export' : '')
}
export function blockRows(data: EvidenceData, notes: BlockNote[]) {
  if (notes.length !== data.guide.ledger.length) throw Error('Notes and guide blocks differ')
  return [['Guide', 'Page', 'Block', 'Source text', 'Analyst note', 'Snapshot', 'Version'],
    ...data.guide.ledger.flatMap((block, i) => notes[i].text.trim() ? [[
      exportTitle(data, block.code || data.guide.title), block.source_page ?? block.page,
      i + 1, block.text, notes[i].text, data.snapshot, data.version,
    ]] : [])]
}

// The reader changes line wrapping. Recover the corresponding raw Python code-point range
// by position, even if the same phrase occurs more than once on the page.
export function selectionRange(raw:string, before:string, selection:string) {
  const compact = (s:string) => s.replace(/\s/g,'')
  const prefix = compact(before)
  const picked = compact(selection)
  if (!picked || !compact(raw).startsWith(prefix + picked)) return
  const points = Array.from(raw)
  const positions = points.flatMap((c,i) => /\s/.test(c) ? [] : [i])
  const offset = Array.from(prefix).length
  const start = positions[offset]
  const end = positions[offset + Array.from(picked).length - 1] + 1
  const quote = points.slice(start,end).join('')
  if (compact(quote) === picked) return {start,end,quote}
}

type Locator = Omit<Excerpt, 'quote'>
type Stored = {decision: string, note: string, updated: string, selected: (string | Locator)[]}

// Keep only IDs for suggested passages and source coordinates for manual additions.
// Even after a reload the actual quotation must come from the current source.
export function serialize(draft: Draft, row: EvidenceItem) {
  const selected = draft.selected.map(p => {
    if (row.evidence.some(e => e.id === p.id)) return p.id
    const {quote: _, ...locator} = p
    return locator
  })
  return JSON.stringify({...draft, selected})
}

export async function restoreDraft(
  raw: string | null, row: EvidenceItem, guide: boolean, snapshot: string,
  read: (id: string, page: number) => Promise<Pick<Excerpt,'document'|'page'|'code'|'title'|'revised'|'total_pages'> &
    {snapshot: string, text: string, role: string}>,
): Promise<Draft> {
  if (raw === null) return blank
  const saved: Stored = JSON.parse(raw)
  if (!saved || !['', ...choices(guide)].includes(saved.decision) || typeof saved.note !== 'string' ||
      typeof saved.updated !== 'string' || new Date(saved.updated).toISOString() !== saved.updated ||
      !Array.isArray(saved.selected)) throw Error('Invalid saved review')
  const selected = await Promise.all(saved.selected.map(async item => {
    if (typeof item === 'string') {
      const original = row.evidence.find(p => p.id === item)
      if (!original) throw Error('Missing passage')
      return original
    }
    const {id, document, code, page, total_pages, start, end} = item
    if (item.role !== 'lead' || typeof document !== 'string' || !/^[a-zA-Z0-9_-]+$/.test(document) ||
        typeof code !== 'string' || !code.trim() || typeof item.title !== 'string' ||
        !(item.revised === null || typeof item.revised === 'string') ||
        ![page, total_pages, start, end].every(Number.isSafeInteger) || page < 1 || page > total_pages ||
        start < 0 || end <= start || id !== [document, page, start, end].join('.')) throw Error('Invalid locator')
    const source = await read(document, page)
    if (source.role !== 'policy' || source.code !== code || source.title !== item.title ||
        source.total_pages !== total_pages || source.revised !== item.revised ||
        source.document !== document || source.page !== page || source.snapshot !== snapshot ||
        typeof source.text !== 'string') throw Error('Source changed')
    const text = Array.from(source.text)
    if (end > text.length) throw Error('Invalid range')
    return {...item, checks: [], quote: text.slice(start, end).join('')}
  }))
  if (new Set(selected.map(p => p.id)).size !== selected.length) throw Error('Duplicate passage')
  return {decision: saved.decision, note: saved.note, updated: saved.updated, selected}
}

export function exportRows(data: EvidenceData, guide: boolean, drafts: Draft[],invalid?:ReadonlySet<string>) {
  const rows = guide ? data.guideReviews : data.forms
  const relations = rows.some(usesRelations)
  if (drafts.length !== rows.length) throw Error('Drafts and review items differ')
  const scope = data.guide
  const title = exportTitle(data, guide ? scope.title + ' · ' + scope.covered_pages.length + '/' + scope.pages + ' pages in scope'
    : 'Form review')
  return [[
    'Review draft', 'Item', guide ? 'Obligation' : 'Question', 'Regulatory source', 'Analyst decision',
    'Review status', 'Selected citations', 'Notes', 'Source notices', 'Edited (UTC)', 'Snapshot', 'Version',
    'Draft readiness','Review issues','Checks without linked passages','Possible differences to review',
    ...(relations ? ['Checks with only related wording'] : []),
  ], ...rows.map((row, i) => {
    const draft = drafts[i]
    const {missing,related} = coverage(row)
    const {status,issues} = draftReview(row,draft,invalid)
    return [
      title, row.number, row.question, [...new Set(row.source.map(p => p.code + ' p. ' + p.page))].join('\n'),
      draft.decision, reviewed(draft) ? 'Reviewed' : 'Open',
      draft.selected.map(p => p.code + ' p. ' + p.page + (p.revised ? ' · revised ' + p.revised : '') +
        '\n' + p.quote).join('\n\n'),
      draft.note, row.warnings.join('\n'), draft.updated, data.snapshot, data.version,
      status,[...issues,row.analysis?.note].filter(Boolean).join('\n'),
      missing.map(c=>c.text).join('\n'),comparisonNotices(row),
      ...(relations ? [usesRelations(row) ? related.map(c=>c.text).join('\n') : 'Not assessed'] : []),
    ]
  })]
}
