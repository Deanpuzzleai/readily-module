import { usesRelations, type EvidenceItem, type Excerpt } from './evidence.ts'

type Group = {label:string, checks:string[]}

export function heading(item:EvidenceItem) {
  return item.question || item.curation?.title || 'Review the original source'
}

export function reference(p:Excerpt, list:Excerpt[]) {
  const same = list.filter(x=>x.code===p.code && x.page===p.page)
  const suffix = same.length>1 ? ' · ' + (same.findIndex(x=>x.id===p.id)+1) : ''
  return p.code + ' · p. ' + p.page + suffix
}

export function rankedHits(hits:Excerpt[], exclude?:Excerpt[]) {
  if (!Array.isArray(hits) || !hits.every(p=>p.role==='lead' && p.id && p.quote &&
    p.document && Number.isInteger(p.page) && p.page>0 && Array.isArray(p.checks))) throw Error()
  // API order already reflects relevance and diversity. Each source range
  // is independent, including additional passages on an already cited page.
  const ids = new Set(exclude?.map(p=>p.id))
  return hits.filter(p=>{
    if (ids.has(p.id)) return false
    ids.add(p.id)
    return true
  })
}

export function wordingOnly(item:EvidenceItem) {
  return !item.analysis || (item.analysis.status==='unavailable' && item.evidence.length>0)
}

// Comparison captions are assembled by the server from two verified phrases.
// Emphasize a phrase only on its own side and only when its location is unique.
// No part of the caption can change the source text, saved ID or citation.
export function comparisonTerm(item:EvidenceItem,p:Excerpt,reason?:string) {
  const terms = new Set<string>()
  for (const flag of item.analysis?.conflicts ?? []) {
    // Multiple comparisons can link the same regulatory page. A comparison
    // button should only highlight the wording on its own side of that pair.
    if (reason!==undefined && flag.reason!==reason) continue
    if (flag.compare!=null && flag.sourceId!=null) continue
    const pair = /^Compare “(.+?)” with “(.+?)”\.$/.exec(flag.reason)
    if (!pair) continue
    if (flag.evidence.includes(p.id)) terms.add(pair[1])
    if ((flag.compare ?? flag.sourceId ?? item.source[0]?.id)===p.id) terms.add(pair[2])
  }
  if (terms.size!==1) return
  const [term] = terms
  const literal = term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/ +/g,'\\s+')
  // The reader locates emphasis with indexOf. Never point inside a longer
  // number or word when the same substring occurs earlier on the page.
  const matches = [...p.quote.matchAll(new RegExp('(?<![\\p{L}\\p{N}_])'+literal+'(?![\\p{L}\\p{N}_])','gu'))]
  if (matches.length===1 && p.quote.indexOf(matches[0][0])===matches[0].index) return matches[0][0]
}

export function comparisonReview(item:EvidenceItem, checks?:string[]) {
  const {analysis,evidence} = item
  const flagged = analysis?.conflicts ?? []
  const byId = new Map(evidence.map(p=>[p.id,p]))
  // Resolve the whole comparison before filtering. Its other side can belong
  // to a different condition or sit below the visible shortlist.
  const pairs = flagged.flatMap(({kind,reason,evidence:ids,compare,sourceId})=>{
    if (compare!=null && sourceId!=null) return []
    const anchor = compare != null ? byId.get(compare) :
      sourceId != null ? item.source.find(p=>p.id===sourceId) : item.source[0]
    const unique = new Set(ids)
    if (!anchor) return []
    unique.delete(anchor.id)
    const policies = [...unique].map(id=>byId.get(id)).filter((p):p is Excerpt=>!!p)
    if (!policies.length || policies.length!==unique.size) return []
    return [{kind,reason,policies,anchor}]
  })
  const visible = checks ? pairs.filter(({policies,anchor})=>
    [...policies,anchor].some(p=>p.checks.some(id=>checks.includes(id)))) : pairs

  function summary() {
    if (pairs.length < flagged.length) return 'Some comparisons are unavailable because a source is missing.'
    if (!analysis) {
      return evidence.some(p=>p.role==='qualification')
        ? 'Text search found possible exceptions. Check the wording in context.'
        : 'Text search only. Read the surrounding policy for limits or exceptions.'
    }
    if (analysis.status==='unavailable') return evidence.length
      ? 'AI comparison unavailable. Wording matches only. Check the source in context.'
      : 'Evidence review unavailable.'
    if (analysis.status==='partial') return 'AI comparison incomplete. Check the excerpts for other differences.'
    if (!evidence.length) return 'No policy excerpts to compare.'
    if (!pairs.length) return 'AI flagged no differences in the reviewed excerpts.'
    return 'AI flagged wording to compare. Check both sources.'
  }
  return {pairs:visible,hidden:pairs.length-visible.length,message:summary()}
}

// Keep every original condition reachable, even when a summary is incomplete.
export function conditions(item:EvidenceItem): Group[] {
  const remaining = new Set(item.checks.map(c=>c.id))
  const groups:Group[] = []
  for (const group of item.curation?.groups ?? []) {
    const checks = group.checks.filter(id=>remaining.delete(id))
    if (checks.length) groups.push({label:group.label || 'Other conditions',checks})
  }
  item.checks.forEach((c,i)=>{
    if (remaining.has(c.id)) groups.push({label:'Condition ' + (i+1), checks:[c.id]})
  })
  return groups
}

export function passages(item:EvidenceItem, checks?:string[]) {
  const visible = checks ? item.evidence.filter(p=>p.checks.some(id=>checks.includes(id))) : item.evidence
  const scoped = checks && usesRelations(item)
  function inFocus(p:Excerpt, links?:string[]) {
    return p.checks.some(id=>checks?.includes(id) && links?.includes(id))
  }
  function ranked(role:Excerpt['role'], order:string[] = [], limit:number) {
    const all = visible.filter(p=>{
      if (item.curation?.references?.includes(p.id)) return false
      if (!scoped || p.role==='lead' || p.role==='source') return p.role===role
      // A qualification for another check must not hide direct wording for this one.
      const limitOnly = inFocus(p,p.qualificationChecks) && !inFocus(p,p.directChecks)
      return role===(limitOnly ? 'qualification' : 'relevant')
    })
    if (scoped) {
      // Stable partition of the agent's selections, including those outside the shortlist.
      return all.sort((a,b)=>Number(inFocus(b,b.directChecks))-Number(inFocus(a,a.directChecks))).slice(0,limit)
    }
    const byId = new Map(all.map(p=>[p.id,p]))
    const chosen = [...new Set(order)].map(id=>byId.get(id)).filter((p):p is Excerpt=>!!p)
    // A narrower condition may be supported only by material outside the global shortlist.
    return (chosen.length ? chosen : all).slice(0,limit)
  }
  const primary = ranked('relevant',item.curation?.primary,3)
  const exceptions = ranked('qualification',item.curation?.exceptions,2)
  const included = new Set([...primary,...exceptions].map(p=>p.id))
  return {primary,exceptions,additional:visible.filter(p=>!included.has(p.id))}
}

// Consecutive sections retain the guide's reading order. The first item gives the
// section a stable identity as additional results arrive or a heading recurs.
export function sections<T extends {row:EvidenceItem, visible:boolean}>(entries:T[]) {
  const result:{id:number, name:string, document?:string, rows:T[]}[] = []
  for (const entry of entries) {
    const {row,visible} = entry
    const name = row.section?.trim() || row.source[0]?.code || 'Other obligations'
    const document = row.source[0]?.document
    let current = result.at(-1)
    if (!current || current.name!==name || current.document!==document) {
      current = {id:row.number,name,document,rows:[]}
      result.push(current)
    }
    if (visible) current.rows.push(entry)
  }
  return result.filter(s=>s.rows.length)
}
