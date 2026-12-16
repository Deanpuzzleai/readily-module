import assert from 'node:assert/strict'
import test from 'node:test'
import { comparisonReview, comparisonTerm, conditions, heading, passages, reference, sections, wordingOnly, rankedHits } from '../src/curation.ts'
import type { EvidenceItem, Excerpt } from '../src/evidence.ts'

function passage(id:string, checks:string[], role:Excerpt['role']='relevant'):Excerpt {
  return {id,checks,role,document:'p',code:'NN',page:1,title:'Notice',start:0,end:4,
    quote:'Rule',total_pages:1,revised:null}
}

const item:EvidenceItem = {
  number:1,question:'Which terms apply?',checks:['a','b','c'].map(id=>({id,text:id})),
  source:[passage('f',[],'source')],coverage:{pages:1,policies:1},warnings:[],
  evidence:[passage('e1',['a']),passage('e2',['a']),passage('e3',['a','b','c']),
    passage('e4',['c'],'qualification'),passage('e5',['a'],'qualification'),passage('e6',[],'lead')],
  curation:{title:'Terms',labels:{},primary:['e2','wrong','e2','e4'],
    exceptions:['e5'],groups:[{label:'First',checks:['a','b']},{label:'Follow up',checks:['b','absent']}]},
}

const analysis:NonNullable<EvidenceItem['analysis']> = {
  status:'complete',followUp:true,conflicts:[
    {kind:'exception',reason:'One rule excludes applicants.',evidence:['e4','e4'],compare:'e1'},
    {kind:'scope',reason:'The form covers a different group.',evidence:['e5','e2']},
  ],
}

test('the main heading preserves the original wording, including conditions after a long preamble',()=>{
  assert.equal(heading(item),item.question)
  const long = {...item,question:'An extended example. '.repeat(10)+'Except when the member declines.'}
  assert.equal(heading(long),long.question)
  assert.equal(heading({...long,curation:undefined}),long.question)
})

test('both sides of a comparison stay linked across filters and beyond the shortlist',()=>{
  const row = {...item,analysis}
  const {pairs,hidden} = comparisonReview(row,['c'])
  assert.equal(pairs.length,1)
  assert.equal(hidden,1)
  assert.deepEqual(pairs[0].policies.map(p=>p.id),['e4'])
  assert.equal(pairs[0].anchor.id,'e1')
  const samePage = [...pairs[0].policies,pairs[0].anchor]
  assert.notEqual(reference(samePage[0],samePage),reference(samePage[1],samePage))
  const other = comparisonReview(row,['a'])
  assert.equal(other.pairs.length,2)
  assert.equal(other.pairs[1].anchor,item.source[0])
  assert.deepEqual(other.pairs[1].policies.map(p=>p.id),['e5','e2'])
  assert.equal(comparisonReview(row,['b']).hidden,2)
})

test('a missing policy link never substitutes a different source or implies no differences',()=>{
  for (const update of [{compare:'missing'},{compare:'e4'},{evidence:['e4','missing']}]) {
    const conflicts = [{...analysis.conflicts[0],...update}]
    const review = comparisonReview({...item,analysis:{...analysis,conflicts}})
    assert.deepEqual(review.pairs,[])
    assert.match(review.message,/source is missing/)
  }
})

test('guide comparisons open the source block with the counterpart even across pages',()=>{
  const onPageTwo = {...passage('next',[],'source'),page:2}
  const conflicts = [{...analysis.conflicts[1],sourceId:'next'}]
  const row = {...item,analysis:{...analysis,conflicts}}
  assert.equal(comparisonReview({...row,source:[...item.source,onPageTwo]}).pairs[0].anchor,onPageTwo)
  assert.equal(comparisonReview(row).pairs.length,0)
})

test('keyword-only leads and model-selected comparisons have distinct labels',()=>{
  assert.equal(wordingOnly(item),true)
  assert.equal(wordingOnly({...item,analysis}),false)
  assert.equal(wordingOnly({...item,analysis:{...analysis,status:'unavailable'}}),true)
  assert.equal(wordingOnly({...item,analysis:{...analysis,status:'partial'}}),false)
})

test('only a finished comparison of available evidence can report no differences flagged',()=>{
  const done = {...analysis,conflicts:[]}
  const reviewed = {...item,analysis:done}
  assert.match(comparisonReview(reviewed).message,/no differences in the reviewed excerpts/)
  assert.match(comparisonReview({...reviewed,evidence:[]}).message,/No policy excerpts/)
  assert.match(comparisonReview({...item,analysis:{...done,status:'partial'}}).message,/incomplete/)
  assert.match(comparisonReview({...item,analysis:{...done,status:'unavailable'}}).message,/unavailable/)
  assert.match(comparisonReview(item).message,/Text search found possible exceptions/)
  assert.match(comparisonReview({...item,evidence:[]}).message,/Text search only/)
})

test('every condition stays reachable when groups are incomplete or duplicated',()=>{
  assert.deepEqual(conditions(item),[{label:'First',checks:['a','b']},{label:'Condition 3',checks:['c']}])
  assert.deepEqual(conditions({...item,curation:undefined}).flatMap(g=>g.checks),['a','b','c'])
})

test('ranked selections use verified roles and retain all remaining passages',()=>{
  const {primary,exceptions,additional} = passages(item)
  assert.deepEqual(primary.map(e=>e.id),['e2'])
  assert.deepEqual(exceptions.map(e=>e.id),['e5'])
  assert.deepEqual(additional.map(e=>e.id),['e1','e3','e4','e6'])
  assert.equal(new Set([...primary,...exceptions,...additional]).size,item.evidence.length)
})

test('a bibliography entry stays expandable without becoming the default on an empty condition',()=>{
  const row = {...item,curation:{...item.curation!,references:['e3']}}
  const visible=passages(row,['b'])
  assert.equal(visible.primary.length,0)
  assert.deepEqual(visible.additional.map(p=>p.id),['e3'])
})

test('focusing a requirement surfaces omitted evidence and exceptions, without unrelated links',()=>{
  const {primary,exceptions,additional} = passages(item,['c'])
  assert.deepEqual(primary.map(e=>e.id),['e3'])
  assert.deepEqual(exceptions.map(e=>e.id),['e4'])
  assert.deepEqual(additional,[])
  assert.deepEqual(passages(item,['absent']),{primary:[],exceptions:[],additional:[]})
  const ungrouped = passages({...item,curation:undefined})
  assert.equal(ungrouped.primary.length,3)
  assert.equal(ungrouped.exceptions.length,2)
})

test('narrowing a review brings direct wording forward and limits qualifications to the right check',()=>{
  const background = passage('broad',['a','b'])
  const mixed = {...passage('mixed',['a','b'],'qualification'),directChecks:['a'],qualificationChecks:['b']}
  const direct = {...passage('narrow',['b']),directChecks:['b']}
  const row = {...item,analysis:{...analysis,relations:'v1' as const},evidence:[background,mixed,direct],
    curation:{...item.curation!,primary:['broad'],exceptions:['mixed']}}
  assert.deepEqual(passages(row).primary,[background])
  assert.deepEqual(passages(row,['a']).primary,[mixed,background])
  assert.deepEqual(passages(row,['a']).exceptions,[])
  assert.deepEqual(passages(row,['b']).primary,[direct,background])
  assert.deepEqual(passages(row,['b']).exceptions,[mixed])
})

test('guide headings preserve source order and stable identities across filters and new results',()=>{
  const rows=['First','First','Next','First'].map((section,i)=>({
    row:{...item,section,number:i+1},visible:i!==0,
  }))
  const groups=sections(rows)
  assert.deepEqual(groups.map(s=>s.id),[1,3,4])
  assert.deepEqual(groups.flatMap(s=>s.rows.map(e=>e.row.number)),[2,3,4])
  assert.equal(sections(rows.slice(0,2))[0].id,groups[0].id)
  const other={...rows[1],row:{...rows[1].row,number:5,source:[{...item.source[0],document:'other'}]}}
  assert.equal(sections([...rows,other]).length,4)
})

test('distinct clauses on a cited page survive both related and manual search',()=>{
  const a = passage('doc.1.0.4',[],'lead')
  const b = {...a,id:'doc.1.5.9',start:5,end:9,quote:'Late'}
  assert.deepEqual(rankedHits([a,b,b],[a]),[b])
  assert.deepEqual(rankedHits([a,b,b]),[a,b])
  assert.notEqual(reference(a,[a,b]),reference(b,[a,b]))
})

test('comparison emphasis respects source identity, exact offsets and ambiguous repetition',()=>{
  const conflicts = [{...analysis.conflicts[0],reason:'Compare “3 working days” with “5 days”.'}]
  const r = {...item,analysis:{...analysis,conflicts}}
  const p = {...item.evidence[3],quote:'🗎 Send within 3 working\ndays. Copy within 5 days.'}
  assert.equal(comparisonTerm(r,p),'3 working\ndays')
  assert.equal(comparisonTerm(r,{...p,id:'e1'}),'5 days')
  assert.equal(comparisonTerm(r,{...p,id:'unlinked'}),undefined)
  assert.equal(comparisonTerm(r,{...p,quote:p.quote.repeat(2)}),undefined)
})

test('a clicked comparison highlights its own term on a shared letter page, independently of form order',()=>{
  const letter = {...passage('letter',[],'source'),code:'APL 10-017',page:4,
    quote:'Give notice within 3 days. Keep records for two\nyears.'}
  const first = 'Compare “within 6 days” with “within 3 days”.'
  const second = 'Compare “one year” with “two years”.'
  const conflicts = [first,second].map(reason=>({
    kind:'difference' as const,reason,evidence:['e1'],sourceId:letter.id,
  }))
  const policy = {...item.evidence[0],quote:'Notify within 6 days. Retain for one year.'}
  const row = {...item,source:[item.source[0],letter],evidence:[policy],analysis:{...analysis,conflicts}}
  const {pairs} = comparisonReview(row)
  assert.equal(reference(pairs[1].anchor,row.source),'APL 10-017 · p. 4')
  assert.equal(comparisonTerm(row,item.source[0],first),undefined)
  assert.equal(comparisonTerm(row,letter),undefined)
  assert.equal(comparisonTerm(row,letter,first),'within 3 days')
  assert.equal(comparisonTerm(row,letter,second),'two\nyears')
  assert.equal(comparisonTerm(row,policy,first),'within 6 days')
  assert.equal(comparisonTerm(row,policy,second),'one year')
  assert.equal(comparisonTerm(row,letter,'unlinked'),undefined)
})

test('a regulatory term never points to a substring in the wrong deadline',()=>{
  const conflicts = [{...analysis.conflicts[1],sourceId:'f',reason:'Compare “7 days” with “5 days”.'}]
  const row = {...item,analysis:{...analysis,conflicts}}
  const source = item.source[0]
  assert.equal(comparisonTerm(row,{...source,quote:'Allow 15 days.'}),undefined)
  assert.equal(comparisonTerm(row,{...source,quote:'Allow 15 days. Send within 5 days.'}),undefined)
  assert.equal(comparisonTerm(row,{...source,quote:'Allow 5 days.'}),'5 days')
  const ambiguous = {...item,analysis:{...analysis,conflicts:[{...conflicts[0],compare:'e1'}]}}
  assert.equal(comparisonReview(ambiguous).pairs.length,0)
})
