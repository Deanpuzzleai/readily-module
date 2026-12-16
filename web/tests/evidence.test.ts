import assert from 'node:assert/strict'
import test from 'node:test'
import { blank, blockKey, blockRows, choices, coverage, deskApi, deskHash, deskRoute, draftReview, exportName, exportRows, tabCopy,
  keyFor, pageUrl, passageRelation, pdfUrl, restoreDraft, reviewed, serialize, selectionRange } from '../src/evidence.ts'
import type { Draft, EvidenceData, Excerpt } from '../src/evidence.ts'
import { csv } from '../src/csv.ts'

const sample: Excerpt = {
  id: 'doc.7.2.6', document: 'doc', page: 7, code: 'PP.0001', title: 'Authorization',
  start: 2, end: 6, quote: 'Text', total_pages: 8, revised: null, role:'qualification', checks:['first'],
}
const manual: Excerpt = {...sample, id:'doc.8.1.5', page:8, start:1, end:5, quote:'Rule', role:'lead', checks:[]}
const item = {
  number:1, question:'Subject to exceptions?', evidence:[sample], checks:[{id:'first',text:'Scope'}],
  source:[{...sample, code:'APL', role:'source' as const}], warnings:[], coverage:{pages:5, policies:1},
}
const data: EvidenceData = {
  project:{id:'review',name:'Review',partial:false},
  schema:'evidence-v1', version:'v', snapshot:'s', forms:[item], guideReviews:[item],
  guide:{title:'Guide', pages:10, covered_pages:[7], ledger:[], issues:[]},
}
const draft: Draft = {decision:'No', note:'=SUM(9)', selected:[manual,sample], updated:'2026-01-01T00:00:00.000Z'}
const source = async (document:string,page:number)=>({...sample,role:'policy',document,page,text:'🗎Rule.',snapshot:'s'})

const analysis = {status:'complete' as const,relations:'v1' as const,conflicts:[],followUp:false}

test('one passage may supply direct wording for one check, qualify another and give background for a third',()=>{
  const p = {...sample,checks:['first','timing','location'],directChecks:['first'],qualificationChecks:['timing']}
  const checks = [...item.checks,{id:'timing',text:'Timing'},{id:'location',text:'Location'},{id:'recipient',text:'Recipient'}]
  const row = {...item,checks,analysis,evidence:[p]}
  assert.equal(passageRelation(p),'Mixed links')
  assert.equal(passageRelation(p,['first']),'Direct wording')
  assert.equal(passageRelation(p,['timing']),'Qualification')
  assert.equal(passageRelation(p,['location']),'Related')
  assert.equal(passageRelation(p,['recipient']),undefined)
  const {direct,related,missing,gaps} = coverage(row)
  assert.deepEqual([...direct!],['first'])
  assert.deepEqual(related.map(c=>c.id),['timing','location'])
  assert.deepEqual(missing.map(c=>c.id),['recipient'])
  assert.deepEqual(gaps.map(c=>c.id),['timing','location','recipient'])
  for (const guide of [true,false]) {
    const choice = {...draft,selected:[p],decision:guide ? 'Covered' : 'Yes'}
    const [header,record] = exportRows({...data,forms:[row],guideReviews:[row]},guide,[choice])
    const field = (name:string)=>record[header.indexOf(name)]
    assert.equal(field('Analyst decision'),choice.decision)
    assert.equal(field('Draft readiness'),'Check evidence')
    assert.equal(field('Selected citations'),'PP.0001 p. 7\nText')
    assert.equal(field('Checks with only related wording'),'Timing\nLocation')
    assert.equal(field('Checks without linked passages'),'Recipient')
  }
})

test('all linked checks can still have a gap and positive drafts keep their selected citations',async()=>{
  const context = {...sample,role:'relevant' as const}
  const row = {...item,analysis,evidence:[context]}
  assert.equal(coverage(row).linked,1)
  assert.equal(coverage(row).gaps.length,1)
  const choice = {...draft,decision:'Covered',selected:[context]}
  assert.match(draftReview(row,choice).issues.join(' '),/only related wording/)
  const direct = {...manual,role:'relevant' as const,checks:['first'],directChecks:['first']}
  const complete = {...row,evidence:[context,direct]}
  assert.equal(coverage(complete).gaps.length,0)
  assert.equal(draftReview(complete,choice).status,'Check evidence')
  const ready = {...choice,selected:[direct]}
  assert.equal(draftReview(complete,ready).status,'Draft prepared')
  assert.deepEqual(await restoreDraft(serialize(ready,complete),complete,true,'s',source),ready)
})

test('manual, reference, unlinked and fallback text cannot acquire a direct classification',()=>{
  const inherited = {...manual,checks:['first'],directChecks:['first']}
  const p = {...sample,directChecks:['first','extra']}
  const row = {...item,analysis,evidence:[inherited,p],checks:[...item.checks,{id:'extra',text:'Extra'}]}
  assert.equal(passageRelation(inherited),undefined)
  assert.deepEqual([...coverage(row).direct!],['first'])
  const refs={...row,curation:{references:[p.id],title:'Scope',groups:[],primary:[],exceptions:[],labels:{}}}
  assert.equal(coverage(refs).direct?.size,0)
  assert.equal(coverage(refs).linked,0)
  const fallback = {...row,analysis:{...analysis,status:'unavailable' as const}}
  assert.equal(coverage(fallback).direct,undefined)
  assert.equal(coverage(item).direct,undefined)
  const [header,,last] = exportRows({...data,forms:[row,fallback]},false,[blank,blank])
  assert.equal(last[header.indexOf('Checks with only related wording')],'Not assessed')
})

test('check coverage distinguishes links from citations, missing passages and partial comparisons',()=>{
  const row={...item,checks:[...item.checks,{id:'second',text:'Additional rule'}]}
  assert.deepEqual(coverage(row).missing.map(c=>c.id),['second'])
  assert.equal(coverage(row).linked,1)
  assert.equal(coverage({...item,evidence:[]}).missing.length,1)
  const refs={...item,curation:{references:[sample.id],title:'Scope',groups:[],primary:[],exceptions:[],labels:{}}}
  assert.equal(coverage(refs).linked,0)
  for (const decision of ['Yes','Covered']) {
    const response={...blank,decision}
    assert.ok(reviewed(response))
    assert.equal(draftReview(row,response).status,'Check evidence')
    assert.match(draftReview(row,response).issues.join(' '),/No citation selected.*no linked passage/)
    const selected={...response,selected:[sample]}
    assert.equal(draftReview(item,selected).status,'Draft prepared')
    const partial={...item,analysis:{status:'partial' as const,conflicts:[],followUp:false}}
    assert.equal(draftReview(partial,selected).status,'Check evidence')
    const complete={...row,evidence:[sample,{...manual,role:'relevant' as const,checks:['second']}]}
    assert.equal(coverage(complete).linked,2)
    assert.equal(draftReview(complete,selected).status,'Check evidence')
  }
})

test('CSV keeps issues and comparison leads separate from the analyst’s decision and exact quotes',()=>{
  const row={...item,checks:[...item.checks,{id:'second',text:'Payment deadline'}],
    analysis:{status:'partial' as const,followUp:true,note:'Some links were omitted.',
      conflicts:[{kind:'scope' as const,reason:'Check the age exception.',evidence:[sample.id]}]}}
  const [header,record]=exportRows({...data,forms:[row]},false,[{...draft,decision:'Yes',selected:[manual]}])
  const field=(name:string)=>record[header.indexOf(name)]
  assert.equal(field('Analyst decision'),'Yes')
  assert.equal(field('Draft readiness'),'Check evidence')
  assert.equal(field('Selected citations'),'PP.0001 p. 8\nRule')
  assert.match(String(field('Review issues')),/Some links were omitted/)
  assert.equal(field('Checks without linked passages'),'Payment deadline')
  assert.match(String(field('Possible differences to review')),/PP\.0001 p\. 7.*\nCheck the age exception/)
  assert.equal(tabCopy([header,record])[1].at(-1),'Tab copy · saved version unverified')
})

test('a previously selected citation with a page error stays visible with an export warning',()=>{
  const invalid=new Set([manual.id])
  const [headers,record]=exportRows(data,false,[draft],invalid)
  assert.equal(record[headers.indexOf('Draft readiness')],'Check evidence')
  assert.match(String(record[headers.indexOf('Review issues')]),/could not be verified/)
  assert.match(String(record[headers.indexOf('Selected citations')]),/Rule/)
  assert.equal(draftReview(item,draft,new Set()).status,'Draft prepared')
})

test('custom citations use the selected occurrence and preserve native line breaks', ()=>{
  assert.deepEqual(selectionRange('🗎Rule 7\nRule\n7.', '🗎Rule 7 ', 'Rule 7'),{start:8,end:14,quote:'Rule\n7'})
  assert.equal(selectionRange('Rule', 'R', 'xx'),undefined)
  assert.equal(selectionRange('Rule', '', ' '),undefined)
})

test('draft keys isolate decisions across workflows and source or extraction changes', ()=>{
  const key = keyFor(data,false,1)
  assert.notEqual(key,keyFor(data,true,1))
  assert.notEqual(key,keyFor(data,false,2))
  assert.notEqual(key,keyFor({...data,snapshot:'s2'},false,1))
  assert.notEqual(key,keyFor({...data,version:'v2'},false,1))
})

test('project links stay within the same review and support guide-only and pending arrivals', ()=>{
  const d = {...data,project:{id:'run_a',name:'Pilot',partial:true},forms:[]}
  assert.deepEqual(deskRoute(d,'#project/run_a'),{guide:true,number:1})
  assert.deepEqual(deskRoute({...d,guideReviews:[]},'#project/run_a'),{guide:true,number:1})
  assert.equal(deskHash(d,true,2),'#project/run_a/guide/2')
  assert.deepEqual(deskRoute(d,deskHash(d,false,3)),{guide:false,number:3})
  assert.deepEqual(deskRoute(d,'#project/run_b/form/4'),{guide:true,number:1})
  assert.equal(pageUrl(deskApi(d),'doc',9),'/api/projects/run_a/documents/doc/pages/9')
  assert.equal(pdfUrl(deskApi(d),'doc',9),'/api/projects/run_a/documents/doc/pdf#page=9')
  assert.equal(deskHash(data,false,2),'#project/review/form/2')
  assert.equal(pageUrl(deskApi(data),'doc',1),'/api/projects/review/documents/doc/pages/1')
})

test('project drafts stay isolated and remain valid as more items arrive and processing ends', ()=>{
  const block = {page:15,source_page:2,document:'b',code:'Notice B',text:'Rule.',disposition:'mapped',numbers:[1]}
  const d = {...data,project:{id:'run_1',name:'My / Project',partial:true},guide:{...data.guide,ledger:[block]}}
  const complete = {...d,project:{...d.project,partial:false},forms:[item,{...item,number:2}]}
  const other = {...d,project:{...d.project,id:'run_2'}}
  assert.notEqual(keyFor(d,false,1),keyFor(data,false,1))
  assert.notEqual(keyFor(d,false,1),keyFor(other,false,1))
  assert.notEqual(blockKey(d,0),blockKey(other,0))
  assert.equal(keyFor(d,false,1),keyFor(complete,false,1))
  assert.equal(blockKey(d,0),blockKey(complete,0))
  assert.equal(exportName(d,'Form-draft'),'My-Project-Form-draft-partial')
  assert.equal(exportName(complete,'Form-draft'),'My-Project-Form-draft')
  const label = exportRows(d,false,[draft])[1][0]
  assert.equal(label,'My / Project · Form review · Partial export')
  assert.equal(exportRows(complete,false,[draft,blank])[2][0],'My / Project · Form review')
  assert.deepEqual(blockRows(d,[{text:'Note',local:true}])[1].slice(0,3),['My / Project · Notice B · Partial export',2,1])
})

test('spreadsheets get literal text even when a cell contains a formula prefix or a hidden delimiter', ()=>{
  for (const value of ['=SUM(1)', ' +1', '\u200b-1', '\tvalue', '\nstart', '＠SUM(1)']) {
    assert.equal(csv([[value]]),'"\'' + value + '"\r\n')
  }
  assert.equal(csv([['a,b', 'A "quote"\nline', 42]]),'"a,b","A ""quote""\nline","42"\r\n')
})

test('ledger notes keep blocks distinct on the same page, with safe and selective CSV export', ()=>{
  const block = {page:7,text:'=hidden',disposition:'unresolved',numbers:[]}
  const d = {...data,guide:{...data.guide,ledger:[block,{...block,text:'@printed'}]}}
  assert.notEqual(blockKey(d,0),blockKey(d,1))
  assert.notEqual(blockKey(d,0),blockKey({...d,version:'next'},0))
  assert.notEqual(blockKey(d,0),keyFor(d,true,1))
  const notes = [{text:' ',local:true},{text:'=formula',local:true}]
  const rows = blockRows(d,notes)
  assert.equal(rows.length,2)
  assert.deepEqual(rows[1].slice(1,5),[7,2,'@printed','=formula'])
  assert.match(csv(rows),/"'@printed","'=formula"/)
  assert.throws(()=>blockRows(d,[]))
})
test('answers are analyst-owned even if evidence is absent or contains an exception', async ()=>{
  for (const guide of [true,false]) {
    for (const decision of choices(guide)) {
      const choice = {...draft,decision,selected:[]}
      assert.deepEqual(await restoreDraft(serialize(choice,item),item,guide,'s',source),choice)
      const batch = exportRows(data,guide,[choice])
      assert.equal(batch[1][4],decision)
      assert.equal(batch[1][6],'')
      assert.equal(reviewed(choice),decision !== 'Needs review')
    }
  }
  assert.equal(reviewed(blank),false)
  assert.deepEqual(await restoreDraft(null,item,false,'s',source),blank)
})
test('restore uses source text and code-point offsets for manual quotes, never a stored quote', async ()=>{
  const raw = serialize(draft,item)
  assert.doesNotMatch(raw,/Text|Rule/)
  const saved = JSON.parse(raw)
  saved.selected[0].quote='override'
  assert.deepEqual(await restoreDraft(JSON.stringify(saved),item,false,'s',source),draft)
  await assert.rejects(restoreDraft(raw,item,false,'other',source))
  await assert.rejects(restoreDraft(raw,{...item,evidence:[]},false,'s',source))
  await assert.rejects(restoreDraft(raw,item,true,'s',source))
  for (const v of [{page:2},{start:0},{document:'../dir'},{role:'source'},{code:'wrong'},{end:99,id:'doc.8.1.99'}]) {
    const broken = JSON.parse(raw)
    Object.assign(broken.selected[0],v)
    await assert.rejects(restoreDraft(JSON.stringify(broken),item,false,'s',source))
  }
})
test('draft export preserves selection order and guards formula cells and unreviewed items', ()=>{
  const sheet = csv(exportRows(data,false,[draft]))
  assert.match(sheet,/PP\.0001 p\. 8\nRule\n\nPP\.0001 p\. 7\nText/)
  assert.match(sheet,/"'=SUM\(9\)"/)
  const pending = csv(exportRows(data,true,[blank]))
  assert.doesNotMatch(pending,/Text|Rule|Covered/)
  assert.match(pending,/1\/10 pages in scope/)
  assert.throws(()=>exportRows(data,false,[]))
})
