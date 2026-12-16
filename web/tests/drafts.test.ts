import assert from 'node:assert/strict'
import test from 'node:test'
import { CloudDrafts, draftKey } from '../src/drafts.ts'
import {resumeSession, sessionPaused} from '../src/session.ts'

const api='/api/projects/one'
const open = (id=api)=>new CloudDrafts(id,()=>{})
function writes(init:RequestInit) {return JSON.parse(init.body as string)}

test('cloud export waits for writes and detects stale remote records, including notes',async t=>{
  const d=open()
  const drafts:Record<string,{revision:number,raw:string}>={}
  let fail=false
  t.mock.method(globalThis,'fetch',async (path:string,init:RequestInit)=>{
    if (fail) throw Error('Offline')
    if (!init.method) return Response.json({drafts})
    const {revision,raw}=writes(init)
    await new Promise(resolve=>setImmediate(resolve))
    const saved={revision:revision+1,raw}
    drafts[path.split('/').at(-1)!]=saved
    return Response.json(saved)
  })
  await d.load()
  d.set('form-1','mine')
  assert.ok(await d.verifyExport(['form-1']))
  assert.equal(d.dirty,false)
  drafts['block-2']={revision:1,raw:'new note'}
  assert.equal(await d.verifyExport(['block-2']),false)
  drafts['form-1']={revision:2,raw:'another reviewer'}
  assert.equal(await d.verifyExport(['form-1']),false)
  assert.equal(d.get('form-1'),'mine')
  fail=true
  assert.equal(await d.verifyExport(['form-2']),false)
})

test('complete exports detect obligations added in another tab before any decision is saved',async t=>{
  const d=open()
  let counts:{forms:number,guides:number}|undefined={forms:1,guides:1}
  t.mock.method(globalThis,'fetch',async ()=>Response.json({drafts:{},counts}))
  await d.load()
  assert.ok(await d.verifyExport(['guide-1'],'guides'))
  counts.guides++
  assert.equal(await d.verifyExport(['guide-1'],'guides'),false)
  assert.ok(await d.verifyExport(['form-1'],'forms'))
  assert.ok(await d.verifyExport(['guide-1'])) // Clearly marked partial export.
  assert.ok(await d.verifyExport(['guide-1','guide-2'],'guides'))
  counts=undefined
  assert.equal(await d.verifyExport(['guide-1'],'guides'),false)
})

test('expired sessions preserve unsaved edits and wait for a manual resume on each 401',async t=>{
  const drafts=open()
  let valid=false
  const calls:{revision:number,raw:string}[]=[]
  t.after(resumeSession)
  t.mock.method(globalThis,'fetch',async (_:string,init:RequestInit)=>{
    if (!init.method) return Response.json({drafts:{}})
    const body=writes(init)
    calls.push(body)
    if (!valid) return new Response(null,{status:401})
    return Response.json({...body,revision:body.revision+1})
  })
  await drafts.load()
  drafts.set('form-1','first')
  const save=drafts.flush()
  await new Promise(resolve=>setImmediate(resolve))
  assert.ok(sessionPaused())
  assert.ok(drafts.dirty)
  assert.equal(calls.length,1)
  drafts.set('form-1','latest')
  resumeSession()
  await new Promise(resolve=>setImmediate(resolve))
  assert.ok(sessionPaused())
  assert.equal(drafts.get('form-1'),'latest')
  assert.equal(calls.length,2)
  valid=true
  resumeSession()
  assert.ok(await save)
  assert.equal(calls.length,4)
  assert.deepEqual(calls.at(-1),{raw:'latest',revision:1})
  assert.equal(drafts.dirty,false)
})

test('cloud revisions are scoped by project and role, including cleared source notes',async t=>{
  const first=open(), second=open('/api/projects/two')
  const paths:string[]=[]
  t.mock.method(globalThis,'fetch',async (path:string, init:RequestInit)=>{
    paths.push(path)
    if (!init.method) return Response.json({drafts:path.startsWith(api+'/') ?
      {'block-1':{revision:3,raw:'note'}, 'form-1':{revision:1,raw:'first'}} : {}})
    assert.equal(init.method,'PUT')
    const {revision,raw}=writes(init)
    assert.equal(revision,path.endsWith('/block-1')?3:0)
    return Response.json({revision:revision+1,raw})
  })
  assert.throws(()=>first.set('form-1','before loading'))
  await first.load()
  await first.load()
  await second.load()
  assert.equal(first.get('block-1'),'note')
  assert.equal(first.get(draftKey(false,1)),'first')
  assert.equal(first.get(draftKey(true,1)),null)
  assert.equal(second.get('form-1'),null)
  first.set('block-1','')
  first.set(draftKey(true,1),'second')
  assert.equal(first.get('block-1'),'')
  assert.equal(first.label,'Saving…')
  assert.ok(await first.flush())
  assert.equal(first.label,'Saved to project')
  assert.deepEqual(paths,[api+'/drafts','/api/projects/two/drafts',api+'/drafts/block-1',api+'/drafts/guide-1'])
})

test('fast edits coalesce and a slower response cannot revert a later edit',async t=>{
  const d=open()
  let release!:()=>void
  const pause=new Promise<void>(resolve=>release=resolve)
  const calls:{revision:number,raw:string}[]=[]
  t.mock.method(globalThis,'fetch',async (_:string,init:RequestInit)=>{
    if (!init.method) return Response.json({drafts:{}})
    const body=writes(init)
    calls.push(body)
    if (calls.length===1) await pause
    return Response.json({...body,revision:body.revision+1})
  })
  await d.load()
  d.set('form-1','a')
  d.set('form-1','ab')
  const pending=d.flush()
  d.set('form-1','abc')
  const again=d.flush()
  assert.equal(calls.length,1)
  assert.equal(d.get('form-1'),'abc')
  release()
  assert.ok(await pending)
  assert.ok(await again)
  assert.deepEqual(calls,[{revision:0,raw:'ab'},{revision:1,raw:'abc'}])
  assert.equal(d.get('form-1'),'abc')
})

test('another tab cannot be overwritten after a conflict, unrelated keys still save',async t=>{
  const d=open()
  let server='before',writes=0
  t.mock.method(globalThis,'fetch',async (path:string,init:RequestInit)=>{
    if (!init.method) return Response.json({drafts:{'form-2':{raw:server,revision:1+writes}}})
    if (path.endsWith('/guide-2')) return Response.json({raw:'other',revision:1})
    writes++
    server='their edit'
    return new Response(null,{status:409})
  })
  await d.load()
  d.set('form-2','mine')
  assert.equal(await d.flush(),false)
  assert.deepEqual(d.problem,{key:'form-2',issue:'conflict'})
  d.set('form-2','mine again')
  d.set('guide-2','other')
  await d.flush()
  assert.equal(writes,1)
  assert.equal(d.get('form-2'),'mine again')
  assert.equal(d.get('guide-2'),'other')
})

test('a lost acknowledgement is reconciled before sending newer edits',async t=>{
  const d=open()
  const calls:string[]=[]
  let committed=false
  t.mock.method(globalThis,'fetch',async (_:string,init:RequestInit)=>{
    if (!init.method) return Response.json({drafts:committed?{'block-1':{revision:1,raw:'first'}}:{}})
    const {revision,raw}=writes(init)
    calls.push(revision+' '+raw)
    if (!committed) {committed=true;throw Error('lost response')}
    return revision===0 ? new Response(null,{status:409}) : Response.json({revision:2,raw})
  })
  await d.load()
  d.set('block-1','first')
  assert.equal(await d.flush(),false)
  assert.equal(d.problem?.issue,'offline')
  d.set('block-1','second')
  assert.ok(await d.flush())
  assert.equal(d.problem,undefined)
  assert.deepEqual(calls,['0 first','0 second','1 second'])
})

test('unreadable snapshots cannot be replaced with empty edits',async t=>{
  const d=open()
  t.mock.method(globalThis,'fetch',async ()=>Response.json({drafts:{'form-1':{revision:'bad',raw:'note'}}}))
  await assert.rejects(d.load())
  assert.equal(d.loaded,false)
  assert.throws(()=>d.set('form-1','new'))
})
