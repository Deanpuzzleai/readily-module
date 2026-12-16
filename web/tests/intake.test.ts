import assert from 'node:assert/strict'
import test from 'node:test'
import {collectFiles, droppedFiles, emptyFiles, fileSummary, uploadProject, type DuplicatePrompt} from '../src/intake.ts'
import {onSessionChange, resumeSession, sessionPaused} from '../src/session.ts'
import {addObligation, aiAllowance, canUseAI, canUseOpenAI, changeRun, isRunning, projectMode, runActions,
  statusLabels, usageBreakdown, type Project} from '../src/projects.ts'

test('a paused run can resume only when permitted and cancelled runs are final',()=>{
  assert.deepEqual(runActions({status:'queued'}),['pause','cancel'])
  assert.deepEqual(runActions({status:'processing'}),['pause','cancel'])
  assert.deepEqual(runActions({status:'pausing'}),['cancel'])
  assert.deepEqual(runActions({status:'paused',canResume:true}),['resume','cancel'])
  assert.deepEqual(runActions({status:'paused',canResume:false}),['cancel'])
  for (const status of ['complete','failed','cancelled','cancelling','uploading'] as const)
    assert.deepEqual(runActions({status}),[])
  assert.equal(statusLabels.cancelled,'Cancelled')
  assert.ok(isRunning('cancelling') && isRunning('pausing'))
  assert.ok(!isRunning('paused') && !isRunning('cancelled'))
})

test('analysis actions are scoped POSTs. Lost responses never automatically restart a job',async t=>{
  const project={id:'my project',status:'processing'} as Project
  const paused={...project,status:'paused'} as Project
  const replies=[
    Response.json(paused),Response.json({...project,id:'different'}),
    Response.json({detail:'Project already stopped.'},{status:409}),
    Response.json({detail:'private server error'},{status:500}),
  ]
  const sent:string[]=[]
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    assert.equal(init.method,'POST')
    sent.push(url)
    return replies.shift()
  })
  await assert.rejects(changeRun({...paused,canResume:false},'resume'),/no longer available/)
  assert.deepEqual(await changeRun(project,'pause'),paused)
  await assert.rejects(changeRun(paused,'resume'),/Could not confirm/)
  await assert.rejects(changeRun(project,'cancel'),/already stopped/)
  await assert.rejects(changeRun(paused,'resume'),/Could not confirm/)
  assert.deepEqual(sent,['pause','resume','cancel','resume'].map(action=>'/api/projects/my%20project/'+action))
})

test('cost details support missing usage data and distinguish tiny amounts from free reuse',()=>{
  const ai={estimatedUSD:0.12,capped:false}
  assert.deepEqual(usageBreakdown(ai),{costs:[],hits:0})
  assert.deepEqual(usageBreakdown({...ai,estimatedUSDByStage:{embedding:0.0002,select:0.12,expand:0},
    responseCacheHits:{expand:2,select:1}}),{
      costs:[['Evidence selection','$0.120'],['Search embeddings','< $0.001']],hits:3})
})

test('cost details distinguish combined evidence review and separately billed stages',()=>{
  const ai={estimatedUSD:0.15,capped:false}
  assert.deepEqual(usageBreakdown({...ai,estimatedUSDByStage:{investigate:0.14,expand:0.01},
    responseCacheHits:{investigate:1}}),{
      costs:[['Evidence review','$0.140'],['Search planning','$0.010']],hits:1})
  assert.deepEqual(usageBreakdown({...ai,estimatedUSDByStage:{select:0.10,contrast:0.05}}),{
    costs:[['Evidence selection','$0.100'],['Comparisons','$0.050']],hits:0})
})

test('adding a missed obligation uses the original ledger index, preserves wording and validates the returned number',async t=>{
  let result=7
  let calls=0
  const api='/api/projects/p'
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    calls++
    assert.equal(url,api+'/obligations')
    assert.equal(init.method,'POST')
    assert.deepEqual(JSON.parse(String(init.body)),{block:0,text:'Track the new deadline.'})
    return Response.json({number:result})
  })
  await assert.rejects(addObligation(api,0,'  '))
  await assert.rejects(addObligation(api,0,'a'.repeat(4001)))
  await assert.rejects(addObligation(api,-1,'Item'))
  assert.equal(calls,0)
  assert.equal(await addObligation(api,0,' Track the new deadline. '),7)
  result=0
  await assert.rejects(addObligation(api,0,'Track the new deadline.'))
})

const pdf=(name:string, body:string) => new File([body], name+'.pdf')
const policy=pdf('Policy','first')
const guide=pdf('Guide','second')

test('AI allowance respects project and available workspace limits',()=>{
  assert.equal(aiAllowance({}),0)
  assert.equal(aiAllowance({aiLimit:5}),5)
  assert.equal(aiAllowance({aiLimit:5,aiRemaining:25}),5)
  assert.equal(aiAllowance({aiLimit:5,aiRemaining:1.25}),1.25)
  assert.equal(aiAllowance({aiLimit:5,aiRemaining:0.01}),0.01)
  for (const aiRemaining of [0.009999,0,-1,NaN,Infinity]) assert.equal(aiAllowance({aiLimit:5,aiRemaining}),0)
})

test('uncapped projects can use AI without a meter and still require an enabled provider',()=>{
  assert.equal(canUseAI({}),false)
  assert.equal(canUseAI({cloud:true,aiLimit:5}),false)
  assert.equal(canUseAI({cloud:true,aiLimit:5,aiRemaining:0}),false)
  assert.equal(canUseAI({cloud:true,aiLimit:5,aiRemaining:1}),true)
  const listing = {cloud:true,aiUncapped:true}
  assert.equal(canUseAI(listing),true)
  assert.equal(canUseOpenAI(listing),false)
  assert.equal(canUseOpenAI({...listing,openaiAvailable:true}),true)
  assert.equal(canUseOpenAI({...listing,openaiAvailable:true,aiRemaining:0}),true)
})

test('capped workspaces require a confirmed balance and a sufficient project cap for OpenAI',()=>{
  const listing={aiLimit:2,openaiAvailable:true}
  assert.equal(canUseOpenAI(listing),false)
  for (const aiRemaining of [0.169999,0,-1,NaN,Infinity]) assert.equal(canUseOpenAI({...listing,aiRemaining}),false)
  assert.equal(canUseOpenAI({...listing,aiRemaining:0.17}),true)
  assert.equal(canUseOpenAI({...listing,aiRemaining:1,aiLimit:0.16}),false)
  assert.equal(canUseOpenAI({...listing,aiRemaining:1,openaiAvailable:false}),false)
})

test('AI provider is shown only for known assisted projects',()=>{
  const mode='AI-assisted review'
  assert.equal(projectMode({mode}),mode)
  assert.equal(projectMode({mode,openai:false}),mode+' · Gemini')
  assert.equal(projectMode({mode,openai:true}),mode+' · Astra')
  assert.equal(projectMode({mode:'Policy search',openai:true}),'Policy search')
})

test('OpenAI requires separate opt-in per assisted project and flags only go to project creation',async t=>{
  const requests:string[]=[]
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    requests.push(url)
    if (url.startsWith('/api/projects/new')) assert.doesNotMatch(url,/assisted|openai/)
    else assert.deepEqual(JSON.parse(init.body as string),{name:'Test project'})
    return Response.json({id:'new',cloud:true})
  })
  const docs = {...emptyFiles,policy:[policy],guide:[guide]}
  for (const [assisted,openai,query] of [
    [true,true,'?assisted=true&openai=true'], [true,undefined,'?assisted=true'],
    [true,false,'?assisted=true'], [false,true,''], [false,false,''], [undefined,undefined,''],
  ] as const) {
    requests.length=0
    await uploadProject('Test project',docs,new AbortController().signal,()=>{},assisted,openai)
    assert.equal(requests[0],'/api/projects'+query)
    assert.equal(requests.at(-1),'/api/projects/new/start')
  }
})

const duplicate = {id:'f'.repeat(32),name:'Previous review'}
const duplicateFiles = {...emptyFiles,policy:[policy],guide:[guide]}

test('cancelling during creation still collects and discards the draft ID',async t=>{
  const ctrl=new AbortController()
  const calls:string[]=[]
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    calls.push(init.method+' '+url)
    if (init.method==='POST') ctrl.abort()
    init.signal?.throwIfAborted()
    return Response.json({id:'draft',cloud:true})
  })
  await assert.rejects(uploadProject('Test',duplicateFiles,ctrl.signal,()=>{}),/Upload canceled/)
  assert.deepEqual(calls,['POST /api/projects','DELETE /api/projects/draft'])
})

test('failed upload cleanup directs the reviewer to pending deletions', async t=>{
  t.mock.method(globalThis,'fetch',async (_:string,init:RequestInit)=>{
    if (init.method==='DELETE') return new Response(null,{status:503})
    if (init.method==='PUT') return Response.json({detail:'Invalid PDF.'},{status:400})
    return Response.json({id:'draft',cloud:true})
  })
  await assert.rejects(uploadProject('Test',duplicateFiles,new AbortController().signal,()=>{}),
    /Invalid PDF.*Check Projects for a pending deletion/)
})

test('interrupted starts reconcile the same project once and never retry a billable job', async t=>{
  const calls:string[]=[]
  let project={id:'draft',status:'processing'}
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    calls.push(init.method+' '+url)
    if (url.endsWith('/start')) throw new TypeError('connection dropped')
    if (init.method==='GET') return Response.json({project})
    return Response.json({id:'draft',cloud:true})
  })
  const submit=()=>uploadProject('Test',duplicateFiles,new AbortController().signal,()=>{},true,true)
  assert.equal(await submit(),'draft')
  assert.deepEqual(calls.slice(3),['POST /api/projects/draft/start','GET /api/projects/draft'])
  calls.length=0
  project={id:'wrong',status:'uploading'}
  await assert.rejects(submit(),/Check Projects/)
  assert.deepEqual(calls.slice(3),['POST /api/projects/draft/start','GET /api/projects/draft'])
  calls.length=0
  project={id:'draft',status:'uploading'}
  await assert.rejects(submit(),/did not start/)
  assert.deepEqual(calls.slice(3),['POST /api/projects/draft/start','GET /api/projects/draft','DELETE /api/projects/draft'])
})

test('duplicate review waits for a choice and discards only the new upload on reuse, cancel or navigation',async t=>{
  const calls:string[]=[]
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    calls.push(init.method+' '+url)
    if (url.endsWith('/start')) return Response.json({detail:{duplicate}},{status:409})
    return Response.json({id:'draft',cloud:true})
  })
  for (const action of ['reuse','cancel','navigate'] as const) {
    calls.length=0
    const ctrl=new AbortController()
    let dialog:DuplicatePrompt|undefined
    const pending=uploadProject('New',duplicateFiles,ctrl.signal,()=>{},true,false,p=>{dialog=p})
    await new Promise(resolve=>setImmediate(resolve))
    assert.equal(dialog?.name,duplicate.name)
    assert.equal(calls.at(-1),'POST /api/projects/draft/start')
    if (action==='navigate') ctrl.abort()
    else dialog.choose(action)
    assert.equal(await pending,action==='reuse'?duplicate.id:undefined)
    assert.equal(dialog,undefined)
    assert.deepEqual(calls.slice(3),['POST /api/projects/draft/start','DELETE /api/projects/draft'])
  }
})

test('fresh review retries only after explicit consent and keeps the same upload',async t=>{
  const calls:string[]=[]
  let attempts=0
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    calls.push(init.method+' '+url)
    if (url.endsWith('/start')) return Response.json({detail:{duplicate}},{status:409})
    if (url.endsWith('?fresh=true') && ++attempts===1) return new Response(null,{status:503})
    return Response.json({id:'draft',cloud:true})
  })
  const errors:string[]=[]
  const id=await uploadProject('New',duplicateFiles,new AbortController().signal,()=>{},true,true,p=>{
    if (!p) return
    errors.push(p.error)
    p.choose(errors.length<=2?'fresh':'cancel')
  })
  assert.equal(id,'draft')
  assert.equal(errors[0],'')
  assert.match(errors[1],/Retry/)
  assert.deepEqual(calls,[
    'POST /api/projects?assisted=true&openai=true',
    'PUT /api/projects/draft/files?role=policy','PUT /api/projects/draft/files?role=guide',
    'POST /api/projects/draft/start',...Array(2).fill('POST /api/projects/draft/start?fresh=true'),
  ])
})

test('ordinary conflicts or invalid duplicate IDs cannot trigger a rerun or a redirect',async t=>{
  let detail:unknown
  t.mock.method(globalThis,'fetch',async (url:string)=>url.endsWith('/start')
    ? Response.json({detail},{status:409}) : Response.json({id:'draft',cloud:true}))
  for (detail of ['Files changed',{duplicate:{...duplicate,id:'../other'}}]) {
    await assert.rejects(uploadProject('New',duplicateFiles,new AbortController().signal,()=>{},false,false,
      ()=>assert.fail('Unexpected duplicate prompt')),/Files changed|Could not start/)
  }
})

test('an expired upload pauses pending files and resumes once without duplicating the project',async t=>{
  const calls:string[]=[]
  let signedIn=false
  t.mock.method(globalThis,'fetch',async (url:string)=>{
    calls.push(url)
    if (!signedIn && url.includes('/files?')) return new Response(null,{status:401})
    return Response.json({id:'new',cloud:true})
  })
  const pauses:boolean[]=[]
  const off=onSessionChange(()=>pauses.push(sessionPaused()))
  t.after(()=>{off();resumeSession()})
  const docs={...emptyFiles,policy:[policy],guide:[guide]}
  const upload=uploadProject('Review',docs,new AbortController().signal,()=>{},true)
  await new Promise(resolve=>setImmediate(resolve))
  assert.deepEqual(pauses,[true])
  assert.equal(calls.length,3)
  signedIn=true
  resumeSession()
  assert.equal(await upload,'new')
  assert.deepEqual(pauses,[true,false])
  assert.equal(calls.filter(u=>u.endsWith('?assisted=true')).length,1)
  assert.equal(calls.filter(u=>u.endsWith('/start')).length,1)
})

test('duplicate checks compare bytes within a role, including nested files with the same name', async ()=>{
  const different=pdf('Policy','later')
  const input = [pdf('Renamed','first'),different,pdf('Empty',''),new File(['bad'],'notes.txt')]
  const {files,notice}=await collectFiles([policy],input)
  assert.deepEqual(files,[policy,different])
  assert.match(notice,/1 duplicate/)
  assert.match(notice,/2 empty or non-PDF/)
  const {count,sources,error}=fileSummary({...emptyFiles,policy:files,guide:[policy]})
  assert.deepEqual({count,sources,error},{count:3,sources:1,error:''})
  assert.match(fileSummary({...emptyFiles,policy:Array(1001).fill(policy)}).error,/1,000/)
  assert.match(fileSummary({...emptyFiles,policy:[{size:2**31+1} as File]}).error,/2 GiB/)
})

test('drop drains every directory batch, nested PDFs and loose files', async ()=>{
  const file=(value:File)=>({isFile:true,file:(cb:Function)=>cb(value)})
  const folder=(...batches:unknown[][])=>({createReader:()=>({readEntries:(cb:Function)=>cb(batches.shift()??[])})})
  const entry=folder([file(policy)],[folder([file(guide)])])
  const loose=pdf('Form','text')
  const data={items:[
    {kind:'file',webkitGetAsEntry:()=>entry, getAsFile:()=>null},
    {kind:'file',getAsFile:()=>loose},
  ]} as unknown as DataTransfer
  assert.deepEqual(await droppedFiles(data),[policy,guide,loose])
})

test('large flat and nested folder drops select every unique PDF including repeated names', async ()=>{
  const input=Array.from({length:373},(_,i)=>pdf('Section '+(i%50),String(i)))
  const entries=input.map(f=>({isFile:true,file:(cb:Function)=>cb(f)}))
  const folder=(children:unknown[])=>({createReader:()=>({
    readEntries:(cb:Function)=>cb(children.splice(0,100)),
  })})
  for(const root of [folder([...entries]),folder([folder(entries.slice(0,100)),folder([folder(entries.slice(100))])])]){
    const data={items:[{kind:'file',webkitGetAsEntry:()=>root}]} as unknown as DataTransfer
    const selected=await collectFiles([],await droppedFiles(data),30)
    assert.deepEqual(selected.files,input)
    assert.equal(selected.notice,'')
  }
})

test('an unreadable drag entry never silently produces a partial selection', async ()=>{
  const items=[{kind:'file',getAsFile:()=>policy},{kind:'file',getAsFile:()=>null}]
  await assert.rejects(droppedFiles({items} as unknown as DataTransfer))
  assert.deepEqual(await droppedFiles({files:[policy]} as unknown as DataTransfer),[policy])
})

test('cloud intake respects the request size limit and keeps filenames out of URL logs', async t=>{
  const original = globalThis.fetch
  t.after(()=>{globalThis.fetch=original})
  const large={name:'Large.pdf',size:30*1024**2+1} as File
  const selection=await collectFiles([], [large,policy], 30)
  assert.deepEqual(selection.files,[policy])
  assert.match(selection.notice,/30 MiB/)
  const docs={...emptyFiles,policy:[pdf('Région #1','text')],guide:[guide]}
  const names:string[]=[]
  globalThis.fetch=async (path,init)=>{
    if (init?.method==='PUT') {
      assert.match(String(path),/files\?role=(policy|guide)$/)
      names.push(decodeURIComponent(new Headers(init.headers).get('X-Readily-File')!))
    }
    return Response.json({id:'new',cloud:true})
  }
  await uploadProject('Cloud',docs,new AbortController().signal,()=>{})
  assert.deepEqual(names,['Région #1.pdf',guide.name])
})

test('retrying a transient cloud upload reuses the same token and reports progress once',async t=>{
  const tokens:string[]=[]
  const progress:number[]=[]
  let starts=0
  t.mock.method(globalThis,'fetch',async (path:string,init:RequestInit)=>{
    if (init.method==='PUT') {
      const token=new Headers(init.headers).get('X-Readily-Upload')!
      assert.match(token,/^[a-f0-9]{32}$/)
      tokens.push(token)
      if (tokens.length===1) throw new TypeError('connection dropped')
      if (tokens.length===2) return new Response(null,{status:503})
    }
    if (path.endsWith('/start')) starts++
    return Response.json({id:'new',cloud:true})
  })
  const docs={...emptyFiles,policy:[policy]}
  await uploadProject('Cloud',docs,new AbortController().signal,n=>progress.push(n))
  assert.equal(tokens.length,3)
  assert.equal(new Set(tokens).size,1)
  assert.deepEqual(progress,[1])
  assert.equal(starts,1)
})

test('bounded parallel uploads complete before starting and failed drafts are discarded',async t=>{
  const original = globalThis.fetch
  t.after(()=>{globalThis.fetch=original})
  let active=0,max=0,starts=0,removed=0,fail=false
  const calls:string[]=[]
  globalThis.fetch=async (path,init)=>{
    if (init?.method==='DELETE') removed++
    if (String(path).endsWith('/start')) { starts++; assert.equal(active,0) }
    if (init?.method==='PUT') {
      calls.push(String(path))
      max=Math.max(max,++active)
      await new Promise(resolve=>setTimeout(resolve,1))
      active--
      if (fail) return Response.json({detail:'Unreadable file'},{status:400})
    }
    return Response.json({id:'new'})
  }
  const docs={...emptyFiles,policy:Array.from({length:7},(_,i)=>pdf('Policy #'+i,String(i))),guide:[guide]}
  const ctrl=new AbortController()
  const progress:number[]=[]
  assert.equal(await uploadProject('Plan',docs,ctrl.signal,n=>progress.push(n)),'new')
  assert.equal(max,4)
  assert.deepEqual(progress,[1,2,3,4,5,6,7,8])
  assert.match(calls[0],/role=policy&name=Policy\+%230.pdf/)
  assert.match(calls.at(-1)!,/role=guide/)
  fail=true
  await assert.rejects(uploadProject('Retry',docs,ctrl.signal,()=>{}),/Unreadable file/)
  assert.equal(removed,1)
  assert.equal(starts,1)
  assert.equal(active,0)
  fail=false
  await assert.rejects(uploadProject('Cancel',docs,ctrl.signal,()=>ctrl.abort()),/canceled/)
  assert.equal(removed,2)
  assert.equal(starts,1)
})
