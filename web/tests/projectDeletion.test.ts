import assert from 'node:assert/strict'
import test from 'node:test'
import {deleteProject} from '../src/projectDeletion.ts'

test('active analyses must stop before deletion, including runs restarted elsewhere',async t=>{
  const calls:string[]=[]
  t.mock.method(globalThis,'fetch',async (url:string,init:RequestInit)=>{
    assert.equal(init.method,'DELETE')
    calls.push(url)
    return new Response(null,{status:409})
  })
  for (const status of ['uploading','queued','processing','pausing','cancelling'] as const)
    assert.equal(await deleteProject({id:'active',status},true),'busy')
  assert.equal(await deleteProject({id:'project 1',status:'paused'},true),'busy')
  assert.deepEqual(calls,['/api/projects/project%201/permanent'])
})

test('only confirmed deletion clears local drafts of the selected project',async t=>{
  const prior = Object.getOwnPropertyDescriptor(globalThis,'localStorage')
  const removed:string[]=[]
  const storage = {
    'evidence-v1:snap:1:project:one:form:2':'a',
    'evidence-v1:snap:1:project:one:guide:5':'b',
    'evidence-v1:old:1:project:one:guide-block:1:2':'c',
    'evidence-v1:snap:1:project:one-more:form:2':'d',
    'other:project:one:form:2':'e',
    removeItem:(key:string)=>removed.push(key),
  }
  Object.defineProperty(globalThis,'localStorage',{value:storage,configurable:true})
  t.after(()=>{
    if (prior) Object.defineProperty(globalThis,'localStorage',prior)
    else Reflect.deleteProperty(globalThis,'localStorage')
  })
  const statuses=[503,409,204,404]
  t.mock.method(globalThis,'fetch',async ()=>new Response(null,{status:statuses.shift()}))
  await assert.rejects(deleteProject({id:'one',status:'failed'}))
  assert.equal(await deleteProject({id:'one',status:'cancelled'}),'busy')
  assert.equal(await deleteProject({id:'one',status:'complete'},true),'deleted')
  assert.deepEqual(removed,[])
  assert.equal(await deleteProject({id:'one',status:'deleting'}),'deleted')
  assert.deepEqual(removed,Object.keys(storage).slice(0,3))
})
