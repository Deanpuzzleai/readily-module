import { projectFetch } from './session.ts'

// One queue per project, one writer per item. Quotes remain source locators.
export type DraftKey = `${'form'|'guide'|'block'}-${number}`
type Version = {revision:number, raw:string}
type Pending = {
  raw:string, uncertain?:string, timer?:ReturnType<typeof setTimeout>, writing?:Promise<void>,
  issue?:'conflict'|'offline'|'rejected', failures:number,
}
export function draftKey(guide:boolean, n:number): DraftKey {
  return guide ? `guide-${n}` : `form-${n}`
}

function version(data:Version) {
  if (!data || !Number.isSafeInteger(data.revision) || data.revision<1 || typeof data.raw!=='string')
    throw Error('Invalid draft response')
  return data
}

export class CloudDrafts {
  private url:string
  private records = new Map<string,Version>()
  private pending = new Map<DraftKey,Pending>()
  private active = false
  private changed:()=>void
  loaded = false

  constructor(projectApi:string, changed:()=>void) {
    this.url = projectApi + '/drafts'
    this.changed = changed
  }

  private async read() {
    const response = await projectFetch(this.url, {cache:'no-store'},15000)
    if (!response.ok) throw Error('Could not load drafts')
    const {drafts,counts} = await response.json()
    if (!drafts || typeof drafts!=='object' || Array.isArray(drafts)) throw Error('Invalid drafts')
    const records = new Map(Object.entries(drafts as Record<string,Version>).map(([k,v])=>[k,version(v)]))
    return {records,counts}
  }
  async load() {
    if (this.loaded) return
    this.records = (await this.read()).records
    this.loaded = true
  }

  get(key:DraftKey) {return this.pending.get(key)?.raw ?? this.records.get(key)?.raw ?? null}

  get dirty() {return this.pending.size>0}
  get problem() {
    const entries = Array.from(this.pending.entries())
    const problem = entries.find(([,p])=>p.issue==='conflict') || entries.find(([,p])=>p.issue)
    return problem && {key:problem[0], issue:problem[1].issue}
  }
  get label() {
    if (this.problem) return 'Changes unsaved'
    return this.dirty ? 'Saving…' : 'Saved to project'
  }

  set(key:DraftKey, raw:string) {
    if (!this.loaded) throw Error('Load saved drafts before editing')
    const p:Pending = this.pending.get(key) ?? {raw, failures:0}
    this.pending.set(key,p)
    p.raw = raw
    if (p.issue==='rejected') p.issue=undefined
    if (p.issue!=='conflict' && !p.writing) this.schedule(key,p,350)
    this.changed()
  }

  private schedule(key:DraftKey,p:Pending,delay:number) {
    clearTimeout(p.timer)
    p.timer=setTimeout(()=>void this.send(key,p),delay)
  }

  private async send(key:DraftKey,p:Pending) {
    clearTimeout(p.timer)
    if (p.issue==='conflict') return
    if (!p.writing) {
      p.writing=this.drain(key,p).finally(()=>{
        p.writing=undefined
        this.changed()
      })
    }
    await p.writing
  }

  private async drain(key:DraftKey,p:Pending) {
    while (this.pending.get(key)===p) {
      const raw=p.raw
      const revision=this.records.get(key)?.revision ?? 0
      const body=JSON.stringify({revision,raw})
      try {
        const response=await projectFetch(this.url+'/'+key, {
          method:'PUT', headers:{'Content-Type':'application/json'}, body,
          keepalive:new Blob([body]).size<=60000,
        },15000)
        let saved:Version
        if (response.status===409) {
          // A reply may have been lost after the server committed this very change.
          const remote=(await this.read()).records.get(key)
          if (!remote || (remote.raw!==raw && remote.raw!==p.uncertain)) {
            p.issue='conflict'
            return
          }
          saved=remote
        } else {
          if (!response.ok && response.status<500 && ![408,429].includes(response.status)) {
            p.issue='rejected'
            return
          }
          if (!response.ok) throw Error('Save interrupted')
          saved=version(await response.json())
          if (saved.revision<=revision || saved.raw!==raw) throw Error('Unverified write')
        }
        this.records.set(key,saved)
        p.issue=undefined
        p.uncertain=undefined
        p.failures=0
        if (p.raw===saved.raw) this.pending.delete(key)
        // A newer edit arrived during the request. Write it against the new revision.
      } catch {
        p.issue='offline'
        p.uncertain=raw
        if (this.active) this.schedule(key,p,Math.min(30000,2000*2**p.failures++))
        return
      }
    }
  }

  async flush() {
    await Promise.all(Array.from(this.pending,([key,p])=>this.send(key,p)))
    return !this.dirty
  }

  // An export is a snapshot of this tab at click time. Confirm that the cloud
  // has those exact values, including unchanged items edited by another user.
  async verifyExport(keys:DraftKey[],completeQueue?:'forms'|'guides') {
    const values = keys.map(k=>this.get(k))
    try {
      if (!await this.flush()) return false
      const {records,counts} = await this.read()
      if (completeQueue && counts?.[completeQueue]!==keys.length) return false
      return !this.dirty && keys.every((k,i)=>(records.get(k)?.raw ?? null)===values[i])
    } catch { return false }
  }

  watch() {
    this.active=true
    const flush=()=>{void this.flush()}
    const visibility=()=>{if (document.hidden) flush()}
    const guard=(e:BeforeUnloadEvent)=>{
      if (this.dirty) {flush();e.preventDefault();e.returnValue=true}
    }
    window.addEventListener('beforeunload',guard)
    window.addEventListener('online',flush)
    window.addEventListener('hashchange',flush)
    window.addEventListener('pagehide',flush)
    document.addEventListener('visibilitychange',visibility)
    return ()=>{
      this.active=false
      window.removeEventListener('beforeunload',guard)
      window.removeEventListener('online',flush)
      window.removeEventListener('hashchange',flush)
      window.removeEventListener('pagehide',flush)
      document.removeEventListener('visibilitychange',visibility)
      flush()
    }
  }
}
