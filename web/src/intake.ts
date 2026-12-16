import { statusLabels, type Role } from './projects.ts'
import { projectFetch } from './session.ts'

export type Documents = Record<Role, File[]>
export const regulatory = ['form', 'guide', 'apl'] as const
export const roles = ['policy', ...regulatory] as const
export const emptyFiles: Documents = {policy: [], form: [], guide: [], apl: []}

// Directory readers can return pages of fewer than 100 entries. Only [] ends a folder.
async function walk(entry: FileSystemEntry, files: File[]) {
  if (entry.isFile) {
    files.push(await new Promise<File>((ok, fail) => (entry as FileSystemFileEntry).file(ok, fail)))
    return
  }
  const reader = (entry as FileSystemDirectoryEntry).createReader()
  while (true) {
    const entries = await new Promise<FileSystemEntry[]>((ok, fail) => reader.readEntries(ok, fail))
    if (!entries.length) break
    for (const child of entries) await walk(child, files)
  }
}

export async function droppedFiles(data: DataTransfer) {
  // Snapshot entries before the browser releases access to the drag data.
  const parts = Array.from(data.items ?? []).filter(i => i.kind === 'file').map(i => {
    const entry = i.webkitGetAsEntry?.()
    return {entry, file:entry ? null : i.getAsFile()}
  })
  if (!parts.length) return Array.from(data.files)
  const files: File[] = []
  for (const {entry, file} of parts) {
    if (entry) await walk(entry, files)
    else if (file) files.push(file)
    else throw Error('Incomplete file selection')
  }
  return files
}

export async function collectFiles(existing: File[], incoming: File[], maxMiB = 50) {
  // File names can repeat across folders. Only hash equal-sized files in the same role.
  const files: File[] = []
  const selection = [...existing,...incoming]
  const sizes = new Map<number, number>()
  for (const f of selection) sizes.set(f.size,(sizes.get(f.size) ?? 0) + 1)
  const seen = new Set<string>()
  async function digest(file: File) {
    const hash = await crypto.subtle.digest('SHA-256',await file.arrayBuffer())
    return new Uint8Array(hash).join('.')
  }
  let duplicates = 0, invalid = 0, large = 0
  for (const file of selection) {
    if (!file.size || !/\.pdf$/i.test(file.name)) {invalid++;continue}
    if (file.size > maxMiB * 1024 ** 2) {large++;continue}
    if ((sizes.get(file.size) ?? 0) > 1 && globalThis.crypto?.subtle) {
      const id = await digest(file)
      if (seen.has(id)) {duplicates++;continue}
      seen.add(id)
    }
    files.push(file)
  }
  const notices = [
    duplicates && `${duplicates} duplicate${duplicates===1?'':'s'} skipped`,
    invalid && `${invalid} empty or non-PDF file${invalid===1?'':'s'} skipped`,
    large && `${large} over ${maxMiB} MiB skipped`,
  ].filter(Boolean)
  return {files, notice: notices.join(' · ') || (!incoming.length ? 'No files found.' : '')}
}

export function fileSummary(docs: Documents) {
  const all = roles.flatMap(role => docs[role])
  const count = all.length
  const bytes = all.reduce((sum,f) => sum+f.size,0)
  const error = count > 1000 ? 'Remove files to stay within the 1,000 PDF limit.' :
    bytes > 2 * 1024 ** 3 ? 'Remove files to stay within the 2 GiB project limit.' : ''
  return {count, bytes, error, sources:count-docs.policy.length}
}

export function sizeLabel(bytes: number) {
  if (!bytes) return '0 KB'
  const unit = bytes >= 1024 ** 3 ? 3 : bytes >= 1024 ** 2 ? 2 : 1
  const value = bytes / 1024 ** unit
  return (unit === 1 ? Math.ceil(value) : Number(value.toFixed(1))) + ' ' + ['','KiB','MiB','GiB'][unit]
}

async function request(path: string, init: RequestInit) {
  return checked(await projectFetch('/api/projects' + path, init, init.method==='DELETE' ? 120000 : 60000))
}

async function checked(response:Response) {
  if (!response.ok) {
    const body = await response.json().catch(() => null)
    throw Error(typeof body?.detail === 'string' ? body.detail : 'Could not save the project. Please try again.')
  }
  return response
}

type DuplicateChoice = 'reuse' | 'fresh' | 'cancel'
export type DuplicatePrompt = {
  name:string, error:string, choose:(choice:DuplicateChoice)=>void,
}
type ShowDuplicate = (prompt:DuplicatePrompt|undefined)=>void

// A lost start response may hide a running, billable job. Read its state once
// before suggesting a retry. The discard endpoint only accepts unsubmitted drafts.
async function recoverStart(id:string, path:string) {
  const state = await request(path,{method:'GET',cache:'no-store'})
    .then(res=>res.json()).catch(()=>null)
  const project = state?.project
  if (project?.id===id && Object.hasOwn(statusLabels,project.status) && project.status!=='deleting') {
    if (project.status!=='uploading') return id
    if (await request(path,{method:'DELETE',keepalive:true}).catch(()=>null))
      throw Error('The review did not start. Your files are still selected. Try again.')
  }
  throw Error('Could not confirm whether the review started. Check Projects before trying again.')
}

// Keep the uploaded draft until the analyst chooses. A retry uses the same ID and files.
async function startProject(id:string, path:string, signal:AbortSignal, show?:ShowDuplicate) {
  const response = await projectFetch('/api/projects'+path+'/start',{method:'POST'},60000).catch(()=>null)
  if (!response || response.status>=500 || response.status===408) return recoverStart(id,path)
  if (response.status!==409) {
    await checked(response)
    return id
  }
  const detail = (await response.json().catch(()=>null))?.detail
  const match = detail?.duplicate
  if (typeof match?.id!=='string' || !/^[a-f0-9]{32}$/.test(match.id) || match.id===id ||
      typeof match.name!=='string' || !match.name.trim())
    throw Error(typeof detail==='string' ? detail : 'Could not start the review. Please try again.')

  let error = '', reuse = false
  while (show && !signal.aborted) {
    const choice = await new Promise<DuplicateChoice>(resolve=>{
      const cancel = ()=>resolve('cancel')
      signal.addEventListener('abort',cancel,{once:true})
      show({name:match.name, error, choose:choice=>{
        signal.removeEventListener('abort',cancel)
        resolve(choice)
      }})
    })
    show(undefined)
    if (signal.aborted || choice!=='fresh') {
      reuse = choice==='reuse' && !signal.aborted
      break
    }
    try {
      await request(path+'/start?fresh=true',{method:'POST'})
      return id
    } catch (err) {
      if (signal.aborted) throw err
      error = 'Could not confirm the new review. Retry with these uploaded files.'
    }
  }
  await request(path,{method:'DELETE',keepalive:true})
  return reuse ? match.id as string : undefined
}

async function putFile(path:string, role:Role, file:File, signal:AbortSignal, cloud:boolean) {
  const query = new URLSearchParams(cloud ? {role} : {role,name:file.name})
  const init:RequestInit = {method:'PUT', body:file, signal, headers:{
    'Content-Type':'application/pdf',
    ...(cloud ? {'X-Readily-File':encodeURIComponent(file.name),
      'X-Readily-Upload':crypto.randomUUID().replaceAll('-','')} : {}),
  }}
  const url = '/api/projects'+path+'/files?'+query
  // Only cloud file PUTs accept replay tokens. Never repeat project creation or /start.
  for (let attempt=0; ; attempt++) {
    const retry = cloud && attempt<2
    try {
      const response = await projectFetch(url,init)
      if (!retry || ![408,429,500,502,503,504].includes(response.status)) return checked(response)
    } catch (error) {
      if (!retry || signal.aborted || !(error instanceof TypeError)) throw error
    }
    await new Promise(resolve=>setTimeout(resolve,(300+Math.random()*200)*2**attempt))
  }
}

export async function uploadProject(name: string, docs: Documents, signal: AbortSignal,
  progress: (sent: number) => void, assisted = false, openai = false, showDuplicate?:ShowDuplicate) {
  const jobs = roles.flatMap(role => docs[role].map(file => ({role,file})))
  const query = assisted ? '?assisted=true' + (openai ? '&openai=true' : '') : ''
  // After creation is dispatched, wait for the draft ID even on cancellation
  // so the cleanup below can remove it without uploading any files.
  signal.throwIfAborted()
  const created = await request(query, {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify({name:name.trim()})})
  const {id,cloud} = await created.json()
  const path = '/' + encodeURIComponent(id)
  let next = 0, sent = 0, failure = ''
  async function worker() {
    while (!failure && !signal.aborted && next < jobs.length) {
      const {role,file} = jobs[next++]
      try {
        await putFile(path,role,file,signal,cloud)
        progress(++sent)
      } catch (error) {
        failure ||= file.name + ' — ' + (error instanceof Error ? error.message : 'Upload failed.')
      }
    }
  }
  // Drain outstanding writes before deleting this draft. Never delete a submitted project.
  await Promise.all(Array.from({length:Math.min(4,jobs.length)},worker))
  if (signal.aborted || failure) {
    const removed = await request(path, {method:'DELETE',keepalive:true}).catch(()=>null)
    const message = signal.aborted ? 'Upload canceled. Your selections are still here.' : failure
    throw Error(message + (removed ? '' : ' Cleanup could not be confirmed. Check Projects for a pending deletion.'))
  }
  return startProject(id,path,signal,showDuplicate)
}
