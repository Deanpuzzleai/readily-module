import { projectFetch } from './session.ts'

export type Role = 'policy' | 'guide' | 'apl' | 'form'
export type Project = {
  cloud?:boolean
  shared?:boolean
  assisted?:boolean
  openai?:boolean
  ai?:{
    estimatedUSD:number,capped:boolean,limitUSD?:number|null,
    estimatedUSDByStage?:Record<string,number>,responseCacheHits?:Record<string,number>,
  }
  reusedPolicyVectors?:number
  vectorCount?:number
  id: string
  name: string
  status: 'uploading' | 'queued' | 'processing' | 'pausing' | 'paused' | 'cancelling' | 'cancelled' | 'complete' | 'failed' | 'deleting'
  canResume?: boolean
  resumeNote?: string
  stage: string
  detail: string
  done: number
  total: number
  forms: number
  guides: number
  formTotal?: number
  guideTotal?: number
  documents: number
  created: string
  error?: string
  warnings: string[]
  mode: string
}
export type Listing = {
  projects:Project[], cloud?:boolean, shared?:boolean,
  aiUncapped?:boolean, aiLimit?:number, aiRemaining?:number, openaiAvailable?:boolean,
}

export const OPENAI_MIN_USD = 0.17

export const statusLabels:Record<Project['status'],string> = {
  uploading:'Uploading', queued:'Queued', processing:'Processing', pausing:'Pausing',
  paused:'Paused', cancelling:'Cancelling', cancelled:'Cancelled', complete:'Complete', failed:'Needs attention',
  deleting:'Deletion pending',
}
export function isRunning(status:Project['status']) {
  return status==='queued' || status==='processing' || status==='pausing' || status==='cancelling'
}

export type RunAction = 'pause' | 'resume' | 'cancel'
export function runActions({status,canResume}:Pick<Project,'status'|'canResume'>):RunAction[] {
  if (status==='queued' || status==='processing') return ['pause','cancel']
  if (status==='paused' && canResume!==false) return ['resume','cancel']
  return status==='paused' || status==='pausing' ? ['cancel'] : []
}

export async function changeRun(project:Project, action:RunAction) {
  if (!runActions(project).includes(action)) throw Error('This action is no longer available.')
  const response = await projectFetch('/api/projects/'+encodeURIComponent(project.id)+'/'+action,
    {method:'POST'},30000)
  const result = await response.json().catch(()=>null)
  if (!response.ok || result?.id!==project.id || !Object.hasOwn(statusLabels,result?.status))
    throw Error(typeof result?.detail==='string' && response.status<500 ? result.detail :
      'Could not confirm the change. Check the latest project status before trying again.')
  return result as Project
}

export function usageBreakdown(ai:NonNullable<Project['ai']>) {
  const labels:Record<string,string> = {
    'extract-form':'Form questions','extract-guide':'Guide obligations','extract-apl':'Letter obligations',
    embedding:'Search embeddings',ranking:'Passage ranking',expand:'Search planning',investigate:'Evidence review',
    select:'Evidence selection',contrast:'Comparisons',
  }
  const costs = Object.entries(ai.estimatedUSDByStage??{})
    .filter(([,v])=>Number.isFinite(v) && v>0)
    .sort((a,b)=>b[1]-a[1])
    .map(([stage,value])=>[labels[stage]??'Other requests',value<0.001?'< $0.001':'$'+value.toFixed(3)])
  const hits = Object.values(ai.responseCacheHits??{}).reduce((sum,n)=>sum+n,0)
  return {costs,hits}
}

export function aiAllowance({aiLimit=0,aiRemaining=aiLimit}:Pick<Listing,'aiLimit'|'aiRemaining'>) {
  const amount = Math.min(aiLimit,aiRemaining)
  return Number.isFinite(aiLimit) && Number.isFinite(aiRemaining) && amount>=0.01 ? amount : 0
}

export function canUseAI(listing:Pick<Listing,'aiUncapped'|'aiLimit'|'aiRemaining'|'cloud'>) {
  return listing.aiUncapped===true ||
    (aiAllowance(listing)>0 && (!listing.cloud || Number.isFinite(listing.aiRemaining)))
}

export function canUseOpenAI(listing:Pick<Listing,'aiUncapped'|'aiLimit'|'aiRemaining'|'openaiAvailable'>) {
  return listing.openaiAvailable===true && (listing.aiUncapped===true ||
    (Number.isFinite(listing.aiRemaining) && aiAllowance(listing)>=OPENAI_MIN_USD))
}

export function projectMode(project:Pick<Project,'mode'|'openai'>) {
  if (project.mode!=='AI-assisted review' || project.openai==null) return project.mode
  return project.mode + (project.openai ? ' · Astra' : ' · Gemini')
}

export async function addObligation(api:string,block:number,wording:string) {
  const text = wording.trim()
  if (!text || text.length>4000 || !Number.isSafeInteger(block) || block<0)
    throw Error('Enter an obligation of up to 4,000 characters.')
  const response = await projectFetch(api+'/obligations',{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({block,text}),
  })
  const result=await response.json().catch(()=>null)
  if (!response.ok || !Number.isSafeInteger(result?.number) || result?.number<1)
    throw Error(typeof result?.detail==='string' ? result.detail : 'The obligation could not be opened. Try again.')
  return result.number as number
}
