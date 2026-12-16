// A 401 means the service refused the request before dispatch. Keep the original
// tab (including unsaved drafts) mounted and retry only on an explicit resume.
let waiting: Promise<void> | undefined
let wake: (()=>void) | undefined
const listeners = new Set<()=>void>()

export const sessionPaused = () => !!waiting
export function onSessionChange(listener:()=>void) {
  listeners.add(listener)
  return () => { listeners.delete(listener) }
}
export function resumeSession() {
  waiting = undefined
  wake?.()
  wake = undefined
  listeners.forEach(fn=>fn())
}

// Callers send replayable bodies (JSON or File). Timeouts cover each HTTP
// attempt separately, so a long sign-in cannot time out a pending draft save.
export async function projectFetch(url:string, init:RequestInit={}, timeout?:number):Promise<Response> {
  if (waiting) await waiting
  init.signal?.throwIfAborted()
  const response = await fetch(url, timeout ? {...init,signal:AbortSignal.timeout(timeout)} : init)
  if (response.status!==401) return response
  init.signal?.throwIfAborted()
  if (!waiting) {
    waiting = new Promise<void>(resolve=>{wake=resolve})
    listeners.forEach(fn=>fn())
  }
  await waiting
  return projectFetch(url,init,timeout)
}
