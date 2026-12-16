import { isRunning, type Project } from './projects.ts'
import { projectFetch } from './session.ts'

export async function deleteProject({id,status}:Pick<Project,'id'|'status'>, cloud?:boolean) {
  if (isRunning(status) || status==='uploading') return 'busy'
  const response = await projectFetch('/api/projects/'+encodeURIComponent(id)+'/permanent',
    {method:'DELETE'},120000)
  if (response.status===409) return 'busy'
  // A retry can find the project already gone after a lost response.
  if (response.status!==204 && response.status!==404) throw Error('Could not confirm deletion.')
  if (!cloud) {
    // Match only this project's reviews and guide notes across past snapshots.
    try {
      for (const key of Object.keys(localStorage)) {
        if (key.startsWith('evidence-v1:') && key.includes(':project:'+id+':'))
          localStorage.removeItem(key)
      }
    } catch { /* Browser storage may be unavailable. */ }
  }
  return 'deleted'
}
