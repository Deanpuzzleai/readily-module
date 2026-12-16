import { useEffect, useRef, useState } from 'react'
import { ArrowRight, LoaderCircle, Trash2 } from 'lucide-react'
import { isRunning, type Project } from './projects'
import { deleteProject } from './projectDeletion'

type Props = {
  project: Project, shared?: boolean, cloud?: boolean, close:()=>void, onDeleted:(id:string)=>void,
}

export function DeleteProject({project,shared,cloud,close,onDeleted}:Props) {
  const dialog = useRef<HTMLDialogElement>(null)
  const [busy, setBusy] = useState(false)
  const [error, warn] = useState('')
  const active = isRunning(project.status)
  const retry = project.status==='deleting'
  const created = new Date(project.created)
  useEffect(()=>{dialog.current?.showModal()},[])

  async function remove() {
    if (busy || active) return
    setBusy(true)
    warn('')
    try {
      if (await deleteProject(project,cloud)==='busy') {
        warn('The analysis is still active or stopping. Wait until it stops, then try again.')
        return
      }
      close()
      onDeleted(project.id)
    } catch {
      warn('Could not confirm deletion. Retry from Projects to finish removing any remaining data.')
    } finally {
      setBusy(false)
    }
  }

  return <dialog ref={dialog} className="run-dialog ph-confirm" aria-labelledby="delete-title"
    aria-describedby="delete-info" onCancel={e=>{if (busy) e.preventDefault()}} onClose={close}>
    <h2 id="delete-title">{active ? 'Analysis is still running' : retry ? 'Retry deletion?' : 'Delete project?'}</h2>
    <div id="delete-info">
      <p><strong>{project.name}</strong>
        {Number.isFinite(created.getTime()) && <time dateTime={project.created}>Created {created.toLocaleString()}</time>}
      </p>
      {active ? <p>{project.status==='cancelling' || project.status==='pausing'
        ? 'Wait for the analysis to stop, then return to Projects to delete this project.'
        : 'Open this project and pause or cancel the analysis first. Once it stops, return to Projects to delete it.'}</p>
        : <>
          <p>This removes the project, uploaded PDFs, search index, review results and saved drafts{shared ? ' for everyone in this workspace' : ''}.</p>
          <p>You can’t undo this in Readily.{cloud && ' Cloud Storage may retain deleted files temporarily under its recovery policy.'}</p>
        </>}
    </div>
    {error && <p className="error" role="alert">{error} {!retry && <a href={'#project/'+project.id}>Open project</a>}</p>}
    <div className="row">
      <button type="button" className="outline" disabled={busy} onClick={()=>dialog.current?.close()}>
        {active || retry || error ? 'Go back' : 'Keep project'}
      </button>
      {active ? <a className="primary" href={'#project/'+project.id}>Open project<ArrowRight size={15}/></a>
        : <button type="button" className="primary destructive" disabled={busy} onClick={remove}>
          {busy ? <><LoaderCircle size={15} className="ph-spin"/>Deleting…</> :
            <><Trash2 size={15}/>{retry ? 'Retry deletion' : 'Delete project'}</>}
        </button>}
    </div>
  </dialog>
}
