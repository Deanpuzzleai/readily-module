import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Pause, Play, Square } from 'lucide-react'
import { changeRun, runActions, type Project, type RunAction } from './projects'

const actions = {
  pause:{name:'Pause', Icon:Pause},
  resume:{name:'Resume', Icon:Play},
  cancel:{name:'Cancel', Icon:Square},
}

function Confirm({action,project,close,accept}:{
  action:'resume'|'cancel', project:Project, close:()=>void, accept:()=>void,
}) {
  const dialog=useRef<HTMLDialogElement>(null)
  useEffect(()=>{dialog.current?.showModal()},[])
  const cancel=action==='cancel'
  return <dialog ref={dialog} className="run-dialog" aria-labelledby="run-title" aria-describedby="run-explain" onClose={close}>
    <h2 id="run-title">{cancel?'Cancel':'Resume'} analysis?</h2>
    <p><strong>{project.name}</strong></p>
    <div id="run-explain">
      {cancel ? <>
        <p>You can’t resume a cancelled run. Uploaded files, completed items and saved drafts will stay in this project.</p>
        {runActions(project).includes('pause') && <p>To continue later, go back and choose Pause.</p>}
        {project.assisted && <p>AI requests already sent may still incur charges.</p>}
      </> : <>
        <p>{project.resumeNote || 'Completed items and saved drafts will stay in this project.'}</p>
        {project.assisted && <p>Resuming may send additional AI requests.</p>}
      </>}
      {project.shared && <p>This change applies to everyone in the workspace.</p>}
    </div>
    <div className="row">
      <button className="outline" onClick={()=>dialog.current?.close()}>Go back</button>
      <button className={'primary'+(cancel?' destructive':'')} onClick={accept}>{cancel?'Cancel':'Resume'} analysis</button>
    </div>
  </dialog>
}

export function RunControls({project, refresh}:{project:Project, refresh:(updated?:Project)=>void}) {
  const [busy, setBusy] = useState<RunAction>()
  const [confirm, ask] = useState<'resume'|'cancel'>()
  const [error, warn] = useState('')
  const choices = runActions(project)
  async function send(action:RunAction) {
    ask(undefined)
    warn('')
    setBusy(action)
    let updated:Project|undefined
    try {
      updated=await changeRun(project,action)
    } catch (e) {
      warn(e instanceof Error && e.name==='Error' ? e.message :
        'Could not confirm the change. Check the latest project status before trying again.')
    } finally {
      // Another tab or a finishing worker may have advanced while the POST was in flight.
      refresh(updated)
      setBusy(undefined)
    }
  }
  if (!choices.length) return null
  return <div className="run-actions" role="group" aria-label="Analysis controls">
    {choices.map(action=>{
      const {name,Icon}=actions[action]
      return <button key={action} type="button" aria-label={name+' analysis'} className={'run-'+action}
        disabled={!!busy} onClick={()=>action==='pause' ? void send(action) : ask(action)}>
        <Icon size={14} fill="currentColor" aria-hidden="true"/>{name}{action===busy && '…'}
      </button>
    })}
    {confirm && choices.includes(confirm) && createPortal(<Confirm project={project} action={confirm}
      close={()=>ask(undefined)} accept={()=>void send(confirm)}/>,document.body)}
    {!!error && createPortal(<div className="run-error" role="alert">{error}
      <button className="link" onClick={()=>warn('')}>Dismiss</button>
    </div>,document.body)}
  </div>
}
