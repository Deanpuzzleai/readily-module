import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { pageUrl, selectionRange, type Excerpt } from './evidence'
import { projectFetch } from './session'

// Display with paragraph breaks. Never compute offsets on the reflowed string.
function reflow(text: string) {
  return text.replace(/\n(?!(?:[A-Z]+\.|\d+[.)]|[a-z]\.|[•▪])\s)/g, ' ')
    .replace(/[ \t]+/g, ' ').replace(/\n/g, '\n\n')
}

type Quote = Pick<Excerpt, 'quote' | 'start' | 'end'>

export function Page({ current, snapshot, citation, onSelectText, onVerify, emphasis, api }: {
  emphasis?: string,
  api: string,
  current: Pick<Excerpt, 'document' | 'page'>, snapshot: string, citation?: Quote,
  onSelectText?: (value?: Quote) => void,
  onVerify?: (ok:boolean)=>void,
}) {
  const [text, setText] = useState<string>()
  const [error, setError] = useState(false)
  const container = useRef<HTMLDivElement>(null)
  const mark = useRef<HTMLElement>(null)
  const { document, page } = current

  useEffect(() => {
    if (!onSelectText || !text) return
    function track() {
      const node = container.current?.querySelector('.paper-text')
      const selected = window.getSelection()
      if (!node || !selected?.rangeCount || selected.isCollapsed) return onSelectText?.()
      const range = selected.getRangeAt(0)
      if (!node.contains(range.commonAncestorContainer)) return onSelectText?.()
      const before = range.cloneRange()
      before.selectNodeContents(node)
      before.setEnd(range.startContainer,range.startOffset)
      onSelectText?.(selectionRange(text!, before.toString(), range.toString()))
    }
    window.document.addEventListener('selectionchange',track)
    return () => window.document.removeEventListener('selectionchange',track)
  },[onSelectText,text])

  useEffect(() => {
    const ctrl = new AbortController()
    projectFetch(pageUrl(api, document, page), { signal: ctrl.signal })
      .then(async res => {
        if (!res.ok) throw Error()
        const data = await res.json()
        if (data.document !== document || data.page !== page || data.snapshot !== snapshot ||
            typeof data.text !== 'string' || !data.text) throw Error()
        if (!ctrl.signal.aborted) setText(data.text)
      })
      .catch(() => { if (!ctrl.signal.aborted) setError(true) })
    return () => ctrl.abort()
  }, [api, document, page, snapshot])

  useLayoutEffect(() => {
    const node = container.current
    const highlight = mark.current
    if (!node || !highlight) return
    function centerQuote(node: HTMLDivElement, highlight: HTMLElement) {
      const bounds = highlight.getBoundingClientRect()
      const top = bounds.top - node.getBoundingClientRect().top + node.scrollTop
      node.scrollTop = bounds.height > node.clientHeight * .8 ? top - 20 :
        top + bounds.height / 2 - node.clientHeight * .46
    }
    centerQuote(node, highlight)
    // Re-center when wrapping changes, including during the first font load.
    const resize = new ResizeObserver(() => centerQuote(node, highlight))
    resize.observe(node)
    resize.observe(highlight.parentElement!)
    return () => resize.disconnect()
  }, [current, text, emphasis])

  const points = Array.from(text ?? '')
  const mismatch = !!text && !!citation && points.slice(citation.start, citation.end).join('') !== citation.quote
  useEffect(()=>{
    if (error || mismatch) onVerify?.(false)
    else if (text) onVerify?.(true)
  },[error,mismatch,text,onVerify])
  if (error || mismatch) return <p className="notice error">Couldn’t verify this page. Check the original PDF.</p>
  if (!text) return <p className="notice">Loading page…</p>
  const preceding = points.slice(0, citation?.start).join('')
  const start = citation && emphasis ? citation.quote.indexOf(emphasis) : -1
  const wholePage = citation?.start===0 && citation.end===points.length
  const paragraph = citation && preceding.endsWith('\n') && /^(?:[A-Z]+\.|\d+[.)]|[a-z]\.)\s/.test(citation.quote)
  return <div className="paper" ref={container} tabIndex={0} aria-label={`Extracted page ${page}`}>
    <div className="paper-text">
      {citation ? <>
        {reflow(preceding)}{paragraph && '\n\n'}
        {emphasis && start>=0 ? <span className={wholePage ? undefined : "source-context"}>
          {reflow(citation.quote.slice(0,start))}<mark ref={mark}>{emphasis}</mark>{reflow(citation.quote.slice(start+emphasis.length))}</span>
          : <mark ref={mark}>{citation.quote}</mark>}
        {reflow(points.slice(citation.end).join(''))}
      </> : reflow(text)}
    </div>
    <div className="page-number">{page}</div>
  </div>
}
