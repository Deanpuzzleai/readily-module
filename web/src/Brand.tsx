type Props = { home?: boolean, onClick?: React.MouseEventHandler<HTMLAnchorElement> }

export function Brand({home, onClick}: Props) {
  const wordmark = <><img src="/mark.svg" alt=""/><span>Readily</span></>
  if (home) return <div className="logo">{wordmark}</div>
  return <a className="logo" href="#projects" aria-label="Readily projects" onClick={onClick}>{wordmark}</a>
}
