type Props = { home?: boolean, onClick?: React.MouseEventHandler<HTMLAnchorElement> }

export function Brand({home, onClick}: Props) {
  const wordmark = <img src="/readily.png" alt="Readily" width="247" height="66"/>
  if (home) return <div className="logo">{wordmark}</div>
  return <a className="logo" href="#projects" aria-label="Readily projects" onClick={onClick}>{wordmark}</a>
}
