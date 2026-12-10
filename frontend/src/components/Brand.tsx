export function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <span className={compact ? 'brand-mark' : 'brand'} dir="ltr" aria-label={compact ? 'ناطق' : 'NATEQ — ناطق'}>
      <img src="/nateq-mark.svg" alt="" width="80" height="70" />
      {!compact && <span className="wordmark">NATE<span>Q</span></span>}
    </span>
  )
}
