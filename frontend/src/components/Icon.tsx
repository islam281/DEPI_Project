import type { CSSProperties } from 'react'

export type IconName = 'chat' | 'info' | 'moon' | 'sun' | 'menu' | 'close' | 'book' | 'file' | 'external' | 'send' | 'pen' | 'user' | 'chevron' | 'plus' | 'arrow' | 'alert' | 'refresh' | 'upload' | 'mic' | 'stop' | 'speaker' | 'micOff' | 'hangup' | 'key' | 'trash' | 'download' | 'copy'

const paths: Record<IconName, React.ReactNode> = {
  chat: <path d="M21 11.5a8.5 8.5 0 0 1-8.5 8.5H5l-4 2 2-6a8.5 8.5 0 1 1 18-4.5Z" />,
  info: <><circle cx="12" cy="12" r="9"/><path d="M12 11v6m0-10v.5"/></>,
  moon: <path d="M20.5 13A8.5 8.5 0 0 1 11 3.5 8.5 8.5 0 1 0 20.5 13Z"/>,
  sun: <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></>,
  menu: <path d="M4 6h16M4 12h16M4 18h16"/>,
  close: <path d="m6 6 12 12M6 18 18 6"/>,
  book: <><path d="M12 5c-3-2-6-2-10-1v15c4-1 7-1 10 1 3-2 6-2 10-1V4c-4-1-7-1-10 1Z"/><path d="M12 5v15"/></>,
  file: <><path d="M14 2H5v20h14V7Z"/><path d="M14 2v6h5M8 12h8m-8 4h8"/></>,
  external: <><path d="M14 3h7v7m0-7L10 14"/><path d="M10 3H3v18h18v-7"/></>,
  send: <><path d="m22 2-7 20-5-8-8-5 20-7Z"/><path d="M10 14 22 2"/></>,
  pen: <><path d="m16 3 5 5L8 21H3v-5L16 3Z"/><path d="m13 6 5 5M3 21l5-1"/></>,
  user: <><circle cx="12" cy="8" r="4"/><path d="M4 21v-2a8 8 0 0 1 16 0v2Z"/></>,
  chevron: <path d="m5 9 7 7 7-7"/>,
  plus: <path d="M12 5v14M5 12h14"/>,
  arrow: <path d="M5 12h14m-5-5 5 5-5 5"/>,
  alert: <><path d="m12 3 10 18H2L12 3Z"/><path d="M12 9v5m0 3v.5"/></>,
  refresh: <><path d="M20 7v5h-5M4 17v-5h5"/><path d="M6 6a8 8 0 0 1 13 2M5 16a8 8 0 0 0 13 2"/></>,
  upload: <><path d="M12 16V4m-5 5 5-5 5 5"/><path d="M4 15v5h16v-5"/></>,
  mic: <><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3M9 21h6"/></>,
  stop: <rect x="7" y="7" width="10" height="10" rx="2"/>,
  micOff: <><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 11.5 5.4M19 11a7 7 0 0 1-.6 2.8M12 18v3M9 21h6M3 3l18 18"/></>,
  hangup: <path d="M3.5 14.5c5-4.7 12-4.7 17 0l-2.3 2.6-3.6-1.4.1-2.4a10 10 0 0 0-5.4 0l.1 2.4-3.6 1.4Z"/>,
  speaker: <><path d="M4 9v6h4l5 4V5L8 9H4Z"/><path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12"/></>,
  key: <><circle cx="8" cy="15" r="4"/><path d="m11 12 9-9m-4 4 3 3m-6 0 2 2"/></>,
  trash: <><path d="M4 7h16M9 7V4h6v3M6 7l1 14h10l1-14"/><path d="M10 11v6m4-6v6"/></>,
  download: <><path d="M12 4v12m-5-5 5 5 5-5"/><path d="M4 15v5h16v-5"/></>,
  copy: <><rect x="8" y="8" width="12" height="12" rx="2"/><path d="M16 8V4H4v12h4"/></>,
}

export function Icon({ name, className = '', style }: { name: IconName; className?: string; style?: CSSProperties }) {
  return <svg aria-hidden="true" className={`icon ${className}`} style={style} width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">{paths[name]}</svg>
}
