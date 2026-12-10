import { useEffect, useRef, useState, type ReactNode } from 'react'
import { Brand } from './Brand'
import { Icon } from './Icon'
import type { ReadingVoice } from '../types'

const voiceOptions: { value: ReadingVoice; label: string }[] = [{ value: 'male', label: 'رجالي' }, { value: 'female', label: 'نسائي' }]

/** The reading voice for answers and chapters; shown only when the server can read aloud. */
function VoiceChoice({ voice, onVoice, className }: { voice: ReadingVoice; onVoice: (voice: ReadingVoice) => void; className: string }) {
  return (
    <div className={className} role="group" aria-label="صوت القراءة">
      <Icon name="speaker" />
      {voiceOptions.map((option) => (
        <button key={option.value} type="button" aria-pressed={voice === option.value}
          className={voice === option.value ? 'selected' : ''} onClick={() => onVoice(option.value)}>{option.label}</button>
      ))}
    </div>
  )
}

/**
 * One top bar for both pages: the page switch and book choice (`children`), the reading
 * voice, «ذاكرتي», «عن المنصة» and the theme. On narrow screens the controls take a second row and
 * the voice and «عن المنصة» move into the menu.
 */
export function Header({ theme, onToggleTheme, onAbout, onMemory, onNewChat, voice, onVoice, children }: {
  theme: 'dark' | 'light'; onToggleTheme: () => void; onAbout: () => void; onMemory?: () => void; onNewChat?: () => void
  voice?: ReadingVoice; onVoice?: (voice: ReadingVoice) => void; children?: ReactNode
}) {
  const [menuOpen, setMenuOpen] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!menuOpen) return
    const dismiss = (event: PointerEvent) => {
      if (!menuRef.current?.contains(event.target as Node)) setMenuOpen(false)
    }
    const escape = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setMenuOpen(false)
        menuRef.current?.querySelector('button')?.focus()
      }
    }
    document.addEventListener('pointerdown', dismiss)
    document.addEventListener('keydown', escape)
    return () => {
      document.removeEventListener('pointerdown', dismiss)
      document.removeEventListener('keydown', escape)
    }
  }, [menuOpen])

  return (
    <header className="site-header">
      <a className="brand-link" href="#workspace" aria-label="ناطق — انتقل للمحتوى"><Brand /></a>
      <div className="mobile-navigation" ref={menuRef}>
        <button className="icon-button menu-toggle" aria-label={menuOpen ? 'إغلاق القائمة' : 'فتح القائمة'} aria-expanded={menuOpen} aria-controls="mobile-menu" onClick={() => setMenuOpen(!menuOpen)}><Icon name={menuOpen ? 'close' : 'menu'} /></button>
        {menuOpen && <nav id="mobile-menu" aria-label="القائمة الرئيسية" className="mobile-menu">
          <button onClick={() => { setMenuOpen(false); onAbout() }}><Icon name="info" /> عن المنصة</button>
          {onMemory && <button onClick={() => { setMenuOpen(false); onMemory() }}><Icon name="key" /> ذاكرتي</button>}
          {onNewChat && <button onClick={() => { setMenuOpen(false); onNewChat() }}><Icon name="plus" /> محادثة جديدة</button>}
          {voice && onVoice && <VoiceChoice voice={voice} onVoice={onVoice} className="voice-choice mobile-voice-choice" />}
        </nav>}
      </div>
      {children && <div className="top-controls">{children}</div>}
      <nav className="desktop-navigation" aria-label="التنقل الرئيسي">
        {voice && onVoice && <VoiceChoice voice={voice} onVoice={onVoice} className="voice-choice" />}
        {onMemory && <button className="nav-link" onClick={onMemory}><Icon name="key" /><span className="nav-label">ذاكرتي</span></button>}
        <button className="nav-link" onClick={onAbout}><Icon name="info" /><span className="nav-label">عن المنصة</span></button>
      </nav>
      <button className="theme-toggle" onClick={onToggleTheme} aria-label={theme === 'dark' ? 'تفعيل المظهر النهاري' : 'تفعيل المظهر الليلي'} aria-pressed={theme === 'light'}>
        <span className={theme === 'dark' ? 'theme-option selected' : 'theme-option'}><Icon name="moon" /></span>
        <span className={theme === 'light' ? 'theme-option selected' : 'theme-option'}><Icon name="sun" /></span>
      </button>
    </header>
  )
}
