import { useCallback, useLayoutEffect, useRef, useState } from 'react'
import { Icon } from './Icon'
import { useVoiceInput } from '../hooks/useVoiceInput'
import type { SpellingSuggestion, Transcript } from '../types'

type Transcribe = (audio: Blob, signal: AbortSignal) => Promise<Transcript>

/** Replace one whole word (not part of another word) the first time it appears. */
function replaceWord(text: string, word: string, replacement: string): string {
  const escaped = word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')
  return text.replace(new RegExp(`(^|[^\\p{L}\\p{M}])${escaped}(?=$|[^\\p{L}\\p{M}])`, 'u'), `$1${replacement}`)
}
const noTranscribe: Transcribe = () => Promise.reject(new Error('voice disabled'))

export function Composer({ loading, disabled = false, demo = false, onSend, transcribe }: {
  loading: boolean; disabled?: boolean; demo?: boolean; onSend: (question: string) => boolean | void
  /** Present only when voice input is enabled on the server and supported by the browser. */
  transcribe?: Transcribe
}) {
  const [value, setValue] = useState('')
  const inputRef = useRef<HTMLTextAreaElement>(null)
  // Spelling suggestions from the books' own words; nothing changes unless the user taps one.
  const [suggestions, setSuggestions] = useState<SpellingSuggestion[]>([])
  // The transcript lands in the box for review and editing; it is never sent automatically.
  const insert = useCallback((transcript: Transcript) => {
    setValue((current) => (current.trim() ? `${current.trimEnd()} ${transcript.text}` : transcript.text).slice(0, 2000))
    setSuggestions(transcript.suggestions)
    requestAnimationFrame(() => inputRef.current?.focus())
  }, [])
  const accept = (item: SpellingSuggestion) => {
    setValue((current) => replaceWord(current, item.word, item.suggestion))
    setSuggestions((current) => current.filter((other) => other !== item))
    inputRef.current?.focus()
  }
  // A suggestion whose word was edited away by hand is no longer shown.
  const visible = suggestions.filter((item) => value.includes(item.word))
  const voice = useVoiceInput(transcribe ?? noTranscribe, insert)
  const recording = voice.state === 'recording'
  const minutes = `${Math.floor(voice.seconds / 60)}:${String(voice.seconds % 60).padStart(2, '0')}`

  useLayoutEffect(() => {
    const input = inputRef.current
    if (!input) return
    input.style.height = 'auto'
    input.style.height = `${Math.min(input.scrollHeight, 144)}px`
  }, [value])

  function submit() {
    if (!value.trim() || loading || disabled) return
    if (onSend(value.trim()) === false) return
    setValue('')
    setSuggestions([])
    inputRef.current?.focus()
  }

  return (
    <form className="composer" aria-label="إرسال سؤال" onSubmit={(event) => { event.preventDefault(); submit() }}>
      <div className="composer-field">
        <Icon name="pen" />
        <label className="sr-only" htmlFor="question">اكتب سؤالك هنا</label>
        <textarea id="question" ref={inputRef} value={value} onChange={(event) => setValue(event.target.value)} rows={1} maxLength={2000} placeholder="اكتب سؤالك هنا..." dir="auto" enterKeyHint="send" aria-describedby="composer-hint" onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault()
            submit()
          }
        }} />
        {value.length > 1800 && <span className="character-count" dir="ltr">{value.length}/2000</span>}
        {transcribe && <button type="button" className={recording ? 'mic-button recording' : 'mic-button'}
          disabled={disabled || loading || voice.state === 'transcribing'} aria-pressed={recording}
          aria-label={recording ? 'إيقاف التسجيل وتحويله إلى نص' : 'اسأل بصوتك'}
          title={recording ? 'إيقاف التسجيل' : 'اسأل بصوتك'}
          onClick={() => { if (recording) voice.stop(); else void voice.start() }}>
          {voice.state === 'transcribing' ? <span className="spinner" /> : <Icon name={recording ? 'stop' : 'mic'} />}
        </button>}
      </div>
      <button className="send-button" type="submit" disabled={!value.trim() || loading || disabled} aria-label={loading ? 'جارٍ إعداد الإجابة' : 'إرسال السؤال'}>{loading ? <span className="spinner" /> : <Icon name="send" />}</button>
      {transcribe && (recording || voice.state === 'transcribing' || voice.error) && <p className="voice-status" role="status" aria-live="polite">
        {recording && <><span className="recording-dot" aria-hidden="true" />جارٍ التسجيل {minutes} من 1:00 · اضغط الزر مرة أخرى للإيقاف
          <button type="button" onClick={voice.cancel}>إلغاء</button></>}
        {voice.state === 'transcribing' && 'جارٍ تحويل الصوت إلى نص… راجع السؤال قبل إرساله.'}
        {voice.state === 'idle' && voice.error && <>{voice.error}<button type="button" onClick={voice.clearError}>إخفاء</button></>}
      </p>}
      {visible.length > 0 && <div className="spelling-hints" role="group" aria-label="اقتراحات تصحيح من كلمات الكتب">
        <span>هل تقصد:</span>
        {visible.map((item) => <button key={`${item.word}-${item.suggestion}`} type="button" onClick={() => accept(item)}
          aria-label={`استبدل ${item.word} بـ ${item.suggestion}`}><strong>{item.suggestion}</strong> <small>(بدل «{item.word}»)</small></button>)}
        <button type="button" className="dismiss" onClick={() => setSuggestions([])}>تجاهل</button>
      </div>}
      <p id="composer-hint" className="composer-hint"><span>{demo ? 'نسخة تجريبية · الردود والمراجع للتوضيح فقط' : 'المراجع المعروضة مرتبطة بإجابة الكتاب المحدد'}</span><span className="keyboard-hint"><kbd>Enter</kbd> للإرسال · <kbd>Shift + Enter</kbd> لسطر جديد</span></p>
    </form>
  )
}
