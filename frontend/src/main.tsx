import React from 'react'
import ReactDOM from 'react-dom/client'
import '@fontsource/tajawal/arabic-400.css'
import '@fontsource/tajawal/arabic-500.css'
import '@fontsource/tajawal/arabic-700.css'
import '@fontsource/tajawal/latin-400.css'
import '@fontsource/tajawal/latin-700.css'
import { App } from './App'
import { apiChatService } from './services/apiClient'
import './styles.css'

const root = ReactDOM.createRoot(document.getElementById('root')!)
async function start() {
  if (import.meta.env.DEV && import.meta.env.VITE_CHAT_MODE === 'demo') {
    const mock = await import('./services/mockChatService')
    root.render(<React.StrictMode><App chatService={mock.mockChatService} initialMessages={mock.createDemoConversation()} demo /></React.StrictMode>)
  } else {
    root.render(<React.StrictMode><App chatService={apiChatService} /></React.StrictMode>)
  }
}
void start()
