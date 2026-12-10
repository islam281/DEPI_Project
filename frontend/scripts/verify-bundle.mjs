import { readFile, readdir, writeFile } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..')
const assets = path.join(root, 'frontend/dist/assets')
const files = (await readdir(assets)).filter((file) => file.endsWith('.js'))
const source = (await Promise.all(files.map((file) => readFile(path.join(assets, file), 'utf8')))).join('\n')
const report = {
  mockAnswerAbsent: !source.includes('وُلد صلاح الدين الأيوبي في مدينة تكريت سنة 532'),
  mockSourcesAbsent: !source.includes('demo-salah'),
  providerCredentialMarkersAbsent: !/gsk_[A-Za-z0-9]{20,}|GROQ_API_KEY/.test(source),
  directProviderEndpointAbsent: !source.includes('api.groq.com'),
  javascriptBundles: files.length,
}
await writeFile(path.join(root, 'docs/integration/bundle-verification.json'), JSON.stringify(report, null, 2))
console.log(JSON.stringify(report, null, 2))
if (Object.values(report).some((value) => value === false)) process.exitCode = 1
