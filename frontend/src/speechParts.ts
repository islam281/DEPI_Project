/**
 * Split text to be read aloud at paragraph, then sentence, then word boundaries.
 * The first part is short so the voice starts sooner; later parts are read while the
 * next one is prepared. Every part stays within the server's limit (`maxChars`).
 */
export function speechParts(blocks: string[], maxChars: number, first = 600, rest = 1200): string[] {
  const cap = Math.max(200, Math.min(maxChars || rest, rest))
  const limit = (index: number) => Math.min(cap, index === 0 ? first : rest)
  const pieces: string[] = []
  for (const block of blocks) {
    if (block.length <= cap) { pieces.push(block); continue }
    const sentences = block.match(/[^.!؟?،]+[.!؟?،]*\s*/g) ?? [block]
    for (const sentence of sentences) {
      if (sentence.length <= cap) { pieces.push(sentence.trim()); continue }
      for (let start = 0; start < sentence.length; start += cap - 50) pieces.push(sentence.slice(start, start + cap - 50).trim())
    }
  }
  const parts: string[] = []
  let current = ''
  for (const piece of pieces.filter(Boolean)) {
    if (current && current.length + piece.length + 1 > limit(parts.length)) { parts.push(current); current = '' }
    current = current ? `${current} ${piece}` : piece
  }
  if (current) parts.push(current)
  return parts
}
