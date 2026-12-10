import type { Book } from '../types'

export function BookSelector({ books, value, loading, onChange }: {
  books: Book[]; value: string; loading: boolean; onChange: (bookId: string) => void
}) {
  return <div className="book-selector">
    <label htmlFor="book-selection">الكتاب</label>
    <select id="book-selection" value={value} disabled={loading || !books.length} onChange={(event) => onChange(event.target.value)}>
      {!books.length && <option value="">{loading ? 'جارٍ تحميل الكتب...' : 'الكتب غير متاحة'}</option>}
      {books.map((book) => <option key={book.id} value={book.id}>{book.title}</option>)}
    </select>
  </div>
}
