import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  Routes,
  Route,
  Navigate,
  NavLink,
  Link,
  useNavigate,
  useParams,
  useSearchParams,
} from 'react-router-dom'
import {
  BookOpen,
  Search,
  Heart,
  Library,
  Compass,
  LogOut,
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Star,
} from 'lucide-react'

import { api, ApiError } from '../services/api'
import './reader.css'

type Book = {
  book_id: number
  goodreads_book_id: number
  title: string
  authors: string
  average_rating: number
  ratings_count: number
  publication_year: number | null
  language: string | null
  image_url: string | null
  small_image_url: string | null
  goodreads_url: string
}

type BookPage = {
  items: Book[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

type ReadingStatus =
  | 'want_to_read'
  | 'reading'
  | 'completed'

type LibraryEntry = {
  book_id: number
  status: ReadingStatus
  is_favorite: boolean
  updated_at: string
  rating: number | null
  book: Book | null
}

type Rating = {
  book_id: number
  rating: number
  updated_at: string
  book: Book | null
}

type CatalogFilters = {
  catalog_size: number
  languages: {
    code: string
    count: number
  }[]
  min_year: number | null
  max_year: number | null
  sort_options: string[]
}

type Recommendations = {
  effective_model: string
  interaction_count: number
  positive_ratings: number
  books: Book[]
}

type Resource<T> = {
  data?: T
  error?: string
  loading: boolean
}

type ReaderProps = {
  session: {
    access_token: string
    user: {
      display_name: string
    }
  }
  onLogout: () => void
  onExpired: () => void
}

const STATUS_LABELS: Record<ReadingStatus, string> = {
  want_to_read: 'Okuyacağım',
  reading: 'Okuyorum',
  completed: 'Okudum',
}

const LANGUAGE_LABELS: Record<string, string> = {
  eng: 'İngilizce',
  'en-US': 'İngilizce (ABD)',
  'en-GB': 'İngilizce (BK)',
  tur: 'Türkçe',
  spa: 'İspanyolca',
  fre: 'Fransızca',
  ger: 'Almanca',
  ita: 'İtalyanca',
  por: 'Portekizce',
}

function useResource<T>(
  path: string,
  token: string,
  onExpired: () => void,
  revision = 0,
): Resource<T> {
  const key = `${path}:${revision}`

  const [result, setResult] = useState<{
    key: string
    data?: T
    error?: string
  } | null>(null)

  useEffect(() => {
    const controller = new AbortController()

    api<T>(
      path,
      { signal: controller.signal },
      token,
    )
      .then((data) => {
        if (!controller.signal.aborted) {
          setResult({ key, data })
        }
      })
      .catch((error) => {
        if (controller.signal.aborted) return

        if (
          error instanceof ApiError &&
          error.status === 401
        ) {
          onExpired()
          return
        }

        setResult({
          key,
          error:
            error instanceof Error
              ? error.message
              : 'Veriler yüklenemedi.',
        })
      })

    return () => controller.abort()
  }, [key, path, token, onExpired])

  if (!result || result.key !== key) {
    return { loading: true }
  }

  return {
    data: result.data,
    error: result.error,
    loading: false,
  }
}

function Cover({ book }: { book: Book }) {
  const [failed, setFailed] = useState(false)

  return (
    <div className="r-cover">
      {book.image_url && !failed ? (
        <img
          src={book.image_url}
          alt={book.title}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setFailed(true)}
        />
      ) : (
        <div className="r-cover-fallback">
          <BookOpen size={28} />
          <span>{book.title}</span>
        </div>
      )}
    </div>
  )
}

function BookCard({
  book,
  entry,
}: {
  book: Book
  entry?: LibraryEntry
}) {
  return (
    <Link
      className="r-book-card"
      to={`/discover/books/${book.book_id}`}
    >
      <div className="r-cover-wrap">
        <Cover book={book} />

        {entry?.is_favorite && (
          <span className="r-favorite-marker">
            <Heart size={15} fill="currentColor" />
          </span>
        )}
      </div>

      <h3>{book.title}</h3>
      <p className="r-author">{book.authors}</p>

      <div className="r-book-rating">
        <Star size={14} fill="currentColor" />
        {book.average_rating.toFixed(2)}
      </div>

      {entry && (
        <span className="r-reading-label">
          {STATUS_LABELS[entry.status]}
        </span>
      )}
    </Link>
  )
}

function BookGrid({
  books,
  library,
}: {
  books: Book[]
  library: LibraryEntry[]
}) {
  if (books.length === 0) {
    return (
      <div className="r-empty">
        <BookOpen size={32} />
        <h3>Kitap bulunamadı</h3>
        <p>Farklı bir arama veya filtre deneyin.</p>
      </div>
    )
  }

  const entries = new Map(
    library.map((item) => [item.book_id, item]),
  )

  return (
    <div className="r-book-grid">
      {books.map((book) => (
        <BookCard
          key={book.book_id}
          book={book}
          entry={entries.get(book.book_id)}
        />
      ))}
    </div>
  )
}

function Feedback({
  loading,
  error,
}: {
  loading: boolean
  error?: string
}) {
  if (loading) {
    return (
      <div className="r-loading">
        <span className="r-spinner" />
        Yükleniyor...
      </div>
    )
  }

  if (error) {
    return (
      <div className="r-error" role="alert">
        {error}
      </div>
    )
  }

  return null
}

function Discover({
  name,
  token,
  library,
  onExpired,
  revision,
}: {
  name: string
  token: string
  library: LibraryEntry[]
  onExpired: () => void
  revision: number
}) {
  const navigate = useNavigate()
  const [query, setQuery] = useState('')

  const recommendations = useResource<Recommendations>(
    '/recommendations?limit=12',
    token,
    onExpired,
    revision,
  )

  const popular = useResource<Book[]>(
    '/books/popular?limit=12',
    token,
    onExpired,
  )

  const coldStart =
    recommendations.data?.effective_model === 'popularity'

  function search(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const params = new URLSearchParams()

    if (query.trim()) {
      params.set('q', query.trim())
    }

    navigate(`/discover/catalog?${params.toString()}`)
  }

  return (
    <>
      <section className="r-welcome">
        <div>
          <p className="r-kicker">KİTAP KEŞFİ</p>
          <h1>Merhaba, {name}.</h1>
          <p>Bugün ne okumak istersiniz?</p>
        </div>

        <form onSubmit={search} className="r-hero-search">
          <Search size={20} />

          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="Kitap veya yazar ara"
            maxLength={150}
            aria-label="Kitap veya yazar ara"
          />

          <button type="submit">Ara</button>
        </form>
      </section>

      <section className="r-section">
        <div className="r-section-heading">
          <div>
            <h2>
              {coldStart
                ? 'Popüler kitaplar'
                : 'Sizin için seçtiklerimiz'}
            </h2>

            {coldStart && (
              <p>
                Beğendiğiniz kitapları puanlayarak kişisel
                önerilerinizi oluşturabilirsiniz.
              </p>
            )}
          </div>

          <Link to="/discover/catalog" className="r-text-link">
            Tüm kitaplar
            <ChevronRight size={18} />
          </Link>
        </div>

        <Feedback {...recommendations} />

        {recommendations.data && (
          <BookGrid
            books={recommendations.data.books}
            library={library}
          />
        )}
      </section>

      {!coldStart && recommendations.data && (
        <section className="r-section">
          <div className="r-section-heading">
            <h2>Popüler kitaplar</h2>

            <Link to="/discover/catalog" className="r-text-link">
              Kataloğa git
              <ChevronRight size={18} />
            </Link>
          </div>

          <Feedback {...popular} />

          {popular.data && (
            <BookGrid books={popular.data} library={library} />
          )}
        </section>
      )}
    </>
  )
}

function Catalog({
  token,
  library,
  onExpired,
}: {
  token: string
  library: LibraryEntry[]
  onExpired: () => void
}) {
  const [params, setParams] = useSearchParams()

  const query = new URLSearchParams(params)
  query.set('page_size', '24')

  const books = useResource<BookPage>(
    `/books?${query.toString()}`,
    token,
    onExpired,
  )

  const filters = useResource<CatalogFilters>(
    '/books/filters',
    token,
    onExpired,
  )

  function applyFilters(
    event: FormEvent<HTMLFormElement>,
  ) {
    event.preventDefault()

    const form = new FormData(event.currentTarget)
    const next = new URLSearchParams()

    for (const [key, value] of form.entries()) {
      if (typeof value === 'string' && value.trim()) {
        next.set(key, value.trim())
      }
    }

    next.set('page', '1')
    setParams(next)
  }

  function changePage(page: number) {
    const next = new URLSearchParams(params)
    next.set('page', String(page))
    setParams(next)
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  return (
    <>
      <header className="r-page-heading">
        <h1>Kitap kataloğu</h1>
        <p>
          {filters.data
            ? `${filters.data.catalog_size.toLocaleString('tr-TR')} kitap`
            : 'Kitapları ve yazarları keşfedin.'}
        </p>
      </header>

      <form
        key={params.toString()}
        className="r-filter-panel"
        onSubmit={applyFilters}
      >
        <label className="r-search-label">
          Kitap veya yazar
          <input
            name="q"
            defaultValue={params.get('q') ?? ''}
            placeholder="Kitap adı veya yazar..."
            maxLength={150}
          />
        </label>

        <label>
          Dil
          <select
            name="language"
            defaultValue={params.get('language') ?? ''}
          >
            <option value="">Tüm diller</option>

            {filters.data?.languages.map((language) => (
              <option
                key={language.code}
                value={language.code}
              >
                {LANGUAGE_LABELS[language.code] ??
                  language.code}
              </option>
            ))}
          </select>
        </label>

        <label>
          Minimum puan
          <select
            name="min_rating"
            defaultValue={params.get('min_rating') ?? ''}
          >
            <option value="">Tümü</option>
            <option value="3">3 ve üzeri</option>
            <option value="3.5">3,5 ve üzeri</option>
            <option value="4">4 ve üzeri</option>
            <option value="4.5">4,5 ve üzeri</option>
          </select>
        </label>

        <label>
          Başlangıç yılı
          <input
            type="number"
            name="year_from"
            defaultValue={params.get('year_from') ?? ''}
            placeholder="Örn. 2000"
          />
        </label>

        <label>
          Bitiş yılı
          <input
            type="number"
            name="year_to"
            defaultValue={params.get('year_to') ?? ''}
            placeholder="Örn. 2026"
          />
        </label>

        <label>
          Sıralama
          <select
            name="sort"
            defaultValue={params.get('sort') ?? 'popular'}
          >
            <option value="popular">En popüler</option>
            <option value="rating">En yüksek puan</option>
            <option value="newest">En yeni</option>
            <option value="oldest">En eski</option>
            <option value="title">Kitap adı (A-Z)</option>
          </select>
        </label>

        <div className="r-filter-actions">
          <button className="r-primary" type="submit">
            <Search size={17} />
            Filtrele
          </button>

          <button
            className="r-secondary"
            type="button"
            onClick={() => setParams({})}
          >
            Temizle
          </button>
        </div>
      </form>

      <Feedback {...books} />

      {books.data && (
        <>
          <p className="r-result-count">
            {books.data.total.toLocaleString('tr-TR')} sonuç
          </p>

          <BookGrid
            books={books.data.items}
            library={library}
          />

          {books.data.total_pages > 1 && (
            <div className="r-pagination">
              <button
                onClick={() =>
                  changePage(books.data!.page - 1)
                }
                disabled={books.data.page <= 1}
                aria-label="Önceki sayfa"
              >
                <ChevronLeft size={19} />
              </button>

              <span>
                {books.data.page} / {books.data.total_pages}
              </span>

              <button
                onClick={() =>
                  changePage(books.data!.page + 1)
                }
                disabled={
                  books.data.page >= books.data.total_pages
                }
                aria-label="Sonraki sayfa"
              >
                <ChevronRight size={19} />
              </button>
            </div>
          )}
        </>
      )}
    </>
  )
}

function BookDetail({
  token,
  library,
  ratings,
  personalReady,
  onExpired,
  onChanged,
}: {
  token: string
  library: LibraryEntry[]
  ratings: Rating[]
  personalReady: boolean
  onExpired: () => void
  onChanged: () => void
}) {
  const { bookId } = useParams()

  const book = useResource<Book>(
    `/books/${bookId}`,
    token,
    onExpired,
  )

  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const id = Number(bookId)

  const entry = library.find(
    (item) => item.book_id === id,
  )

  const rating = ratings.find(
    (item) => item.book_id === id,
  )?.rating ?? 0

  async function update(
    path: string,
    method: string,
    successMessage: string,
    payload?: object,
  ) {
    setBusy(true)
    setError('')
    setMessage('')

    try {
      await api(
        path,
        {
          method,
          ...(payload
            ? { body: JSON.stringify(payload) }
            : {}),
        },
        token,
      )

      setMessage(successMessage)
      onChanged()
    } catch (err) {
      if (
        err instanceof ApiError &&
        err.status === 401
      ) {
        onExpired()
      } else {
        setError(
          err instanceof Error
            ? err.message
            : 'İşlem başarısız.',
        )
      }
    } finally {
      setBusy(false)
    }
  }

  const disabled = busy || !personalReady

  return (
    <>
      <Link
        to="/discover/catalog"
        className="r-back-link"
      >
        <ArrowLeft size={18} />
        Kitap kataloğu
      </Link>

      <Feedback {...book} />

      {book.data && (
        <section className="r-detail">
          <div className="r-detail-cover">
            <Cover
              key={book.data.book_id}
              book={book.data}
            />
          </div>

          <div className="r-detail-information">
            <p className="r-kicker">KİTAP DETAYI</p>
            <h1>{book.data.title}</h1>
            <p className="r-detail-author">
              {book.data.authors}
            </p>

            <div className="r-detail-rating">
              <Star size={22} fill="currentColor" />
              <strong>
                {book.data.average_rating.toFixed(2)}
              </strong>

              <span>
                {book.data.ratings_count.toLocaleString(
                  'tr-TR',
                )}{' '}
                Goodreads değerlendirmesi
              </span>
            </div>

            <dl className="r-book-meta">
              <div>
                <dt>Yayın yılı</dt>
                <dd>
                  {book.data.publication_year ?? 'Bilinmiyor'}
                </dd>
              </div>
              <div>
                <dt>Dil</dt>
                <dd>
                  {book.data.language
                    ? LANGUAGE_LABELS[book.data.language] ??
                      book.data.language
                    : 'Bilinmiyor'}
                </dd>
              </div>
            </dl>

            <div className="r-detail-actions">
              <label>
                Okuma durumunuz
                <select
                  value={entry?.status ?? ''}
                  disabled={disabled}
                  onChange={(event) => {
                    if (event.target.value) {
                      void update(
                        `/library/${id}/status`,
                        'PUT',
                        'Okuma durumu güncellendi.',
                        { status: event.target.value },
                      )
                    }
                  }}
                >
                  <option value="" disabled>
                    Kitaplığıma ekle
                  </option>

                  {Object.entries(STATUS_LABELS).map(
                    ([value, label]) => (
                      <option key={value} value={value}>
                        {label}
                      </option>
                    ),
                  )}
                </select>
              </label>

              <button
                className={`r-secondary ${
                  entry?.is_favorite
                    ? 'r-favorite-active'
                    : ''
                }`}
                disabled={disabled}
                onClick={() =>
                  void update(
                    `/library/${id}/favorite`,
                    'PUT',
                    entry?.is_favorite
                      ? 'Favorilerden çıkarıldı.'
                      : 'Favorilere eklendi.',
                    {
                      is_favorite: !entry?.is_favorite,
                    },
                  )
                }
              >
                <Heart
                  size={19}
                  fill={
                    entry?.is_favorite
                      ? 'currentColor'
                      : 'none'
                  }
                />

                {entry?.is_favorite
                  ? 'Favorilerden çıkar'
                  : 'Favorilere ekle'}
              </button>

              {entry && (
                <button
                  className="r-remove"
                  disabled={disabled}
                  onClick={() =>
                    void update(
                      `/library/${id}`,
                      'DELETE',
                      'Kitaplığınızdan kaldırıldı.',
                    )
                  }
                >
                  Kitaplıktan kaldır
                </button>
              )}
            </div>

            <div className="r-rating-panel">
              <h2>Bu kitabı puanlayın</h2>

              <div className="r-stars">
                {[1, 2, 3, 4, 5].map((score) => (
                  <button
                    key={score}
                    disabled={disabled}
                    className={
                      score <= rating
                        ? 'r-star-selected'
                        : ''
                    }
                    aria-label={`${score} yıldız`}
                    aria-pressed={rating === score}
                    onClick={() =>
                      void update(
                        `/ratings/${id}`,
                        'PUT',
                        'Puanınız kaydedildi. Önerileriniz güncellenecek.',
                        { rating: score },
                      )
                    }
                  >
                    <Star
                      size={33}
                      fill={
                        score <= rating
                          ? 'currentColor'
                          : 'none'
                      }
                    />
                  </button>
                ))}
              </div>

              {rating > 0 ? (
                <div className="r-rating-caption">
                  Puanınız: {rating}/5

                  <button
                    disabled={disabled}
                    className="r-remove"
                    onClick={() =>
                      void update(
                        `/ratings/${id}`,
                        'DELETE',
                        'Puanınız kaldırıldı.',
                      )
                    }
                  >
                    Puanı kaldır
                  </button>
                </div>
              ) : (
                <p>
                  Puanlarınız kişisel öneriler oluşturmak
                  için kullanılır.
                </p>
              )}
            </div>

            {message && (
              <p className="r-success" role="status">
                {message}
              </p>
            )}

            {error && (
              <p className="r-error" role="alert">
                {error}
              </p>
            )}

            <a
              href={book.data.goodreads_url}
              target="_blank"
              rel="noopener noreferrer"
              className="r-text-link"
            >
              Goodreads'te görüntüle
              <ChevronRight size={17} />
            </a>
          </div>
        </section>
      )}
    </>
  )
}

function LibraryPage({
  library,
  loading,
  error,
  favoritesOnly = false,
}: {
  library: LibraryEntry[]
  loading: boolean
  error?: string
  favoritesOnly?: boolean
}) {
  const [status, setStatus] = useState<
    'all' | ReadingStatus
  >('all')

  const filtered = library.filter((entry) => {
    if (favoritesOnly && !entry.is_favorite) return false

    if (!favoritesOnly && status !== 'all') {
      return entry.status === status
    }

    return true
  })

  const books = filtered.flatMap((entry) =>
    entry.book ? [entry.book] : [],
  )

  return (
    <>
      <header className="r-page-heading">
        <h1>
          {favoritesOnly ? 'Favorilerim' : 'Kitaplığım'}
        </h1>
        <p>{filtered.length} kitap</p>
      </header>

      {!favoritesOnly && (
        <div className="r-tabs">
          {[
            ['all', 'Tümü'],
            ['want_to_read', 'Okuyacağım'],
            ['reading', 'Okuyorum'],
            ['completed', 'Okudum'],
          ].map(([value, label]) => (
            <button
              key={value}
              className={
                status === value ? 'r-tab-active' : ''
              }
              onClick={() =>
                setStatus(value as 'all' | ReadingStatus)
              }
            >
              {label}
            </button>
          ))}
        </div>
      )}

      <Feedback loading={loading} error={error} />

      {!loading && !error && (
        books.length > 0 ? (
          <BookGrid books={books} library={library} />
        ) : (
          <div className="r-empty">
            {favoritesOnly
              ? <Heart size={36} />
              : <Library size={36} />}

            <h3>
              {favoritesOnly
                ? 'Henüz favori kitabınız yok.'
                : 'Bu bölümde henüz kitap yok.'}
            </h3>

            <p>
              Katalogdan beğendiğiniz kitapları
              keşfedebilirsiniz.
            </p>

            <Link
              className="r-primary"
              to="/discover/catalog"
            >
              Kitap keşfet
            </Link>
          </div>
        )
      )}
    </>
  )
}

export default function ReaderApp({
  session,
  onLogout,
  onExpired,
}: ReaderProps) {
  const [revision, setRevision] = useState(0)

  const token = session.access_token

  const personalLibrary = useResource<LibraryEntry[]>(
    '/library',
    token,
    onExpired,
    revision,
  )

  const personalRatings = useResource<Rating[]>(
    '/ratings',
    token,
    onExpired,
    revision,
  )

  const library = personalLibrary.data ?? []
  const ratings = personalRatings.data ?? []

  const personalReady =
    !!personalLibrary.data && !!personalRatings.data

  return (
    <div className="r-shell">
      <header className="r-header">
        <Link to="/discover" className="r-brand">
          <BookOpen size={27} strokeWidth={1.6} />
          BookAI
        </Link>

        <nav className="r-navigation">
          <NavLink to="/discover" end>
            <Compass size={18} />
            Keşfet
          </NavLink>

          <NavLink to="/discover/catalog">
            <Search size={18} />
            Katalog
          </NavLink>

          <NavLink to="/discover/library">
            <Library size={18} />
            Kitaplığım
          </NavLink>

          <NavLink to="/discover/favorites">
            <Heart size={18} />
            Favorilerim
          </NavLink>
        </nav>

        <div className="r-account">
          <div className="r-avatar">
            {session.user.display_name
              .charAt(0)
              .toUpperCase()}
          </div>

          <span>{session.user.display_name}</span>

          <button
            onClick={onLogout}
            aria-label="Oturumu kapat"
            title="Oturumu kapat"
          >
            <LogOut size={19} />
          </button>
        </div>
      </header>

      <main className="r-main">
        {personalLibrary.error && (
          <div className="r-error" role="alert">
            Kitaplığınız yüklenemedi.
          </div>
        )}

        {personalRatings.error && (
          <div className="r-error" role="alert">
            Kişisel puanlarınız yüklenemedi.
          </div>
        )}

        <Routes>
          <Route
            index
            element={
              <Discover
                name={session.user.display_name}
                token={token}
                library={library}
                onExpired={onExpired}
                revision={revision}
              />
            }
          />

          <Route
            path="catalog"
            element={
              <Catalog
                token={token}
                library={library}
                onExpired={onExpired}
              />
            }
          />

          <Route
            path="books/:bookId"
            element={
              <BookDetail
                token={token}
                library={library}
                ratings={ratings}
                personalReady={personalReady}
                onExpired={onExpired}
                onChanged={() =>
                  setRevision((value) => value + 1)
                }
              />
            }
          />

          <Route
            path="library"
            element={
              <LibraryPage
                library={library}
                loading={personalLibrary.loading}
                error={personalLibrary.error}
              />
            }
          />

          <Route
            path="favorites"
            element={
              <LibraryPage
                library={library}
                loading={personalLibrary.loading}
                error={personalLibrary.error}
                favoritesOnly
              />
            }
          />

          <Route
            path="*"
            element={<Navigate to="/discover" replace />}
          />
        </Routes>
      </main>

      <footer className="r-footer">
        <span>BookAI</span>
        <span>© 2026</span>
      </footer>
    </div>
  )
}