import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  BrowserRouter,
  Routes,
  Route,
  Navigate,
} from 'react-router-dom'
import {
  BookOpen,
  ArrowRight,
  Eye,
  EyeOff,
  LogOut,
} from 'lucide-react'

import './index.css'
import ReaderApp from './reader/ReaderApp'
import { api, ApiError } from './services/api'

type User = {
  id: number
  username: string
  display_name: string
  role: 'USER' | 'ADMIN'
  is_active: boolean
  created_at: string
}

type Session = {
  access_token: string
  user: User
}

type Book = {
  book_id: number
  title: string
  authors: string
  average_rating: number
  image_url?: string | null
}



type Dashboard = {
  accounts: {
    total: number
    readers: number
    active: number
    administrators: number
  }
  library: {
    total: number
    favorites: number
    reading: number
    completed: number
  }
  ratings: {
    total: number
    average_rating: number | null
  }
  catalog_size: number
  model_count: number
  default_model: string
}

const TOKEN_KEY = 'bookai_session'



function Brand({ studio = false }: { studio?: boolean }) {
  return (
    <div className="brand">
      <BookOpen size={26} strokeWidth={1.6} />
      <span>BookAI</span>
      {studio && <small>Studio</small>}
    </div>
  )
}

function BookCover({ book }: { book: Book }) {
  const [failed, setFailed] = useState(false)

  return (
    <div className="book-cover">
      {book.image_url && !failed ? (
        <img
          src={book.image_url}
          alt={book.title}
          onError={() => setFailed(true)}
          referrerPolicy="no-referrer"
          loading="lazy"
        />
      ) : (
        <div className="cover-fallback">
          <BookOpen size={24} />
          <span>{book.title}</span>
        </div>
      )}
    </div>
  )
}

function AuthPage({
  onLogin,
}: {
  onLogin: (session: Session) => void
}) {
  const [register, setRegister] = useState(false)
  const [username, setUsername] = useState('')
  const [displayName, setDisplayName] = useState('')
  const [password, setPassword] = useState('')
  const [visible, setVisible] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [books, setBooks] = useState<Book[]>([])

  useEffect(() => {
    api<Book[] | { items: Book[] }>('/books/popular?limit=3')
      .then((data) => {
        setBooks(Array.isArray(data) ? data : data.items ?? [])
      })
      .catch(() => setBooks([]))
  }, [])

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    setBusy(true)
    setError('')
    setNotice('')

    try {
      if (register) {
        await api('/auth/register', {
          method: 'POST',
          body: JSON.stringify({
            username: username.trim(),
            display_name: displayName.trim(),
            password,
          }),
        })

        setRegister(false)
        setPassword('')
        setNotice('Hesabınız oluşturuldu. Giriş yapabilirsiniz.')
      } else {
        const session = await api<Session>('/auth/login', {
          method: 'POST',
          body: JSON.stringify({
            username: username.trim(),
            password,
          }),
        })

        onLogin(session)
      }
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        setError('Kullanıcı adı veya şifre hatalı.')
      } else {
        setError(
          err instanceof Error
            ? err.message
            : 'Bağlantı kurulamadı.',
        )
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="auth-layout">
      <section className="auth-panel">
        <header>
          <Brand />
        </header>

        <div className="auth-form-wrap">
          <p className="eyebrow">OKUMA YOLCULUĞUNUZ</p>

          <h1>
            {register
              ? 'Yeni bir başlangıç.'
              : 'Bir sonraki kitabınızı keşfedin.'}
          </h1>

          <p className="auth-description">
            {register
              ? 'Kendi kitaplığınızı oluşturmak için kayıt olun.'
              : 'Kişisel kitaplığınıza erişmek için giriş yapın.'}
          </p>

          <form onSubmit={submit} className="auth-form">
            {register && (
              <label>
                Adınız
                <input
                  value={displayName}
                  onChange={(event) =>
                    setDisplayName(event.target.value)
                  }
                  autoComplete="name"
                  minLength={2}
                  maxLength={80}
                  required
                />
              </label>
            )}

            <label>
              Kullanıcı adı
              <input
                value={username}
                onChange={(event) =>
                  setUsername(event.target.value)
                }
                autoComplete="username"
                required
                maxLength={register ? 32 : 128}
                placeholder="Kullanıcı adınız"
              />
            </label>

            <label>
              Şifre
              <div className="password-field">
                <input
                  type={visible ? 'text' : 'password'}
                  value={password}
                  onChange={(event) =>
                    setPassword(event.target.value)
                  }
                  autoComplete={
                    register
                      ? 'new-password'
                      : 'current-password'
                  }
                  minLength={register ? 12 : 1}
                  maxLength={128}
                  required
                  placeholder="Şifreniz"
                />

                <button
                  type="button"
                  className="password-toggle"
                  onClick={() => setVisible(!visible)}
                  aria-label={
                    visible ? 'Şifreyi gizle' : 'Şifreyi göster'
                  }
                >
                  {visible ? <EyeOff size={18} /> : <Eye size={18} />}
                </button>
              </div>
            </label>

            {register && (
              <p className="hint">
                Şifreniz en az 12 karakter olmalıdır.
              </p>
            )}

            {error && (
              <div className="error-message" role="alert">
                {error}
              </div>
            )}

            {notice && (
              <div className="success-message" role="status">
                {notice}
              </div>
            )}

            <button
              className="primary-button"
              disabled={busy}
              type="submit"
            >
              {busy
                ? 'Lütfen bekleyin...'
                : register
                  ? 'Hesap oluştur'
                  : 'Giriş yap'}

              <ArrowRight size={18} />
            </button>
          </form>

          <div className="auth-switch">
            {register
              ? 'Zaten hesabınız var mı?'
              : 'Henüz hesabınız yok mu?'}

            <button
              type="button"
              disabled={busy}
              onClick={() => {
                setRegister(!register)
                setPassword('')
                setError('')
                setNotice('')
              }}
            >
              {register ? 'Giriş yap' : 'Kayıt olun'}
            </button>
          </div>
        </div>

        <footer className="auth-footer">
          © 2026 BookAI
        </footer>
      </section>

      <aside className="auth-visual">
        <div className="visual-content">
          <div className="visual-label">
            KİŞİSEL KİTAPLIĞINIZ
          </div>

          <h2>
            Her kitap,
            <br />
            başka bir dünya.
          </h2>

          <div className="visual-books">
            {books.map((book) => (
              <BookCover key={book.book_id} book={book} />
            ))}
          </div>

          <div className="visual-footer">
            <span>10.000 kitap</span>
            <span>6 öneri modeli</span>
          </div>
        </div>
      </aside>
    </main>
  )
}



function AdminHome({
  session,
  onLogout,
  onExpired,
}: {
  session: Session
  onLogout: () => void
  onExpired: () => void
}) {
  const [data, setData] = useState<Dashboard | null>(null)
  const [error, setError] = useState('')

  useEffect(() => {
    let active = true

    api<Dashboard>(
      '/admin/dashboard',
      {},
      session.access_token,
    )
      .then((result) => {
        if (active) setData(result)
      })
      .catch((err) => {
        if (!active) return

        if (err instanceof ApiError && err.status === 401) {
          onExpired()
        } else {
          setError('Yönetim verileri yüklenemedi.')
        }
      })

    return () => {
      active = false
    }
  }, [session.access_token, onExpired])

  const format = (value: number) =>
    value.toLocaleString('tr-TR')

  return (
    <main className="admin-layout">
      <aside className="admin-sidebar">
        <Brand studio />

        <nav>
          <div className="admin-current">Genel bakış</div>
        </nav>

        <div className="admin-account">
          <strong>{session.user.display_name}</strong>
          <span>Yönetici</span>

          <button className="logout-button" onClick={onLogout}>
            <LogOut size={17} />
            Oturumu kapat
          </button>
        </div>
      </aside>

      <section className="admin-main">
        <header className="admin-heading">
          <h1>Sistem genel bakış</h1>
          <p>Uygulama hesapları, katalog ve öneri sistemi.</p>
        </header>

        {error && <div className="error-message">{error}</div>}

        {!data && !error && <p>Veriler yükleniyor...</p>}

        {data && (
          <>
            <div className="metric-grid">
              {[
                ['Uygulama hesapları', data.accounts.total],
                ['Aktif hesaplar', data.accounts.active],
                ['Kitap kataloğu', data.catalog_size],
                ['Öneri modelleri', data.model_count],
              ].map(([name, value]) => (
                <article className="metric-card" key={name}>
                  <span>{name}</span>
                  <strong>{format(Number(value))}</strong>
                </article>
              ))}
            </div>

            <div className="admin-detail-grid">
              <article className="admin-card">
                <h2>Okuyucu etkileşimleri</h2>
                <dl>
                  <div>
                    <dt>Kitaplık kayıtları</dt>
                    <dd>{format(data.library.total)}</dd>
                  </div>
                  <div>
                    <dt>Favoriler</dt>
                    <dd>{format(data.library.favorites)}</dd>
                  </div>
                  <div>
                    <dt>Okunmakta olan kitaplar</dt>
                    <dd>{format(data.library.reading)}</dd>
                  </div>
                  <div>
                    <dt>Tamamlanan kitaplar</dt>
                    <dd>{format(data.library.completed)}</dd>
                  </div>
                  <div>
                    <dt>Verilen puanlar</dt>
                    <dd>{format(data.ratings.total)}</dd>
                  </div>
                </dl>
              </article>

              <article className="admin-card">
                <h2>Model yapılandırması</h2>
                <p>Varsayılan öneri modeli</p>
                <strong className="model-name">
                  {data.default_model.replaceAll('_', ' ')}
                </strong>
              </article>
            </div>
          </>
        )}
      </section>
    </main>
  )
}

function Application() {
  const [session, setSession] = useState<Session | null>(null)
  const [loading, setLoading] = useState(
  () => Boolean(sessionStorage.getItem(TOKEN_KEY))
)
  const [logoutError, setLogoutError] = useState('')

  const clearSession = useCallback(() => {
    sessionStorage.removeItem(TOKEN_KEY)
    setSession(null)
  }, [])

  useEffect(() => {
    let active = true

    const token = sessionStorage.getItem(TOKEN_KEY)

   if (!token) {
  return
}

    api<User>('/auth/me', {}, token)
      .then((user) => {
        if (active) {
          setSession({
            access_token: token,
            user,
          })
        }
      })
      .catch(() => {
        if (active) clearSession()
      })
      .finally(() => {
        if (active) setLoading(false)
      })

    return () => {
      active = false
    }
  }, [clearSession])

  function login(value: Session) {
    sessionStorage.setItem(TOKEN_KEY, value.access_token)
    setLogoutError('')
    setSession(value)
  }

  async function logout() {
    if (!session) return

    try {
      await api(
        '/auth/logout',
        { method: 'POST' },
        session.access_token,
      )

      clearSession()
      setLogoutError('')
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        clearSession()
      } else {
        setLogoutError(
          'Oturum kapatılamadı. Bağlantıyı kontrol edip tekrar deneyin.',
        )
      }
    }
  }

  if (loading) {
    return (
      <div className="loading-screen">
        <Brand />
        <p>Yükleniyor...</p>
      </div>
    )
  }

  const destination = session
    ? session.user.role === 'ADMIN'
      ? '/admin'
      : '/discover'
    : '/login'

  return (
    <>
      {logoutError && (
        <div className="global-error" role="alert">
          {logoutError}
        </div>
      )}

      <Routes>
        <Route
          path="/login"
          element={
            session
              ? <Navigate to={destination} replace />
              : <AuthPage onLogin={login} />
          }
        />

        <Route
          path="/discover/*"
          element={
            session?.user.role === 'USER'
              ? (
                <ReaderApp
                  session={session}
                  onLogout={logout}
                  onExpired={clearSession}
                />
              )
              : <Navigate to={destination} replace />
          }
        />

        <Route
          path="/admin"
          element={
            session?.user.role === 'ADMIN'
              ? (
                <AdminHome
                  session={session}
                  onLogout={logout}
                  onExpired={clearSession}
                />
              )
              : <Navigate to={destination} replace />
          }
        />

        <Route
          path="*"
          element={<Navigate to={destination} replace />}
        />
      </Routes>
    </>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <Application />
    </BrowserRouter>
  )
}