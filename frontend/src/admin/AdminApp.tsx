import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  Routes,
  Route,
  NavLink,
  Navigate,
  Link,
  useSearchParams,
} from 'react-router-dom'
import {
  BookOpen,
  LayoutDashboard,
  Users,
  Settings,
  BarChart3,
  Activity,
  LogOut,
  Search,
  ChevronLeft,
  ChevronRight,
  Database,
  Check,
  FlaskConical,
} from 'lucide-react'
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,

} from 'recharts'

import { api, ApiError } from '../services/api'
import './admin.css'
import ResearchLab from './ResearchLab'

type AdminProps = {
  session: {
    access_token: string
    user: {
      display_name: string
    }
  }
  onLogout: () => void
  onExpired: () => void
}

type PageProps = {
  token: string
  onExpired: () => void
}

type Dashboard = {
  accounts: {
    total: number
    readers: number
    administrators: number
    active: number
    inactive: number
  }
  library: {
    total: number
    favorites: number
    want_to_read: number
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

type Account = {
  id: number
  username: string
  display_name: string
  role: 'ADMIN' | 'USER'
  is_active: boolean
  created_at: string
}

type AccountPage = {
  items: Account[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

type Model = {
  id: string
  name: string
  is_default: boolean
}

type ModelsResponse = {
  default_model: string
  model_count: number
  models: Model[]
}

type Cell = string | number | boolean | null

type Report = {
  filename: string
  available: boolean
  columns: string[]
  row_count?: number
  rows: Record<string, Cell>[]
  error?: string
}

type ReportsResponse = {
  source: string
  reports: Record<string, Report>
}

const MODEL_LABELS: Record<string, string> = {
  cosine_cf: 'Cosine CF',
  implicit_als: 'Implicit ALS',
  adaptive_hybrid: 'Adaptive Hybrid',
  weighted_hybrid: 'Weighted Hybrid',
  adaptive_weighted_balanced: 'Adaptive Balanced',
  adaptive_weighted_optimized: 'Adaptive Optimized',
}

const EXPERIMENT_LABELS: Record<string, string> = {
  final_comparison: 'Nihai model karşılaştırması',
  statistical_analysis: 'İstatistiksel analiz',
  user_groups: 'Kullanıcı grupları',
  hyperparameter_optimization: 'Hiperparametre optimizasyonu',
  verification_checks: 'Veri doğrulaması',
  service_regression: 'Servis regresyonu',
}

const PERFORMANCE_LABELS: Record<string, string> = {
  benchmark: 'Model performansı',
  resources: 'Kaynak kullanımı',
  groups: 'Kullanıcı grupları',
  evaluation_timing: 'Deney süreleri',
}

function format(value: number) {
  return value.toLocaleString('tr-TR')
}

function modelName(value: string) {
  return MODEL_LABELS[value] ?? value.replaceAll('_', ' ')
}

function useAdminData<T>(
  path: string,
  token: string,
  onExpired: () => void,
  revision = 0,
) {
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
  }, [path, token, key, onExpired])

  if (result?.key !== key) {
    return {
      loading: true,
      data: undefined,
      error: undefined,
    }
  }

  return {
    loading: false,
    data: result.data,
    error: result.error,
  }
}

function PageHeading({
  title,
  description,
}: {
  title: string
  description?: string
}) {
  return (
    <header className="s-page-heading">
      <h1>{title}</h1>
      {description && <p>{description}</p>}
    </header>
  )
}

function Feedback({
  loading,
  error,
}: {
  loading?: boolean
  error?: string
}) {
  if (loading) {
    return (
      <div className="s-feedback">
        Veriler yükleniyor...
      </div>
    )
  }

  if (error) {
    return (
      <div className="s-error" role="alert">
        {error}
      </div>
    )
  }

  return null
}

function Metric({
  label,
  value,
}: {
  label: string
  value: number | string
}) {
  return (
    <article className="s-metric">
      <span>{label}</span>
      <strong>
        {typeof value === 'number'
          ? format(value)
          : value}
      </strong>
    </article>
  )
}

function MetricChart({
  report,
  kind = 'accuracy',
}: {
  report?: Report
  kind?: 'accuracy' | 'coverage' | 'latency'
}) {
  if (!report?.available) {
    return (
      <div className="s-feedback">
        İlgili deney raporu bulunamadı.
      </div>
    )
  }

  const data = report.rows.map((row) => ({
    name: modelName(String(row.model)),
    precision:
      typeof row['precision@10'] === 'number'
        ? row['precision@10']
        : undefined,
    recall:
      typeof row['recall@10'] === 'number'
        ? row['recall@10']
        : undefined,
    ndcg:
      typeof row['ndcg@10'] === 'number'
        ? row['ndcg@10']
        : undefined,
    coverage:
      typeof row.catalog_coverage === 'number'
        ? row.catalog_coverage * 100
        : undefined,
    mean:
      typeof row.mean_latency_ms === 'number'
        ? row.mean_latency_ms
        : undefined,
    p95:
      typeof row.p95_latency_ms === 'number'
        ? row.p95_latency_ms
        : undefined,
  }))

  return (
    <div className="s-chart">
      <ResponsiveContainer width="100%" height={340}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{
            top: 10,
            right: 25,
            bottom: 10,
            left: 10,
          }}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            horizontal={false}
            stroke="#e5e9ef"
          />

          <XAxis type="number" />

          <YAxis
            type="category"
            dataKey="name"
            width={140}
            tick={{ fontSize: 11 }}
          />

          <Tooltip />

          <Legend />

          {kind === 'accuracy' && (
            <>
              <Bar
                dataKey="precision"
                name="Precision@10"
                fill="#54789d"
                barSize={12}
              />
              <Bar
                dataKey="recall"
                name="Recall@10"
                fill="#9bb6cc"
                barSize={12}
              />
              <Bar
                dataKey="ndcg"
                name="NDCG@10"
                fill="#294d70"
                barSize={12}
              />
            </>
          )}

          {kind === 'coverage' && (
            <Bar
              dataKey="coverage"
              name="Katalog kapsamı (%)"
              fill="#4d867b"
              barSize={21}
            />
          )}

          {kind === 'latency' && (
            <>
              <Bar
                dataKey="mean"
                name="Ortalama (ms)"
                fill="#54789d"
                barSize={17}
              />
              <Bar
                dataKey="p95"
                name="P95 (ms)"
                fill="#b3c8d9"
                barSize={17}
              />
            </>
          )}
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

function DashboardPage({
  token,
  onExpired,
}: PageProps) {
  const dashboard = useAdminData<Dashboard>(
    '/admin/dashboard',
    token,
    onExpired,
  )

  const experiments = useAdminData<ReportsResponse>(
    '/admin/experiments',
    token,
    onExpired,
  )

  const data = dashboard.data

  return (
    <>
      <PageHeading
        title="Sistem genel bakış"
        description="Uygulama hesapları, okuyucu etkileşimleri ve araştırma sonuçları."
      />

      <Feedback {...dashboard} />

      {data && (
        <>
          <div className="s-metric-grid">
            <Metric
              label="Uygulama hesapları"
              value={data.accounts.total}
            />

            <Metric
              label="Aktif hesaplar"
              value={data.accounts.active}
            />

            <Metric
              label="Kitap kataloğu"
              value={data.catalog_size}
            />

            <Metric
              label="Öneri modelleri"
              value={data.model_count}
            />
          </div>

          <div className="s-overview-grid">
            <article className="s-card">
              <div className="s-card-heading">
                <h2>Okuyucu etkileşimleri</h2>
                <Users size={19} />
              </div>

              <dl className="s-stat-list">
                <div>
                  <dt>Kitaplık kayıtları</dt>
                  <dd>{format(data.library.total)}</dd>
                </div>
                <div>
                  <dt>Favoriler</dt>
                  <dd>{format(data.library.favorites)}</dd>
                </div>
                <div>
                  <dt>Okunacak kitaplar</dt>
                  <dd>{format(data.library.want_to_read)}</dd>
                </div>
                <div>
                  <dt>Okunan kitaplar</dt>
                  <dd>{format(data.library.completed)}</dd>
                </div>
                <div>
                  <dt>Toplam puanlama</dt>
                  <dd>{format(data.ratings.total)}</dd>
                </div>
                <div>
                  <dt>Ortalama kullanıcı puanı</dt>
                  <dd>
                    {data.ratings.average_rating === null
                      ? '—'
                      : data.ratings.average_rating.toFixed(2)}
                  </dd>
                </div>
              </dl>
            </article>

            <article className="s-card">
              <div className="s-card-heading">
                <h2>Model yapılandırması</h2>
                <Settings size={19} />
              </div>

              <p className="s-muted">
                Varsayılan öneri modeli
              </p>

              <h3 className="s-model-title">
                {modelName(data.default_model)}
              </h3>

              <Link
                to="/admin/models"
                className="s-primary"
              >
                Modelleri yönet
              </Link>
            </article>
          </div>
        </>
      )}

      <article className="s-card">
        <div className="s-card-heading">
          <div>
            <h2>Öneri modellerinin deneysel başarısı</h2>
            <p className="s-muted">
              Goodbooks-10k nihai test sonuçları
            </p>
          </div>

          <Link
            to="/admin/experiments"
            className="s-link"
          >
            Tüm sonuçlar
          </Link>
        </div>

        <Feedback {...experiments} />

        {experiments.data && (
          <MetricChart
            report={
              experiments.data.reports.final_comparison
            }
          />
        )}
      </article>
    </>
  )
}

function UsersPage({
  token,
  onExpired,
}: PageProps) {
  const [params, setParams] = useSearchParams()
  const [revision, setRevision] = useState(0)
  const [busy, setBusy] = useState<number | null>(null)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const query = new URLSearchParams(params)
  query.set('page_size', '15')

  const accounts = useAdminData<AccountPage>(
    `/admin/users?${query.toString()}`,
    token,
    onExpired,
    revision,
  )

  function search(event: FormEvent<HTMLFormElement>) {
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

  async function changeStatus(account: Account) {
    if (account.role === 'ADMIN') return

    const next = !account.is_active

    if (!window.confirm(
      `${account.username} hesabı ${
        next ? 'etkinleştirilsin mi?' : 'pasifleştirilsin mi?'
      }`,
    )) {
      return
    }

    setBusy(account.id)
    setError('')
    setMessage('')

    try {
      await api(
        `/admin/users/${account.id}/status`,
        {
          method: 'PATCH',
          body: JSON.stringify({
            is_active: next,
          }),
        },
        token,
      )

      setMessage('Hesap durumu güncellendi.')
      setRevision((value) => value + 1)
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
            : 'Hesap güncellenemedi.',
        )
      }
    } finally {
      setBusy(null)
    }
  }

  function goToPage(page: number) {
    const next = new URLSearchParams(params)
    next.set('page', String(page))
    setParams(next)
  }

  return (
    <>
      <PageHeading
        title="Kullanıcı yönetimi"
        description="BookAI uygulamasına kayıtlı hesaplar."
      />

      <form
        className="s-filter"
        onSubmit={search}
        key={params.toString()}
      >
        <label>
          Kullanıcı ara
          <input
            name="q"
            defaultValue={params.get('q') ?? ''}
            placeholder="Kullanıcı adı veya ad..."
            maxLength={100}
          />
        </label>

        <label>
          Rol
          <select
            name="role"
            defaultValue={params.get('role') ?? ''}
          >
            <option value="">Tüm roller</option>
            <option value="USER">Okuyucu</option>
            <option value="ADMIN">Yönetici</option>
          </select>
        </label>

        <label>
          Durum
          <select
            name="active"
            defaultValue={params.get('active') ?? ''}
          >
            <option value="">Tümü</option>
            <option value="true">Aktif</option>
            <option value="false">Pasif</option>
          </select>
        </label>

        <button className="s-primary" type="submit">
          <Search size={16} />
          Ara
        </button>
      </form>

      {message && (
        <div className="s-success" role="status">
          {message}
        </div>
      )}

      <Feedback
        loading={accounts.loading}
        error={error || accounts.error}
      />

      {accounts.data && (
        <article className="s-card">
          <div className="s-card-heading">
            <h2>Hesaplar</h2>
            <span className="s-muted">
              {format(accounts.data.total)} kayıt
            </span>
          </div>

          <div className="s-table-scroll">
            <table className="s-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Kullanıcı</th>
                  <th>Rol</th>
                  <th>Durum</th>
                  <th>Kayıt tarihi</th>
                  <th>İşlem</th>
                </tr>
              </thead>

              <tbody>
                {accounts.data.items.map((account) => (
                  <tr key={account.id}>
                    <td>{account.id}</td>

                    <td>
                      <strong>{account.display_name}</strong>
                      <small>@{account.username}</small>
                    </td>

                    <td>
                      {account.role === 'ADMIN'
                        ? 'Yönetici'
                        : 'Okuyucu'}
                    </td>

                    <td>
                      <span className={
                        account.is_active
                          ? 's-status s-active'
                          : 's-status s-inactive'
                      }>
                        {account.is_active
                          ? 'Aktif'
                          : 'Pasif'}
                      </span>
                    </td>

                    <td>{account.created_at}</td>

                    <td>
                      {account.role === 'ADMIN' ? (
                        <span className="s-muted">
                          Korumalı hesap
                        </span>
                      ) : (
                        <button
                          className="s-secondary"
                          disabled={busy !== null}
                          onClick={() =>
                            void changeStatus(account)
                          }
                        >
                          {account.is_active
                            ? 'Pasifleştir'
                            : 'Etkinleştir'}
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {accounts.data.items.length === 0 && (
            <div className="s-feedback">
              Kullanıcı bulunamadı.
            </div>
          )}

          {accounts.data.total_pages > 1 && (
            <div className="s-pagination">
              <button
                disabled={accounts.data.page <= 1}
                onClick={() =>
                  goToPage(accounts.data!.page - 1)
                }
                aria-label="Önceki sayfa"
              >
                <ChevronLeft size={20} />
              </button>

              {accounts.data.page} / {accounts.data.total_pages}

              <button
                disabled={
                  accounts.data.page >=
                  accounts.data.total_pages
                }
                onClick={() =>
                  goToPage(accounts.data!.page + 1)
                }
                aria-label="Sonraki sayfa"
              >
                <ChevronRight size={20} />
              </button>
            </div>
          )}
        </article>
      )}
    </>
  )
}

function ModelsPage({
  token,
  onExpired,
}: PageProps) {
  const [revision, setRevision] = useState(0)
  const [busy, setBusy] = useState(false)
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')

  const models = useAdminData<ModelsResponse>(
    '/admin/models',
    token,
    onExpired,
    revision,
  )

  async function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    const form = new FormData(event.currentTarget)
    const model = form.get('model')

    if (typeof model !== 'string') return

    setBusy(true)
    setMessage('')
    setError('')

    try {
      await api(
        '/admin/settings/default-model',
        {
          method: 'PUT',
          body: JSON.stringify({ model }),
        },
        token,
      )

      setMessage('Varsayılan model kaydedildi.')
      setRevision((value) => value + 1)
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
            : 'Model kaydedilemedi.',
        )
      }
    } finally {
      setBusy(false)
    }
  }

  return (
    <>
      <PageHeading
        title="Model yönetimi"
        description="Okuyucu önerilerinde kullanılacak varsayılan algoritmayı seçin."
      />

      {message && (
        <div className="s-success" role="status">
          {message}
        </div>
      )}

      <Feedback
        loading={models.loading}
        error={error || models.error}
      />

      {models.data && (
        <form
          onSubmit={save}
          key={models.data.default_model}
        >
          <div className="s-model-grid">
            {models.data.models.map((model) => (
              <label
                key={model.id}
                className="s-model-option"
              >
                <div className="s-model-option-top">
                  <Database size={23} />

                  <input
                    type="radio"
                    name="model"
                    value={model.id}
                    defaultChecked={model.is_default}
                  />
                </div>

                <h3>{model.name}</h3>

                <code>{model.id}</code>

                {model.is_default && (
                  <span className="s-status s-active">
                    <Check size={13} />
                    Varsayılan model
                  </span>
                )}
              </label>
            ))}
          </div>

          <div className="s-save-row">
            <button
              type="submit"
              className="s-primary"
              disabled={busy}
            >
              {busy ? 'Kaydediliyor...' : 'Modeli kaydet'}
            </button>

            <p className="s-muted">
              Bu ayar akademik deney raporlarını değiştirmez.
            </p>
          </div>
        </form>
      )}
    </>
  )
}

function formatCell(value: Cell | undefined) {
  if (value === null || value === undefined) return '—'

  if (typeof value === 'number') {
    if (Number.isInteger(value)) return format(value)

    if (
      Math.abs(value) > 0 &&
      Math.abs(value) < 0.0001
    ) {
      return value.toExponential(3)
    }

    return value.toFixed(6).replace(/0+$/, '').replace(/\.$/, '')
  }

  if (typeof value === 'boolean') {
    return value ? 'Evet' : 'Hayır'
  }

  return value
}

function ReportTable({
  report,
}: {
  report: Report
}) {
  if (!report.available) {
    return (
      <div className="s-feedback">
        Rapor bulunamadı veya okunamadı.
      </div>
    )
  }

  return (
    <>
      <div className="s-report-info">
        <span>{report.filename}</span>
        <span>{report.row_count ?? report.rows.length} kayıt</span>
      </div>

      <div className="s-table-scroll">
        <table className="s-table s-report-table">
          <thead>
            <tr>
              {report.columns.map((column) => (
                <th key={column}>{column}</th>
              ))}
            </tr>
          </thead>

          <tbody>
            {report.rows.map((row, index) => (
              <tr key={index}>
                {report.columns.map((column) => (
                  <td key={column}>
                    {formatCell(row[column])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function ReportsPage({
  token,
  onExpired,
  performance = false,
}: PageProps & {
  performance?: boolean
}) {
  const labels = performance
    ? PERFORMANCE_LABELS
    : EXPERIMENT_LABELS

  const [selected, setSelected] = useState(
    performance ? 'benchmark' : 'final_comparison',
  )

  const resource = useAdminData<ReportsResponse>(
    performance
      ? '/admin/performance'
      : '/admin/experiments',
    token,
    onExpired,
  )

  const report = resource.data?.reports[selected]

  return (
    <>
      <PageHeading
        title={
          performance
            ? 'Performans analizi'
            : 'Akademik deney sonuçları'
        }
        description={
          performance
            ? 'Kaydedilmiş performans, gecikme ve kaynak ölçümleri.'
            : 'Goodbooks-10k üzerinde yürütülen araştırma deneyleri.'
        }
      />

      <div className="s-report-tabs">
        {Object.entries(labels).map(([key, label]) => (
          <button
            key={key}
            className={selected === key ? 'selected' : ''}
            onClick={() => setSelected(key)}
          >
            {label}
          </button>
        ))}
      </div>

      <Feedback {...resource} />

      {report && selected === 'final_comparison' && (
        <div className="s-chart-grid">
          <article className="s-card">
            <h2>Öneri doğruluğu</h2>
            <MetricChart report={report} />
          </article>

          <article className="s-card">
            <h2>Katalog kapsamı (%)</h2>
            <MetricChart
              report={report}
              kind="coverage"
            />
          </article>
        </div>
      )}

      {report && selected === 'benchmark' && (
        <article className="s-card">
          <h2>Model gecikmeleri</h2>

          <MetricChart
            report={report}
            kind="latency"
          />
        </article>
      )}

      {report && (
        <article className="s-card">
          <div className="s-card-heading">
            <h2>{labels[selected]}</h2>
          </div>

          <ReportTable report={report} />
        </article>
      )}
    </>
  )
}

export default function AdminApp({
  session,
  onLogout,
  onExpired,
}: AdminProps) {
  const props = {
    token: session.access_token,
    onExpired,
  }

  return (
    <div className="s-shell">
      <aside className="s-sidebar">
        <Link to="/admin" className="s-brand">
          <BookOpen size={26} strokeWidth={1.6} />
          <span>BookAI</span>
          <small>Studio</small>
        </Link>

        <p className="s-nav-label">YÖNETİM</p>

        <nav className="s-navigation">
          <NavLink to="/admin" end>
            <LayoutDashboard size={19} />
            Genel bakış
          </NavLink>

          <NavLink to="/admin/users">
            <Users size={19} />
            Kullanıcılar
          </NavLink>

          <NavLink to="/admin/models">
            <Settings size={19} />
            Model yönetimi
          </NavLink>

          <div className="s-nav-label">ARAŞTIRMA</div>

          <NavLink to="/admin/experiments">
            <BarChart3 size={19} />
            Deney sonuçları
          </NavLink>

          <NavLink to="/admin/performance">
            <Activity size={19} />
            Performans
          </NavLink>
<NavLink to="/admin/research">
  <FlaskConical size={19} />
  Model laboratuvarı
</NavLink>
        </nav>

        <div className="s-account">
          <div className="s-avatar">
            {session.user.display_name
              .charAt(0)
              .toUpperCase()}
          </div>

          <div>
            <strong>{session.user.display_name}</strong>
            <small>Yönetici</small>
          </div>

          <button
            onClick={onLogout}
            aria-label="Oturumu kapat"
            title="Oturumu kapat"
          >
            <LogOut size={19} />
          </button>
        </div>
      </aside>

      <div className="s-workspace">
        <header className="s-topbar">
          <span>BookAI Studio</span>
          <span>Yönetim paneli</span>
        </header>

        <main className="s-main">
          <Routes>
            <Route
              index
              element={<DashboardPage {...props} />}
            />

            <Route
              path="users"
              element={<UsersPage {...props} />}
            />

            <Route
              path="models"
              element={<ModelsPage {...props} />}
            />

            <Route
              path="experiments"
              element={
                <ReportsPage
                  key="experiments"
                  {...props}
                />
              }
            />

            <Route
              path="performance"
              element={
                <ReportsPage
                  key="performance"
                  {...props}
                  performance
                />
              }
            />
<Route
  path="research"
  element={<ResearchLab {...props} />}
/>
            <Route
              path="*"
              element={<Navigate to="/admin" replace />}
            />
          </Routes>
        </main>
      </div>
    </div>
  )
}