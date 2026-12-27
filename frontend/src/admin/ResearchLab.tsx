import { useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import {
  BookOpen,
  FlaskConical,
  ChevronLeft,
  ChevronRight,
} from 'lucide-react'

import { api, ApiError } from '../services/api'
import './research.css'

type Props = {
  token: string
  onExpired: () => void
}

type ResearchSummary = {
  dataset: string
  research_users: number
  books: number
  training_interactions: number
  model_count: number
  latent_factors: number
  user_id_min: number
  user_id_max: number
  groups: Record<string, number>
}

type Profile = {
  user_id: number
  known_user: boolean
  interaction_count: number
  positive_ratings: number
  average_rating: number | null
  group: string
}

type Book = {
  book_id: number
  title: string
  authors: string
  average_rating: number
  image_url?: string | null
  goodreads_url?: string
}

type HistoryEntry = {
  book_id: number
  rating: number
  book: Book | null
}

type History = {
  items: HistoryEntry[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

type ResearchUser = {
  profile: Profile
  history: History
}

type Recommendation = {
  rank: number
  book_id: number
  book: Book | null
}

type ModelResult = {
  requested_model: string
  effective_model: string
  model_name: string
  interaction_count: number
  cf_weight: number | null
  als_weight: number | null
  latency_ms: number
  book_ids: number[]
  books: Recommendation[]
}

type Overlap = {
  model_a: string
  model_b: string
  common_books: number
  union_books: number
  jaccard_similarity: number
}

type Comparison = {
  profile: Profile
  limit: number
  models: ModelResult[]
  unique_recommended_books: number
  overlap: Overlap[]
  timing_scope: string
  data_scope: string
}

const MODEL_LABELS: Record<string, string> = {
  cosine_cf: 'Cosine CF',
  implicit_als: 'Implicit ALS',
  adaptive_hybrid: 'Adaptive Hybrid',
  weighted_hybrid: 'Weighted Hybrid',
  adaptive_weighted_balanced: 'Adaptive Balanced',
  adaptive_weighted_optimized: 'Adaptive Optimized',
}

function modelName(value: string) {
  return MODEL_LABELS[value] ?? value
}

function format(value: number) {
  return value.toLocaleString('tr-TR')
}

function numberOrDash(value: number | null) {
  return value === null
    ? '—'
    : value.toFixed(2)
}

function errorMessage(error: unknown) {
  return error instanceof Error
    ? error.message
    : 'İşlem gerçekleştirilemedi.'
}

function BookThumbnail({
  book,
}: {
  book: Book | null
}) {
  const [failed, setFailed] = useState(false)

  return (
    <div className="l-thumbnail">
      {book?.image_url && !failed ? (
        <img
          src={book.image_url}
          alt={book.title}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setFailed(true)}
        />
      ) : (
        <BookOpen size={18} />
      )}
    </div>
  )
}

function Metric({
  label,
  value,
}: {
  label: string
  value: number | string
}) {
  return (
    <article className="l-metric">
      <span>{label}</span>
      <strong>
        {typeof value === 'number'
          ? format(value)
          : value}
      </strong>
    </article>
  )
}

function BookLabel({
  book,
  id,
}: {
  book: Book | null
  id: number
}) {
  const title = book?.title ?? `Kitap #${id}`

  return (
    <div className="l-book-label">
      <BookThumbnail book={book} />

      <div>
        {book?.goodreads_url ? (
          <a
            href={book.goodreads_url}
            target="_blank"
            rel="noopener noreferrer"
          >
            {title}
          </a>
        ) : (
          <strong>{title}</strong>
        )}

        <small>{book?.authors ?? '—'}</small>
      </div>
    </div>
  )
}

function ModelWeights({
  models,
}: {
  models: ModelResult[]
}) {
  return (
    <article className="s-card">
      <div className="s-card-heading">
        <h2>Algoritma karşılaştırması</h2>
      </div>

      <div className="s-table-scroll">
        <table className="s-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>CF ağırlığı</th>
              <th>ALS ağırlığı</th>
              <th>Ağırlık dağılımı</th>
              <th>Öneri sayısı</th>
              <th>Gecikme (ms)</th>
            </tr>
          </thead>

          <tbody>
            {models.map((model) => (
              <tr key={model.requested_model}>
                <td>
                  <strong>
                    {modelName(model.requested_model)}
                  </strong>

                  {model.effective_model === 'popularity' && (
                    <small>Popülerlik tabanlı</small>
                  )}
                </td>

                <td>
                  {numberOrDash(model.cf_weight)}
                </td>

                <td>
                  {numberOrDash(model.als_weight)}
                </td>

                <td>
                  {model.cf_weight === null ? (
                    '—'
                  ) : (
                    <div className="l-weight-bar">
                      <div
                        className="l-cf-weight"
                        style={{
                          width: `${model.cf_weight * 100}%`,
                        }}
                      />

                      <div
                        className="l-als-weight"
                        style={{
                          width: `${
                            (model.als_weight ?? 0) * 100
                          }%`,
                        }}
                      />
                    </div>
                  )}
                </td>

                <td>{model.book_ids.length}</td>
                <td>{model.latency_ms.toFixed(3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="l-legend">
        <span>
          <i className="l-cf-weight" />
          Collaborative Filtering
        </span>
        <span>
          <i className="l-als-weight" />
          Implicit ALS
        </span>
      </div>

      <p className="l-note">
        Gecikmeler anlık algoritma hesaplama süreleridir.
        Kontrollü performans benchmark sonuçları değildir.
      </p>
    </article>
  )
}

function RecommendationTable({
  data,
}: {
  data: Comparison
}) {
  const rowCount = Math.max(
    ...data.models.map((model) => model.books.length),
    0,
  )

  return (
    <article className="s-card">
      <div className="s-card-heading">
        <div>
          <h2>Top-{data.limit} kitap önerileri</h2>

          <p className="s-muted">
            {data.unique_recommended_books} farklı kitap
          </p>
        </div>
      </div>

      <div className="s-table-scroll">
        <table className="s-table l-recommendations">
          <thead>
            <tr>
              <th>Sıra</th>

              {data.models.map((model) => (
                <th key={model.requested_model}>
                  {modelName(model.requested_model)}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {Array.from(
              { length: rowCount },
              (_, index) => (
                <tr key={index}>
                  <td className="l-rank">
                    {index + 1}
                  </td>

                  {data.models.map((model) => {
                    const book = model.books[index]

                    return (
                      <td
                        key={model.requested_model}
                      >
                        {book ? (
                          <BookLabel
                            id={book.book_id}
                            book={book.book}
                          />
                        ) : (
                          '—'
                        )}
                      </td>
                    )
                  })}
                </tr>
              ),
            )}
          </tbody>
        </table>
      </div>
    </article>
  )
}

function SimilarityMatrix({
  data,
}: {
  data: Comparison
}) {
  function findOverlap(
    a: ModelResult,
    b: ModelResult,
  ) {
    if (a.requested_model === b.requested_model) {
      return {
        similarity: a.book_ids.length > 0 ? 1 : 0,
        common: a.book_ids.length,
      }
    }

    const pair = data.overlap.find((item) =>
      (
        item.model_a === a.requested_model &&
        item.model_b === b.requested_model
      ) ||
      (
        item.model_b === a.requested_model &&
        item.model_a === b.requested_model
      ),
    )

    return {
      similarity: pair?.jaccard_similarity ?? 0,
      common: pair?.common_books ?? 0,
    }
  }

  return (
    <article className="s-card">
      <div className="s-card-heading">
        <div>
          <h2>Jaccard benzerlik matrisi</h2>

          <p className="s-muted">
            Öneri listelerindeki ortak kitapların karşılaştırılması
          </p>
        </div>
      </div>

      <div className="s-table-scroll">
        <table className="s-table l-matrix">
          <thead>
            <tr>
              <th>Model</th>

              {data.models.map((model) => (
                <th key={model.requested_model}>
                  {modelName(model.requested_model)}
                </th>
              ))}
            </tr>
          </thead>

          <tbody>
            {data.models.map((a) => (
              <tr key={a.requested_model}>
                <th>
                  {modelName(a.requested_model)}
                </th>

                {data.models.map((b) => {
                  const cell = findOverlap(a, b)

                  return (
                    <td
                      key={b.requested_model}
                      style={{
                        backgroundColor:
                          `rgba(49, 91, 131, ${
                            0.05 + cell.similarity * 0.85
                          })`,
                        color:
                          cell.similarity >= 0.65
                            ? '#ffffff'
                            : '#233247',
                      }}
                      title={`${cell.common} ortak kitap`}
                    >
                      <strong>
                        {cell.similarity.toFixed(2)}
                      </strong>

                      <small>
                        {cell.common} ortak
                      </small>
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="l-scale">
        <span>0 · Benzerlik yok</span>
        <div />
        <span>1 · Aynı kitap kümesi</span>
      </div>

      <p className="l-note">
        Jaccard benzerliği, ortak kitap sayısının birleşimdeki
        farklı kitap sayısına oranıdır. Sıralama konumlarını
        ve öneri doğruluğunu ölçmez.
      </p>
    </article>
  )
}

export default function ResearchLab({
  token,
  onExpired,
}: Props) {
  const [summary, setSummary] =
    useState<ResearchSummary | null>(null)

  const [summaryError, setSummaryError] = useState('')

  const [userId, setUserId] = useState('1')
  const [limit, setLimit] = useState('10')

  const [user, setUser] =
    useState<ResearchUser | null>(null)

  const [comparison, setComparison] =
    useState<Comparison | null>(null)

  const [busy, setBusy] = useState(false)
  const [historyBusy, setHistoryBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const controller = new AbortController()

    api<ResearchSummary>(
      '/admin/research/summary',
      { signal: controller.signal },
      token,
    )
      .then((result) => {
        if (!controller.signal.aborted) {
          setSummary(result)
        }
      })
      .catch((err) => {
        if (controller.signal.aborted) return

        if (
          err instanceof ApiError &&
          err.status === 401
        ) {
          onExpired()
        } else {
          setSummaryError(errorMessage(err))
        }
      })

    return () => controller.abort()
  }, [token, onExpired])

  async function run(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()

    setBusy(true)
    setError('')
    setUser(null)
    setComparison(null)

    try {
      const [profile, results] = await Promise.all([
        api<ResearchUser>(
          `/admin/research/users/${Number(userId)}?page_size=10`,
          {},
          token,
        ),

        api<Comparison>(
          `/admin/research/users/${Number(userId)}/compare?limit=${Number(limit)}`,
          {},
          token,
        ),
      ])

      setUser(profile)
      setComparison(results)

    } catch (err) {
      if (
        err instanceof ApiError &&
        err.status === 401
      ) {
        onExpired()
      } else {
        setError(errorMessage(err))
      }
    } finally {
      setBusy(false)
    }
  }

  async function changeHistoryPage(page: number) {
    if (!user) return

    setHistoryBusy(true)
    setError('')

    try {
      const data = await api<ResearchUser>(
        `/admin/research/users/${user.profile.user_id}?page=${page}&page_size=10`,
        {},
        token,
      )

      setUser(data)

    } catch (err) {
      if (
        err instanceof ApiError &&
        err.status === 401
      ) {
        onExpired()
      } else {
        setError(errorMessage(err))
      }
    } finally {
      setHistoryBusy(false)
    }
  }

  return (
    <>
      <header className="s-page-heading">
        <h1>Model Laboratuvarı</h1>
        <p>
          Araştırma kullanıcıları üzerinden öneri
          algoritmalarını karşılaştırın.
        </p>
      </header>

      {summaryError && (
        <div className="s-error" role="alert">
          {summaryError}
        </div>
      )}

      {!summary && !summaryError && (
        <div className="s-feedback">
          Araştırma motoru yükleniyor...
        </div>
      )}

      {summary && (
        <div className="l-metric-grid">
          <Metric
            label="Araştırma kullanıcıları"
            value={summary.research_users}
          />

          <Metric
            label="Araştırma kataloğu"
            value={summary.books}
          />

          <Metric
            label="Eğitim etkileşimleri"
            value={summary.training_interactions}
          />

          <Metric
            label="Gizli faktörler"
            value={summary.latent_factors}
          />
        </div>
      )}

      <article className="s-card">
        <div className="s-card-heading">
          <h2>Araştırma profili seç</h2>
        </div>

        <form onSubmit={run} className="l-form">
          <label>
            Araştırma kullanıcı ID
            <input
              type="number"
              min={summary?.user_id_min ?? 1}
              max={summary?.user_id_max}
              step={1}
              value={userId}
              required
              onChange={(event) =>
                setUserId(event.target.value)
              }
            />
          </label>

          <label>
            Öneri sayısı
            <select
              value={limit}
              onChange={(event) =>
                setLimit(event.target.value)
              }
            >
              <option value="5">Top-5</option>
              <option value="10">Top-10</option>
              <option value="20">Top-20</option>
              <option value="50">Top-50</option>
            </select>
          </label>

          <button
            className="s-primary"
            type="submit"
            disabled={
              busy || historyBusy || !summary
            }
          >
            <FlaskConical size={18} />
            {busy
              ? 'Karşılaştırılıyor...'
              : 'Modelleri karşılaştır'}
          </button>
        </form>

        <p className="l-note">
          Araştırma kullanıcıları Goodbooks-10k eğitim
          veri setine aittir; uygulama hesaplarından
          bağımsızdır.
        </p>
      </article>

      {error && (
        <div className="s-error" role="alert">{error}</div>
      )}

      {busy && (
        <div className="s-feedback">
          Altı öneri modeli çalıştırılıyor...
        </div>
      )}

      {user && comparison && (
        <>
          <h2 className="l-section-title">
            Araştırma kullanıcısı #{user.profile.user_id}
          </h2>

          <div className="l-metric-grid">
            <Metric
              label="Eğitim etkileşimleri"
              value={user.profile.interaction_count}
            />

            <Metric
              label="Olumlu puanlar (4–5)"
              value={user.profile.positive_ratings}
            />

            <Metric
              label="Ortalama puan"
              value={numberOrDash(
                user.profile.average_rating,
              )}
            />

            <Metric
              label="Etkileşim grubu"
              value={user.profile.group}
            />
          </div>

          <ModelWeights models={comparison.models} />

          <RecommendationTable data={comparison} />

          <SimilarityMatrix data={comparison} />

          <article className="s-card">
            <div className="s-card-heading">
              <h2>Eğitim geçmişi</h2>
              <span className="s-muted">
                {format(user.history.total)} kitap
              </span>
            </div>

            <div className="s-table-scroll">
              <table className="s-table">
                <thead>
                  <tr>
                    <th>Kitap ID</th>
                    <th>Kitap</th>
                    <th>Kullanıcı puanı</th>
                  </tr>
                </thead>

                <tbody>
                  {user.history.items.map((entry) => (
                    <tr key={entry.book_id}>
                      <td>{entry.book_id}</td>
                      <td>
                        <BookLabel
                          id={entry.book_id}
                          book={entry.book}
                        />
                      </td>
                      <td>{entry.rating.toFixed(1)} / 5</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {user.history.total_pages > 1 && (
              <div className="s-pagination">
                <button
                  disabled={
                    historyBusy ||
                    user.history.page <= 1
                  }
                  onClick={() =>
                    void changeHistoryPage(
                      user.history.page - 1,
                    )
                  }
                  aria-label="Önceki sayfa"
                >
                  <ChevronLeft size={20} />
                </button>

                {user.history.page} / {user.history.total_pages}

                <button
                  disabled={
                    historyBusy ||
                    user.history.page >=
                    user.history.total_pages
                  }
                  onClick={() =>
                    void changeHistoryPage(
                      user.history.page + 1,
                    )
                  }
                  aria-label="Sonraki sayfa"
                >
                  <ChevronRight size={20} />
                </button>
              </div>
            )}
          </article>
        </>
      )}
    </>
  )
}