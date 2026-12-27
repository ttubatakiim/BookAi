import { test, expect } from '@playwright/test'
import type { Page } from '@playwright/test'

const PASSWORD = 'BookAI-E2E-Only-2026!'

async function login(
  page: Page,
  username: string,
  password = PASSWORD,
) {
  await page.goto('/login')

  await page
    .locator('input[autocomplete="username"]')
    .fill(username)

  await page
    .locator('input[autocomplete="current-password"]')
    .fill(password)

  await page
    .getByRole('button', {
      name: 'Giriş yap',
      exact: true,
    })
    .click()
}

test('invalid credentials are rejected', async ({ page }) => {
  await login(
    page,
    'e2ereader',
    'IncorrectPassword123!',
  )

  await expect(
    page.getByRole('alert'),
  ).toContainText(
    'Kullanıcı adı veya şifre hatalı.',
  )

  await expect(page).toHaveURL(/\/login$/)
})

test('administrator authentication and role routing', async ({
  page,
}) => {
  await login(page, 'e2eadmin')

  await expect(page).toHaveURL(/\/admin$/)

  await expect(
    page.getByRole('heading', {
      name: 'Sistem genel bakış',
    }),
  ).toBeVisible()

  await page.reload()

  await expect(page).toHaveURL(/\/admin$/)

  await page.goto('/discover')

  await expect(page).toHaveURL(/\/admin$/)

  await page
    .getByRole('button', {
      name: 'Oturumu kapat',
      exact: true,
    })
    .click()

  await expect(page).toHaveURL(/\/login$/)
})

test('reader registration and authentication', async ({
  page,
}) => {
  const username = `e2enew${Date.now()}`

  await page.goto('/login')

  await page
    .getByRole('button', {
      name: 'Kayıt olun',
      exact: true,
    })
    .click()

  await page
    .locator('input[autocomplete="name"]')
    .fill('New E2E Reader')

  await page
    .locator('input[autocomplete="username"]')
    .fill(username)

  await page
    .locator('input[autocomplete="new-password"]')
    .fill(PASSWORD)

  await page
    .getByRole('button', {
      name: 'Hesap oluştur',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('status'),
  ).toContainText('Hesabınız oluşturuldu')

  await login(page, username)

  await expect(page).toHaveURL(/\/discover$/)

  await page.goto('/admin')

  await expect(page).toHaveURL(/\/discover$/)
})

test('catalog search filtering and book details', async ({
  page,
}) => {
  await login(page, 'e2ereader')

  await page
    .getByRole('link', {
      name: 'Katalog',
      exact: true,
    })
    .click()

  await page
    .getByLabel('Kitap veya yazar')
    .fill('Harry Potter')

  await page
    .getByLabel('Minimum puan')
    .selectOption('4')

  await page
    .getByRole('button', {
      name: 'Filtrele',
      exact: true,
    })
    .click()

  await expect(page).toHaveURL(/q=Harry\+Potter/)

  const firstBook = page
    .locator('.r-book-card')
    .first()

  await expect(firstBook).toBeVisible()

  await firstBook.click()

  await expect(page).toHaveURL(
    /\/discover\/books\/\d+$/,
  )

  await expect(
    page.getByRole('heading', {
      name: 'Bu kitabı puanlayın',
    }),
  ).toBeVisible()
})

test('library favorites ratings and personalized recommendations', async ({
  page,
}) => {
  await login(page, 'e2ereader')

  await expect(
    page.getByRole('heading', {
      name: 'Popüler kitaplar',
      exact: true,
    }),
  ).toBeVisible({ timeout: 60000 })

  const book = page
    .locator('.r-book-card')
    .first()

  const bookPath = await book.getAttribute('href')

  await book.click()

  await page
    .getByLabel('Okuma durumunuz')
    .selectOption('completed')

  await expect(
    page.getByRole('status'),
  ).toContainText('Okuma durumu güncellendi')

  await page
    .getByRole('button', {
      name: 'Favorilere ekle',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('status'),
  ).toContainText('Favorilere eklendi')

  await page
    .getByRole('button', {
      name: '5 yıldız',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('status'),
  ).toContainText('Puanınız kaydedildi')

  await page
    .getByRole('link', {
      name: 'Kitaplığım',
      exact: true,
    })
    .click()

  await expect(
    page.locator('.r-book-card').first(),
  ).toBeVisible()

  await page
    .getByRole('link', {
      name: 'Favorilerim',
      exact: true,
    })
    .click()

  await expect(
    page.locator('.r-book-card').first(),
  ).toBeVisible()

  await page.reload()

  await expect(
    page.locator('.r-book-card').first(),
  ).toBeVisible()

  await page
    .getByRole('link', {
      name: 'Keşfet',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('heading', {
      name: 'Sizin için seçtiklerimiz',
    }),
  ).toBeVisible({ timeout: 60000 })

  expect(bookPath).not.toBeNull()

  await expect(
    page.locator('.r-section').first().locator(
      `.r-book-card[href="${bookPath}"]`,
    ),
  ).toHaveCount(0)
})

test('administrator account status management', async ({
  page,
}) => {
  await login(page, 'e2eadmin')

  await page
    .getByRole('link', {
      name: 'Kullanıcılar',
      exact: true,
    })
    .click()

  await page
    .getByLabel('Kullanıcı ara')
    .fill('e2estatus')

  await page
    .getByRole('button', {
      name: 'Ara',
      exact: true,
    })
    .click()

  await expect(
    page.getByText('@e2estatus', { exact: true }),
  ).toBeVisible()

  page.once('dialog', (dialog) => dialog.accept())

  await page
    .getByRole('button', {
      name: 'Pasifleştir',
      exact: true,
    })
    .click()

  await expect(
  page
    .getByRole('row')
    .filter({ hasText: '@e2estatus' })
    .getByRole('cell', {
      name: 'Pasif',
      exact: true,
    }),
).toBeVisible()
  page.once('dialog', (dialog) => dialog.accept())

  await page
    .getByRole('button', {
      name: 'Etkinleştir',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('button', {
      name: 'Pasifleştir',
      exact: true,
    }),
  ).toBeVisible()
})

test('administrator model configuration', async ({ page }) => {
  await login(page, 'e2eadmin')

  await page
    .getByRole('link', {
      name: 'Model yönetimi',
      exact: true,
    })
    .click()

  await page
    .locator('input[value="implicit_als"]')
    .check()

  await page
    .getByRole('button', {
      name: 'Modeli kaydet',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('status'),
  ).toContainText('Varsayılan model kaydedildi')

  await page
    .locator('input[value="adaptive_weighted_balanced"]')
    .check()

  await page
    .getByRole('button', {
      name: 'Modeli kaydet',
      exact: true,
    })
    .click()

  await expect(
    page.locator(
      'input[value="adaptive_weighted_balanced"]',
    ),
  ).toBeChecked()
})

test('research reports and performance charts', async ({
  page,
}) => {
  await login(page, 'e2eadmin')

  await page
    .getByRole('link', {
      name: 'Deney sonuçları',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('heading', {
      name: 'Öneri doğruluğu',
      exact: true,
    }),
  ).toBeVisible()

  await expect(
    page.getByRole('heading', {
      name: 'Katalog kapsamı (%)',
    }),
  ).toBeVisible()

  await page
    .getByRole('link', {
      name: 'Performans',
      exact: true,
    })
    .click()

  await expect(
    page.getByRole('heading', {
      name: 'Model gecikmeleri',
      exact: true,
    }),
  ).toBeVisible()
})

test('research laboratory and similarity matrix', async ({
  page,
}) => {
  await login(page, 'e2eadmin')

  await page
    .getByRole('link', {
      name: 'Model laboratuvarı',
      exact: true,
    })
    .click()

  await page
    .getByLabel('Araştırma kullanıcı ID')
    .fill('1')

  await page
    .getByRole('button', {
      name: 'Modelleri karşılaştır',
      exact: true,
    })
    .click({ timeout: 60000 })

  await expect(
    page.getByRole('heading', {
      name: 'Araştırma kullanıcısı #1',
    }),
  ).toBeVisible({ timeout: 60000 })

  await expect(
    page.getByRole('heading', {
      name: 'Top-10 kitap önerileri',
    }),
  ).toBeVisible()

  await expect(
    page.getByRole('heading', {
      name: 'Jaccard benzerlik matrisi',
    }),
  ).toBeVisible()

  await expect(
    page.locator('.l-matrix tbody td'),
  ).toHaveCount(36)
})