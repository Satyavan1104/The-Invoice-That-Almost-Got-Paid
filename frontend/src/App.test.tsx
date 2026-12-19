import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'
import App from './App'

const field = (
  value: string | null,
  status: 'present' | 'missing' | 'uncertain' = 'present',
  evidence: {
    source_page?: number | null
    supporting_text?: string | null
    uncertainty_reason?: string | null
  } = {},
) => ({
  value,
  status,
  source_page: evidence.source_page ?? null,
  supporting_text: evidence.supporting_text ?? null,
  uncertainty_reason: evidence.uncertainty_reason ?? null,
})

const completedAttempt = {
  id: 'attempt-1',
  invoice_id: 'invoice-1',
  provider: 'gemini',
  model_identifier: 'synthetic-model',
  status: 'completed',
  error_category: null,
  created_at: '2026-12-19T12:00:00Z',
  completed_at: '2026-12-19T12:00:01Z',
  result: {
    vendor_name: field('Northwind Services', 'present', {
      source_page: 1,
      supporting_text: 'Northwind Services',
    }),
    invoice_number: field('INV-001'),
    invoice_date: field('2026-12-01', 'uncertain', {
      source_page: 1,
      supporting_text: 'Date: 01/12/26',
      uncertainty_reason: 'Date format is ambiguous.',
    }),
    due_date: field(null, 'missing'),
    currency: field('USD'),
    subtotal: field('30.00'),
    total_tax: field('3.00'),
    grand_total: field('33.00'),
    line_items: [
      {
        description: field('Consulting'),
        quantity: field('2'),
        unit_price: field('15.00'),
        tax_amount: field('3.00'),
        line_total: field('33.00'),
      },
    ],
  },
}

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
  } as Response
}

const uploads: string[] = []

class MockXMLHttpRequest {
  upload = {
    onprogress: null as ((event: ProgressEvent) => void) | null,
    onload: null as ((event: ProgressEvent) => void) | null,
  }
  onload: ((event: ProgressEvent) => void) | null = null
  onerror: ((event: ProgressEvent) => void) | null = null
  status = 0
  responseText = ''
  private url = ''

  open(_method: string, url: string) {
    this.url = url
  }

  send(_body: FormData) {
    uploads.push(this.url)
    this.upload.onload?.(new ProgressEvent('load'))
    window.setTimeout(() => {
      this.status = 201
      this.responseText = JSON.stringify({
        id: 'invoice-1',
        processing_status: 'text_extracted',
      })
      this.onload?.(new ProgressEvent('load'))
    })
  }
}

function mockUploadAndAI(
  statusResponse: (attemptId: string) => unknown,
  onPost?: () => unknown,
) {
  const fetchMock = vi.fn(
    async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      const url = String(input)
      if (url.endsWith('/api/invoices/upload-info')) {
        return jsonResponse({
          max_upload_size_bytes: 15 * 1024 * 1024,
          accepted_file_types: ['PDF', 'JPG', 'PNG'],
        })
      }
      if (
        url.endsWith('/api/invoices/invoice-1/ai-extractions') &&
        init?.method === 'POST'
      ) {
        return jsonResponse(
          onPost?.() ?? {
            ...completedAttempt,
            status: 'processing',
            completed_at: null,
            result: null,
          },
          202,
        )
      }
      if (url.includes('/api/invoices/invoice-1/ai-extractions/')) {
        const attemptId = url.split('/').pop() ?? ''
        return jsonResponse(statusResponse(attemptId))
      }
      throw new Error(`Unexpected request: ${url}`)
    },
  )
  vi.stubGlobal('fetch', fetchMock)
  vi.stubGlobal('XMLHttpRequest', MockXMLHttpRequest)
  return fetchMock
}

function beginUpload() {
  const file = new File(['invoice contents'], 'invoice.pdf', {
    type: 'application/pdf',
  })
  fireEvent.change(screen.getByLabelText('Choose an invoice file'), {
    target: { files: [file] },
  })
  fireEvent.click(screen.getByRole('button', { name: 'Upload invoice' }))
}

afterEach(() => {
  cleanup()
  uploads.length = 0
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('automatic invoice extraction UI', () => {
  it('uploads once, starts AI extraction automatically, polls the same attempt, and shows evidence', async () => {
    let statusChecks = 0
    const fetchMock = mockUploadAndAI((attemptId) => {
      statusChecks += 1
      expect(attemptId).toBe('attempt-1')
      return completedAttempt
    })
    render(<App />)

    beginUpload()
    expect(await screen.findByText('Extracting document text')).toBeTruthy()
    expect(
      await screen.findByText(
        'Northwind Services',
        { selector: 'strong' },
        { timeout: 5000 },
      ),
    ).toBeTruthy()

    await waitFor(() => {
      expect(uploads).toHaveLength(1)
      expect(statusChecks).toBe(1)
    })
    expect(
      fetchMock.mock.calls.filter(([, init]) => init?.method === 'POST'),
    ).toHaveLength(1)
    expect(
      fetchMock.mock.calls.some(([url]) =>
        String(url).includes('/api/invoices/invoice-1/ai-extractions/attempt-1'),
      ),
    ).toBe(true)
    expect(screen.getByText('Results ready')).toBeTruthy()
    expect(screen.getAllByText('present').length).toBeGreaterThan(0)
    expect(screen.getByText('missing')).toBeTruthy()
    expect(screen.getByText('uncertain')).toBeTruthy()
    expect(screen.getByText('Date format is ambiguous.')).toBeTruthy()
    expect(screen.getAllByText('Page 1')).toHaveLength(2)
    expect(
      screen.getByText('Northwind Services', { selector: 'blockquote' }),
    ).toBeTruthy()
    expect(screen.getByText('Consulting')).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Uploaded invoices' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'Extract AI fields' })).toBeNull()
    expect(screen.queryByRole('button', { name: 'View AI results' })).toBeNull()
  })

  it('does not start AI extraction when document text extraction fails', async () => {
    const fetchMock = vi.fn(
      async (
        input: RequestInfo | URL,
        _init?: RequestInit,
      ): Promise<Response> => {
        const url = String(input)
        if (url.endsWith('/api/invoices/upload-info')) {
          return jsonResponse({
            max_upload_size_bytes: 15 * 1024 * 1024,
            accepted_file_types: ['PDF', 'JPG', 'PNG'],
          })
        }
        throw new Error(`Unexpected request: ${url}`)
      },
    )
    vi.stubGlobal('fetch', fetchMock)
    class FailedTextXHR extends MockXMLHttpRequest {
      send(_body: FormData) {
        uploads.push('/api/invoices')
        this.upload.onload?.(new ProgressEvent('load'))
        window.setTimeout(() => {
          this.status = 201
          this.responseText = JSON.stringify({
            id: 'invoice-1',
            processing_status: 'no_text_found',
          })
          this.onload?.(new ProgressEvent('load'))
        })
      }
    }
    vi.stubGlobal('XMLHttpRequest', FailedTextXHR)
    render(<App />)

    beginUpload()

    expect(
      await screen.findByText(
        'Document text extraction needs attention (status: no_text_found). AI extraction was not started.',
      ),
    ).toBeTruthy()
    expect(
      fetchMock.mock.calls.filter(([, init]) => init?.method === 'POST'),
    ).toHaveLength(0)
    expect(screen.queryByRole('heading', { name: 'AI-extracted fields' })).toBeNull()
  })

  it('allows a new extraction only after a failed attempt reaches a terminal state', async () => {
    let submissions = 0
    const fetchMock = mockUploadAndAI(
      (attemptId) =>
        attemptId === 'attempt-1'
          ? {
              ...completedAttempt,
              status: 'failed',
              error_category: 'provider_unavailable',
              result: null,
            }
          : { ...completedAttempt, id: 'attempt-2' },
      () => {
        submissions += 1
        return {
          ...completedAttempt,
          id: submissions === 1 ? 'attempt-1' : 'attempt-2',
          status: 'processing',
          completed_at: null,
          result: null,
        }
      },
    )
    render(<App />)
    beginUpload()

    expect(
      await screen.findByText(
        'Gemini is temporarily unavailable after the automatic retries. Please retry later.',
        {},
        { timeout: 5000 },
      ),
    ).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Retry AI extraction' }))

    expect(
      await screen.findByText(
        'Northwind Services',
        { selector: 'strong' },
        { timeout: 5000 },
      ),
    ).toBeTruthy()
    expect(submissions).toBe(2)
    expect(
      fetchMock.mock.calls.filter(([, init]) => init?.method === 'POST'),
    ).toHaveLength(2)
    expect(screen.getByText('AI extraction complete')).toBeTruthy()
  }, 15000)
})
