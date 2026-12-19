import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from 'react'
import './App.css'

type UploadInfo = {
  max_upload_size_bytes: number
  accepted_file_types: string[]
}

type UploadResponse = {
  id: string
  processing_status: string
}

type ProcessingStage =
  | 'idle'
  | 'uploading'
  | 'extracting_text'
  | 'extracting_ai'
  | 'ready'
  | 'failed'
  | 'needs_attention'

type ExtractedField = {
  value: string | null
  status: 'present' | 'missing' | 'uncertain'
  source_page: number | null
  supporting_text: string | null
  uncertainty_reason: string | null
}

type ExtractedLineItem = {
  description: ExtractedField
  quantity: ExtractedField
  unit_price: ExtractedField
  tax_amount: ExtractedField
  line_total: ExtractedField
}

type InvoiceFieldExtraction = {
  vendor_name: ExtractedField
  invoice_number: ExtractedField
  invoice_date: ExtractedField
  due_date: ExtractedField
  currency: ExtractedField
  subtotal: ExtractedField
  total_tax: ExtractedField
  grand_total: ExtractedField
  line_items: ExtractedLineItem[]
}

type AIExtractionAttempt = {
  id: string
  invoice_id?: string
  provider: string
  model_identifier: string
  status: string
  error_category: string | null
  provider_retry_count?: number
  provider_status_code?: number | null
  created_at: string
  completed_at: string | null
  result: InvoiceFieldExtraction | null
}

type ConnectionStatus = 'checking' | 'connected' | 'unavailable'

type AIPollingState = {
  attemptId: string
  cancelled: boolean
  timeoutId?: number
  requestController?: AbortController
}

const apiBaseUrl = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/+$/, '')
const defaultMaxUploadSize = 15 * 1024 * 1024
const aiPollingIntervalMs = 2000
const aiPollingTimeoutMs = 120_000
const aiStatusRequestTimeoutMs = 10_000
const aiStartRequestTimeoutMs = 15_000

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toLocaleString(undefined, {
      maximumFractionDigits: 1,
    })} KiB`
  }
  return `${(bytes / (1024 * 1024)).toLocaleString(undefined, {
    maximumFractionDigits: 1,
  })} MiB`
}

function describeError(response: Response, body: unknown): string {
  if (
    typeof body === 'object' &&
    body !== null &&
    'detail' in body &&
    typeof body.detail === 'string'
  ) {
    return body.detail
  }
  return `Request failed (${response.status}). Please try again.`
}

function describeAIError(category: string): string {
  switch (category) {
    case 'timeout':
      return 'The Gemini request timed out. Review the saved attempt before retrying.'
    case 'provider_unavailable':
      return 'Gemini is temporarily unavailable after the automatic retries. Please retry later.'
    case 'rate_limited':
      return 'Gemini is rate-limiting requests. Wait a little before retrying.'
    case 'quota_exceeded':
      return 'The configured Gemini account has reached its quota or billing limit.'
    case 'invalid_credentials':
    case 'missing_api_key':
      return 'Gemini authentication is not configured correctly on the backend.'
    case 'invalid_model_or_request':
      return 'The Gemini model or request configuration is invalid. Check the backend configuration.'
    case 'invalid_response':
      return 'Gemini returned a response that did not match the required invoice format.'
    case 'persistence_failed':
      return 'The result could not be saved. Check the attempt history before retrying.'
    case 'interrupted':
      return 'The backend stopped while this attempt was running. Recover it before retrying.'
    default:
      return 'The AI provider could not complete this extraction. Check backend logs and retry.'
  }
}

function AIFieldDisplay({
  label,
  field,
}: {
  label: string
  field: ExtractedField
}) {
  return (
    <div className={`ai-field ${field.status}`}>
      <span className="ai-field-label">{label}</span>
      <strong>{field.value ?? (field.status === 'missing' ? 'Missing' : 'Uncertain')}</strong>
      <span className="ai-field-status">{field.status}</span>
      {field.source_page !== null && (
        <span className="ai-page-reference">Page {field.source_page}</span>
      )}
      {field.supporting_text && (
        <blockquote>{field.supporting_text}</blockquote>
      )}
      {field.uncertainty_reason && (
        <span className="ai-uncertainty">{field.uncertainty_reason}</span>
      )}
    </div>
  )
}

function App() {
  const fileInput = useRef<HTMLInputElement>(null)
  const aiPolling = useRef(new Map<string, AIPollingState>())
  const aiSubmissionLocks = useRef(new Set<string>())
  const workflowBusy = useRef(false)
  const [files, setFiles] = useState<File[]>([])
  const [maxUploadSize, setMaxUploadSize] = useState(defaultMaxUploadSize)
  const [connectionStatus, setConnectionStatus] =
    useState<ConnectionStatus>('checking')
  const [connectionError, setConnectionError] = useState('')
  const [uploadError, setUploadError] = useState('')
  const [processingError, setProcessingError] = useState('')
  const [uploadProgress, setUploadProgress] = useState<number | null>(null)
  const [processingStage, setProcessingStage] =
    useState<ProcessingStage>('idle')
  const [currentInvoiceId, setCurrentInvoiceId] = useState<string | null>(null)
  const [canRetryAI, setCanRetryAI] = useState(false)
  const [aiAttemptsByInvoice, setAIAttemptsByInvoice] = useState<
    Record<string, AIExtractionAttempt[]>
  >({})
  const [activeAIAttempts, setActiveAIAttempts] = useState<Record<string, string>>({})
  const [aiErrors, setAIErrors] = useState<Record<string, string>>({})

  const loadUploadInfo = useCallback(async () => {
    setConnectionError('')
    try {
      const infoResponse = await fetch(`${apiBaseUrl}/api/invoices/upload-info`)
      if (!infoResponse.ok) {
        throw new Error(`Could not load upload settings (${infoResponse.status}).`)
      }

      const info: UploadInfo = await infoResponse.json()
      setMaxUploadSize(info.max_upload_size_bytes)
      setConnectionStatus('connected')
    } catch (error) {
      setConnectionStatus('unavailable')
      setConnectionError(
        error instanceof Error ? error.message : 'Could not connect to the backend.',
      )
    }
  }, [])

  useEffect(() => {
    void loadUploadInfo()
  }, [loadUploadInfo])

  useEffect(
    () => () => {
      for (const polling of aiPolling.current.values()) {
        polling.cancelled = true
        if (polling.timeoutId !== undefined) {
          window.clearTimeout(polling.timeoutId)
        }
        polling.requestController?.abort()
      }
      aiPolling.current.clear()
      aiSubmissionLocks.current.clear()
      workflowBusy.current = false
    },
    [],
  )

  function saveAIAttempt(invoiceId: string, attempt: AIExtractionAttempt) {
    setAIAttemptsByInvoice((current) => ({
      ...current,
      [invoiceId]: [
        attempt,
        ...(current[invoiceId] ?? []).filter((item) => item.id !== attempt.id),
      ],
    }))
  }

  function clearActiveAIAttempt(invoiceId: string, attemptId?: string) {
    setActiveAIAttempts((current) => {
      if (attemptId && current[invoiceId] !== attemptId) return current
      const next = { ...current }
      delete next[invoiceId]
      return next
    })
  }

  function stopAIPolling(invoiceId: string) {
    const polling = aiPolling.current.get(invoiceId)
    if (!polling) return
    polling.cancelled = true
    if (polling.timeoutId !== undefined) {
      window.clearTimeout(polling.timeoutId)
    }
    polling.requestController?.abort()
    aiPolling.current.delete(invoiceId)
  }

  function pollAIAttempt(invoiceId: string, attemptId: string) {
    const currentPolling = aiPolling.current.get(invoiceId)
    if (currentPolling?.attemptId === attemptId) return
    stopAIPolling(invoiceId)

    const polling: AIPollingState = { attemptId, cancelled: false }
    aiPolling.current.set(invoiceId, polling)
    const pollingStartedAt = Date.now()
    const poll = async () => {
      while (!polling.cancelled) {
        const remainingMs =
          aiPollingTimeoutMs - (Date.now() - pollingStartedAt)
        if (remainingMs <= 0) {
          setProcessingStage('needs_attention')
          setAIErrors((current) => ({
            ...current,
            [invoiceId]:
              'Automatic status checks stopped after two minutes. The attempt may still be processing. If the backend restarted, follow the README recovery steps before retrying.',
          }))
          return
        }
        await new Promise<void>((resolve) => {
          polling.timeoutId = window.setTimeout(
            resolve,
            Math.min(aiPollingIntervalMs, remainingMs),
          )
        })
        polling.timeoutId = undefined
        if (polling.cancelled) return

        const requestRemainingMs =
          aiPollingTimeoutMs - (Date.now() - pollingStartedAt)
        if (requestRemainingMs <= 0) continue
        const controller = new AbortController()
        polling.requestController = controller
        const requestTimeoutId = window.setTimeout(
          () => controller.abort(),
          Math.min(aiStatusRequestTimeoutMs, requestRemainingMs),
        )
        try {
          const response = await fetch(
            `${apiBaseUrl}/api/invoices/${invoiceId}/ai-extractions/${attemptId}`,
            { signal: controller.signal },
          )
          let body: unknown = null
          try {
            body = await response.json()
          } catch {
            body = null
          }
          if (!response.ok) throw new Error(describeError(response, body))

          const attempt = body as AIExtractionAttempt
          if (polling.cancelled) return
          saveAIAttempt(invoiceId, attempt)
          setAIErrors((current) => ({ ...current, [invoiceId]: '' }))
          if (attempt.status !== 'processing') {
            aiSubmissionLocks.current.delete(invoiceId)
            workflowBusy.current = false
            const completed = attempt.status === 'completed'
            setProcessingStage(completed ? 'ready' : 'failed')
            setCanRetryAI(!completed)
            clearActiveAIAttempt(invoiceId, attemptId)
            return
          }
        } catch {
          if (!polling.cancelled) {
            setAIErrors((current) => ({
              ...current,
              [invoiceId]: 'Cannot check extraction status. The app will keep checking.',
            }))
          }
        } finally {
          window.clearTimeout(requestTimeoutId)
          polling.requestController = undefined
        }
      }
    }

    void poll().finally(() => {
      if (aiPolling.current.get(invoiceId) === polling) {
        aiPolling.current.delete(invoiceId)
      }
    })
  }

  function chooseFiles(selectedFiles: FileList | File[]) {
    if (workflowBusy.current) return
    const selected = Array.from(selectedFiles).slice(0, 1)
    setFiles(selected)
    setUploadError('')
    setProcessingError('')
  }

  function handleFileChange(event: ChangeEvent<HTMLInputElement>) {
    if (event.target.files) chooseFiles(event.target.files)
    event.target.value = ''
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    if (!workflowBusy.current && event.dataTransfer.files.length > 0) {
      chooseFiles(event.dataTransfer.files)
    }
  }

  function uploadSelectedFile() {
    const file = files[0]
    if (!file || workflowBusy.current) return

    setUploadError('')
    setProcessingError('')
    setCanRetryAI(false)
    if (file.size > maxUploadSize) {
      setUploadError(`This file is larger than the ${formatBytes(maxUploadSize)} limit.`)
      setProcessingStage('failed')
      return
    }

    workflowBusy.current = true
    setProcessingStage('uploading')
    setCurrentInvoiceId(null)
    const formData = new FormData()
    formData.append('file', file)
    const request = new XMLHttpRequest()
    request.open('POST', `${apiBaseUrl}/api/invoices`)
    setUploadProgress(0)

    request.upload.onprogress = (event) => {
      if (event.lengthComputable) {
        setUploadProgress(Math.round((event.loaded / event.total) * 100))
      }
    }
    request.upload.onload = () => {
      setUploadProgress(null)
      setProcessingStage('extracting_text')
    }
    request.onload = () => {
      setUploadProgress(null)
      let body: unknown
      try {
        body = JSON.parse(request.responseText)
      } catch {
        body = null
      }

      if (request.status < 200 || request.status >= 300) {
        workflowBusy.current = false
        setProcessingStage('failed')
        setUploadError(
          typeof body === 'object' &&
            body !== null &&
            'detail' in body &&
            typeof body.detail === 'string'
            ? body.detail
            : `Upload failed (${request.status}). Please try again.`,
        )
        return
      }

      if (
        typeof body !== 'object' ||
        body === null ||
        !('id' in body) ||
        typeof body.id !== 'string' ||
        !('processing_status' in body) ||
        typeof body.processing_status !== 'string'
      ) {
        workflowBusy.current = false
        setProcessingStage('failed')
        setUploadError('The upload completed, but its processing status was not returned.')
        return
      }

      const uploaded = body as UploadResponse
      setFiles([])
      setCurrentInvoiceId(uploaded.id)
      if (uploaded.processing_status !== 'text_extracted') {
        workflowBusy.current = false
        setProcessingStage('failed')
        setProcessingError(
          `Document text extraction needs attention (status: ${uploaded.processing_status}). AI extraction was not started.`,
        )
        return
      }

      setProcessingStage('extracting_ai')
      void extractInvoiceFields(uploaded.id)
    }
    request.onerror = () => {
      setUploadProgress(null)
      workflowBusy.current = false
      setProcessingStage('failed')
      setUploadError('Could not reach the backend. Check that it is running and try again.')
    }
    request.send(formData)
  }

  async function extractInvoiceFields(invoiceId: string) {
    if (
      aiSubmissionLocks.current.has(invoiceId) ||
      activeAIAttempts[invoiceId]
    ) {
      return
    }
    aiSubmissionLocks.current.add(invoiceId)
    workflowBusy.current = true
    setCurrentInvoiceId(invoiceId)
    setProcessingStage('extracting_ai')
    setProcessingError('')
    setCanRetryAI(false)
    setActiveAIAttempts((current) => ({ ...current, [invoiceId]: 'requesting' }))
    setAIErrors((current) => ({ ...current, [invoiceId]: '' }))
    const controller = new AbortController()
    const requestTimeoutId = window.setTimeout(
      () => controller.abort(),
      aiStartRequestTimeoutMs,
    )
    try {
      const response = await fetch(
        `${apiBaseUrl}/api/invoices/${invoiceId}/ai-extractions`,
        { method: 'POST', signal: controller.signal },
      )
      let body: unknown = null
      try {
        body = await response.json()
      } catch {
        body = null
      }
      if (!response.ok) throw new Error(describeError(response, body))
      const attempt = body as AIExtractionAttempt
      saveAIAttempt(invoiceId, attempt)
      if (attempt.status === 'processing') {
        setActiveAIAttempts((current) => ({
          ...current,
          [invoiceId]: attempt.id,
        }))
        pollAIAttempt(invoiceId, attempt.id)
      } else {
        aiSubmissionLocks.current.delete(invoiceId)
        workflowBusy.current = false
        const completed = attempt.status === 'completed'
        setProcessingStage(completed ? 'ready' : 'failed')
        setCanRetryAI(!completed)
        clearActiveAIAttempt(invoiceId)
      }
    } catch (error) {
      aiSubmissionLocks.current.delete(invoiceId)
      workflowBusy.current = false
      setProcessingStage('failed')
      setCanRetryAI(true)
      setAIErrors((current) => ({
        ...current,
        [invoiceId]:
          error instanceof DOMException && error.name === 'AbortError'
            ? 'The start request took too long to confirm. You can retry; the backend prevents duplicate active attempts.'
            : error instanceof Error
              ? error.message
              : 'AI field extraction failed.',
      }))
      clearActiveAIAttempt(invoiceId)
    } finally {
      window.clearTimeout(requestTimeoutId)
    }
  }

  const selectedAIAttempts = currentInvoiceId
    ? aiAttemptsByInvoice[currentInvoiceId] ?? []
    : []
  const selectedAIError = currentInvoiceId ? aiErrors[currentInvoiceId] ?? '' : ''
  const selectedAIIsActive = currentInvoiceId
    ? Boolean(activeAIAttempts[currentInvoiceId])
    : false
  const isWorkflowBusy =
    processingStage === 'uploading' ||
    processingStage === 'extracting_text' ||
    processingStage === 'extracting_ai' ||
    processingStage === 'needs_attention'
  const processingStageLabel: Record<ProcessingStage, string> = {
    idle: '',
    uploading: 'Uploading invoice',
    extracting_text: 'Extracting document text',
    extracting_ai: 'Extracting fields using AI',
    ready: 'Results ready',
    failed: 'Processing failed / needs attention',
    needs_attention: 'Processing failed / needs attention',
  }

  const allowedTypes = '.pdf,.jpg,.jpeg,.png'
  const statusText = {
    checking: 'Connecting to the backend',
    connected: 'Backend connected',
    unavailable: 'Backend unavailable',
  }[connectionStatus]

  return (
    <main className="page-shell">
      <header className="top-bar">
        <span className="brand-mark" aria-hidden="true">I</span>
        <span className="brand-name">Invoice Intelligence</span>
        <span className={`connection-pill ${connectionStatus}`} aria-live="polite">
          <span className="connection-indicator" aria-hidden="true" />
          {statusText}
        </span>
      </header>

      <section className="content">
        <div className="page-heading">
          <div>
            <p className="eyebrow">Accounts workspace</p>
            <h1>Invoice review</h1>
            <p className="intro">
              Upload an invoice to automatically extract and review its fields.
              Extracted information is unverified and is not an approval decision.
            </p>
          </div>
        </div>

        <section className="panel upload-panel" aria-labelledby="upload-title">
          <div className="section-heading">
            <div>
              <h2 id="upload-title">Upload an invoice</h2>
              <p>Choose a document from your computer or drop it below.</p>
            </div>
          </div>

          <div
            className={`drop-zone ${files.length ? 'has-file' : ''}`}
            onDragOver={(event) => event.preventDefault()}
            onDrop={handleDrop}
          >
            <input
              ref={fileInput}
              className="visually-hidden"
              type="file"
              accept={allowedTypes}
              onChange={handleFileChange}
              aria-label="Choose an invoice file"
            />
            <span className="file-icon" aria-hidden="true">↑</span>
            {files.length ? (
              <>
                <strong className="selected-name">{files[0].name}</strong>
                <span className="file-size">{formatBytes(files[0].size)}</span>
              </>
            ) : (
              <>
                <strong>Drop a file here</strong>
                <span>or choose one from your computer</span>
              </>
            )}
            <button
              className="secondary-button"
              type="button"
              onClick={() => fileInput.current?.click()}
            >
              Choose file
            </button>
            <span className="format-hint">
              PDF, JPG or PNG · Up to {formatBytes(maxUploadSize)}
            </span>
          </div>

          {uploadProgress !== null && (
            <div className="progress-area" aria-live="polite">
              <div className="progress-caption">
                <span>Uploading invoice</span>
                <span>{uploadProgress}%</span>
              </div>
              <progress value={uploadProgress} max="100">
                {uploadProgress}%
              </progress>
            </div>
          )}

          {uploadError && <p className="message error-message" role="alert">{uploadError}</p>}
          {connectionError && (
            <p className="message error-message" role="alert">{connectionError}</p>
          )}
          {processingStage !== 'idle' && (
            <div
              className={`message ${
                processingStage === 'ready'
                  ? 'success-message'
                  : processingStage === 'failed' || processingStage === 'needs_attention'
                    ? 'error-message'
                    : 'ai-processing'
              }`}
              role={
                processingStage === 'failed' || processingStage === 'needs_attention'
                  ? 'alert'
                  : 'status'
              }
              aria-live="polite"
            >
              <strong>{processingStageLabel[processingStage]}</strong>
              {processingError && <p>{processingError}</p>}
            </div>
          )}

          <div className="upload-actions">
            <button
              className="primary-button"
              type="button"
              onClick={uploadSelectedFile}
              disabled={!files.length || isWorkflowBusy}
            >
              {processingStage === 'uploading'
                ? 'Uploading…'
                : processingStage === 'extracting_text' ||
                    processingStage === 'extracting_ai' ||
                    processingStage === 'needs_attention'
                  ? 'Processing…'
                  : 'Upload invoice'}
            </button>
            {files.length > 0 && uploadProgress === null && (
              <button
                className="text-button"
                type="button"
                onClick={() => setFiles([])}
                disabled={isWorkflowBusy}
              >
                Clear selection
              </button>
            )}
          </div>
        </section>

        {currentInvoiceId &&
          (selectedAIAttempts.length > 0 ||
            selectedAIIsActive ||
            selectedAIError ||
            canRetryAI) && (
            <section className="ai-results" aria-labelledby="ai-results-title">
              <div className="section-heading">
                <div>
                  <h3 id="ai-results-title">AI-extracted fields</h3>
                  <p>
                    This is an unverified extraction result. Review it against the
                    original invoice before using it.
                  </p>
                </div>
              </div>
              {selectedAIError && (
                <p className="message error-message" role="alert">
                  {selectedAIError}
                </p>
              )}
              {selectedAIIsActive && (
                <div className="empty-state" aria-live="polite">
                  AI extraction is processing. This screen will update when it
                  finishes. If the backend restarted, follow the README recovery
                  steps before retrying.
                </div>
              )}
              {!selectedAIIsActive &&
                !selectedAIError &&
                selectedAIAttempts.length === 0 && (
                  <div className="empty-state">AI extraction has not started yet.</div>
                )}
              {selectedAIAttempts.map((attempt) => (
                <article className="ai-attempt" key={attempt.id}>
                  <div className="ai-attempt-heading">
                    <strong>
                      {attempt.status === 'processing'
                        ? 'AI extraction processing'
                        : attempt.status === 'completed'
                          ? 'AI extraction complete'
                          : 'AI extraction needs attention'}
                    </strong>
                    <span>
                      {attempt.model_identifier} ·{' '}
                      {new Date(attempt.created_at).toLocaleString()}
                    </span>
                  </div>
                  {attempt.status === 'processing' && (
                    <p className="message ai-processing" role="status">
                      Processing. The result will appear here automatically.
                    </p>
                  )}
                  {attempt.error_category && (
                    <p className="message error-message" role="status">
                      {describeAIError(attempt.error_category)}
                    </p>
                  )}
                  {attempt.result && (
                    <>
                      <div className="ai-field-grid">
                        <AIFieldDisplay label="Vendor" field={attempt.result.vendor_name} />
                        <AIFieldDisplay
                          label="Invoice number"
                          field={attempt.result.invoice_number}
                        />
                        <AIFieldDisplay
                          label="Invoice date"
                          field={attempt.result.invoice_date}
                        />
                        <AIFieldDisplay label="Due date" field={attempt.result.due_date} />
                        <AIFieldDisplay label="Currency" field={attempt.result.currency} />
                        <AIFieldDisplay label="Subtotal" field={attempt.result.subtotal} />
                        <AIFieldDisplay label="Tax" field={attempt.result.total_tax} />
                        <AIFieldDisplay
                          label="Grand total"
                          field={attempt.result.grand_total}
                        />
                      </div>
                      <h4 className="ai-line-items-title">Line items</h4>
                      {attempt.result.line_items.length === 0 ? (
                        <p className="muted-copy">No line items were identified.</p>
                      ) : (
                        attempt.result.line_items.map((item, index) => (
                          <div className="ai-line-item" key={`${attempt.id}-${index}`}>
                            <AIFieldDisplay
                              label="Description"
                              field={item.description}
                            />
                            <AIFieldDisplay label="Quantity" field={item.quantity} />
                            <AIFieldDisplay
                              label="Unit price"
                              field={item.unit_price}
                            />
                            <AIFieldDisplay label="Tax" field={item.tax_amount} />
                            <AIFieldDisplay
                              label="Line total"
                              field={item.line_total}
                            />
                          </div>
                        ))
                      )}
                    </>
                  )}
                </article>
              ))}
              {canRetryAI && (
                <button
                  className="secondary-button"
                  type="button"
                  onClick={() => void extractInvoiceFields(currentInvoiceId)}
                  disabled={isWorkflowBusy}
                >
                  Retry AI extraction
                </button>
              )}
            </section>
          )}
      </section>

      <footer className="page-footer">
        Invoice Intelligence · Document text extraction · No payments are made
      </footer>
    </main>
  )
}

export default App
