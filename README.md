# Invoice Intelligence: The Invoice That Almost Got Paid – Satyavan

## The problem, in my words

Manually entering invoice details can lead to mistakes and missed warning signs. This application extracts invoice information so a clerk can review it against the source document. Its AI output is unverified and is not an approval or payment decision.

## Assumptions I made

- This is a local learning prototype for one clerk; it has no authentication and is not ready for shared or production use.
- Use only synthetic or otherwise approved documents. If Gemini is configured, extracted text is sent to the Gemini Developer API.
- Council rules for financial checks, duplicate handling, and approval have not been supplied, so the application does not implement those decisions.

## What I built and how to run it

The frontend is React, TypeScript, and Vite. The backend is Python, FastAPI, SQLAlchemy, and SQLite. PyMuPDF extracts text from PDFs; Tesseract OCR handles scanned pages and images. The Google GenAI SDK sends extracted text to Gemini for structured field extraction.

The clerk can upload PDF, JPG, or PNG invoices, then see extracted invoice details, financial fields, and line items. The interface automatically starts AI extraction after document text extraction and polls for the result. Field status, supporting text, and page references are shown when available. Extraction attempts and results are stored. AI output may be missing or uncertain; there is no financial validation, duplicate detection, correction workflow, approval recommendation, or payment function.

Install Tesseract for Windows separately and ensure `tesseract.exe` is on `PATH`. In the first PowerShell window, from the project root:

```powershell
Set-Location .\backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Add your Gemini API key to backend\.env if you want to use Gemini.
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8001
```

In a second PowerShell window, from the project root:

```powershell
Set-Location .\frontend
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm.cmd install
npm.cmd run dev
```

Open the address printed by Vite. The backend API documentation is at `http://127.0.0.1:8001/docs`. Keep credentials private and do not expose the unauthenticated API to a shared network.

## How I checked it works

- The backend Pytest suite was run previously: 117 tests passed.
- The frontend Vitest suite was run: 3 tests passed, including automatic upload-to-extraction behavior and failure/retry handling.
- `npm.cmd run build` passed the TypeScript check and Vite production build.
- Gemini provider tests use mocked responses. The automated checks do not verify live Gemini availability.

## How I used AI tools

I used GitHub Copilot to help plan, implement, debug, and test the application. Gemini is integrated as a configurable provider that structures text already extracted from an invoice. Gemini output is treated as unverified data; it does not approve invoices or initiate payments. Automated tests mock provider responses rather than calling Gemini.

## What I'd do next with more time

I would confirm the council's rules, then add deterministic financial checks, duplicate warnings, and a clear recommendation with reasons. I would also add a clerk correction and audit workflow, authentication, and stronger operational safeguards before considering real or shared use.

## #demo video

Demo video: [Add demo video link here]
