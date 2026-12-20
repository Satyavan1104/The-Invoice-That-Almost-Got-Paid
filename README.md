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

## demo video Architecture

Demo video:https://drive.google.com/file/d/1h5iilWobDt7OVtGOt92N0XC9Uijz8Mdy/view?usp=drivesdk

**Screenshots**

<img width="959" height="443" alt="Screenshot 2026-12-20 094705" src="https://github.com/user-attachments/assets/ff251a9d-645e-4afa-b703-be6700cb5d77" />

Result page

<img width="372" height="437" alt="Screenshot 2026-12-20 094807" src="https://github.com/user-attachments/assets/1ad02047-7eb5-4e15-88bb-dd6e76d867c6" />

Database page

<img width="954" height="502" alt="Screenshot 2026-12-20 094946" src="https://github.com/user-attachments/assets/ee0b65c4-8bc3-43cf-a1b7-d75f1553eee5" />


**Architecture**

a.System Architecture Diagram
<img width="1755" height="896" alt="System architecture" src="https://github.com/user-attachments/assets/d40aa678-cd8c-45b2-9087-75ebc54a19ef" />
The application uses a React and Vite frontend connected to a Python FastAPI backend through REST APIs.
The backend processes uploaded invoices using PyMuPDF for text extraction, Tesseract OCR for scanned documents, and Google Gemini for structured data extraction.
SQLite stores invoice records, extracted information, validation results, and review history, while uploaded files are stored locally.
Business-rule validation identifies potential issues and helps users decide which invoices need human review.

b.Frontend Component Architecture Diagram
<img width="1536" height="1024" alt="Frontend component architecture" src="https://github.com/user-attachments/assets/ad28b2fe-9e2f-49a2-91c5-080b7d8d1174" />
The frontend is built using React, Vite, and TypeScript to provide an interactive invoice management interface.
It organizes the application into modules for invoice uploading, invoice listing, invoice details, and extracted data viewing.
Reusable UI components manage forms, buttons, status indicators, loading states, and error messages.
Frontend services communicate with the FastAPI backend to retrieve invoice data, trigger AI extraction, and display processing and validation results.

c.API Request & Response Flow
<img width="1774" height="887" alt="Api request and response flow" src="https://github.com/user-attachments/assets/042dd887-af9d-40b0-9e5e-06ab8af998dd" />
The React frontend communicates with the FastAPI backend through REST API endpoints.
Users upload invoice files, and the backend processes them through text extraction, OCR, and AI-based data extraction.
The backend stores invoice information and processing results in SQLite and returns structured JSON responses to the frontend.
The frontend displays extracted fields, processing status, and validation results to help users identify invoices requiring human review.

**Invoice_Intelligence_Copilot_Prompt_and_Chat**

[Invoice_Intelligence_Copilot_Prompt_and_Chat_Record.pdf](https://github.com/user-attachments/files/36608336/Invoice_Intelligence_Copilot_Prompt_and_Chat_Record.pdf)








