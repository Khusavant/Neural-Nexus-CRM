# Neural Nexus CRM — Frontend

React (Vite) dashboard for the Customer Churn Prediction & Retention platform.

## Tech Stack

| Layer | Choice |
|---|---|
| Framework | Vite + React 18 |
| Styling | CSS Modules (dark glassmorphism theme) |
| State | `useState` + `useCallback` (no external state library) |
| Routing | Single-page state switch (no router library) |

## Setup

```bash
cd Frontend_BackEnd/frontend

# 1. Install dependencies
npm install

# 2. Set the backend URL (optional — defaults to http://127.0.0.1:8000)
cp .env.example .env.local
# Edit .env.local if your backend runs on a different port

# 3. Start the dev server
npm run dev
```

The app will open at **http://localhost:5173**

## Connecting to the Backend

The frontend never calls Groq directly.
All LLM calls happen server-side in the FastAPI backend.

Make sure the backend is running first:

```bash
cd Frontend_BackEnd/backend
source venv/bin/activate
uvicorn main:app --reload   # runs at http://127.0.0.1:8000
```

## Features

### CRM Table (main landing)
- Lists all 20 customers sorted by churn probability (highest risk first)
- Summary stats: total · high risk · not contacted · resolved
- Colour-coded risk tier and status badges
- Inline status dropdown — update retention status without leaving the table
- Click any row → opens customer detail view

### Customer Detail View
- Back button returns to CRM table
- **Risk Card** — CSS arc gauge showing churn probability, colour-coded by tier
- **Top Factors** — SHAP-style factors with ▲/▼ direction arrows and impact bars
- **Segment Card** — customer segment with icon
- **Generate Retention Email** — calls backend → Groq → returns subject + body in email preview card
- **Generate Call Script** — calls backend → Groq → returns bullet talking points with copy button
- Full loading and error states on all async actions

## Env Variables

| Variable | Default | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | FastAPI backend URL |

## Folder Structure

```
src/
├── api/
│   └── client.js          # All API calls (listCustomers, getCustomerContext, generateEmail, generateCallScript, updateStatus)
├── components/
│   ├── CRMTable/          # Sortable customer table
│   ├── RiskCard/          # Arc gauge + risk badge
│   ├── FactorsList/       # SHAP factors with direction arrows
│   ├── SegmentCard/       # Customer segment card
│   ├── EmailPreview/      # Email generation + preview
│   ├── CallScriptPreview/ # Call script generation + bullet list
│   ├── StatusBadge/       # Reusable risk/status pill badges
│   ├── LoadingSpinner/    # Reusable spinner
│   └── ErrorBanner/       # Reusable error display
├── pages/
│   ├── CRMTablePage.jsx   # Main landing view
│   └── CustomerDetail.jsx # Per-customer detail view
├── App.jsx                # Root: state-switches between views
└── index.css              # Global design tokens + reset
```

## Notes

- No Groq API key needed on the frontend — only the backend `.env` needs it.
- Re-seed demo data: `python seed.py` in the backend directory.
- When real model artifacts are ready, only `mock_shap_data.py` in the backend needs updating.
