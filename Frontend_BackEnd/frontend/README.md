# Neural Nexus CRM — Frontend

React (Vite) dashboard for the Customer Churn Prediction & Retention platform.

## Tech Stack

| Layer | Choice |
|---|---|
| Framework | Vite + React 18 |
| Styling | Vanilla CSS Modules (dark glassmorphism theme) |
| State | React hooks (`useState`, `useCallback`, `useMemo`) |
| API Client | Fetch API wrapper (`src/api/client.js`) |

## Quick Setup Guide

Follow these steps to run the frontend locally:

### 1. Configure Environment Variables
```bash
cd Frontend_BackEnd/frontend

# Copy environment template to .env
cp .env.example .env
```

The `.env` file defaults to:
```env
VITE_API_BASE_URL=http://127.0.0.1:8000
```

> **Security Note**: Never commit your real `.env` file — it's already gitignored, keep it that way.

### 2. Install Dependencies & Start Dev Server
```bash
# Install Node dependencies
npm install

# Start Vite development server
npm run dev
```

- Web App URL: **http://localhost:5173**

---

## Backend Dependency Setup

Make sure the FastAPI backend is running so the React app can fetch live customer predictions, SHAP factors, and Groq retention actions:

### 1. Get a Free Groq API Key
- Go to [console.groq.com](https://console.groq.com)
- Sign up or log in, then create an API key under **API Keys** *(free, ~2 minutes)*.

### 2. Launch Backend Server
```bash
cd Frontend_BackEnd/backend

# Copy backend env and set GROQ_API_KEY=your_key_here & USE_REAL_DATA=true
cp .env.example .env

# Install Python packages and start FastAPI
pip install -r requirements.txt
python seed.py
uvicorn main:app --reload
```

---

## Features

- **CRM Table View**: Search 10,000 customers, filter by risk tier, view summary metrics, update retention status inline.
- **Customer Detail View**: Real-time risk gauge, SHAP drivers with direction arrows, K-Means segment badges.
- **AI Retention Actions**: Server-side Groq LLM email generation and rep talking point call scripts.
