/**
 * api/client.js
 *
 * All HTTP calls to the FastAPI backend live here.
 * The frontend NEVER calls Groq directly — LLM calls happen server-side only.
 *
 * Base URL is pulled from the Vite env var, with a safe fallback for dev.
 */

const BASE_URL = import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000";

/**
 * Shared fetch wrapper — throws a structured Error on non-2xx responses.
 * @param {string} path
 * @param {RequestInit} options
 */
async function apiFetch(path, options = {}) {
  const url = `${BASE_URL}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail ?? detail;
    } catch {
      // ignore JSON parse errors on error responses
    }
    throw new Error(detail);
  }

  return res.json();
}

/** List all customers from the CRM database, sorted by churn probability. */
export async function listCustomers() {
  return apiFetch("/customers?limit=50000");
}

/** Health check endpoint to verify backend ML pipeline connectivity. */
export async function getHealthCheck() {
  return apiFetch("/");
}


/**
 * Get full churn context for one customer.
 * Returns: { prediction, explanation, segment }
 */
export async function getCustomerContext(customerId) {
  return apiFetch(`/customers/${encodeURIComponent(customerId)}/context`);
}

/**
 * Generate a personalised retention email via the LLM (server-side Groq call).
 * Returns: { customer_id, context_used, email: { subject, body } }
 */
export async function generateEmail(customerId) {
  return apiFetch(`/customers/${encodeURIComponent(customerId)}/generate-email`, {
    method: "POST",
  });
}

/**
 * Generate a spoken retention call script via the LLM.
 * Returns: { customer_id, context_used, call_script: string }
 */
export async function generateCallScript(customerId) {
  return apiFetch(
    `/customers/${encodeURIComponent(customerId)}/generate-call-script`,
    { method: "POST" }
  );
}

/**
 * Update a customer's retention status after a rep acts on it.
 * status: "not_contacted" | "email_sent" | "call_scheduled" | "resolved"
 * Returns the updated customer object.
 */
export async function updateStatus(customerId, status) {
  return apiFetch(`/customers/${encodeURIComponent(customerId)}/status`, {
    method: "PATCH",
    body: JSON.stringify({ status }),
  });
}

/**
 * Create a new customer and execute real prediction pipeline immediately.
 * Returns: full CustomerContext { prediction, explanation, segment }
 */
export async function createCustomer(customerData) {
  return apiFetch("/customers", {
    method: "POST",
    body: JSON.stringify(customerData),
  });
}

/**
 * Generate AI Executive Churn Assessment via Groq LLM.
 * Returns: { insight: string }
 */
export async function generateExecutiveInsight(metrics) {
  return apiFetch("/customers/executive-insight", {
    method: "POST",
    body: JSON.stringify(metrics),
  });
}

