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
  let errorDetail = "";

  try {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json" },
      ...options,
    });

    if (!res.ok) {
      try {
        const body = await res.json();
        errorDetail = body.detail ?? `HTTP ${res.status}`;
      } catch {
        errorDetail = `HTTP ${res.status}`;
      }
      throw new Error(errorDetail);
    }

    return res.json();
  } catch (err) {
    // Handle network errors or other fetch failures
    if (err instanceof TypeError) {
      throw new Error("Network error - unable to reach the backend API. Please ensure the backend server is running.");
    }
    throw err;
  }
}

/** List customers from the CRM database with optional pagination, search, filters, and sort params. */
export async function listCustomers(params = {}) {
  const query = new URLSearchParams();
  if (params.page) query.append("page", params.page);
  if (params.page_size) query.append("page_size", params.page_size);
  if (params.search) query.append("search", params.search);
  if (params.risk_tier) query.append("risk_tier", params.risk_tier);
  if (params.segment_name) query.append("segment_name", params.segment_name);
  if (params.retention_status) query.append("retention_status", params.retention_status);
  if (params.sort_by) query.append("sort_by", params.sort_by);
  if (params.sort_order) query.append("sort_order", params.sort_order);

  const queryString = query.toString();
  return apiFetch(`/customers${queryString ? `?${queryString}` : ""}`);
}

/** Get global customer statistics for summary cards and AI insight panel. */
export async function getCustomerStats() {
  return apiFetch("/customers/stats");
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

