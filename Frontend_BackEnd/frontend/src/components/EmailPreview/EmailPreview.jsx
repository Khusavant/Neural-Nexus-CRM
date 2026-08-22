import { useState, useCallback } from "react";
import { generateEmail } from "../../api/client";
import LoadingSpinner from "../LoadingSpinner/LoadingSpinner";
import ErrorBanner from "../ErrorBanner/ErrorBanner";
import styles from "./EmailPreview.module.css";

/**
 * "Generate Retention Email" button + result card.
 * customerId: string
 */
export default function EmailPreview({ customerId }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [email, setEmail] = useState(null);

  const handleGenerate = useCallback(async () => {
    setLoading(true);
    setError(null);
    setEmail(null);
    try {
      const data = await generateEmail(customerId);
      setEmail(data.email);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [customerId]);

  return (
    <div className={styles.wrapper}>
      <button
        id={`btn-generate-email-${customerId}`}
        className={styles.btn}
        onClick={handleGenerate}
        disabled={loading}
      >
        {loading ? "Generating…" : "✉️ Generate Retention Email"}
      </button>

      {loading && <LoadingSpinner label="Drafting email via Groq…" />}
      {error && <ErrorBanner message={error} onRetry={handleGenerate} />}

      {email && (
        <div className={`${styles.card} glass`}>
          <div className={styles.emailHeader}>
            <span className={styles.from}>From: retention@nexustelecom.com</span>
            <span className={styles.subject}>{email.subject}</span>
          </div>
          <hr className={styles.divider} />
          <p className={styles.body}>{email.body}</p>
        </div>
      )}
    </div>
  );
}
