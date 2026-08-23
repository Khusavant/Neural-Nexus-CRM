import { useState, useCallback } from "react";
import { Mail } from "lucide-react";
import { generateEmail } from "../../api/client";
import LoadingSpinner from "../LoadingSpinner/LoadingSpinner";
import ErrorBanner from "../ErrorBanner/ErrorBanner";
import { useToast } from "../Toast/ToastContext";
import styles from "./EmailPreview.module.css";

/**
 * "Generate Retention Email" button + result card.
 * customerId: string
 */
const sanitizePlaceholders = (str) => {
  if (!str) return "";
  return str
    .replace(/\[(?:Your |My |Our |The )?(?:Company|Telecom|Organization|Brand)(?: Name)?\]/gi, "Neural Nexus Telecom")
    .replace(/\[Company\]/gi, "Neural Nexus Telecom")
    .replace(/\[Company Name\]/gi, "Neural Nexus Telecom")
    .replace(/\[(?:Your |My |Rep |Representative )?(?:Name|Sender|Agent|Title)\]/gi, "your account representative")
    .replace(/\[Customer's Name\]/gi, "Customer's")
    .replace(/\[Customer Name\]/gi, "Customer")
    .replace(/\[Customer\]/gi, "Customer")
    .replace(/\[Name\]/gi, "Customer");
};

export default function EmailPreview({ customerId }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [email, setEmail] = useState(null);
  const { addToast } = useToast();

  const handleGenerate = useCallback(async () => {
    setLoading(true);
    setError(null);
    setEmail(null);
    try {
      const data = await generateEmail(customerId);
      setEmail(data.email);
      addToast("Personalised retention email generated!", "success");
    } catch (err) {
      setError(err.message);
      addToast(`Failed to generate email: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }, [customerId, addToast]);

  return (
    <div className={styles.wrapper}>
      <button
        id={`btn-generate-email-${customerId}`}
        className={styles.btn}
        onClick={handleGenerate}
        disabled={loading}
      >
        <Mail size={16} style={{ marginRight: 6 }} />
        {loading ? "Drafting…" : "Generate Retention Email"}
      </button>

      {loading && <LoadingSpinner label="Drafting email via Groq…" />}
      {error && <ErrorBanner message={error} onRetry={handleGenerate} />}

      {email && (
        <div className={`${styles.card} glass`}>
          <div className={styles.emailHeader}>
            <span className={styles.from}>From: retention@nexustelecom.com</span>
            <span className={styles.subject}>{sanitizePlaceholders(email.subject)}</span>
          </div>
          <hr className={styles.divider} />
          <p className={styles.body}>{sanitizePlaceholders(email.body)}</p>
        </div>
      )}
    </div>
  );
}
