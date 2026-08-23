import { useState, useCallback } from "react";
import { PhoneCall, FileText, Copy, Check } from "lucide-react";
import { generateCallScript } from "../../api/client";
import LoadingSpinner from "../LoadingSpinner/LoadingSpinner";
import ErrorBanner from "../ErrorBanner/ErrorBanner";
import { useToast } from "../Toast/ToastContext";
import styles from "./CallScriptPreview.module.css";

/**
 * "Generate Call Script" button + formatted talking points.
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

export default function CallScriptPreview({ customerId }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [script, setScript] = useState(null);
  const [copied, setCopied] = useState(false);
  const { addToast } = useToast();

  const handleGenerate = useCallback(async () => {
    setLoading(true);
    setError(null);
    setScript(null);
    try {
      const data = await generateCallScript(customerId);
      setScript(sanitizePlaceholders(data.call_script));
      addToast("Retention call script generated!", "success");
    } catch (err) {
      setError(err.message);
      addToast(`Failed to generate script: ${err.message}`, "error");
    } finally {
      setLoading(false);
    }
  }, [customerId, addToast]);

  const handleCopy = useCallback(() => {
    if (!script) return;
    navigator.clipboard.writeText(script).then(() => {
      setCopied(true);
      addToast("Call script copied to clipboard!", "info");
      setTimeout(() => setCopied(false), 2000);
    });
  }, [script, addToast]);

  // Split bullet lines for rendering
  const bullets = script
    ? script.split("\n").filter((l) => l.trim().length > 0)
    : [];

  return (
    <div className={styles.wrapper}>
      <button
        id={`btn-generate-script-${customerId}`}
        className={styles.btn}
        onClick={handleGenerate}
        disabled={loading}
      >
        <PhoneCall size={16} style={{ marginRight: 6 }} />
        {loading ? "Writing…" : "Generate Call Script"}
      </button>

      {loading && <LoadingSpinner label="Writing call script via Groq…" />}
      {error && <ErrorBanner message={error} onRetry={handleGenerate} />}

      {script && (
        <div className={`${styles.card} glass`}>
          <div className={styles.cardHeader}>
            <h3 className={styles.cardTitle}>
              <FileText size={16} style={{ marginRight: 6 }} />
              Rep Talking Points
            </h3>
            <button className={styles.copyBtn} onClick={handleCopy}>
              {copied ? (
                <>
                  <Check size={14} style={{ marginRight: 4 }} /> Copied!
                </>
              ) : (
                <>
                  <Copy size={14} style={{ marginRight: 4 }} /> Copy
                </>
              )}
            </button>
          </div>

          <ul className={styles.bulletList}>
            {bullets.map((line, i) => (
              <li key={i} className={styles.bullet}>
                <span className={styles.dot}>•</span>
                <span>{sanitizePlaceholders(line.replace(/^[•\-*]\s*/, ""))}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
