import { useState, useCallback } from "react";
import { generateCallScript } from "../../api/client";
import LoadingSpinner from "../LoadingSpinner/LoadingSpinner";
import ErrorBanner from "../ErrorBanner/ErrorBanner";
import styles from "./CallScriptPreview.module.css";

/**
 * "Generate Call Script" button + formatted talking points.
 * customerId: string
 */
export default function CallScriptPreview({ customerId }) {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [script, setScript] = useState(null);
  const [copied, setCopied] = useState(false);

  const handleGenerate = useCallback(async () => {
    setLoading(true);
    setError(null);
    setScript(null);
    try {
      const data = await generateCallScript(customerId);
      setScript(data.call_script);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [customerId]);

  const handleCopy = useCallback(() => {
    if (!script) return;
    navigator.clipboard.writeText(script).then(() => {
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    });
  }, [script]);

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
        {loading ? "Generating…" : "📞 Generate Call Script"}
      </button>

      {loading && <LoadingSpinner label="Writing call script via Groq…" />}
      {error && <ErrorBanner message={error} onRetry={handleGenerate} />}

      {script && (
        <div className={`${styles.card} glass`}>
          <div className={styles.cardHeader}>
            <h3 className={styles.cardTitle}>📋 Rep Talking Points</h3>
            <button className={styles.copyBtn} onClick={handleCopy}>
              {copied ? "✓ Copied!" : "📋 Copy"}
            </button>
          </div>
          <ul className={styles.bulletList}>
            {bullets.map((line, i) => (
              <li key={i} className={styles.bullet}>
                <span className={styles.dot}>•</span>
                <span>{line.replace(/^[•\-*]\s*/, "")}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}
