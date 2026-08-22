import { useEffect, useState, useCallback } from "react";
import { getCustomerContext } from "../api/client";
import RiskCard from "../components/RiskCard/RiskCard";
import FactorsList from "../components/FactorsList/FactorsList";
import SegmentCard from "../components/SegmentCard/SegmentCard";
import EmailPreview from "../components/EmailPreview/EmailPreview";
import CallScriptPreview from "../components/CallScriptPreview/CallScriptPreview";
import LoadingSpinner from "../components/LoadingSpinner/LoadingSpinner";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";
import LogoIcon from "../components/LogoIcon/LogoIcon";
import styles from "./CustomerDetail.module.css";

/**
 * Customer detail view — shown when user clicks a row in the CRM table.
 * Props:
 *   customerId: string
 *   onBack: () => void
 */
export default function CustomerDetail({ customerId, onBack }) {
  const [context, setContext]   = useState(null);
  const [loading, setLoading]   = useState(true);
  const [error, setError]       = useState(null);

  const fetchContext = useCallback(async () => {
    setLoading(true);
    setError(null);
    setContext(null);
    try {
      const data = await getCustomerContext(customerId);
      setContext(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [customerId]);

  useEffect(() => { fetchContext(); }, [fetchContext]);

  return (
    <div className={styles.page}>
      {/* Top nav */}
      <header className={styles.header}>
        <button id="btn-back" className={styles.backBtn} onClick={onBack}>
          ← Back to CRM
        </button>
        <div className={styles.headerTitle}>
          <LogoIcon size={24} />
          <span>Neural Nexus CRM</span>
          <span className={styles.separator}>/</span>
          <span className={styles.customerId}>{customerId}</span>
        </div>
      </header>

      {loading && <LoadingSpinner size="lg" label="Loading customer context…" />}
      {error   && <ErrorBanner message={error} onRetry={fetchContext} />}

      {context && (
        <>
          {/* Top row: risk + segment */}
          <div className={styles.topRow}>
            <RiskCard prediction={context.prediction} />
            <SegmentCard segment={context.segment} />
            <FactorsList explanation={context.explanation} />
          </div>

          {/* Bottom row: LLM actions */}
          <div className={styles.actionsSection}>
            <h2 className={styles.sectionTitle}>Retention Actions</h2>
            <div className={styles.actionsRow}>
              <div className={styles.actionCard}>
                <EmailPreview customerId={customerId} />
              </div>
              <div className={styles.actionCard}>
                <CallScriptPreview customerId={customerId} />
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
