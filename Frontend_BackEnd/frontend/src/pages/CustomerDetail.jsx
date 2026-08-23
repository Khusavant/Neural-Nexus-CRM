import { useEffect, useState, useCallback } from "react";
import { ArrowLeft } from "lucide-react";
import { getCustomerContext } from "../api/client";
import Sidebar from "../components/Sidebar/Sidebar";
import RiskCard from "../components/RiskCard/RiskCard";
import FactorsList from "../components/FactorsList/FactorsList";
import SegmentCard from "../components/SegmentCard/SegmentCard";
import EmailPreview from "../components/EmailPreview/EmailPreview";
import CallScriptPreview from "../components/CallScriptPreview/CallScriptPreview";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";
import { DetailSkeleton } from "../components/Skeleton/Skeleton";
import LogoIcon from "../components/LogoIcon/LogoIcon";
import styles from "./CustomerDetail.module.css";

/**
 * Customer detail view — shown when user selects a customer from CRM table/directory.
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
    <div className={styles.dashboardContainer}>
      {/* Sidebar Navigation */}
      <Sidebar activeTab="customers" onTabSelect={onBack} />

      {/* Main Content Area */}
      <div className={styles.mainContent}>
        {/* Top nav / breadcrumb */}
        <header className={styles.header}>
          <button id="btn-back" className={styles.backBtn} onClick={onBack}>
            <ArrowLeft size={15} style={{ marginRight: 6 }} /> Back to CRM
          </button>
          <div className={styles.headerTitle}>
            <LogoIcon size={24} />
            <span className={styles.brandName}>Neural Nexus CRM</span>
            <span className={styles.separator}>/</span>
            <span className={styles.customerId}>{customerId}</span>
          </div>
        </header>

        {loading && <DetailSkeleton />}
        {error   && <ErrorBanner message={error} onRetry={fetchContext} />}

        {context && (
          <div className={styles.detailBody}>
            {/* Top row: 2-column rebalanced risk summary + SHAP factors */}
            <div className={styles.topRow}>
              <div className={styles.leftCol}>
                <RiskCard prediction={context.prediction} />
                <SegmentCard segment={context.segment} />
              </div>
              <div className={styles.rightCol}>
                <FactorsList explanation={context.explanation} />
              </div>
            </div>

            {/* Bottom section: Retention Actions */}
            <div className={styles.actionsSection}>
              <h2 className={styles.sectionTitle}>RETENTION ACTIONS</h2>
              <div className={styles.actionsRow}>
                <div className={styles.actionCard}>
                  <EmailPreview customerId={customerId} />
                </div>
                <div className={styles.actionCard}>
                  <CallScriptPreview customerId={customerId} />
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

