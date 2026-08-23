import { TrendingUp, TrendingDown, AlertCircle } from "lucide-react";
import styles from "./FactorsList.module.css";

/**
 * Renders the top SHAP factors for a customer.
 * positive impact = increases churn risk
 * negative impact = decreases churn risk
 */
export default function FactorsList({ explanation }) {
  const { top_factors } = explanation;
  const maxAbs = Math.max(...top_factors.map((f) => Math.abs(f.impact)));

  return (
    <div className={`${styles.card} glass`}>
      <h2 className={styles.title}>
        <AlertCircle size={18} style={{ marginRight: 8, verticalAlign: "text-bottom" }} />
        Top Risk Factors
      </h2>
      <ul className={styles.list}>
        {top_factors.map((factor) => {
          const isRisk = factor.impact > 0;
          const barPct = Math.round((Math.abs(factor.impact) / maxAbs) * 100);
          return (
            <li key={factor.feature} className={styles.item}>
              <div className={styles.row}>
                <span className={`${styles.arrow} ${isRisk ? styles.up : styles.down}`}>
                  {isRisk ? <TrendingUp size={14} /> : <TrendingDown size={14} />}
                </span>

                <span className={styles.meaning}>{factor.business_meaning}</span>
                <span className={`${styles.impact} ${isRisk ? styles.impactUp : styles.impactDown}`}>
                  {isRisk ? "+" : ""}{factor.impact.toFixed(2)}
                </span>
              </div>
              {/* Mini bar showing relative magnitude */}
              <div className={styles.barTrack}>
                <div
                  className={`${styles.bar} ${isRisk ? styles.barUp : styles.barDown}`}
                  style={{ width: `${barPct}%` }}
                />
              </div>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
