import { ShieldAlert } from "lucide-react";
import styles from "./RiskCard.module.css";

const TIER_LABEL = { high: "High Risk", medium: "Medium Risk", low: "Low Risk" };
const TIER_CLS   = { high: "high",      medium: "medium",      low: "low" };

/**
 * Displays churn probability as a CSS arc gauge + risk tier badge.
 * prediction: { customer_id, churn_probability, risk_tier }
 */
export default function RiskCard({ prediction }) {
  const { churn_probability, risk_tier } = prediction;
  const pct    = Math.round(churn_probability * 100);
  const tier   = risk_tier.toLowerCase();
  const degVal = pct * 1.8; // 0–100% → 0–180deg for a half-circle gauge

  return (
    <div className={`${styles.card} glass`}>
      <h2 className={styles.title}>
        <ShieldAlert size={18} style={{ marginRight: 8, verticalAlign: "text-bottom" }} />
        Churn Risk
      </h2>


      {/* Arc gauge */}
      <div className={styles.gaugeWrap}>
        <div className={styles.gaugeOuter}>
          <div
            className={`${styles.gaugeFill} ${styles[TIER_CLS[tier]]}`}
            style={{ "--deg": `${degVal}deg` }}
          />
          <div className={styles.gaugeInner}>
            <span className={`${styles.pct} ${styles[TIER_CLS[tier]]}`}>{pct}%</span>
            <span className={styles.pctLabel}>churn prob.</span>
          </div>
        </div>
      </div>

      <span className={`${styles.tierBadge} ${styles[TIER_CLS[tier]]}`}>
        {TIER_LABEL[tier] ?? risk_tier}
      </span>
    </div>
  );
}
