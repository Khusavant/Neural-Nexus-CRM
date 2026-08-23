import styles from "./StatCard.module.css";

/**
 * Modular StatCard featuring a title, live value, and icon badge.
 */
export default function StatCard({ title, value, variant = "default", icon: Icon, trend = "up" }) {
  return (
    <div className={`${styles.card} ${styles[variant]}`}>
      <div className={styles.topRow}>
        <div className={styles.iconWrap}>
          {Icon && <Icon size={16} />}
        </div>
        <div className={styles.trendWrap}>
          <span className={styles.trendArrow}>{trend === "up" ? "↑" : "↓"}</span>
        </div>
      </div>

      <div className={styles.mainRow}>
        <div className={styles.valGroup}>
          <span className={styles.value}>{value.toLocaleString()}</span>
          <span className={styles.title}>{title}</span>
        </div>
      </div>
    </div>
  );
}
