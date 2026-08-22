import styles from "./LoadingSpinner.module.css";

export default function LoadingSpinner({ size = "md", label = "Loading…" }) {
  return (
    <div className={styles.wrapper} role="status" aria-label={label}>
      <div className={`${styles.spinner} ${styles[size]}`} />
      {label && <span className={styles.label}>{label}</span>}
    </div>
  );
}
