import styles from "./ErrorBanner.module.css";

export default function ErrorBanner({ message, onRetry }) {
  return (
    <div className={styles.banner} role="alert">
      <span className={styles.icon}>⚠️</span>
      <span className={styles.message}>{message}</span>
      {onRetry && (
        <button className={styles.retry} onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}
