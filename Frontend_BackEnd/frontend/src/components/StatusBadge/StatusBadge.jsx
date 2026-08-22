import styles from "./StatusBadge.module.css";

const RISK_CONFIG = {
  High:   { label: "High",   cls: "high" },
  Medium: { label: "Medium", cls: "medium" },
  Low:    { label: "Low",    cls: "low" },
};

const STATUS_CONFIG = {
  not_contacted:  { label: "Not Contacted",  cls: "notContacted" },
  email_sent:     { label: "Email Sent",     cls: "emailSent" },
  call_scheduled: { label: "Call Scheduled", cls: "callScheduled" },
  resolved:       { label: "Resolved",       cls: "resolved" },
};

/**
 * Displays a coloured pill badge for either a risk tier or a retention status.
 * Pass `type="risk"` or `type="status"` with the corresponding value.
 */
export default function StatusBadge({ type, value }) {
  const config =
    type === "risk" ? RISK_CONFIG[value] : STATUS_CONFIG[value];

  if (!config) return <span className={styles.unknown}>{value}</span>;

  return (
    <span className={`${styles.badge} ${styles[config.cls]}`}>
      {config.label}
    </span>
  );
}
