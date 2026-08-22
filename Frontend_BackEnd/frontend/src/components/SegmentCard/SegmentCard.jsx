import styles from "./SegmentCard.module.css";

const SEGMENT_ICONS = {
  "Price-sensitive long-tenure": "💰",
  "New high-risk onboarders":    "🚨",
  "Loyal bundle users":          "⭐",
  "Service-frustrated":          "🔧",
};

/**
 * segment: { id, name, description }
 */
export default function SegmentCard({ segment }) {
  const icon = SEGMENT_ICONS[segment.name] ?? "📊";
  return (
    <div className={`${styles.card} glass`}>
      <h2 className={styles.title}>Customer Segment</h2>
      <div className={styles.body}>
        <span className={styles.icon}>{icon}</span>
        <div className={styles.text}>
          <p className={styles.name}>{segment.name}</p>
          <p className={styles.desc}>{segment.description}</p>
        </div>
      </div>
    </div>
  );
}
