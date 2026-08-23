import { Layers, Award, DollarSign, AlertTriangle, Users } from "lucide-react";
import styles from "./SegmentCard.module.css";

/**
 * segment: { id, name, description }
 */
export default function SegmentCard({ segment }) {
  const getIcon = () => {
    const name = (segment.name || "").toLowerCase();
    if (name.includes("enterprise") || name.includes("high-value")) return <Award size={20} className={styles.iconAccent} />;
    if (name.includes("budget") || name.includes("price")) return <DollarSign size={20} className={styles.iconWarn} />;
    if (name.includes("risk") || name.includes("frustrated")) return <AlertTriangle size={20} className={styles.iconDanger} />;
    return <Users size={20} className={styles.iconAccent} />;
  };

  return (
    <div className={`${styles.card} glass`}>
      <h2 className={styles.title}>
        <Layers size={18} style={{ marginRight: 8, verticalAlign: "text-bottom" }} />
        Customer Segment
      </h2>
      <div className={styles.body}>
        <div className={styles.iconWrap}>{getIcon()}</div>
        <div className={styles.text}>
          <p className={styles.name}>{segment.name}</p>
          <p className={styles.desc}>{segment.description}</p>
        </div>
      </div>
    </div>
  );
}

