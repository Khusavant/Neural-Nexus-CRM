import { useState, useMemo } from "react";
import { Sparkles, Layers } from "lucide-react";
import styles from "./AIInsightPanel.module.css";

/**
 * AI Insight Panel — Classic Floating Glassmorphism Drawer with Smooth Hover Pop-up
 */
export default function AIInsightPanel({ customers = [], stats = null }) {
  const [isHovered, setIsHovered] = useState(false);

  const insights = useMemo(() => {
    if (stats && stats.total > 0) {
      return {
        total: stats.total,
        highPct: Math.round((stats.high / stats.total) * 100),
        medPct: Math.round((stats.medium / stats.total) * 100),
        lowPct: Math.round((stats.low / stats.total) * 100),
        topRiskSegment: stats.top_risk_segment || "Standard",
        topSegmentPct: stats.top_segment_pct || 0,
        engagementRate: stats.engagement_rate || 0,
        avgRiskScore: stats.avg_risk_score || "0.0",
      };
    }

    if (!customers || customers.length === 0) {
      return {
        total: 0,
        highPct: 0,
        medPct: 0,
        lowPct: 0,
        topRiskSegment: "None",
        topSegmentPct: 0,
        engagementRate: 0,
        avgRiskScore: 0,
      };
    }

    const total = customers.length;
    const highCount = customers.filter((c) => c.risk_tier?.toLowerCase() === "high").length;
    const medCount = customers.filter((c) => c.risk_tier?.toLowerCase() === "medium").length;
    const lowCount = customers.filter((c) => c.risk_tier?.toLowerCase() === "low").length;

    const highCustomers = customers.filter((c) => c.risk_tier?.toLowerCase() === "high");
    const segmentCounts = {};
    highCustomers.forEach((c) => {
      const seg = c.segment_name || "Standard";
      segmentCounts[seg] = (segmentCounts[seg] || 0) + 1;
    });

    let topRiskSegment = "Standard";
    let maxCount = 0;
    Object.entries(segmentCounts).forEach(([seg, count]) => {
      if (count > maxCount) {
        maxCount = count;
        topRiskSegment = seg;
      }
    });

    const contactedCount = customers.filter((c) => c.retention_status !== "not_contacted").length;
    const sumProb = customers.reduce((acc, c) => acc + (c.churn_probability || 0), 0);

    return {
      total,
      highPct: Math.round((highCount / total) * 100),
      medPct: Math.round((medCount / total) * 100),
      lowPct: Math.round((lowCount / total) * 100),
      topRiskSegment,
      topSegmentPct: highCustomers.length > 0 ? Math.round((maxCount / highCustomers.length) * 100) : 0,
      engagementRate: Math.round((contactedCount / total) * 100),
      avgRiskScore: (sumProb / total * 100).toFixed(1),
    };
  }, [customers, stats]);

  return (
    <div
      className={`${styles.container} ${isHovered ? styles.expanded : styles.collapsed}`}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
    >
      {/* Floating Pill Badge when collapsed */}
      {!isHovered && (
        <div className={styles.floatingBadge}>
          <Sparkles size={15} className={styles.sparkleGlow} />
          <span>AI Insights</span>
        </div>
      )}

      {/* Expanded Glass Drawer */}
      {isHovered && (
        <div className={styles.drawerContent}>
          <div className={styles.header}>
            <div className={styles.sparkleIcon}>
              <Sparkles size={16} />
            </div>
            <h3 className={styles.title}>AI Insight</h3>
          </div>

          <div className={styles.section}>
            <p className={styles.sectionTitle}>Top Churn Drivers Summary:</p>
            <div className={styles.insightCard}>
              <div className={styles.cardRow}>
                <span className={styles.label}>
                  <Layers size={13} style={{ marginRight: 6 }} /> Top At-Risk Segment
                </span>
                <span className={styles.badgeVal}>{insights.topSegmentPct}%</span>
              </div>
              <p className={styles.segmentName}>{insights.topRiskSegment}</p>
              <p className={styles.subtext}>
                Accounts in this cluster carry the highest concentration of high churn risk profiles.
              </p>
            </div>
          </div>

          <div className={styles.section}>
            <p className={styles.sectionTitle}>Dataset Risk Breakdown:</p>

            <div className={styles.riskItem}>
              <div className={styles.riskRow}>
                <span className={styles.riskDotHigh} />
                <span className={styles.riskLabel}>High Risk ({insights.highPct}%)</span>
                <span className={styles.riskVal}>{insights.highPct}%</span>
              </div>
              <div className={styles.barTrack}>
                <div className={styles.barHigh} style={{ width: `${insights.highPct}%` }} />
              </div>
            </div>

            <div className={styles.riskItem}>
              <div className={styles.riskRow}>
                <span className={styles.riskDotMed} />
                <span className={styles.riskLabel}>Medium Risk ({insights.medPct}%)</span>
                <span className={styles.riskVal}>{insights.medPct}%</span>
              </div>
              <div className={styles.barTrack}>
                <div className={styles.barMed} style={{ width: `${insights.medPct}%` }} />
              </div>
            </div>

            <div className={styles.riskItem}>
              <div className={styles.riskRow}>
                <span className={styles.riskDotLow} />
                <span className={styles.riskLabel}>Low Risk ({insights.lowPct}%)</span>
                <span className={styles.riskVal}>{insights.lowPct}%</span>
              </div>
              <div className={styles.barTrack}>
                <div className={styles.barLow} style={{ width: `${insights.lowPct}%` }} />
              </div>
            </div>
          </div>

          <div className={styles.section}>
            <p className={styles.sectionTitle}>Retention Health Metrics:</p>
            <div className={styles.metricGrid}>
              <div className={styles.metricBox}>
                <span className={styles.metricVal}>{insights.engagementRate}%</span>
                <span className={styles.metricLabel}>Contact Engagement</span>
              </div>
              <div className={styles.metricBox}>
                <span className={styles.metricVal}>{insights.avgRiskScore}%</span>
                <span className={styles.metricLabel}>Avg Risk Score</span>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
