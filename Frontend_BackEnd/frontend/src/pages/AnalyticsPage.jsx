import { useEffect, useState, useCallback, useMemo } from "react";
import { Sparkles, TrendingUp, AlertTriangle, ShieldAlert, DollarSign, Activity, PieChart, BarChart2 } from "lucide-react";
import { listCustomers, generateExecutiveInsight } from "../api/client";
import Sidebar from "../components/Sidebar/Sidebar";
import StatCard from "../components/StatCard/StatCard";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";
import { TableSkeleton } from "../components/Skeleton/Skeleton";
import { useToast } from "../components/Toast/ToastContext";
import styles from "./AnalyticsPage.module.css";

export default function AnalyticsPage({ onNavigate }) {
  const [customers, setCustomers] = useState([]);
  const [loading, setLoading]     = useState(true);
  const [error, setError]         = useState(null);
  const [aiInsight, setAiInsight] = useState(null);
  const [loadingInsight, setLoadingInsight] = useState(false);
  const { addToast } = useToast();

  const fetchCustomers = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await listCustomers();
      setCustomers(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { fetchCustomers(); }, [fetchCustomers]);

  // Derived real analytics computations
  const analytics = useMemo(() => {
    if (!customers || customers.length === 0) {
      return {
        total: 0,
        highCount: 0,
        medCount: 0,
        lowCount: 0,
        highPct: 0,
        medPct: 0,
        lowPct: 0,
        retentionRate: 0,
        atRiskRevenue: 0,
        avgMonthlyBill: 0,
        segments: [],
        drivers: [],
      };
    }

    const total = customers.length;
    const highCustomers = customers.filter((c) => c.risk_tier?.toLowerCase() === "high");
    const medCustomers  = customers.filter((c) => c.risk_tier?.toLowerCase() === "medium");
    const lowCustomers  = customers.filter((c) => c.risk_tier?.toLowerCase() === "low");

    const highCount = highCustomers.length;
    const medCount  = medCustomers.length;
    const lowCount  = lowCustomers.length;

    const highPct = (highCount / total) * 100;
    const medPct  = (medCount / total) * 100;
    const lowPct  = (lowCount / total) * 100;

    const sumProb = customers.reduce((acc, c) => acc + (c.churn_probability || 0), 0);
    const avgProb = sumProb / total;
    const retentionRate = (1 - avgProb) * 100;

    // Helper to safely parse features_json
    const getFeatures = (c) => {
      if (!c || !c.features_json) return {};
      if (typeof c.features_json === "object") return c.features_json;
      try { return JSON.parse(c.features_json); } catch (e) { return {}; }
    };

    // Real Avg Monthly Bill from c.features_json
    let totalMonthlyCharges = 0;
    customers.forEach((c) => {
      const f = getFeatures(c);
      const mc = f.MonthlyCharges !== undefined ? Number(f.MonthlyCharges) : 65.0;
      totalMonthlyCharges += mc;
    });
    const avgMonthlyBill = (totalMonthlyCharges / total).toFixed(2);

    // Real At-Risk Revenue: sum(MonthlyCharges * churn_probability) for high-risk accounts
    let rawAtRiskRev = 0;
    highCustomers.forEach((c) => {
      const f = getFeatures(c);
      const mc = f.MonthlyCharges !== undefined ? Number(f.MonthlyCharges) : 65.0;
      rawAtRiskRev += mc * (c.churn_probability || 0);
    });

    // Real Churn Drivers computed dynamically across High-Risk accounts
    let tenureCount = 0;
    let lowCsatCount = 0;
    let mtmContractCount = 0;
    let complaintCount = 0;

    highCustomers.forEach((c) => {
      const f = getFeatures(c);
      if (f.Tenure_Months !== undefined && Number(f.Tenure_Months) < 12) tenureCount++;
      if (f.CustomerSatisfactionScore !== undefined && Number(f.CustomerSatisfactionScore) <= 3.0) lowCsatCount++;
      if (f.ContractType === "Month-to-Month") mtmContractCount++;
      if ((f.NumComplaints !== undefined && Number(f.NumComplaints) > 0) || (f.BillingComplaintsCount !== undefined && Number(f.BillingComplaintsCount) > 0)) complaintCount++;
    });

    const hTotal = Math.max(1, highCount);
    const drivers = [
      { label: "Customer complaints & support escalations", pct: Number(((complaintCount / hTotal) * 100).toFixed(1)) },
      { label: "Low satisfaction rating (CSAT ≤ 3.0)", pct: Number(((lowCsatCount / hTotal) * 100).toFixed(1)) },
      { label: "Lack of long-term contract (Month-to-Month)", pct: Number(((mtmContractCount / hTotal) * 100).toFixed(1)) },
      { label: "Short customer tenure (<12 months)", pct: Number(((tenureCount / hTotal) * 100).toFixed(1)) },
    ].sort((a, b) => b.pct - a.pct);

    // Segment counts
    const segMap = {};
    customers.forEach((c) => {
      const seg = c.segment_name || "Standard";
      segMap[seg] = (segMap[seg] || 0) + 1;
    });

    const segments = Object.entries(segMap).map(([name, count]) => ({
      name,
      count,
      pct: (count / total * 100).toFixed(1),
    })).sort((a, b) => b.count - a.count);

    return {
      total,
      highCount,
      medCount,
      lowCount,
      highPct: highPct.toFixed(1),
      medPct: medPct.toFixed(1),
      lowPct: lowPct.toFixed(1),
      retentionRate: retentionRate.toFixed(1),
      atRiskRevenue: (rawAtRiskRev / 1000).toFixed(1), // $K
      avgMonthlyBill,
      segments,
      drivers,
    };
  }, [customers]);

  const handleGenerateAIInsight = async () => {
    setLoadingInsight(true);
    try {
      const metrics = {
        total: analytics.total,
        highCount: analytics.highCount,
        highPct: analytics.highPct,
        atRiskRevenue: analytics.atRiskRevenue,
        topSegment: analytics.segments[0]?.name || "High-Value Enterprise",
      };
      const res = await generateExecutiveInsight(metrics);
      setAiInsight(res.insight);
      addToast("Executive AI Churn Assessment updated via Groq LLM!", "success");
    } catch (err) {
      addToast(`AI Generation Error: ${err.message}`, "error");
    } finally {
      setLoadingInsight(false);
    }
  };

  return (
    <div className={styles.dashboardContainer}>
      <Sidebar activeTab="analytics" onTabSelect={onNavigate} />

      <div className={styles.mainContent}>
        {/* Header */}
        <header className={styles.header}>
          <div>
            <h1 className={styles.title}>Analytics & Churn Insights</h1>
            <p className={styles.subtitle}>
              Deep dive into risk distributions, segment breakdowns, and aggregated churn drivers
            </p>
          </div>
          <button
            className={styles.insightBtn}
            onClick={handleGenerateAIInsight}
            disabled={loadingInsight || loading}
          >
            <Sparkles size={16} style={{ marginRight: 6 }} />
            {loadingInsight ? "Analyzing dataset…" : "Generate AI Insights"}
          </button>
        </header>

        {loading && <TableSkeleton rows={6} />}
        {error && <ErrorBanner message={error} onRetry={fetchCustomers} />}

        {!loading && !error && customers.length > 0 && (
          <>
            {/* Top Stat Cards */}
            <div className={styles.statsGrid}>
              <StatCard
                title="High Risk Churn Rate"
                value={`${analytics.highPct}%`}
                variant="highRisk"
                icon={ShieldAlert}
                trend="down"
              />
              <StatCard
                title="Avg Monthly Bill"
                value={`$${analytics.avgMonthlyBill}`}
                variant="default"
                icon={DollarSign}
                trend="up"
              />
              <StatCard
                title="Retention Rate (1 - Churn)"
                value={`${analytics.retentionRate}%`}
                variant="resolved"
                icon={Activity}
                trend="up"
              />
              <StatCard
                title="At-Risk Recurring Revenue"
                value={`$${analytics.atRiskRevenue}K/mo`}
                variant="warn"
                icon={AlertTriangle}
                trend="down"
              />
            </div>

            {/* AI Insight Box Banner */}
            {aiInsight && (
              <div className={styles.aiInsightBanner}>
                <div className={styles.aiIconWrap}>
                  <Sparkles size={20} />
                </div>
                <div className={styles.aiTextGroup}>
                  <h4 className={styles.aiTitle}>AI Executive Churn Insight</h4>
                  <p className={styles.aiBody}>{aiInsight}</p>
                </div>
              </div>
            )}

            {/* Main Analytics Grid */}
            <div className={styles.analyticsGrid}>
              {/* Card 1: Churn Risk Tier Distribution */}
              <div className={`${styles.card} glass`}>
                <div className={styles.cardHeader}>
                  <h3 className={styles.cardTitle}>
                    <BarChart2 size={18} style={{ marginRight: 8 }} />
                    Dataset Churn Risk Distribution
                  </h3>
                  <span className={styles.cardBadge}>Real DB Data</span>
                </div>
                <p className={styles.cardSub}>
                  Breakdown across {analytics.total.toLocaleString()} customer records in crm.db
                </p>

                <div className={styles.distBarGroup}>
                  <div className={styles.distBarTrack}>
                    <div className={styles.distBarHigh} style={{ width: `${analytics.highPct}%` }} title={`High Risk: ${analytics.highPct}%`} />
                    <div className={styles.distBarMed}  style={{ width: `${analytics.medPct}%` }}  title={`Medium Risk: ${analytics.medPct}%`} />
                    <div className={styles.distBarLow}  style={{ width: `${analytics.lowPct}%` }}  title={`Low Risk: ${analytics.lowPct}%`} />
                  </div>
                  <div className={styles.distLegend}>
                    <div className={styles.legendItem}>
                      <span className={styles.dotHigh} /> High Risk: <strong>{analytics.highPct}%</strong> ({analytics.highCount.toLocaleString()})
                    </div>
                    <div className={styles.legendItem}>
                      <span className={styles.dotMed} /> Medium Risk: <strong>{analytics.medPct}%</strong> ({analytics.medCount.toLocaleString()})
                    </div>
                    <div className={styles.legendItem}>
                      <span className={styles.dotLow} /> Low Risk: <strong>{analytics.lowPct}%</strong> ({analytics.lowCount.toLocaleString()})
                    </div>
                  </div>
                </div>
              </div>

              {/* Card 2: Risk Factor Prevalence */}
              <div className={`${styles.card} glass`}>
                <div className={styles.cardHeader}>
                  <h3 className={styles.cardTitle}>
                    <TrendingUp size={18} style={{ marginRight: 8 }} />
                    Risk Factor Prevalence
                  </h3>
                  <span className={styles.cardBadge}>Dataset Profiles</span>
                </div>
                <p className={styles.cardSub}>Common risk attributes observed across High-Risk accounts based on customer profile patterns</p>

                <div className={styles.driversList}>
                  {analytics.drivers.map((drv) => (
                    <div key={drv.label} className={styles.driverItem}>
                      <div className={styles.driverRow}>
                        <span className={styles.driverLabel}>{drv.label}</span>
                        <span className={styles.driverVal}>{drv.pct}%</span>
                      </div>
                      <div className={styles.driverBarTrack}>
                        <div className={styles.driverBarFill} style={{ width: `${drv.pct}%` }} />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Card 3: Customers by Segment */}
              <div className={`${styles.card} glass`}>
                <div className={styles.cardHeader}>
                  <h3 className={styles.cardTitle}>
                    <PieChart size={18} style={{ marginRight: 8 }} />
                    Customers by K-Means Segment
                  </h3>
                  <span className={styles.cardBadge}>Clustering</span>
                </div>

                <div className={styles.segmentsList}>
                  {analytics.segments.map((seg, idx) => (
                    <div key={seg.name} className={styles.segRow}>
                      <div className={styles.segInfo}>
                        <span className={styles.segIndex}>#{idx + 1}</span>
                        <span className={styles.segName}>{seg.name}</span>
                      </div>
                      <div className={styles.segCountWrap}>
                        <span className={styles.segCount}>{seg.count.toLocaleString()}</span>
                        <span className={styles.segPct}>({seg.pct}%)</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
