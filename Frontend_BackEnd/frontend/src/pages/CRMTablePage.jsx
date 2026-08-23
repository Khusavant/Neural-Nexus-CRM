import { useEffect, useState, useCallback, useMemo } from "react";
import { UserPlus, Search, X, Users, ShieldAlert, Clock, CheckCircle2, ArrowRight, AlertTriangle, ChevronLeft, ChevronRight } from "lucide-react";
import { listCustomers } from "../api/client";
import CRMTable from "../components/CRMTable/CRMTable";
import Sidebar from "../components/Sidebar/Sidebar";
import StatCard from "../components/StatCard/StatCard";
import AIInsightPanel from "../components/AIInsightPanel/AIInsightPanel";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";
import { TableSkeleton } from "../components/Skeleton/Skeleton";
import AddCustomerModal from "../components/AddCustomerModal/AddCustomerModal";
import styles from "./CRMTablePage.module.css";

const PAGE_SIZE = 15;

/**
 * Main Executive Dashboard Page — Executive overview, high-risk churn priority alert,
 * top priority action queue, and AI insights.
 */
export default function CRMTablePage({ onSelectCustomer, onNavigate }) {
  const [customers, setCustomers] = useState([]);
  const [loading, setLoading]     = useState(true);
  const [error, setError]         = useState(null);
  const [isAddModalOpen, setIsAddModalOpen] = useState(false);

  const [searchTerm, setSearchTerm] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [currentPage, setCurrentPage] = useState(1);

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

  const handleStatusChanged = useCallback((updated) => {
    setCustomers((prev) =>
      prev.map((c) => (c.customer_id === updated.customer_id ? updated : c))
    );
  }, []);

  const filteredCustomers = useMemo(() => {
    return customers.filter((c) => {
      const matchesSearch =
        c.customer_id.toLowerCase().includes(searchTerm.toLowerCase()) ||
        c.name.toLowerCase().includes(searchTerm.toLowerCase());
      const matchesRisk =
        riskFilter === "All" || c.risk_tier.toLowerCase() === riskFilter.toLowerCase();
      return matchesSearch && matchesRisk;
    });
  }, [customers, searchTerm, riskFilter]);

  useEffect(() => {
    setCurrentPage(1);
  }, [searchTerm, riskFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredCustomers.length / PAGE_SIZE));
  const paginatedCustomers = useMemo(() => {
    const start = (currentPage - 1) * PAGE_SIZE;
    return filteredCustomers.slice(start, start + PAGE_SIZE);
  }, [filteredCustomers, currentPage]);

  const stats = useMemo(() => {
    const total = customers.length;
    const highCustomers = customers.filter((c) => c.risk_tier?.toLowerCase() === "high");
    const high = highCustomers.length;
    const notContacted = customers.filter((c) => c.retention_status === "not_contacted").length;
    const resolved = customers.filter((c) => c.retention_status === "resolved").length;

    let rawAtRiskRev = 0;
    highCustomers.forEach((c) => {
      let mc = 65.0;
      if (c.features_json) {
        try {
          const parsed = JSON.parse(c.features_json);
          if (parsed.MonthlyCharges !== undefined) mc = Number(parsed.MonthlyCharges);
        } catch (e) {}
      }
      rawAtRiskRev += mc * (c.churn_probability || 0);
    });

    return {
      total,
      high,
      notContacted,
      resolved,
      atRiskRevenueK: (rawAtRiskRev / 1000).toFixed(1),
    };
  }, [customers]);

  return (
    <div className={styles.dashboardContainer}>
      {/* 1. Left Sidebar Navigation */}
      <Sidebar activeTab="dashboard" onTabSelect={onNavigate} />

      {/* 2. Center Main Dashboard Area */}
      <div className={styles.mainContent}>
        {/* Header */}
        <header className={styles.header}>
          <div>
            <h1 className={styles.title}>Neural Nexus Executive Dashboard</h1>
            <p className={styles.subtitle}>
              Executive overview of {stats.total.toLocaleString()} accounts, high-risk churn alerts, and retention engagement
            </p>
          </div>
          <button
            className={styles.addCustomerBtn}
            onClick={() => setIsAddModalOpen(true)}
          >
            <UserPlus size={16} style={{ marginRight: 6 }} /> Add New Customer
          </button>
        </header>

        <AddCustomerModal
          isOpen={isAddModalOpen}
          onClose={() => setIsAddModalOpen(false)}
          onSuccess={async (newCustomerId) => {
            setIsAddModalOpen(false);
            await fetchCustomers();
            onSelectCustomer(newCustomerId);
          }}
        />

        {/* Top Summary Stat Cards */}
        {!loading && !error && (
          <div className={styles.statsGrid}>
            <StatCard
              title="Total Active Accounts"
              value={stats.total}
              variant="default"
              icon={Users}
              trend="up"
            />
            <StatCard
              title="High Risk Accounts"
              value={stats.high}
              variant="highRisk"
              icon={ShieldAlert}
              trend="down"
            />
            <StatCard
              title="Not Yet Contacted"
              value={stats.notContacted}
              variant="warn"
              icon={Clock}
              trend="down"
            />
            <StatCard
              title="Retention Resolved"
              value={stats.resolved}
              variant="resolved"
              icon={CheckCircle2}
              trend="up"
            />
          </div>
        )}

        {/* High Risk Priority Alert Banner */}
        {!loading && !error && (
          <div className={styles.priorityBanner}>
            <div className={styles.bannerInfo}>
              <div className={styles.bannerIcon}>
                <AlertTriangle size={18} />
              </div>
              <div>
                <h4 className={styles.bannerTitle}>Priority Retention Queue</h4>
                <p className={styles.bannerSub}>
                  {stats.high.toLocaleString()} High-Risk accounts require active outreach (${stats.atRiskRevenueK}K/mo at-risk recurring revenue).
                </p>
              </div>
            </div>
            <button
              className={styles.directoryLinkBtn}
              onClick={() => onNavigate && onNavigate("customers")}
            >
              Open Full Directory <ArrowRight size={14} style={{ marginLeft: 6 }} />
            </button>
          </div>
        )}

        {/* Controls Bar: Quick Search & Tier Filter */}
        {!loading && !error && (
          <div className={styles.controlsBar}>
            <div className={styles.searchGroup}>
              <span className={styles.searchIcon}>
                <Search size={15} />
              </span>
              <input
                type="text"
                placeholder="Quick search active accounts..."
                className={styles.searchInput}
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
              />
              {searchTerm && (
                <button className={styles.clearSearch} onClick={() => setSearchTerm("")}>
                  <X size={14} />
                </button>
              )}
            </div>

            <div className={styles.filterGroup}>
              <label className={styles.filterLabel}>Risk Tier:</label>
              <select
                className={styles.filterSelect}
                value={riskFilter}
                onChange={(e) => setRiskFilter(e.target.value)}
              >
                <option value="All">All Tiers</option>
                <option value="High">High Risk Only</option>
                <option value="Medium">Medium Risk</option>
                <option value="Low">Low Risk</option>
              </select>
            </div>
          </div>
        )}

        {/* Main Priority Action Queue Table */}
        <main className={styles.tableSection}>
          {loading && <TableSkeleton rows={6} />}
          {error && <ErrorBanner message={error} onRetry={fetchCustomers} />}

          {!loading && !error && customers.length === 0 && (
            <p className={styles.empty}>
              No customers found. Run <code>python seed.py</code> in the backend to seed demo data.
            </p>
          )}

          {!loading && !error && filteredCustomers.length === 0 && customers.length > 0 && (
            <p className={styles.empty}>
              No accounts match search query "{searchTerm}".
            </p>
          )}

          {!loading && !error && paginatedCustomers.length > 0 && (
            <>
              <CRMTable
                customers={paginatedCustomers}
                onSelectCustomer={onSelectCustomer}
                onStatusChanged={handleStatusChanged}
              />

              {/* Pagination Controls */}
              <div className={styles.paginationBar}>
                <span className={styles.pageInfo}>
                  Showing <strong>{((currentPage - 1) * PAGE_SIZE) + 1}</strong>–
                  <strong>{Math.min(currentPage * PAGE_SIZE, filteredCustomers.length)}</strong> of{" "}
                  <strong>{filteredCustomers.length.toLocaleString()}</strong> priority accounts
                </span>

                <div className={styles.pageButtons}>
                  <button
                    className={styles.pageBtn}
                    disabled={currentPage === 1}
                    onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                  >
                    <ChevronLeft size={16} /> Previous
                  </button>

                  <span className={styles.pageNum}>
                    Page {currentPage} of {totalPages}
                  </span>

                  <button
                    className={styles.pageBtn}
                    disabled={currentPage >= totalPages}
                    onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                  >
                    Next <ChevronRight size={16} />
                  </button>
                </div>
              </div>
            </>
          )}
        </main>

        <footer className={styles.footer}>
          <span>Neural Nexus CRM · Executive Overview</span>
          <span className={styles.hint}>Click any customer row to generate retention email & call script →</span>
        </footer>
      </div>

      {/* 3. Right AI Insight Panel */}
      <AIInsightPanel customers={customers} />
    </div>
  );
}
