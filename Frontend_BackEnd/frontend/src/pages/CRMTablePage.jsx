import { useEffect, useState, useCallback, useMemo } from "react";
import { listCustomers } from "../api/client";
import CRMTable from "../components/CRMTable/CRMTable";
import LoadingSpinner from "../components/LoadingSpinner/LoadingSpinner";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";
import LogoIcon from "../components/LogoIcon/LogoIcon";
import styles from "./CRMTablePage.module.css";

const PAGE_SIZE = 25;

/**
 * Main landing page — fetches 45,000 customers, provides search, filtering,
 * pagination controls, and renders the CRM table.
 */
export default function CRMTablePage({ onSelectCustomer }) {
  const [customers, setCustomers] = useState([]);
  const [loading, setLoading]     = useState(true);
  const [error, setError]         = useState(null);

  // Search, Filter & Pagination state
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

  // Called when inline status update succeeds
  const handleStatusChanged = useCallback((updated) => {
    setCustomers((prev) =>
      prev.map((c) => (c.customer_id === updated.customer_id ? updated : c))
    );
  }, []);

  // Filter customers by search term and risk tier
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

  // Reset pagination when search/filter changes
  useEffect(() => {
    setCurrentPage(1);
  }, [searchTerm, riskFilter]);

  // Paginated subset for current view
  const totalPages = Math.max(1, Math.ceil(filteredCustomers.length / PAGE_SIZE));
  const paginatedCustomers = useMemo(() => {
    const start = (currentPage - 1) * PAGE_SIZE;
    return filteredCustomers.slice(start, start + PAGE_SIZE);
  }, [filteredCustomers, currentPage]);

  const stats = useMemo(() => ({
    total: customers.length,
    high:  customers.filter((c) => c.risk_tier === "High").length,
    notContacted: customers.filter((c) => c.retention_status === "not_contacted").length,
    resolved: customers.filter((c) => c.retention_status === "resolved").length,
  }), [customers]);

  return (
    <div className={styles.page}>
      {/* Header */}
      <header className={styles.header}>
        <div>
          <h1 className={styles.title}>
            <LogoIcon size={32} /> Neural Nexus CRM
          </h1>
          <p className={styles.subtitle}>Customer Churn Prediction & Retention Platform (45,000 Real Customer Dataset)</p>

        </div>
      </header>

      {/* Summary stats */}
      {!loading && !error && customers.length > 0 && (
        <div className={styles.statsRow}>
          <div className={`${styles.stat} glass`}>
            <span className={styles.statVal}>{stats.total.toLocaleString()}</span>
            <span className={styles.statLabel}>Total Customers</span>
          </div>
          <div className={`${styles.stat} glass`}>
            <span className={`${styles.statVal} ${styles.statHigh}`}>{stats.high.toLocaleString()}</span>
            <span className={styles.statLabel}>High Risk</span>
          </div>
          <div className={`${styles.stat} glass`}>
            <span className={`${styles.statVal} ${styles.statWarn}`}>{stats.notContacted.toLocaleString()}</span>
            <span className={styles.statLabel}>Not Yet Contacted</span>
          </div>
          <div className={`${styles.stat} glass`}>
            <span className={`${styles.statVal} ${styles.statGood}`}>{stats.resolved.toLocaleString()}</span>
            <span className={styles.statLabel}>Resolved</span>
          </div>
        </div>
      )}

      {/* Controls Bar: Search & Filter */}
      {!loading && !error && (
        <div className={styles.controlsBar}>
          <div className={styles.searchGroup}>
            <span className={styles.searchIcon}>🔍</span>
            <input
              type="text"
              placeholder="Search by Customer ID or Name..."
              className={styles.searchInput}
              value={searchTerm}
              onChange={(e) => setSearchTerm(e.target.value)}
            />
            {searchTerm && (
              <button className={styles.clearBtn} onClick={() => setSearchTerm("")}>
                ✕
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
              <option value="High">High Risk</option>
              <option value="Medium">Medium Risk</option>
              <option value="Low">Low Risk</option>
            </select>
          </div>
        </div>
      )}

      {/* Main content */}
      <main className={styles.main}>
        {loading && <LoadingSpinner size="lg" label="Loading customers…" />}
        {error && <ErrorBanner message={error} onRetry={fetchCustomers} />}
        {!loading && !error && customers.length === 0 && (
          <p className={styles.empty}>
            No customers found. Run <code>python seed.py</code> in the backend to seed demo data.
          </p>
        )}
        {!loading && !error && filteredCustomers.length === 0 && customers.length > 0 && (
          <p className={styles.empty}>
            No customers match your search query "{searchTerm}".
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
                <strong>{filteredCustomers.length.toLocaleString()}</strong> customers
              </span>

              <div className={styles.pageButtons}>
                <button
                  className={styles.pageBtn}
                  disabled={currentPage === 1}
                  onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                >
                  ← Previous
                </button>

                <span className={styles.pageNum}>
                  Page {currentPage} of {totalPages}
                </span>

                <button
                  className={styles.pageBtn}
                  disabled={currentPage >= totalPages}
                  onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                >
                  Next →
                </button>
              </div>
            </div>
          </>
        )}
      </main>

      <footer className={styles.footer}>
        <span>Student D · Khushvant · Neural Nexus Team · Parul University 2027</span>
        <span className={styles.hint}>Click any row to view full customer detail →</span>
      </footer>
    </div>
  );
}
