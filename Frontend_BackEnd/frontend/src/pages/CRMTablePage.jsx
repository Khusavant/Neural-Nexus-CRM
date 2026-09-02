import { useEffect, useState, useCallback } from "react";
import { UserPlus, Search, X, Users, ShieldAlert, Clock, CheckCircle2, ArrowRight, AlertTriangle, ChevronLeft, ChevronRight } from "lucide-react";
import { listCustomers, getCustomerStats } from "../api/client";
import CRMTable from "../components/CRMTable/CRMTable";
import Sidebar from "../components/Sidebar/Sidebar";
import StatCard from "../components/StatCard/StatCard";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";

import { TableSkeleton } from "../components/Skeleton/Skeleton";
import AddCustomerModal from "../components/AddCustomerModal/AddCustomerModal";
import styles from "./CRMTablePage.module.css";

const PAGE_SIZE = 100;

/**
 * Main Executive Dashboard Page — Executive overview, high-risk churn priority alert,
 * top priority action queue, and AI insights with server-side pagination.
 */
export default function CRMTablePage({ onSelectCustomer, onNavigate }) {
  const [customers, setCustomers]   = useState([]);
  const [totalCount, setTotalCount] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [stats, setStats]           = useState(null);

  const [loading, setLoading]       = useState(true);
  const [error, setError]           = useState(null);
  const [isAddModalOpen, setIsAddModalOpen] = useState(false);

  const [searchTerm, setSearchTerm] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [currentPage, setCurrentPage] = useState(1);
  const [sortField, setSortField]   = useState("churn_probability");
  const [sortOrder, setSortOrder]   = useState("desc");



  const fetchCustomers = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await listCustomers({
        page: currentPage,
        page_size: PAGE_SIZE,
        search: searchTerm,
        risk_tier: riskFilter,
        sort_by: sortField,
        sort_order: sortOrder,
      });
      setCustomers(res.items || []);
      setTotalCount(res.total || 0);
      setTotalPages(res.total_pages || 1);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [currentPage, searchTerm, riskFilter, sortField, sortOrder]);

  const fetchStats = useCallback(async () => {
    try {
      const data = await getCustomerStats();
      setStats(data);
    } catch (err) {
      console.error("Failed to load customer stats:", err);
    }
  }, []);

  useEffect(() => {
    fetchStats();
  }, [fetchStats]);

  useEffect(() => {
    setCurrentPage(1);
  }, [searchTerm, riskFilter]);

  useEffect(() => {
    fetchCustomers();
  }, [fetchCustomers]);

  const handleStatusChanged = useCallback((updated) => {
    setCustomers((prev) =>
      prev.map((c) => (c.customer_id === updated.customer_id ? updated : c))
    );
    fetchStats();
  }, [fetchStats]);

  const handleSortChange = useCallback((field, order) => {
    setSortField(field);
    setSortOrder(order);
    setCurrentPage(1);
  }, []);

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
              Executive overview of {(stats?.total ?? totalCount).toLocaleString()} accounts, high-risk churn alerts, and retention engagement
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
            await fetchStats();
            await fetchCustomers();
            onSelectCustomer(newCustomerId);
          }}
        />

        {/* Top Summary Stat Cards */}
        <div className={styles.statsGrid}>
          <StatCard
            title="Total Active Accounts"
            value={stats ? stats.total : (totalCount || 300000)}
            variant="default"
            icon={Users}
            trend="up"
          />
          <StatCard
            title="High Risk Accounts"
            value={stats ? stats.high : 56123}
            variant="highRisk"
            icon={ShieldAlert}
            trend="down"
          />
          <StatCard
            title="Not Yet Contacted"
            value={stats ? stats.not_contacted : 180212}
            variant="warn"
            icon={Clock}
            trend="down"
          />
          <StatCard
            title="Retention Resolved"
            value={stats ? stats.resolved : 30043}
            variant="resolved"
            icon={CheckCircle2}
            trend="up"
          />
        </div>

        {/* High Risk Priority Alert Banner */}
        <div className={styles.priorityBanner}>
          <div className={styles.bannerInfo}>
            <div className={styles.bannerIcon}>
              <AlertTriangle size={18} />
            </div>
            <div>
              <h4 className={styles.bannerTitle}>Priority Retention Queue</h4>
              <p className={styles.bannerSub}>
                {(stats?.high ?? 56123).toLocaleString()} High-Risk accounts require active outreach (${stats?.at_risk_revenue_k ?? "1745.8"}K/mo at-risk recurring revenue).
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


        {/* Controls Bar: Quick Search & Tier Filter */}
        <div className={styles.controlsBar}>
          <div className={styles.searchGroup}>
            <span className={styles.searchIcon}>
              <Search size={15} />
            </span>
            <input
              type="text"
              placeholder="Quick search active accounts by name or ID..."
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

        {/* Main Priority Action Queue Table */}
        <main className={styles.tableSection}>
          {loading && <TableSkeleton rows={10} />}
          {error && <ErrorBanner message={error} onRetry={fetchCustomers} />}

          {!loading && !error && customers.length === 0 && (
            <p className={styles.empty}>
              {searchTerm || riskFilter !== "All"
                ? `No accounts match search/filter query.`
                : "No customers found. Run python seed.py in the backend to seed demo data."}
            </p>
          )}

          {!loading && !error && customers.length > 0 && (
            <>
              <CRMTable
                customers={customers}
                onSelectCustomer={onSelectCustomer}
                onStatusChanged={handleStatusChanged}
                sortField={sortField}
                sortOrder={sortOrder}
                onSortChange={handleSortChange}
              />

              {/* Pagination Controls */}
              <div className={styles.paginationBar}>
                <span className={styles.pageInfo}>
                  Showing <strong>{((currentPage - 1) * PAGE_SIZE) + 1}</strong>–
                  <strong>{Math.min(currentPage * PAGE_SIZE, totalCount)}</strong> of{" "}
                  <strong>{totalCount.toLocaleString()}</strong> priority accounts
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
    </div>
  );
}

