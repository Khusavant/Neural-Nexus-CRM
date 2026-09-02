import { useEffect, useState, useCallback } from "react";
import { UserPlus, Search, Download, X, ChevronLeft, ChevronRight } from "lucide-react";
import { listCustomers, getCustomerStats } from "../api/client";
import CRMTable from "../components/CRMTable/CRMTable";
import Sidebar from "../components/Sidebar/Sidebar";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";

import { TableSkeleton } from "../components/Skeleton/Skeleton";
import AddCustomerModal from "../components/AddCustomerModal/AddCustomerModal";
import { useToast } from "../components/Toast/ToastContext";
import styles from "./CustomersDirectoryPage.module.css";

const PAGE_SIZE = 100;

const KNOWN_SEGMENTS = [
  "High-Spender At-Risk",
  "Low-Engagement Silent",
  "Standard",
  "Value-Oriented Heavy",
  "Power-User Enterprise",
];

export default function CustomersDirectoryPage({ onSelectCustomer, onNavigate }) {
  const [customers, setCustomers]   = useState([]);
  const [totalCount, setTotalCount] = useState(0);
  const [totalPages, setTotalPages] = useState(1);
  const [stats, setStats]           = useState(null);

  const [loading, setLoading]       = useState(true);
  const [error, setError]           = useState(null);
  const [isAddModalOpen, setIsAddModalOpen] = useState(false);
  const { addToast } = useToast();

  // Multi-Filter States
  const [searchTerm, setSearchTerm]       = useState("");
  const [riskFilter, setRiskFilter]       = useState("All");
  const [segmentFilter, setSegmentFilter] = useState("All");
  const [statusFilter, setStatusFilter]   = useState("All");
  const [currentPage, setCurrentPage]     = useState(1);
  const [sortField, setSortField]         = useState("churn_probability");
  const [sortOrder, setSortOrder]         = useState("desc");



  const fetchCustomers = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await listCustomers({
        page: currentPage,
        page_size: PAGE_SIZE,
        search: searchTerm,
        risk_tier: riskFilter,
        segment_name: segmentFilter,
        retention_status: statusFilter,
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
  }, [currentPage, searchTerm, riskFilter, segmentFilter, statusFilter, sortField, sortOrder]);

  const fetchStats = useCallback(async () => {
    try {
      const data = await getCustomerStats();
      setStats(data);
    } catch (err) {
      console.error("Failed to fetch customer stats:", err);
    }
  }, []);

  useEffect(() => {
    fetchStats();
  }, [fetchStats]);

  useEffect(() => {
    setCurrentPage(1);
  }, [searchTerm, riskFilter, segmentFilter, statusFilter]);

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

  // Export filtered dataset to CSV by fetching full matching set
  const handleExportCSV = async () => {
    try {
      addToast("Preparing CSV export...", "info");
      const fullRes = await listCustomers({
        page: 1,
        page_size: 50000,
        search: searchTerm,
        risk_tier: riskFilter,
        segment_name: segmentFilter,
        retention_status: statusFilter,
        sort_by: sortField,
        sort_order: sortOrder,
      });

      const exportItems = fullRes.items || [];
      if (exportItems.length === 0) {
        addToast("No customer data available to export.", "error");
        return;
      }

      const headers = ["Customer ID", "Name", "Risk Tier", "Churn Probability", "Segment Name", "Retention Status", "Last Contacted At"];
      const rows = exportItems.map((c) => [
        c.customer_id,
        `"${c.name}"`,
        c.risk_tier,
        c.churn_probability,
        `"${c.segment_name}"`,
        c.retention_status,
        c.last_contacted_at || "Not Contacted",
      ]);

      const csvContent = [headers.join(","), ...rows.map((r) => r.join(","))].join("\n");
      const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.setAttribute("download", `neural_nexus_customers_${Date.now()}.csv`);
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);

      addToast(`Exported ${exportItems.length.toLocaleString()} customer records to CSV!`, "success");
    } catch (err) {
      addToast(`Export failed: ${err.message}`, "error");
    }
  };

  return (
    <div className={styles.dashboardContainer}>
      <Sidebar activeTab="customers" onTabSelect={onNavigate} />

      <div className={styles.mainContent}>

        {/* Header */}
        <header className={styles.header}>
          <div>
            <h1 className={styles.title}>All Customers</h1>
            <p className={styles.subtitle}>
              {(stats?.total ?? totalCount).toLocaleString()} customer directory across all risk tiers and segments
            </p>
          </div>
          <div className={styles.actionGroup}>
            <button className={styles.exportBtn} onClick={handleExportCSV}>
              <Download size={15} style={{ marginRight: 6 }} /> Export CSV
            </button>
            <button className={styles.addCustomerBtn} onClick={() => setIsAddModalOpen(true)}>
              <UserPlus size={16} style={{ marginRight: 6 }} /> Add New Customer
            </button>
          </div>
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

        {/* Multi-Filters Controls Bar */}
        <div className={styles.controlsBar}>
          <div className={styles.searchGroup}>
            <span className={styles.searchIcon}>
              <Search size={15} />
            </span>
            <input
              type="text"
              placeholder="Search by Customer ID or Name..."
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

          <div className={styles.filtersGroup}>
            <div className={styles.filterItem}>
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

            <div className={styles.filterItem}>
              <label className={styles.filterLabel}>Segment:</label>
              <select
                className={styles.filterSelect}
                value={segmentFilter}
                onChange={(e) => setSegmentFilter(e.target.value)}
              >
                <option value="All">All Segments</option>
                {KNOWN_SEGMENTS.map((s) => (
                  <option key={s} value={s}>
                    {s}
                  </option>
                ))}
              </select>
            </div>

            <div className={styles.filterItem}>
              <label className={styles.filterLabel}>Status:</label>
              <select
                className={styles.filterSelect}
                value={statusFilter}
                onChange={(e) => setStatusFilter(e.target.value)}
              >
                <option value="All">All Statuses</option>
                <option value="not_contacted">Not Contacted</option>
                <option value="email_sent">Email Sent</option>
                <option value="call_scheduled">Call Scheduled</option>
                <option value="resolved">Resolved</option>
              </select>
            </div>
          </div>
        </div>

        {/* Main Table Section */}
        <main className={styles.tableSection}>
          {loading && <TableSkeleton rows={10} />}
          {error && <ErrorBanner message={error} onRetry={fetchCustomers} />}

          {!loading && !error && customers.length === 0 && (
            <p className={styles.empty}>
              No customer records match the selected filter criteria.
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

              {/* Pagination */}
              <div className={styles.paginationBar}>
                <span className={styles.pageInfo}>
                  Showing <strong>{((currentPage - 1) * PAGE_SIZE) + 1}</strong>–
                  <strong>{Math.min(currentPage * PAGE_SIZE, totalCount)}</strong> of{" "}
                  <strong>{totalCount.toLocaleString()}</strong> customers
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
          <span>Neural Nexus CRM · Full Customer Directory</span>
          <span className={styles.hint}>Click any customer row to open churn context view</span>
        </footer>
      </div>
    </div>
  );
}


