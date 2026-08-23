import { useEffect, useState, useCallback, useMemo } from "react";
import { UserPlus, Search, Download, X, Filter, ChevronLeft, ChevronRight } from "lucide-react";
import { listCustomers } from "../api/client";
import CRMTable from "../components/CRMTable/CRMTable";
import Sidebar from "../components/Sidebar/Sidebar";
import AIInsightPanel from "../components/AIInsightPanel/AIInsightPanel";
import ErrorBanner from "../components/ErrorBanner/ErrorBanner";
import { TableSkeleton } from "../components/Skeleton/Skeleton";
import AddCustomerModal from "../components/AddCustomerModal/AddCustomerModal";
import { useToast } from "../components/Toast/ToastContext";
import styles from "./CustomersDirectoryPage.module.css";

const PAGE_SIZE = 25;

export default function CustomersDirectoryPage({ onSelectCustomer, onNavigate }) {
  const [customers, setCustomers] = useState([]);
  const [loading, setLoading]     = useState(true);
  const [error, setError]         = useState(null);
  const [isAddModalOpen, setIsAddModalOpen] = useState(false);
  const { addToast } = useToast();

  // Multi-Filter States
  const [searchTerm, setSearchTerm] = useState("");
  const [riskFilter, setRiskFilter] = useState("All");
  const [segmentFilter, setSegmentFilter] = useState("All");
  const [statusFilter, setStatusFilter] = useState("All");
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

  // Dynamic list of unique segment names
  const availableSegments = useMemo(() => {
    const set = new Set();
    customers.forEach((c) => {
      if (c.segment_name) set.add(c.segment_name);
    });
    return Array.from(set).sort();
  }, [customers]);

  // Apply multi-filter matching
  const filteredCustomers = useMemo(() => {
    return customers.filter((c) => {
      const matchesSearch =
        c.customer_id.toLowerCase().includes(searchTerm.toLowerCase()) ||
        c.name.toLowerCase().includes(searchTerm.toLowerCase());
      const matchesRisk =
        riskFilter === "All" || c.risk_tier.toLowerCase() === riskFilter.toLowerCase();
      const matchesSegment =
        segmentFilter === "All" || c.segment_name === segmentFilter;
      const matchesStatus =
        statusFilter === "All" || c.retention_status === statusFilter;

      return matchesSearch && matchesRisk && matchesSegment && matchesStatus;
    });
  }, [customers, searchTerm, riskFilter, segmentFilter, statusFilter]);

  useEffect(() => {
    setCurrentPage(1);
  }, [searchTerm, riskFilter, segmentFilter, statusFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredCustomers.length / PAGE_SIZE));
  const paginatedCustomers = useMemo(() => {
    const start = (currentPage - 1) * PAGE_SIZE;
    return filteredCustomers.slice(start, start + PAGE_SIZE);
  }, [filteredCustomers, currentPage]);

  // Export filtered dataset to CSV
  const handleExportCSV = () => {
    if (filteredCustomers.length === 0) {
      addToast("No customer data available to export.", "error");
      return;
    }

    const headers = ["Customer ID", "Name", "Risk Tier", "Churn Probability", "Segment Name", "Retention Status", "Last Contacted At"];
    const rows = filteredCustomers.map((c) => [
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

    addToast(`Exported ${filteredCustomers.length.toLocaleString()} customer records to CSV!`, "success");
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
              {customers.length.toLocaleString()} customer directory across all risk tiers and segments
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
            await fetchCustomers();
            onSelectCustomer(newCustomerId);
          }}
        />

        {/* Multi-Filters Controls Bar */}
        {!loading && !error && (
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
                  {availableSegments.map((s) => (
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
        )}

        {/* Main Table Section */}
        <main className={styles.tableSection}>
          {loading && <TableSkeleton rows={10} />}
          {error && <ErrorBanner message={error} onRetry={fetchCustomers} />}

          {!loading && !error && filteredCustomers.length === 0 && customers.length > 0 && (
            <p className={styles.empty}>
              No customer records match the selected filter criteria.
            </p>
          )}

          {!loading && !error && paginatedCustomers.length > 0 && (
            <>
              <CRMTable
                customers={paginatedCustomers}
                onSelectCustomer={onSelectCustomer}
                onStatusChanged={handleStatusChanged}
              />

              {/* Pagination */}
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

      <AIInsightPanel customers={customers} />
    </div>
  );
}
