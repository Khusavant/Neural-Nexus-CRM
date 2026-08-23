import { useState, useCallback, useMemo } from "react";
import { ArrowUpDown, ChevronUp, ChevronDown } from "lucide-react";
import { updateStatus } from "../../api/client";
import StatusBadge from "../StatusBadge/StatusBadge";
import AvatarBadge from "../AvatarBadge/AvatarBadge";
import { useToast } from "../Toast/ToastContext";
import styles from "./CRMTable.module.css";


const STATUS_OPTIONS = ["not_contacted", "email_sent", "call_scheduled", "resolved"];

/**
 * CRM Table — lists customers, allows sorting by column headers,
 * inline status updates with toasts, and row clicks for detail view.
 */
export default function CRMTable({ customers, onSelectCustomer, onStatusChanged }) {
  const [updatingId, setUpdatingId] = useState(null);
  const [sortField, setSortField] = useState("churn_probability");
  const [sortOrder, setSortOrder] = useState("desc");
  const { addToast } = useToast();

  const handleSort = (field) => {
    if (sortField === field) {
      setSortOrder((prev) => (prev === "asc" ? "desc" : "asc"));
    } else {
      setSortField(field);
      setSortOrder(field === "churn_probability" ? "desc" : "asc");
    }
  };

  const sortedCustomers = useMemo(() => {
    return [...customers].sort((a, b) => {
      let valA = a[sortField];
      let valB = b[sortField];

      if (typeof valA === "string") {
        valA = valA.toLowerCase();
        valB = (valB || "").toLowerCase();
      }

      if (valA < valB) return sortOrder === "asc" ? -1 : 1;
      if (valA > valB) return sortOrder === "asc" ? 1 : -1;
      return 0;
    });
  }, [customers, sortField, sortOrder]);

  const handleStatusChange = useCallback(
    async (customerId, newStatus) => {
      setUpdatingId(customerId);
      try {
        const updated = await updateStatus(customerId, newStatus);
        onStatusChanged(updated);
        addToast(`Status updated to "${newStatus.replace(/_/g, " ")}"`, "success");
      } catch (err) {
        addToast(`Failed to update status: ${err.message}`, "error");
      } finally {
        setUpdatingId(null);
      }
    },
    [onStatusChanged, addToast]
  );

  const formatDate = (iso) => {
    if (!iso) return <span className={styles.na}>—</span>;
    return new Date(iso).toLocaleDateString("en-GB", {
      day: "2-digit",
      month: "short",
      year: "numeric",
    });
  };

  const renderSortArrow = (field) => {
    if (sortField !== field) return <span className={styles.sortDim}>⇅</span>;
    return <span className={styles.sortActive}>{sortOrder === "asc" ? "▲" : "▼"}</span>;
  };

  return (
    <div className={styles.tableWrap}>
      <table className={styles.table}>
        <thead>
          <tr>
            <th onClick={() => handleSort("customer_id")} className={styles.sortableHead}>
              Customer ID {renderSortArrow("customer_id")}
            </th>
            <th onClick={() => handleSort("name")} className={styles.sortableHead}>
              Name {renderSortArrow("name")}
            </th>
            <th onClick={() => handleSort("risk_tier")} className={styles.sortableHead}>
              Risk Tier {renderSortArrow("risk_tier")}
            </th>
            <th onClick={() => handleSort("churn_probability")} className={styles.sortableHead}>
              Churn % {renderSortArrow("churn_probability")}
            </th>
            <th onClick={() => handleSort("segment_name")} className={styles.sortableHead}>
              Segment {renderSortArrow("segment_name")}
            </th>
            <th onClick={() => handleSort("retention_status")} className={styles.sortableHead}>
              Status {renderSortArrow("retention_status")}
            </th>
            <th onClick={() => handleSort("last_contacted_at")} className={styles.sortableHead}>
              Last Contacted {renderSortArrow("last_contacted_at")}
            </th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          {sortedCustomers.map((c) => (
            <tr
              key={c.customer_id}
              className={styles.row}
              onClick={() => onSelectCustomer(c.customer_id)}
              title="Click to view full customer detail"
            >
              <td>
                <span className={styles.cid}>{c.customer_id}</span>
              </td>
              <td className={styles.nameCell}>
                <AvatarBadge name={c.name} size={26} />
                <span className={styles.name}>{c.name}</span>
              </td>

              <td>
                <StatusBadge type="risk" value={c.risk_tier} />
              </td>
              <td>
                <div className={styles.probCell}>
                  <span className={`${styles.prob} ${styles[`prob${c.risk_tier}`]}`}>
                    {(c.churn_probability * 100).toFixed(2)}%
                  </span>
                  <div className={styles.miniBarTrack}>
                    <div
                      className={`${styles.miniBarFill} ${styles[`bg${c.risk_tier}`]}`}
                      style={{ width: `${Math.round(c.churn_probability * 100)}%` }}
                    />
                  </div>
                </div>
              </td>

              <td className={styles.segment}>{c.segment_name}</td>
              <td>
                <StatusBadge type="status" value={c.retention_status} />
              </td>
              <td className={styles.date}>{formatDate(c.last_contacted_at)}</td>
              <td onClick={(e) => e.stopPropagation()}>
                <select
                  id={`status-select-${c.customer_id}`}
                  className={styles.statusSelect}
                  value={c.retention_status}
                  disabled={updatingId === c.customer_id}
                  onChange={(e) => handleStatusChange(c.customer_id, e.target.value)}
                >
                  {STATUS_OPTIONS.map((s) => (
                    <option key={s} value={s}>
                      {s.replace(/_/g, " ")}
                    </option>
                  ))}
                </select>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

