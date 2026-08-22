import { useState, useCallback } from "react";
import { updateStatus } from "../../api/client";
import StatusBadge from "../StatusBadge/StatusBadge";
import styles from "./CRMTable.module.css";

const STATUS_OPTIONS = ["not_contacted", "email_sent", "call_scheduled", "resolved"];

/**
 * CRM Table — lists all customers, lets reps click a row to view detail
 * or change retention status inline.
 *
 * Props:
 *   customers: CustomerOut[]
 *   onSelectCustomer: (customer_id: string) => void
 *   onStatusChanged: (updated: CustomerOut) => void
 */
export default function CRMTable({ customers, onSelectCustomer, onStatusChanged }) {
  const [updatingId, setUpdatingId] = useState(null);

  const handleStatusChange = useCallback(
    async (customerId, newStatus) => {
      setUpdatingId(customerId);
      try {
        const updated = await updateStatus(customerId, newStatus);
        onStatusChanged(updated);
      } catch (err) {
        alert(`Failed to update status: ${err.message}`);
      } finally {
        setUpdatingId(null);
      }
    },
    [onStatusChanged]
  );

  const formatDate = (iso) => {
    if (!iso) return <span className={styles.na}>—</span>;
    return new Date(iso).toLocaleDateString("en-GB", {
      day: "2-digit",
      month: "short",
      year: "numeric",
    });
  };

  return (
    <div className={styles.tableWrap}>
      <table className={styles.table}>
        <thead>
          <tr>
            <th>Customer ID</th>
            <th>Name</th>
            <th>Risk Tier</th>
            <th>Churn %</th>
            <th>Segment</th>
            <th>Status</th>
            <th>Last Contacted</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          {customers.map((c) => (
            <tr
              key={c.customer_id}
              className={styles.row}
              onClick={() => onSelectCustomer(c.customer_id)}
              title="Click to view full customer detail"
            >
              <td>
                <span className={styles.cid}>{c.customer_id}</span>
              </td>
              <td className={styles.name}>{c.name}</td>
              <td>
                <StatusBadge type="risk" value={c.risk_tier} />
              </td>
              <td>
                <span
                  className={`${styles.prob} ${styles[`prob${c.risk_tier}`]}`}
                >
                  {Math.round(c.churn_probability * 100)}%
                </span>
              </td>
              <td className={styles.segment}>{c.segment_name}</td>
              <td>
                <StatusBadge type="status" value={c.retention_status} />
              </td>
              <td className={styles.date}>{formatDate(c.last_contacted_at)}</td>
              <td
                onClick={(e) => e.stopPropagation()} /* prevent row click */
              >
                <select
                  id={`status-select-${c.customer_id}`}
                  className={styles.statusSelect}
                  value={c.retention_status}
                  disabled={updatingId === c.customer_id}
                  onChange={(e) =>
                    handleStatusChange(c.customer_id, e.target.value)
                  }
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
