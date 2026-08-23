import { LayoutDashboard, Users, BarChart3, ShieldCheck } from "lucide-react";
import LogoIcon from "../LogoIcon/LogoIcon";
import styles from "./Sidebar.module.css";

export default function Sidebar({ activeTab = "dashboard", onTabSelect }) {
  const handleNavClick = (tabId) => {
    if (onTabSelect) {
      onTabSelect(tabId);
    }
  };

  return (
    <aside className={styles.sidebar}>
      {/* Brand Header */}
      <div className={styles.brand}>
        <LogoIcon size={32} />
        <div className={styles.brandText}>
          <span className={styles.brandTitle}>Neural Nexus</span>
          <span className={styles.brandSub}>CRM Platform</span>
        </div>
      </div>

      {/* Navigation items */}
      <nav className={styles.nav}>
        <button
          className={`${styles.navItem} ${activeTab === "dashboard" ? styles.active : ""}`}
          onClick={() => handleNavClick("dashboard")}
        >
          <LayoutDashboard size={18} />
          <span>Dashboard</span>
        </button>

        <button
          className={`${styles.navItem} ${activeTab === "customers" ? styles.active : ""}`}
          onClick={() => handleNavClick("customers")}
        >
          <Users size={18} />
          <span>Customers</span>
        </button>

        <button
          className={`${styles.navItem} ${activeTab === "analytics" ? styles.active : ""}`}
          onClick={() => handleNavClick("analytics")}
        >
          <BarChart3 size={18} />
          <span>Analytics</span>
        </button>
      </nav>

      {/* Footer Status */}
      <div className={styles.footer}>
        <div className={styles.statusPill}>
          <span className={styles.statusDot} />
          <ShieldCheck size={14} className={styles.statusIcon} />
          <span>ML Pipeline Live</span>
        </div>
      </div>
    </aside>
  );
}
