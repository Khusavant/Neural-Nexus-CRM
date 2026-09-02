import { useState, useEffect } from "react";
import { LayoutDashboard, Users, BarChart3, ShieldCheck, AlertCircle } from "lucide-react";
import LogoIcon from "../LogoIcon/LogoIcon";
import { getHealthCheck } from "../../api/client";
import styles from "./Sidebar.module.css";

/**
 * Sidebar Component — Classic Executive Nav Rail with Smooth Hover Expansion
 */
export default function Sidebar({
  activeTab = "dashboard",
  onTabSelect,
  setActiveTab,
}) {
  const [isOnline, setIsOnline] = useState(true);
  const [isHovered, setIsHovered] = useState(false);

  useEffect(() => {
    let isMounted = true;
    const checkStatus = async () => {
      try {
        const data = await getHealthCheck();
        if (isMounted) setIsOnline(data && data.status === "ok");
      } catch {
        if (isMounted) setIsOnline(false);
      }
    };

    checkStatus();
    const interval = setInterval(checkStatus, 10000);
    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  const handleNavClick = (tabId) => {
    if (onTabSelect) onTabSelect(tabId);
    if (setActiveTab) setActiveTab(tabId);
  };

  return (
    <aside
      className={`${styles.sidebar} ${isHovered ? styles.expanded : styles.rail}`}
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
    >
      {/* Brand Header */}
      <div className={styles.brand}>
        <div className={styles.logoWrap}>
          <LogoIcon size={30} />
          {isHovered && (
            <div className={styles.brandText}>
              <span className={styles.brandTitle}>Neural Nexus</span>
              <span className={styles.brandSub}>Retention CRM</span>
            </div>
          )}
        </div>
      </div>

      {/* Nav Items */}
      <nav className={styles.nav}>
        <button
          className={`${styles.navItem} ${activeTab === "dashboard" ? styles.active : ""}`}
          onClick={() => handleNavClick("dashboard")}
          title="Executive Dashboard"
        >
          <LayoutDashboard size={20} className={styles.icon} />
          {isHovered && <span>Dashboard</span>}
        </button>

        <button
          className={`${styles.navItem} ${activeTab === "customers" ? styles.active : ""}`}
          onClick={() => handleNavClick("customers")}
          title="Customer Directory"
        >
          <Users size={20} className={styles.icon} />
          {isHovered && <span>Customers</span>}
        </button>

        <button
          className={`${styles.navItem} ${activeTab === "analytics" ? styles.active : ""}`}
          onClick={() => handleNavClick("analytics")}
          title="Risk Analytics"
        >
          <BarChart3 size={20} className={styles.icon} />
          {isHovered && <span>Analytics</span>}
        </button>
      </nav>

      {/* Footer Status */}
      <div className={styles.footer}>
        <div className={`${styles.statusPill} ${isOnline ? styles.online : styles.offline}`}>
          <span className={`${styles.statusDot} ${isOnline ? styles.dotOnline : styles.dotOffline}`} />
          {isHovered && (
            isOnline ? (
              <>
                <ShieldCheck size={14} className={styles.statusIcon} />
                <span>ML Pipeline Live</span>
              </>
            ) : (
              <>
                <AlertCircle size={14} className={styles.statusIcon} />
                <span>Pipeline Offline</span>
              </>
            )
          )}
        </div>
      </div>
    </aside>
  );
}
