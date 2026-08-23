import logoImg from "../../assets/logo.png";
import styles from "./LogoIcon.module.css";

/**
 * Modern Neural Nexus CRM logo using generated high-tech emblem icon.
 */
export default function LogoIcon({ size = 32 }) {
  return (
    <div className={styles.logoContainer} style={{ width: size, height: size }}>
      <img
        src={logoImg}
        alt="Neural Nexus CRM Logo"
        className={styles.logoImage}
        style={{ width: size, height: size, objectFit: "contain", borderRadius: "8px" }}
      />
    </div>
  );
}
