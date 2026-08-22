import styles from "./LogoIcon.module.css";

/**
 * Modern, enterprise/business-oriented Neural Nexus logo icon.
 * Vector SVG featuring connected neural network nodes forming an "N" (Neural Nexus).
 */
export default function LogoIcon({ size = 30 }) {
  return (
    <div className={styles.logoContainer} style={{ width: size, height: size }}>
      <svg
        width={size}
        height={size}
        viewBox="0 0 36 36"
        fill="none"
        xmlns="http://www.w3.org/2000/svg"
        className={styles.svgIcon}
      >
        <defs>
          <linearGradient id="nnBadgeGrad" x1="0" y1="0" x2="36" y2="36" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#818cf8" />
            <stop offset="50%" stopColor="#6366f1" />
            <stop offset="100%" stopColor="#4338ca" />
          </linearGradient>

          <linearGradient id="nnLineGrad" x1="10" y1="11" x2="26" y2="25" gradientUnits="userSpaceOnUse">
            <stop offset="0%" stopColor="#38bdf8" />
            <stop offset="50%" stopColor="#818cf8" />
            <stop offset="100%" stopColor="#c084fc" />
          </linearGradient>

          <filter id="nnGlowFilter" x="-20%" y="-20%" width="140%" height="140%">
            <feGaussianBlur stdDeviation="1.2" result="blur" />
            <feComposite in="SourceGraphic" in2="blur" operator="over" />
          </filter>
        </defs>

        {/* Outer Enterprise Shield / Rounded Badge */}
        <rect
          x="1.5"
          y="1.5"
          width="33"
          height="33"
          rx="10"
          fill="url(#nnBadgeGrad)"
          fillOpacity="0.12"
          stroke="url(#nnBadgeGrad)"
          strokeWidth="1.5"
        />

        {/* Interconnecting Neural Lines forming "N" */}
        {/* Left vertical: (10,25) -> (10,11), Diagonal: (10,11) -> (26,25), Right vertical: (26,25) -> (26,11) */}
        <path
          d="M10 25V11L26 25V11"
          stroke="url(#nnLineGrad)"
          strokeWidth="3.2"
          strokeLinecap="round"
          strokeLinejoin="round"
          filter="url(#nnGlowFilter)"
        />

        {/* Neural Network Nodes at key structural points */}
        <circle cx="10" cy="25" r="2.2" fill="#6366f1" />
        <circle cx="10" cy="11" r="2.5" fill="#38bdf8" />
        <circle cx="18" cy="18" r="2.0" fill="#c084fc" />
        <circle cx="26" cy="25" r="2.5" fill="#818cf8" />
        <circle cx="26" cy="11" r="2.2" fill="#38bdf8" />
      </svg>
    </div>
  );
}
