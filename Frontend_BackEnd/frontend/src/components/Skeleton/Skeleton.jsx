import styles from "./Skeleton.module.css";

export function Skeleton({ width, height, borderRadius, style }) {
  return (
    <div
      className={styles.skeleton}
      style={{
        width: width || "100%",
        height: height || "20px",
        borderRadius: borderRadius || "var(--radius-sm)",
        ...style,
      }}
    />
  );
}

export function TableSkeleton({ rows = 6 }) {
  return (
    <div className={styles.tableSkeleton}>
      <div className={styles.tableHeaderSkeleton}>
        {Array.from({ length: 6 }).map((_, i) => (
          <Skeleton key={i} height="18px" width={i === 0 ? "80px" : i === 1 ? "120px" : "90px"} />
        ))}
      </div>
      {Array.from({ length: rows }).map((_, r) => (
        <div key={r} className={styles.tableRowSkeleton}>
          <Skeleton height="16px" width="70px" />
          <Skeleton height="16px" width="140px" />
          <Skeleton height="24px" width="80px" borderRadius="12px" />
          <Skeleton height="16px" width="60px" />
          <Skeleton height="16px" width="110px" />
          <Skeleton height="28px" width="100px" borderRadius="8px" />
        </div>
      ))}
    </div>
  );
}

export function DetailSkeleton() {
  return (
    <div className={styles.detailSkeletonGroup}>
      <div className={styles.topRowSkeleton}>
        <div className={styles.cardSkeleton}>
          <Skeleton height="24px" width="50%" />
          <Skeleton height="48px" width="70%" style={{ marginTop: "16px" }} />
          <Skeleton height="16px" width="80%" style={{ marginTop: "12px" }} />
        </div>
        <div className={styles.cardSkeleton}>
          <Skeleton height="24px" width="40%" />
          <Skeleton height="32px" width="80%" style={{ marginTop: "16px" }} />
          <Skeleton height="40px" width="100%" style={{ marginTop: "12px" }} />
        </div>
        <div className={styles.cardSkeleton}>
          <Skeleton height="24px" width="60%" />
          <Skeleton height="20px" width="90%" style={{ marginTop: "12px" }} />
          <Skeleton height="20px" width="85%" style={{ marginTop: "8px" }} />
          <Skeleton height="20px" width="95%" style={{ marginTop: "8px" }} />
        </div>
      </div>
    </div>
  );
}
