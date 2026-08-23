import styles from "./AvatarBadge.module.css";

const GRADIENTS = [
  "linear-gradient(135deg, #6366f1 0%, #4f46e5 100%)",
  "linear-gradient(135deg, #ec4899 0%, #d946ef 100%)",
  "linear-gradient(135deg, #14b8a6 0%, #0d9488 100%)",
  "linear-gradient(135deg, #f59e0b 0%, #d97706 100%)",
  "linear-gradient(135deg, #8b5cf6 0%, #7c3aed 100%)",
  "linear-gradient(135deg, #3b82f6 0%, #2563eb 100%)",
];

export default function AvatarBadge({ name = "Customer", size = 28 }) {
  const getInitials = (str) => {
    if (!str) return "CU";
    const parts = str.trim().split(/\s+/);
    if (parts.length >= 2) {
      return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
    }
    return str.slice(0, 2).toUpperCase();
  };

  const getGradient = (str) => {
    let hash = 0;
    for (let i = 0; i < str.length; i++) {
      hash = str.charCodeAt(i) + ((hash << 5) - hash);
    }
    const idx = Math.abs(hash) % GRADIENTS.length;
    return GRADIENTS[idx];
  };

  const initials = getInitials(name);
  const background = getGradient(name);

  return (
    <div
      className={styles.avatar}
      style={{
        width: size,
        height: size,
        background,
        fontSize: size * 0.42,
      }}
      title={name}
    >
      {initials}
    </div>
  );
}
