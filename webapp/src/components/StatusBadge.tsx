interface StatusBadgeProps {
  status: "complete" | "incomplete";
}

export function StatusBadge({ status }: StatusBadgeProps) {
  const isComplete = status === "complete";
  return (
    <span
      className={`inline-block px-2 py-0.5 rounded-full text-xs font-medium ${
        isComplete
          ? "bg-green-900/50 text-green-300"
          : "bg-yellow-900/50 text-yellow-300"
      }`}
    >
      {isComplete ? "Complete" : "Incomplete"}
    </span>
  );
}
