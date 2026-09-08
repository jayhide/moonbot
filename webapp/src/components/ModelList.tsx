import { useMemo, useState } from "react";
import type { ModelRun } from "../types/models";
import { ModelDetail } from "./ModelDetail";
import { StatusBadge } from "./StatusBadge";
import { ModelCard } from "./ModelCard";

type SortKey = "name" | "date" | "loss";

interface ModelListProps {
  models: ModelRun[];
  onCompare: (models: ModelRun[]) => void;
}

export function ModelList({ models, onCompare }: ModelListProps) {
  const [selectedNames, setSelectedNames] = useState<string[]>([]);
  const [sortKey, setSortKey] = useState<SortKey>("name");

  const sortedModels = useMemo(() => {
    const sorted = [...models];
    switch (sortKey) {
      case "name":
        sorted.sort((a, b) => a.name.localeCompare(b.name));
        break;
      case "date":
        sorted.sort((a, b) => {
          const dateA = a.training_info?.ended_at ?? null;
          const dateB = b.training_info?.ended_at ?? null;
          if (!dateA && !dateB) return 0;
          if (!dateA) return 1;
          if (!dateB) return -1;
          return dateB.localeCompare(dateA);
        });
        break;
      case "loss":
        sorted.sort((a, b) => {
          const lossA = a.training_info?.final_loss ?? null;
          const lossB = b.training_info?.final_loss ?? null;
          if (lossA == null && lossB == null) return 0;
          if (lossA == null) return 1;
          if (lossB == null) return -1;
          return lossA - lossB;
        });
        break;
    }
    return sorted;
  }, [models, sortKey]);

  const sortButtons: { key: SortKey; label: string }[] = [
    { key: "name", label: "Name" },
    { key: "date", label: "Date Trained" },
    { key: "loss", label: "Loss" },
  ];

  return (
    <div>
      {selectedNames.length > 0 && (
        <div
          className="mb-6 grid gap-4"
          style={{
            gridTemplateColumns: `repeat(${selectedNames.length}, minmax(0, 1fr))`,
          }}
        >
          {selectedNames.map((name) => {
            const model = models.find((m) => m.name === name);
            if (!model) return null;
            return (
              <div
                key={name}
                className="rounded-lg border border-blue-500 bg-gray-800 p-4"
              >
                <div className="mb-4 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <h2 className="text-base font-semibold text-gray-100">
                      {model.name}
                    </h2>
                    <StatusBadge status={model.status} />
                  </div>
                  <button
                    onClick={() =>
                      setSelectedNames((prev) =>
                        prev.filter((n) => n !== name)
                      )
                    }
                    className="text-gray-400 hover:text-gray-200 text-lg leading-none px-1"
                  >
                    ✕
                  </button>
                </div>
                <ModelDetail model={model} />
              </div>
            );
          })}
        </div>
      )}

      <div className="mb-4 flex items-center gap-2">
        {sortButtons.map(({ key, label }) => (
          <button
            key={key}
            onClick={() => setSortKey(key)}
            className={`rounded px-3 py-1 text-sm font-medium transition-colors ${
              sortKey === key
                ? "bg-blue-600 text-white"
                : "bg-zinc-700 text-zinc-300 hover:bg-zinc-600"
            }`}
          >
            {label}
          </button>
        ))}
        {selectedNames.length > 0 && (
          <>
            <div className="mx-2 h-5 w-px bg-gray-700" />
            <button
              onClick={() => {
                const selected = selectedNames
                  .map((name) => models.find((m) => m.name === name))
                  .filter((m): m is ModelRun => m != null && m.status === "complete");
                if (selected.length > 0) onCompare(selected);
              }}
              className="rounded px-3 py-1 text-sm font-medium bg-green-700 text-green-100 hover:bg-green-600 transition-colors"
            >
              Compare Outputs ({selectedNames.filter((n) => models.find((m) => m.name === n)?.status === "complete").length})
            </button>
          </>
        )}
      </div>
      <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
        {sortedModels.map((model) => (
          <ModelCard
            key={model.name}
            model={model}
            isSelected={selectedNames.includes(model.name)}
            onSelect={() =>
              setSelectedNames(prev =>
                prev.includes(model.name)
                ? prev.filter(n => n !== model.name)
                : [...prev, model.name]
              )
            }
          />
        ))}
      </div>
    </div>
  );
}
