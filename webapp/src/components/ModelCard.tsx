import type { ModelRun } from "../types/models";
import { StatusBadge } from "./StatusBadge";

interface ModelCardProps {
  model: ModelRun;
  isSelected: boolean;
  onSelect: () => void;
}

function getSummaryStats(model: ModelRun): { label: string; value: string }[] {
  const ti = model.training_info;
  const lossValue = ti?.eval_loss?.toFixed(4) ?? ti?.final_loss.toFixed(4) ?? "—";
  const lossLabel = ti?.eval_loss != null ? "Eval Loss" : "Loss";
  const stats: { label: string; value: string }[] = [
    { label: lossLabel, value: lossValue },
    { label: "Seq Length", value: String(model.model_config.max_seq_length) },
    { label: "Strategy", value: model.model_config.context_strategy },
    { label: "Context Mode", value: model.model_config.reply_context_mode },
  ];
  if (ti?.perplexity != null) {
    stats.splice(1, 0, { label: "PPL", value: ti.perplexity.toFixed(2) });
  }
  return stats;
}

export function ModelCard({ model, isSelected, onSelect }: ModelCardProps) {
  const stats = getSummaryStats(model);

  return (
    <div
      className={`rounded-lg border transition-colors ${
        isSelected
          ? "border-blue-500 bg-gray-800"
          : "border-gray-700 bg-gray-800/50 hover:border-gray-500"
      }`}
    >
      <button
        onClick={onSelect}
        className="w-full text-left p-4"
      >
        <div className="flex items-center justify-between mb-2">
          <h2 className="text-base font-semibold text-gray-100">
            {model.name}
          </h2>
          <StatusBadge status={model.status} />
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-400">
          {stats.map((stat) => (
            <span key={stat.label}>
              <span className="text-gray-500">{stat.label}:</span>{" "}
              <span className="text-gray-300">{stat.value}</span>
            </span>
          ))}
        </div>
      </button>
    </div>
  );
}
