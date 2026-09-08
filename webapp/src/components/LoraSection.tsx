import type { LoraConfig } from "../types/models";

interface LoraSectionProps {
  config: LoraConfig | null;
}

export function LoraSection({ config }: LoraSectionProps) {
  return (
    <div>
      <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wide mb-2">
        LoRA Adapter
      </h3>
      {config ? (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
          <dt className="text-gray-400">Rank (r)</dt>
          <dd className="text-gray-200">{config.r}</dd>
          <dt className="text-gray-400">Alpha</dt>
          <dd className="text-gray-200">{config.lora_alpha}</dd>
          <dt className="text-gray-400">Dropout</dt>
          <dd className="text-gray-200">{config.lora_dropout}</dd>
          <dt className="text-gray-400">Target Modules</dt>
          <dd className="text-gray-200">{config.target_modules.join(", ")}</dd>
          <dt className="text-gray-400">Base Model</dt>
          <dd className="text-gray-200 break-all">{config.base_model_name_or_path}</dd>
        </dl>
      ) : (
        <p className="text-sm text-gray-500 italic">No adapter found</p>
      )}
    </div>
  );
}
