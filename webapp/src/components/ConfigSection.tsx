import { useState } from "react";
import type { ModelConfig } from "../types/models";

interface ConfigSectionProps {
  config: ModelConfig;
}

/** Key/value display for model configuration fields. */
export function ConfigSection({ config }: ConfigSectionProps) {
  const [promptExpanded, setPromptExpanded] = useState(false);

  // Fields to display as key/value rows (excluding system_prompt which gets special treatment)
  const fields: [string, string | number | boolean][] = [
    ["System Prompt", config.use_system_prompt ? "Enabled" : "Disabled"],
    ["Display Name", config.display_name],
    ["Context Messages", config.context_messages],
    ["Reply Context Mode", config.reply_context_mode],
    ["Context Strategy", config.context_strategy],
    ["Format", config.format_type],
    ["Max Sequence Length", config.max_seq_length],
    ["Model", config.model_name],
    ["Inference Headroom", config.inference_headroom],
    ["Staleness Cutoff", config.staleness_cutoff_minutes > 0 ? `${config.staleness_cutoff_minutes} min` : "None"],
    ["Min Response Length", config.min_response_length],
    ["Temperature", config.temperature],
    ["Max Tokens", config.max_tokens],
    ["Top P", config.top_p],
    ["Repetition Penalty", config.repetition_penalty],
  ];

  return (
    <div>
      <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wide mb-2">
        Configuration
      </h3>
      <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
        {fields.map(([label, value]) => (
          <div key={label} className="contents">
            <dt className="text-gray-400">{label}</dt>
            <dd className="text-gray-200">{String(value)}</dd>
          </div>
        ))}
      </dl>

      {config.use_system_prompt && (
        <div className="mt-3">
          <button
            onClick={() => setPromptExpanded(!promptExpanded)}
            className="text-xs text-blue-400 hover:text-blue-300"
          >
            {promptExpanded ? "Hide" : "Show"} system prompt
          </button>
          {promptExpanded && (
            <pre className="mt-1 p-2 bg-gray-950 rounded text-xs text-gray-300 whitespace-pre-wrap overflow-x-auto">
              {config.system_prompt}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
