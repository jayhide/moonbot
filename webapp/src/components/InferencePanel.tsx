import { useState } from "react";
import type {
  InferenceResult,
  InferenceStatus,
  InferenceError,
} from "../types/inference";

interface InferencePanelProps {
  modelName: string;
  result: InferenceResult | null;
  status: InferenceStatus | null;
  error: InferenceError | null;
  isRunning: boolean;
}

function Spinner() {
  return (
    <svg
      className="inline-block h-4 w-4 animate-spin text-blue-400"
      viewBox="0 0 24 24"
      fill="none"
    >
      <circle
        className="opacity-25"
        cx="12"
        cy="12"
        r="10"
        stroke="currentColor"
        strokeWidth="4"
      />
      <path
        className="opacity-75"
        fill="currentColor"
        d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"
      />
    </svg>
  );
}

export function InferencePanel({
  modelName,
  result,
  status,
  error,
  isRunning,
}: InferencePanelProps) {
  const [showPrompt, setShowPrompt] = useState(false);
  const isActive = status?.model === modelName;
  const phase = isActive ? status.phase : null;

  return (
    <div className="rounded-lg border border-gray-700 bg-gray-800/50 p-4">
      <div className="flex items-center justify-between mb-3">
        <h3 className="text-sm font-semibold text-gray-200">{modelName}</h3>
        {phase && (
          <span className="flex items-center gap-1.5 text-xs text-blue-300">
            <Spinner />
            {phase === "loading_base"
              ? "Loading base model..."
              : phase === "loading_adapter" || phase === "loading"
                ? "Loading adapter..."
                : "Generating..."}
          </span>
        )}
        {result && !isActive && (
          <span className="text-xs text-green-400">Done</span>
        )}
        {error && (
          <span className="text-xs text-red-400">Error</span>
        )}
      </div>

      {result ? (
        <div>
          <div className="text-sm text-gray-200 whitespace-pre-wrap">
            {result.response}
          </div>
          <button
            onClick={() => setShowPrompt((v) => !v)}
            className="mt-2 text-xs text-gray-500 hover:text-gray-300"
          >
            {showPrompt ? "Hide prompt" : "Show prompt"}
          </button>
          {showPrompt && (
            <pre className="mt-2 text-xs text-gray-500 whitespace-pre-wrap bg-gray-900 rounded p-2 max-h-60 overflow-y-auto">
              {result.prompt}
            </pre>
          )}
        </div>
      ) : error ? (
        <div className="text-sm text-red-400">{error.message}</div>
      ) : isRunning && !isActive ? (
        <div className="text-sm text-gray-500 italic">Waiting...</div>
      ) : !isRunning ? (
        <div className="text-sm text-gray-600 italic">
          Select a sample and run comparison
        </div>
      ) : null}
    </div>
  );
}
