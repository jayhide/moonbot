import { useCallback, useEffect, useState } from "react";
import type { Sample } from "../types/inference";
import { getSamples, getUnseenSamples } from "../api/client";

type SampleSource = "training" | "unseen";

interface SamplePickerProps {
  selected: Sample | null;
  onSelect: (sample: Sample) => void;
  disabled?: boolean;
}

export function SamplePicker({
  selected,
  onSelect,
  disabled,
}: SamplePickerProps) {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [source, setSource] = useState<SampleSource>("training");

  const fetchSamples = useCallback(async (src: SampleSource) => {
    setLoading(true);
    setError(null);
    try {
      const fetcher = src === "training" ? getSamples : getUnseenSamples;
      const data = await fetcher(20);
      setSamples(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load samples");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchSamples(source);
  }, [fetchSamples, source]);

  const switchSource = (src: SampleSource) => {
    if (src !== source) {
      setSource(src);
    }
  };

  const truncate = (text: string, maxLen: number) =>
    text.length > maxLen ? text.slice(0, maxLen) + "..." : text;

  return (
    <div>
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-1">
          <button
            onClick={() => switchSource("training")}
            disabled={disabled}
            className={`rounded-l px-3 py-1 text-xs font-medium transition-colors ${
              source === "training"
                ? "bg-blue-600 text-white"
                : "bg-zinc-700 text-zinc-400 hover:bg-zinc-600"
            } disabled:opacity-50`}
          >
            Training
          </button>
          <button
            onClick={() => switchSource("unseen")}
            disabled={disabled}
            className={`rounded-r px-3 py-1 text-xs font-medium transition-colors ${
              source === "unseen"
                ? "bg-blue-600 text-white"
                : "bg-zinc-700 text-zinc-400 hover:bg-zinc-600"
            } disabled:opacity-50`}
          >
            Unseen
          </button>
        </div>
        <button
          onClick={() => fetchSamples(source)}
          disabled={loading || disabled}
          className="rounded px-3 py-1 text-xs font-medium bg-zinc-700 text-zinc-300 hover:bg-zinc-600 disabled:opacity-50"
        >
          {loading ? "Loading..." : "Shuffle"}
        </button>
      </div>

      {error && (
        <div className="mb-2 text-sm text-red-400">{error}</div>
      )}

      <div className="space-y-1.5 max-h-[60vh] overflow-y-auto pr-1">
        {samples.map((sample) => {
          const isSelected = selected?.id === sample.id;
          const lastContext =
            sample.context.length > 0
              ? sample.context[sample.context.length - 1]
              : null;
          return (
            <button
              key={sample.id}
              onClick={() => onSelect(sample)}
              disabled={disabled}
              className={`w-full text-left rounded-lg border p-2.5 text-sm transition-colors ${
                isSelected
                  ? "border-blue-500 bg-blue-900/20"
                  : "border-gray-700 bg-gray-800/50 hover:border-gray-500"
              } disabled:opacity-50`}
            >
              <div className="flex items-center gap-2 mb-1">
                <span className="text-xs text-gray-500">
                  #{sample.channel_name}
                </span>
                <span className="text-xs text-gray-600">
                  {sample.context.length} ctx msgs
                </span>
                {sample.response?.is_reply && (
                  <span className="text-xs text-purple-400">reply</span>
                )}
              </div>
              {lastContext && (
                <div className="text-gray-400 text-xs mb-1">
                  <span className="text-blue-400">{lastContext.author}</span>:{" "}
                  {truncate(lastContext.content, 80)}
                </div>
              )}
              {sample.response && (
                <div className="text-green-400/70 text-xs">
                  &rarr; {truncate(sample.response.content, 80)}
                </div>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
