import { useEffect, useRef, useState } from "react";
import type { ModelRun } from "../types/models";
import type { ContextMessage, Sample } from "../types/inference";
import { useInference } from "../hooks/useInference";
import { unloadModel } from "../api/client";
import { SamplePicker } from "./SamplePicker";
import { SampleContext } from "./SampleContext";
import { InferencePanel } from "./InferencePanel";

interface ComparisonPageProps {
  models: ModelRun[];
  onBack: () => void;
}

export function ComparisonPage({ models, onBack }: ComparisonPageProps) {
  const [selectedSample, setSelectedSample] = useState<Sample | null>(null);
  const [editedContext, setEditedContext] = useState<ContextMessage[] | null>(null);
  const [editing, setEditing] = useState(false);
  const inference = useInference();
  const contextRef = useRef<HTMLDivElement>(null);

  // Unload cached model when leaving the comparison page
  useEffect(() => {
    return () => {
      unloadModel();
    };
  }, []);

  useEffect(() => {
    if (contextRef.current) {
      contextRef.current.scrollTop = contextRef.current.scrollHeight;
    }
  }, [selectedSample]);

  // Reset edited context when sample changes
  useEffect(() => {
    setEditedContext(null);
    setEditing(false);
  }, [selectedSample]);

  const handleRun = () => {
    if (!selectedSample) return;
    inference.run(
      models.map((m) => m.name),
      selectedSample.id,
      editedContext ?? undefined
    );
  };

  const handleToggleEdit = () => {
    if (!editing && editedContext === null && selectedSample) {
      // Entering edit mode for the first time: copy original context
      setEditedContext([...selectedSample.context]);
    }
    setEditing(!editing);
  };

  const handleReset = () => {
    setEditedContext(null);
  };

  const isModified = editedContext !== null;

  return (
    <div>
      {/* Header */}
      <div className="mb-6 flex items-center justify-between">
        <div className="flex items-center gap-4">
          <button
            onClick={onBack}
            className="rounded px-3 py-1.5 text-sm font-medium bg-zinc-700 text-zinc-300 hover:bg-zinc-600"
          >
            &larr; Back
          </button>
          <h2 className="text-lg font-semibold text-gray-100">
            Compare Outputs
          </h2>
        </div>
        <div className="flex items-center gap-2">
          {models.map((m) => (
            <span
              key={m.name}
              className="rounded-full bg-blue-900/40 border border-blue-700 px-3 py-0.5 text-xs text-blue-300"
            >
              {m.name}
            </span>
          ))}
        </div>
      </div>

      <div className="grid grid-cols-[320px_1fr] gap-6">
        {/* Left: Sample picker */}
        <div>
          <SamplePicker
            selected={selectedSample}
            onSelect={setSelectedSample}
            disabled={inference.isRunning}
          />
        </div>

        {/* Right: Context + results */}
        <div className="space-y-4">
          {/* Selected sample context */}
          {selectedSample && (
            <div className={`rounded-lg border ${isModified ? "border-yellow-600" : "border-gray-700"} bg-gray-800/50 p-4`}>
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <h3 className="text-sm font-semibold text-gray-300">
                    Conversation Context
                  </h3>
                  {isModified && (
                    <span className="text-xs text-yellow-400 bg-yellow-900/30 border border-yellow-700 rounded px-1.5 py-0.5">
                      edited
                    </span>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={handleToggleEdit}
                    disabled={inference.isRunning}
                    className={`rounded px-3 py-1.5 text-sm font-medium disabled:opacity-50 ${
                      editing
                        ? "bg-yellow-600 text-white hover:bg-yellow-500"
                        : "bg-zinc-700 text-zinc-300 hover:bg-zinc-600"
                    }`}
                  >
                    {editing ? "Done Editing" : "Edit Context"}
                  </button>
                  <button
                    onClick={handleRun}
                    disabled={inference.isRunning}
                    className="rounded px-4 py-1.5 text-sm font-medium bg-blue-600 text-white hover:bg-blue-500 disabled:opacity-50 disabled:hover:bg-blue-600"
                  >
                    {inference.isRunning ? "Running..." : "Run Comparison"}
                  </button>
                </div>
              </div>
              <div ref={contextRef} className="max-h-80 overflow-y-auto">
                <SampleContext
                  sample={selectedSample}
                  editable={editing}
                  editedContext={editedContext}
                  onContextChange={setEditedContext}
                  onReset={handleReset}
                />
              </div>
            </div>
          )}

          {/* Global error */}
          {inference.error && (
            <div className="rounded-lg bg-red-900/30 border border-red-700 p-3 text-sm text-red-300">
              {inference.error}
            </div>
          )}

          {/* Inference panels */}
          {(inference.isRunning ||
            Object.keys(inference.results).length > 0 ||
            Object.keys(inference.errors).length > 0) && (
            <div
              className="grid gap-4"
              style={{
                gridTemplateColumns: `repeat(${models.length}, minmax(0, 1fr))`,
              }}
            >
              {models.map((m) => (
                <InferencePanel
                  key={m.name}
                  modelName={m.name}
                  result={inference.results[m.name] ?? null}
                  status={inference.currentStatus}
                  error={inference.errors[m.name] ?? null}
                  isRunning={inference.isRunning}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
