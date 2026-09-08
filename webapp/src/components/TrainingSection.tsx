import type { TrainingInfo } from "../types/models";

interface TrainingSectionProps {
  info: TrainingInfo | null;
  dataSizeBytes: number | null;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function TrainingSection({ info, dataSizeBytes }: TrainingSectionProps) {
  return (
    <div>
      <h3 className="text-sm font-semibold text-gray-400 uppercase tracking-wide mb-2">
        Training
      </h3>
      {info ? (
        <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-sm">
          <dt className="text-gray-400">Final Loss</dt>
          <dd className="text-gray-200 font-mono">{info.final_loss.toFixed(4)}</dd>
          {info.tail_loss != null && (
            <>
              <dt className="text-gray-400">Tail Loss</dt>
              <dd className="text-gray-200 font-mono">{info.tail_loss.toFixed(4)}</dd>
            </>
          )}
          {info.eval_loss != null && (
            <>
              <dt className="text-gray-400">Eval Loss</dt>
              <dd className="text-gray-200 font-mono">{info.eval_loss.toFixed(4)}</dd>
            </>
          )}
          {info.perplexity != null && (
            <>
              <dt className="text-gray-400">Perplexity</dt>
              <dd className="text-gray-200 font-mono">{info.perplexity.toFixed(2)}</dd>
            </>
          )}
          {info.best_eval_loss != null && info.best_eval_loss !== info.eval_loss && (
            <>
              <dt className="text-gray-400">Best Eval Loss</dt>
              <dd className="text-gray-200 font-mono">{info.best_eval_loss.toFixed(4)}</dd>
            </>
          )}
          {info.overfitting_gap != null && (
            <>
              <dt className="text-gray-400">Overfitting Gap</dt>
              <dd className={`font-mono ${info.overfitting_gap > 0.1 ? "text-yellow-400" : "text-gray-200"}`}>
                {info.overfitting_gap > 0 ? "+" : ""}{info.overfitting_gap.toFixed(4)}
              </dd>
            </>
          )}
          <dt className="text-gray-400">Training Samples</dt>
          <dd className="text-gray-200">{info.training_samples.toLocaleString()}</dd>
          {info.eval_samples != null && (
            <>
              <dt className="text-gray-400">Eval Samples</dt>
              <dd className="text-gray-200">{info.eval_samples.toLocaleString()}</dd>
            </>
          )}
          <dt className="text-gray-400">Epochs</dt>
          <dd className="text-gray-200">
            {info.epochs_completed != null
              ? `${info.epochs_completed.toFixed(1)} / ${info.epochs ?? "—"}`
              : (info.epochs ?? "—")}
            {info.stopped_early && " (early stop)"}
          </dd>
          {info.batch_size != null && (
            <>
              <dt className="text-gray-400">Batch Size</dt>
              <dd className="text-gray-200">{info.batch_size}</dd>
            </>
          )}
          {info.learning_rate != null && (
            <>
              <dt className="text-gray-400">Learning Rate</dt>
              <dd className="text-gray-200 font-mono">{info.learning_rate}</dd>
            </>
          )}
          {info.warmup_ratio != null && (
            <>
              <dt className="text-gray-400">Warmup Ratio</dt>
              <dd className="text-gray-200">{info.warmup_ratio}</dd>
            </>
          )}
          <dt className="text-gray-400">Base Model</dt>
          <dd className="text-gray-200 break-all">{info.base_model}</dd>
          {info.duration_seconds != null && (
            <>
              <dt className="text-gray-400">Duration</dt>
              <dd className="text-gray-200">
                {info.duration_seconds >= 3600
                  ? `${Math.floor(info.duration_seconds / 3600)}h ${Math.floor((info.duration_seconds % 3600) / 60)}m`
                  : `${Math.floor(info.duration_seconds / 60)}m ${Math.floor(info.duration_seconds % 60)}s`}
              </dd>
            </>
          )}
          {info.peak_gpu_memory_gb != null && (
            <>
              <dt className="text-gray-400">Peak GPU Memory</dt>
              <dd className="text-gray-200 font-mono">{info.peak_gpu_memory_gb.toFixed(1)} GB</dd>
            </>
          )}
          {dataSizeBytes != null && (
            <>
              <dt className="text-gray-400">Training Data</dt>
              <dd className="text-gray-200">{formatBytes(dataSizeBytes)}</dd>
            </>
          )}
        </dl>
      ) : (
        <p className="text-sm text-gray-500 italic">No training info available</p>
      )}
    </div>
  );
}
