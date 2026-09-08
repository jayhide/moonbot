/** ModelConfig fields from pipeline/model_config.py (excludes name_map). */
export interface ModelConfig {
  use_system_prompt: boolean;
  system_prompt: string;
  display_name: string;
  context_messages: number;
  reply_context_mode: string;
  context_strategy: string;
  format_type: string;
  min_response_length: number;
  max_seq_length: number;
  model_name: string;
  inference_headroom: number;
  staleness_cutoff_minutes: number;
  temperature: number;
  max_tokens: number;
  top_p: number;
  repetition_penalty: number;
}

/** LoRA adapter configuration from adapter_config.json. */
export interface LoraConfig {
  r: number;
  lora_alpha: number;
  lora_dropout: number;
  target_modules: string[];
  base_model_name_or_path: string;
}

/** Normalized training info from training_info.json. */
export interface TrainingInfo {
  base_model: string;
  training_samples: number;
  eval_samples: number | null;
  final_loss: number;
  tail_loss: number | null;
  eval_loss: number | null;
  perplexity: number | null;
  best_eval_loss: number | null;
  overfitting_gap: number | null;
  stopped_early: boolean | null;
  epochs_completed: number | null;
  epochs: number | null;
  batch_size: number | null;
  learning_rate: number | null;
  warmup_ratio: number | null;
  duration_seconds: number | null;
  peak_gpu_memory_gb: number | null;
  started_at: string | null;
  ended_at: string | null;
}

/** A single model run as returned by GET /api/models. */
export interface ModelRun {
  name: string;
  status: "complete" | "incomplete";
  model_config: ModelConfig;
  lora_config: LoraConfig | null;
  training_info: TrainingInfo | null;
  training_data_size_bytes: number | null;
}
