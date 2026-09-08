/** A context message within a training sample. */
export interface ContextMessage {
  author: string;
  author_id: string;
  content: string;
  timestamp: string;
  is_reply_target: boolean;
}

/** The ground-truth response in a training sample. */
export interface SampleResponse {
  content: string;
  timestamp: string;
  is_reply: boolean;
  reply_to_id: string | null;
}

/** A training sample as returned by GET /api/samples. */
export interface Sample {
  id: string;
  channel_name: string;
  context: ContextMessage[];
  response: SampleResponse | null;
  reply_context: ContextMessage[] | null;
}

/** SSE status event from the compare endpoint. */
export interface InferenceStatus {
  phase: "loading" | "loading_base" | "loading_adapter" | "generating";
  model: string;
  model_index: number;
  total: number;
}

/** SSE result event — one model's generated response. */
export interface InferenceResult {
  model: string;
  response: string;
  prompt: string;
}

/** SSE error event — a per-model failure. */
export interface InferenceError {
  model: string;
  message: string;
}
