import { useCallback, useRef, useState } from "react";
import type {
  ContextMessage,
  InferenceStatus,
  InferenceResult,
  InferenceError,
} from "../types/inference";

export interface UseInferenceReturn {
  results: Record<string, InferenceResult>;
  errors: Record<string, InferenceError>;
  currentStatus: InferenceStatus | null;
  isRunning: boolean;
  error: string | null;
  run: (modelNames: string[], sampleId: string, contextOverride?: ContextMessage[]) => void;
  cancel: () => void;
}

/** Parse SSE events from a fetch ReadableStream response. */
async function readSSE(
  response: Response,
  handlers: {
    onEvent: (event: string, data: string) => void;
    onError: (msg: string) => void;
    onDone: () => void;
  },
  abortSignal: AbortSignal,
) {
  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  try {
    while (true) {
      if (abortSignal.aborted) break;
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Parse complete SSE messages (separated by double newline)
      const parts = buffer.split("\n\n");
      buffer = parts.pop() ?? "";

      for (const part of parts) {
        if (!part.trim()) continue;

        let eventType = "message";
        let data = "";

        for (const line of part.split("\n")) {
          if (line.startsWith("event: ")) {
            eventType = line.slice(7);
          } else if (line.startsWith("data: ")) {
            data = line.slice(6);
          }
        }

        if (eventType === "done") {
          handlers.onDone();
          return;
        }

        if (data) {
          handlers.onEvent(eventType, data);
        }
      }
    }
    // Stream ended without explicit done event
    handlers.onDone();
  } catch (err) {
    if (!abortSignal.aborted) {
      handlers.onError("Connection to server lost");
    }
  } finally {
    reader.releaseLock();
  }
}

export function useInference(): UseInferenceReturn {
  const [results, setResults] = useState<Record<string, InferenceResult>>({});
  const [errors, setErrors] = useState<Record<string, InferenceError>>({});
  const [currentStatus, setCurrentStatus] = useState<InferenceStatus | null>(
    null
  );
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const cancel = useCallback(() => {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsRunning(false);
    setCurrentStatus(null);
  }, []);

  const run = useCallback(
    (modelNames: string[], sampleId: string, contextOverride?: ContextMessage[]) => {
      // Close any existing connection
      cancel();

      // Reset state
      setResults({});
      setErrors({});
      setError(null);
      setIsRunning(true);
      setCurrentStatus(null);

      if (contextOverride) {
        // POST with JSON body — use fetch + ReadableStream SSE parsing
        const abortController = new AbortController();
        abortRef.current = abortController;

        fetch("/api/compare", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            models: modelNames,
            sample_id: sampleId,
            context_override: contextOverride,
          }),
          signal: abortController.signal,
        })
          .then((resp) => {
            if (!resp.ok) {
              if (resp.status === 409) {
                setError("Another inference job is already running.");
              } else {
                setError(`Server error: ${resp.status}`);
              }
              setIsRunning(false);
              setCurrentStatus(null);
              return;
            }

            return readSSE(
              resp,
              {
                onEvent: (event, data) => {
                  if (event === "status") {
                    setCurrentStatus(JSON.parse(data));
                  } else if (event === "result") {
                    const parsed: InferenceResult = JSON.parse(data);
                    setResults((prev) => ({ ...prev, [parsed.model]: parsed }));
                  } else if (event === "error") {
                    const parsed: InferenceError = JSON.parse(data);
                    setErrors((prev) => ({ ...prev, [parsed.model]: parsed }));
                  }
                },
                onError: (msg) => {
                  setError(msg);
                  setIsRunning(false);
                  setCurrentStatus(null);
                },
                onDone: () => {
                  abortRef.current = null;
                  setIsRunning(false);
                  setCurrentStatus(null);
                },
              },
              abortController.signal,
            );
          })
          .catch((err) => {
            if (err.name !== "AbortError") {
              setError("Failed to connect to server.");
              setIsRunning(false);
              setCurrentStatus(null);
            }
          });
      } else {
        // GET with EventSource (original path)
        const params = new URLSearchParams({
          models: modelNames.join(","),
          sample_id: sampleId,
        });

        const es = new EventSource(`/api/compare?${params}`);
        eventSourceRef.current = es;

        es.addEventListener("status", (e) => {
          const data: InferenceStatus = JSON.parse(e.data);
          setCurrentStatus(data);
        });

        es.addEventListener("result", (e) => {
          const data: InferenceResult = JSON.parse(e.data);
          setResults((prev) => ({ ...prev, [data.model]: data }));
        });

        es.addEventListener("error", (e) => {
          if (e instanceof MessageEvent && e.data) {
            const data: InferenceError = JSON.parse(e.data);
            setErrors((prev) => ({ ...prev, [data.model]: data }));
          } else {
            setError("Connection to server lost");
            es.close();
            eventSourceRef.current = null;
            setIsRunning(false);
            setCurrentStatus(null);
          }
        });

        es.addEventListener("done", () => {
          es.close();
          eventSourceRef.current = null;
          setIsRunning(false);
          setCurrentStatus(null);
        });

        es.onerror = () => {
          if (es.readyState === EventSource.CLOSED) {
            setError("Failed to connect. Another inference job may be running.");
            es.close();
            eventSourceRef.current = null;
            setIsRunning(false);
            setCurrentStatus(null);
          }
        };
      }
    },
    [cancel]
  );

  return { results, errors, currentStatus, isRunning, error, run, cancel };
}
