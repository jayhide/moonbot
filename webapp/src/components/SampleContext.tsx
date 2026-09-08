import type { ContextMessage, Sample } from "../types/inference";

interface SampleContextProps {
  sample: Sample;
  editable?: boolean;
  editedContext?: ContextMessage[] | null;
  onContextChange?: (context: ContextMessage[]) => void;
  onReset?: () => void;
}

export function SampleContext({
  sample,
  editable = false,
  editedContext,
  onContextChange,
  onReset,
}: SampleContextProps) {
  const context = editedContext ?? sample.context;
  const isModified = editedContext !== null && editedContext !== undefined;

  const updateMessage = (index: number, field: "author" | "content", value: string) => {
    const updated = context.map((msg, i) =>
      i === index ? { ...msg, [field]: value } : msg
    );
    onContextChange?.(updated);
  };

  const deleteMessage = (index: number) => {
    onContextChange?.(context.filter((_, i) => i !== index));
  };

  const addMessage = () => {
    onContextChange?.([
      ...context,
      { author: "", author_id: "", content: "", timestamp: "", is_reply_target: false },
    ]);
  };

  return (
    <div className="space-y-1">
      <div className="mb-2 flex items-center justify-between">
        <div className="text-xs font-medium text-gray-400 uppercase tracking-wide">
          #{sample.channel_name}
        </div>
        {editable && isModified && (
          <button
            onClick={onReset}
            className="text-xs text-yellow-400 hover:text-yellow-300"
          >
            Reset
          </button>
        )}
      </div>

      {editable ? (
        <div className="space-y-1.5">
          {context.map((msg, i) => (
            <div key={i} className="flex items-start gap-1.5 text-sm group">
              <button
                onClick={() => deleteMessage(i)}
                className="mt-0.5 text-gray-600 hover:text-red-400 text-xs font-mono shrink-0"
                title="Remove message"
              >
                &times;
              </button>
              {msg.is_reply_target && (
                <span className="text-gray-500 text-xs mt-0.5 shrink-0">[replying to]</span>
              )}
              <input
                type="text"
                value={msg.author}
                onChange={(e) => updateMessage(i, "author", e.target.value)}
                className="w-24 shrink-0 bg-gray-700 border border-gray-600 rounded px-1.5 py-0.5 text-blue-300 font-medium text-sm focus:outline-none focus:border-blue-500"
              />
              <span className="text-gray-400 mt-0.5">:</span>
              <input
                type="text"
                value={msg.content}
                onChange={(e) => updateMessage(i, "content", e.target.value)}
                className="flex-1 bg-gray-700 border border-gray-600 rounded px-1.5 py-0.5 text-gray-300 text-sm focus:outline-none focus:border-blue-500"
              />
            </div>
          ))}
          <button
            onClick={addMessage}
            className="text-xs text-gray-500 hover:text-gray-300 mt-1"
          >
            + Add message
          </button>
        </div>
      ) : (
        context.map((msg, i) => (
          <div key={i} className="text-sm">
            {msg.is_reply_target && (
              <span className="text-gray-500 text-xs mr-1">[replying to]</span>
            )}
            <span className="font-medium text-blue-300">{msg.author}</span>
            <span className="text-gray-400">: </span>
            <span className="text-gray-300">{msg.content}</span>
          </div>
        ))
      )}

      {sample.response && (
        <div className="mt-3 pt-2 border-t border-gray-700">
          <div className="text-xs font-medium text-gray-500 mb-1">
            Ground truth
          </div>
          <div className="text-sm text-green-300">{sample.response.content}</div>
        </div>
      )}
    </div>
  );
}
