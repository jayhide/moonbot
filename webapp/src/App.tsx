import { useState } from "react";
import { useModels } from "./hooks/useModels";
import { ModelList } from "./components/ModelList";
import { ComparisonPage } from "./components/ComparisonPage";
import type { ModelRun } from "./types/models";

type Page = { kind: "list" } | { kind: "compare"; models: ModelRun[] };

function App() {
  const { models, loading, error } = useModels();
  const [page, setPage] = useState<Page>({ kind: "list" });

  return (
    <div className="min-h-screen bg-gray-900 text-gray-100">
      <header className="border-b border-gray-800 px-6 py-4">
        <h1 className="text-xl font-bold">Moonbot Dashboard</h1>
        <p className="text-sm text-gray-400">
          {models.length > 0
            ? `${models.length} model runs`
            : loading
              ? "Loading..."
              : "No models found"}
        </p>
      </header>

      <main className="mx-auto max-w-7xl p-6">
        {error && (
          <div className="mb-4 rounded-lg bg-red-900/30 border border-red-700 p-4 text-red-300">
            Failed to load models: {error}
          </div>
        )}

        {loading ? (
          <div className="flex justify-center py-20 text-gray-500">
            Loading model runs...
          </div>
        ) : page.kind === "compare" ? (
          <ComparisonPage
            models={page.models}
            onBack={() => setPage({ kind: "list" })}
          />
        ) : (
          <ModelList
            models={models}
            onCompare={(selected) =>
              setPage({ kind: "compare", models: selected })
            }
          />
        )}
      </main>
    </div>
  );
}

export default App;
