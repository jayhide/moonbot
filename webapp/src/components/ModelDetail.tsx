import type { ModelRun } from "../types/models";
import { ConfigSection } from "./ConfigSection";
import { LoraSection } from "./LoraSection";
import { TrainingSection } from "./TrainingSection";

interface ModelDetailProps {
  model: ModelRun;
}

export function ModelDetail({ model }: ModelDetailProps) {
  return (
    <div className="space-y-6">
      <ConfigSection config={model.model_config} />
      <LoraSection config={model.lora_config} />
      <TrainingSection info={model.training_info} dataSizeBytes={model.training_data_size_bytes} />
    </div>
  );
}
