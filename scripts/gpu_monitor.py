"""CLI GPU & Ollama VRAM telemetry monitor."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research_assistant_fastapi"))

from app.monitoring import query_nvidia_smi, query_ollama_loaded_models  # noqa: E402


def main() -> None:
    report = {
        "gpus": query_nvidia_smi(),
        "ollama_loaded_models": query_ollama_loaded_models(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
