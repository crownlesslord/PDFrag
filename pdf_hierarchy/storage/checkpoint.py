import json
from pathlib import Path
from typing import Dict, Any

class CheckpointManager:
    def __init__(self, checkpoint_file: Path = Path("data/ingestion_checkpoints.json")):
        self.checkpoint_file = Path(checkpoint_file)
        self.checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.checkpoint_file.exists():
            self._save_checkpoints({})

    def _load_checkpoints(self) -> Dict[str, Dict[str, Any]]:
        try:
            if self.checkpoint_file.exists():
                with open(self.checkpoint_file, "r", encoding="utf-8") as f:
                    return json.load(f)
        except Exception as e:
            print(f"[WARNING] Failed to load checkpoints: {e}")
        return {}

    def _save_checkpoints(self, data: Dict[str, Dict[str, Any]]):
        try:
            with open(self.checkpoint_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
        except Exception as e:
            print(f"[ERROR] Failed to save checkpoints: {e}")

    def get_status(self, filename: str) -> str:
        """
        Returns the current ingestion status of a file. Defaults to 'PENDING'.
        """
        checkpoints = self._load_checkpoints()
        return checkpoints.get(filename, {}).get("status", "PENDING")

    def set_status(self, filename: str, status: str, metadata: Dict[str, Any] = None):
        """
        Sets the status for a given file.
        """
        checkpoints = self._load_checkpoints()
        if filename not in checkpoints:
            checkpoints[filename] = {}
        checkpoints[filename]["status"] = status
        if metadata:
            if "metadata" not in checkpoints[filename]:
                checkpoints[filename]["metadata"] = {}
            checkpoints[filename]["metadata"].update(metadata)
        self._save_checkpoints(checkpoints)

    def get_metadata(self, filename: str) -> Dict[str, Any]:
        checkpoints = self._load_checkpoints()
        return checkpoints.get(filename, {}).get("metadata", {})

    def reset(self, filename: str):
        """
        Resets checkpoint status of a file to PENDING.
        """
        checkpoints = self._load_checkpoints()
        if filename in checkpoints:
            checkpoints[filename]["status"] = "PENDING"
            self._save_checkpoints(checkpoints)
