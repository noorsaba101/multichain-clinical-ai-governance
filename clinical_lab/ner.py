"""Offline access to the published BioBERT symptom tagger."""

import json
import os
from pathlib import Path
import subprocess

from .symptoms import ROOT


RUNTIME = ROOT / "models/biobert-symptom-runtime"
RUNTIME_PYTHON = RUNTIME / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
WORKER = Path(__file__).with_name("biobert_worker.py")


class BioBERTSymptomTagger:
    @property
    def available(self):
        return RUNTIME_PYTHON.is_file()

    def extract(self, text):
        try:
            result = subprocess.run(
                [str(RUNTIME_PYTHON), "-I", "-B", str(WORKER)],
                input=json.dumps(text), capture_output=True, text=True, encoding="utf-8",
                timeout=60, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(
                "BioBERT extraction failed. Check the installation with python -m clinical_lab.download_models."
            ) from exc
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("BioBERT extraction timed out. Try a shorter case.") from exc
        return json.loads(result.stdout)
