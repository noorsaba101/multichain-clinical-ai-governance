"""Download the two public, pinned NLP checkpoints for offline use."""

from concurrent.futures import ThreadPoolExecutor
import os

from .symptoms import ROOT


MODELS = (
    ("d4data/biomedical-ner-all", "015a4050c9ac99722e61c547aa9b4282bcbedc7f", "symptom-ner",
     ["model.safetensors", "config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]),
    ("dmis-lab/biobert-base-cased-v1.1", "924f12e0c3db7f156a765ad53fb6b11e7afedbc8", "biobert",
     ["pytorch_model.bin", "config.json", "vocab.txt"]),
)


def main():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "45")
    from huggingface_hub import snapshot_download

    def fetch(spec):
        repo, revision, local_name, files = spec
        return snapshot_download(repo, revision=revision, local_dir=ROOT / "models/pretrained" / local_name,
                                 allow_patterns=files, token=False, max_workers=4)

    with ThreadPoolExecutor(max_workers=2) as executor:
        for folder in executor.map(fetch, MODELS):
            print(folder)


if __name__ == "__main__":
    main()
