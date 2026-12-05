"""Run the BioBERT spaCy pipeline in its isolated Python environment."""

import json
import os
import sys


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import en_biobert_ner_symptom
    import torch

    torch.set_num_threads(2)
    text = json.load(sys.stdin)
    with torch.inference_mode():
        document = en_biobert_ner_symptom.load()(text)
    print(json.dumps([
        {"phrase": entity.text, "start": entity.start_char, "end": entity.end_char, "label": entity.label_}
        for entity in document.ents
    ]))


if __name__ == "__main__":
    main()
