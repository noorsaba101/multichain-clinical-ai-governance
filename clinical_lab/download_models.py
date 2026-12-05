"""Install the ready-trained BioBERT symptom tagger in its local environment."""

import subprocess
import sys

from .ner import BioBERTSymptomTagger, RUNTIME, RUNTIME_PYTHON


MODEL_WHEEL = (
    "https://huggingface.co/pmaitra/en_biobert_ner_symptom/resolve/"
    "55e47eee03744e52eb2474d6cbb0ffc131b8ccae/en_biobert_ner_symptom-any-py3-none-any.whl"
)


def main():
    if not RUNTIME_PYTHON.exists():
        subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(RUNTIME)], check=True)
    # The published pipeline needs spaCy 3.5. Keep its dependencies separate from the app's.
    subprocess.run(
        [str(RUNTIME_PYTHON), "-m", "pip", "install", "--only-binary=:all:",
         "numpy<2", "spacy==3.5.4", "spacy-transformers==1.2.5", MODEL_WHEEL],
        check=True,
    )
    BioBERTSymptomTagger().extract("The patient has a cough.")
    print(f"BioBERT symptom tagger installed in {RUNTIME}")


if __name__ == "__main__":
    main()
