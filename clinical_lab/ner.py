"""Optional local neural symptom inspection and BioBERT alias suggestions."""

from functools import lru_cache

from .symptoms import ROOT, mention_status, normalize


PRETRAINED = ROOT / "models/pretrained"


class LocalMedicalNLP:
    def __init__(self, matcher, root=PRETRAINED):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

        self.torch = torch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.root = root
        path = root / "symptom-ner"
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        tagger = AutoModelForTokenClassification.from_pretrained(
            path, local_files_only=True, use_safetensors=True, trust_remote_code=False
        )
        self.tagger = pipeline("token-classification", model=tagger, tokenizer=tokenizer,
                               aggregation_strategy="simple", device=self.device)
        self.labels = [(term, label) for term, label in matcher.labels.items()
                       if matcher.aliases.get(normalize(label)) == (term,)]

    @lru_cache(maxsize=1)
    def _encoder(self):
        from tokenizers import BertWordPieceTokenizer, Tokenizer
        from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

        path = self.root / "biobert"
        # The original cased BioBERT release supplies a WordPiece vocabulary
        # but no tokenizer.json. Build its fast tokenizer locally.
        wordpiece = BertWordPieceTokenizer(str(path / "vocab.txt"), lowercase=False)
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer.from_str(wordpiece.to_str()), unk_token="[UNK]", sep_token="[SEP]",
            pad_token="[PAD]", cls_token="[CLS]", mask_token="[MASK]",
        )
        config = BertConfig.from_json_file(path / "config.json")
        model = BertModel.from_pretrained(
            path, config=config, local_files_only=True, weights_only=True,
        ).eval()
        return tokenizer, model.to(self.device)

    def embed(self, texts):
        tokenizer, model = self._encoder()
        torch = self.torch
        data = tokenizer(texts, padding=True, truncation=True, max_length=40, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            hidden = model(**data).last_hidden_state
            mask = data["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, dim=-1)

    @lru_cache(maxsize=1)
    def label_embeddings(self):
        return self.torch.cat([
            self.embed([label for _, label in self.labels[start:start + 48]])
            for start in range(0, len(self.labels), 48)
        ])

    def inspect(self, text, matcher):
        normalized = normalize(text)
        spans = []
        distinct = set()
        for entity in self.tagger(normalized, stride=48):
            if entity["entity_group"].lower() != "sign_symptom":
                continue
            start, end = int(entity["start"]), int(entity["end"])
            phrase = normalized[start:end]
            if (start, end) in distinct:
                continue
            distinct.add((start, end))
            spans.append({"phrase": phrase, "score": round(float(entity["score"]), 3),
                          "status": mention_status(normalized, start, end),
                          "known_alias": bool(matcher.pattern.search(phrase))})
        unresolved = [span for span in spans if span["status"] == "present" and not span["known_alias"]][:8]
        if unresolved:
            similarities = self.embed([span["phrase"] for span in unresolved]) @ self.label_embeddings().T
            top = similarities.topk(k=3, dim=1)
            for span, values, indices in zip(unresolved, top.values.tolist(), top.indices.tolist()):
                span["biobert_suggestions"] = [
                    {"feature_id": self.labels[index][0], "symptom": self.labels[index][1],
                     "cosine_similarity": round(float(value), 3)}
                    for value, index in zip(values, indices)
                ]
        return spans
