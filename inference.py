"""Local CPU inference shared by the web application and follow-up experiments."""
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class Classifier:
    def __init__(self, path=Path("output/grouped/best")):
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(path), local_files_only=True, use_safetensors=True).cpu().eval()

    def lengths(self, texts):
        ids = self.tokenizer(texts, truncation=False, padding=False, verbose=False)["input_ids"]
        return [len(row) for row in ids]

    @torch.inference_mode()
    def scores(self, texts, limit=128, batch_size=32):
        """Return P(label=0) in input order, with no rounding before thresholding."""
        result = []
        for start in range(0, len(texts), batch_size):
            batch = self.tokenizer(texts[start:start+batch_size], padding=True, truncation=True,
                                   max_length=limit, return_tensors="pt")
            logits = self.model(**batch).logits
            result.extend(logits.softmax(dim=1)[:, 0].tolist())
        return result
