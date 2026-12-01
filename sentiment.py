import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import tarfile
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL_ID = "Xenova/distilbert-base-uncased-finetuned-sst-2-english"
MODEL_REVISION = "0b6928efcb76139cae2c6881d49cda67fe119f42"
MODEL_DIR = Path(__file__).resolve().parent / ".models" / MODEL_REVISION
IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"
IMDB_FILE = Path(__file__).resolve().parent / ".data" / "aclImdb_v1.tar.gz"
IMDB_MIXED_LABELS = Path(__file__).resolve().parent / "examples" / "imdb_mixed_labels.csv"
IMDB_MIXED_DEV_LABELS = IMDB_MIXED_LABELS.with_name("imdb_mixed_dev_labels.csv")
MOBO_URL = "https://zenodo.org/records/6348894/files/MOBO%20Dataset.zip?download=1"
MOBO_FILE = IMDB_FILE.with_name("mobo-0.2.zip")
MOBO_SHA256 = "8edb76cf834ab01a0dac34d2d06468368424bdbe1143fce1c56d121f476d94e6"
LABELS = ("NEGATIVE", "POSITIVE", "MIXED")
STRONG_EVIDENCE = 0.85
MIN_EVIDENCE_SHARE = 0.35
SEGMENT_BREAK = re.compile(r"(?<=[.!?])\s+|\s*;\s*|\s*,?\s+\b(?:but|yet|however)\b\s*,?\s*", re.IGNORECASE)


def cached_download(url, target):
    if target.is_file():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as download:
        temporary = Path(download.name)
    try:
        with urlopen(url, timeout=60) as response, temporary.open("wb") as output:
            shutil.copyfileobj(response, output)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def model_file(name):
    return cached_download(
        f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}", MODEL_DIR / name
    )


def read_imdb_reviews(archive, labels_by_path):
    rows = []
    # Read in archive order to avoid seeking backward through the compressed file.
    for member in archive.getmembers():
        if member.name in labels_by_path and member.isfile():
            with archive.extractfile(member) as stream:
                text = stream.read().decode("utf-8").replace("<br />", " ")
            rows.append({"text": text, "label": labels_by_path[member.name]})
    if len(rows) != len(labels_by_path):
        raise ValueError("The IMDb archive does not match the selected review IDs.")
    return rows


def imdb_test_sample():
    randomizer = random.Random(42)
    with tarfile.open(cached_download(IMDB_URL, IMDB_FILE), "r:gz") as archive:
        files = sorted(
            member.name
            for member in archive.getmembers()
            if member.isfile() and member.name.startswith("aclImdb/test/")
        )
        picked = {}
        for folder, label in (("neg", "NEGATIVE"), ("pos", "POSITIVE")):
            names = [name for name in files if name.startswith(f"aclImdb/test/{folder}/")]
            picked.update(dict.fromkeys(randomizer.sample(names, 50), label))
        return read_imdb_reviews(archive, picked)


def imdb_mixed_sample(labels_path=IMDB_MIXED_LABELS):
    with labels_path.open(encoding="utf-8", newline="") as stream:
        labels = list(csv.DictReader(stream))
    review_ids = [row["review_id"] for row in labels]
    if len(set(review_ids)) != len(labels) or any(not review_id.isascii() or not review_id.isdecimal() for review_id in review_ids):
        raise ValueError("Expected unique numeric IMDb review IDs.")
    picked = {
        f"aclImdb/train/unsup/{row['review_id']}_0.txt": row["label"]
        for row in labels
    }
    with tarfile.open(cached_download(IMDB_URL, IMDB_FILE), "r:gz") as archive:
        return read_imdb_reviews(archive, picked)


def mobo_sample():
    archive_path = cached_download(MOBO_URL, MOBO_FILE)
    if hashlib.sha256(archive_path.read_bytes()).hexdigest() != MOBO_SHA256:
        raise ValueError("The MOBO archive does not match the published v0.2 release.")
    # The release codes 0/1 as positive/negative and 2/3 as plot/other.
    sentiment_labels = {0: "POSITIVE", 1: "NEGATIVE"}
    groups = defaultdict(list)
    with zipfile.ZipFile(archive_path) as archive, archive.open("IMDB_annotated.json") as records:
        for line in records:
            row = json.loads(line)
            meta = row["meta"]
            labels = {annotation["label"] for annotation in row["annotations"]}
            groups[meta["doc_index"]].append((int(meta["sent_index"]), row["text"], labels))

    reviews = []
    for sentences in groups.values():
        sentences.sort(key=lambda sentence: sentence[0])
        if [index for index, _, _ in sentences] != list(range(len(sentences))):
            continue
        if any(len(labels) != 1 for _, _, labels in sentences):
            continue
        polarities = {
            sentiment_labels[label]
            for _, _, labels in sentences
            for label in labels
            if label in sentiment_labels
        }
        if polarities:
            text = " ".join(sentence for _, sentence, _ in sentences)
            reviews.append({"text": text, "label": "MIXED" if len(polarities) == 2 else polarities.pop()})
    return reviews


class Classifier:
    def __init__(self):
        config = json.loads(model_file("config.json").read_text(encoding="utf-8"))
        self.labels = [config["id2label"][str(index)] for index in range(len(config["id2label"]))]
        if set(self.labels) != set(LABELS[:2]):
            raise ValueError("The model must use POSITIVE and NEGATIVE labels.")
        self.tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"), pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_file("onnx/model_quantized.onnx")), options, providers=["CPUExecutionProvider"]
        )

    def predict(self, texts):
        encoded = self.tokenizer.encode_batch(texts)
        inputs = {
            "input_ids": np.asarray([entry.ids for entry in encoded], dtype=np.int64),
            "attention_mask": np.asarray([entry.attention_mask for entry in encoded], dtype=np.int64),
        }
        logits = self.session.run(None, inputs)[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = exp / exp.sum(axis=1, keepdims=True)
        return [
            {"text": text, "label": self.labels[index], "score": float(row[index])}
            for text, row, index in zip(texts, probabilities, probabilities.argmax(axis=1))
        ]

    def analyze(self, text, min_share=MIN_EVIDENCE_SHARE):
        text = text.strip()
        if not text:
            raise ValueError("Enter a non-empty review.")
        segments = [part.strip() for part in SEGMENT_BREAK.split(text) if part.strip()]
        document, = self.predict([text])
        evidence = [document]
        if segments and segments != [text]:
            evidence = []
            for start in range(0, len(segments), 32):
                evidence.extend(self.predict(segments[start:start + 32]))
        strong_votes = Counter(item["label"] for item in evidence if item["score"] >= STRONG_EVIDENCE)
        mixed = all(
            strong_votes[label] / len(evidence) >= min_share for label in self.labels
        )
        return {
            "label": "MIXED" if mixed else document["label"],
            "document_label": document["label"],
            "evidence": evidence,
        }


def metrics(expected, predicted):
    matrix = {label: dict.fromkeys(LABELS, 0) for label in LABELS}
    for actual, guess in zip(expected, predicted, strict=True):
        matrix[actual][guess] += 1
    f1 = {}
    precision = {}
    recall = {}
    for label in LABELS:
        support = sum(matrix[label].values())
        if support == 0:
            continue
        hits = matrix[label][label]
        predictions = sum(row[label] for row in matrix.values())
        total = support + predictions
        f1[label] = 2 * hits / total
        precision[label] = hits / predictions if predictions else 0.0
        recall[label] = hits / support
    return {
        "samples": len(expected),
        "accuracy": sum(matrix[label][label] for label in LABELS) / len(expected),
        "macro_f1": sum(f1.values()) / len(f1),
        "mixed_predictions": sum(row["MIXED"] for row in matrix.values()),
        "precision_by_label": precision,
        "recall_by_label": recall,
        "f1_by_label": f1,
        "confusion_matrix": matrix,
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze sentiment in English movie reviews.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text", help="Classify one review.")
    mode.add_argument("--evaluate", type=Path, help="Evaluate a CSV with text and label columns.")
    mode.add_argument("--imdb-sample", action="store_true", help="Evaluate 100 IMDb test reviews.")
    mode.add_argument("--imdb-mixed", action="store_true", help="Evaluate reference labels for real mixed IMDb reviews.")
    mode.add_argument("--imdb-mixed-dev", action="store_true", help="Evaluate the development set used for rule selection.")
    mode.add_argument("--mobo", action="store_true", help="Evaluate labels derived from the human-annotated MOBO sentences.")
    parser.add_argument(
        "--mixed-share", type=float, default=MIN_EVIDENCE_SHARE,
        help="Minimum share of evidence for each polarity, from 0 to 0.5 (default: 0.35).",
    )
    args = parser.parse_args()
    if not 0 < args.mixed_share <= 0.5:
        parser.error("--mixed-share must be greater than 0 and at most 0.5.")
    if args.text is not None:
        if not args.text.strip():
            parser.error("--text must contain a review.")
        print(json.dumps(Classifier().analyze(args.text, args.mixed_share), indent=2))
        return

    if args.imdb_sample:
        rows = imdb_test_sample()
    elif args.imdb_mixed:
        rows = imdb_mixed_sample()
    elif args.imdb_mixed_dev:
        rows = imdb_mixed_sample(IMDB_MIXED_DEV_LABELS)
    elif args.mobo:
        rows = mobo_sample()
    else:
        with args.evaluate.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
    if not rows or any(
        None in row or not (row.get("text") or "").strip() or row.get("label") not in LABELS
        for row in rows
    ):
        parser.error("The CSV must contain examples with text and valid label fields.")
    classifier = Classifier()
    results = [classifier.analyze(row["text"], args.mixed_share) for row in rows]
    labels = [row["label"] for row in rows]
    print(json.dumps({
        "document_baseline": metrics(labels, [row["document_label"] for row in results]),
        "segment_based": metrics(labels, [row["label"] for row in results]),
    }, indent=2))


if __name__ == "__main__":
    main()
