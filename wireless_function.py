"""Train and evaluate the proposed wireless-function classifier and its ablations.

Requires Python 3.10+, PyTorch, transformers>=4.48 with ModernBERT support,
scikit-learn, numpy and joblib. Each UTF-8 CSV row describes one labeled family.
Example: python wireless_function.py --data labels.csv --out runs/full --variant full
"""

import argparse
import csv
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path


TOPIC_VARIANTS = {"full", "single", "concat"}


@dataclass
class Family:
    family_id: str
    title: str
    abstract: str
    label: int

    @property
    def text(self):
        return " ".join(x for x in (self.title, self.abstract) if x)


def read_families(path):
    groups = {"train": [], "val": [], "test": []}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = csv.DictReader(handle)
        required = {"docdb_family_id", "split", "title", "abstract", "label"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError(f"Missing CSV fields: {sorted(required - set(rows.fieldnames or []))}")
        for line, row in enumerate(rows, 2):
            family_id, split, title, abstract, label = [
                (row[key] or "").strip() for key in
                ("docdb_family_id", "split", "title", "abstract", "label")
            ]
            if not family_id or family_id in seen:
                raise ValueError(f"Line {line}: empty or duplicate family ID {family_id!r}")
            if split not in groups or label not in ("0", "1") or not (title or abstract):
                raise ValueError(f"Line {line}: invalid split, binary label or missing text")
            groups[split].append(Family(family_id, title, abstract, int(label)))
            seen.add(family_id)
    for split, families in groups.items():
        if {f.label for f in families} != {0, 1}:
            raise ValueError(f"Both classes are needed for the {split} evaluation protocol")
    return groups


def limit_document(family, tokenizer, max_length):
    # Truncate once before making windows so every variant sees the same text.
    budget = max_length - tokenizer.num_special_tokens_to_add(pair=False)
    if budget < 1:
        raise ValueError("Token cap leaves no room for document text")
    full = family.text
    offsets = tokenizer(full, add_special_tokens=False, truncation=True, max_length=budget,
                        return_offsets_mapping=True)["offset_mapping"]
    if not offsets:
        raise ValueError(f"No text tokens for family {family.family_id}")
    visible = full[:offsets[-1][1]]
    if family.title:
        title = visible[:len(family.title)]
        abstract = visible[len(family.title):].strip()
    else:
        title, abstract = "", visible
    return Family(family.family_id, title, abstract, family.label)


def windows(family, variant):
    if variant == "document":
        return [family.text]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", family.abstract) if s.strip()]
    if family.title:
        sentences.insert(0, family.title)
    if variant == "single":
        return sentences
    return sentences + [a + " " + b for a, b in zip(sentences, sentences[1:])]


def fit_topics(families, topics, seed):
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.pipeline import Pipeline

    pipeline = Pipeline([
        ("counts", CountVectorizer(stop_words="english", max_features=20000)),
        ("lda", LatentDirichletAllocation(n_components=topics, max_iter=10,
                                          learning_method="batch", random_state=seed)),
    ])
    pipeline.fit([family.text for family in families])
    return pipeline


def classifier(torch, encoder, variant, topics):
    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            width = encoder.config.hidden_size
            if variant in ("full", "single"):
                self.gate = torch.nn.Linear(topics, width)
            self.score = torch.nn.Linear(width + (topics if variant == "concat" else 0), 1)

        def forward(self, tokens, sizes, theta):
            hidden = self.encoder(**tokens).last_hidden_state[:, 0]
            if variant in TOPIC_VARIANTS:
                expanded = torch.repeat_interleave(theta, sizes, dim=0)
                if variant == "concat":
                    hidden = torch.cat((hidden, expanded), dim=-1)
                else:
                    hidden = hidden * self.gate(expanded).sigmoid()
            scores = self.score(hidden).squeeze(-1)
            return torch.stack([torch.logsumexp(s, dim=0) - math.log(s.numel())
                                for s in scores.split(sizes.tolist())])

    return Classifier()


def make_loader(torch, tokenizer, families, topic_model, args, train=False):
    blocks = [windows(f, args.variant) for f in families]
    weights = None
    if topic_model is not None:
        weights = torch.from_numpy(topic_model.transform([f.text for f in families])).float()

    def collate(indices):
        texts = [s for i in indices for s in blocks[i]]
        tokens = tokenizer(texts, padding=True, truncation=True, max_length=args.max_length,
                           return_tensors="pt")
        sizes = torch.tensor([len(blocks[i]) for i in indices])
        labels = torch.tensor([families[i].label for i in indices], dtype=torch.float32)
        theta = weights[indices] if weights is not None else None
        return tokens, sizes, theta, labels

    return torch.utils.data.DataLoader(
        range(len(families)), batch_size=args.batch_size, shuffle=train, collate_fn=collate,
        generator=torch.Generator().manual_seed(args.seed),
    )


def run_epoch(torch, model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    probabilities = []
    with torch.set_grad_enabled(training):
        for tokens, sizes, theta, labels in loader:
            tokens = {k: v.to(device) for k, v in tokens.items()}
            logits = model(tokens, sizes.to(device), theta.to(device) if theta is not None else None)
            if training:
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels.to(device))
                if not torch.isfinite(loss):
                    raise ValueError("Training loss is not finite")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            else:
                probabilities.extend(logits.sigmoid().cpu().tolist())
    if not all(math.isfinite(p) for p in probabilities):
        raise ValueError("Predicted probabilities are not finite")
    return probabilities


def macro_f1(tp, fp, tn, fn):
    def f1(correct, errors):
        total = 2 * correct + errors
        return 2 * correct / total if total else 0.0

    return (f1(tp, fp + fn) + f1(tn, fp + fn)) / 2


def choose_threshold(labels, probabilities):
    # Score on the preregistered integer percentage grid. Integer tie-breaks
    # avoid floating-point asymmetry between thresholds on opposite sides of 0.5.
    candidates = []
    for percent in range(5, 96):
        threshold = percent / 100
        predictions = [p >= threshold for p in probabilities]
        tp = sum(pred and gold == 1 for pred, gold in zip(predictions, labels))
        fp = sum(pred and gold == 0 for pred, gold in zip(predictions, labels))
        fn = sum(labels) - tp
        tn = len(labels) - sum(labels) - fp
        candidates.append((macro_f1(tp, fp, tn, fn), -abs(percent - 50), -percent))
    score, _, negative_percent = max(candidates)
    return score, -negative_percent / 100


def metrics(labels, predictions):
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    p, r, f, _ = precision_recall_fscore_support(labels, predictions, labels=[0, 1],
                                                 average=None, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {"accuracy": float(accuracy_score(labels, predictions)), "precision": float(p[1]),
            "recall": float(r[1]), "f1": float(f[1]), "macro_f1": float(f.mean()),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def run(args):
    import joblib
    import sklearn
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer, set_seed

    groups = read_families(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise ValueError("Choose an empty output directory for each run")
    set_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    source = {"revision": args.revision, "local_files_only": args.offline}
    tokenizer = AutoTokenizer.from_pretrained(args.backbone, **source)
    encoder = AutoModel.from_pretrained(args.backbone, **source)
    limit = min(tokenizer.model_max_length,
                getattr(encoder.config, "max_position_embeddings", args.max_length))
    if args.max_length > limit:
        raise ValueError(f"--max-length exceeds the backbone limit of {limit}")
    if not tokenizer.is_fast:
        raise ValueError("The common document budget requires a fast tokenizer with offset mappings")
    groups = {split: [limit_document(f, tokenizer, args.max_length) for f in families]
              for split, families in groups.items()}
    topic_model = None
    if args.variant in TOPIC_VARIANTS:
        topic_model = fit_topics(groups["train"], args.topics, args.seed)
        joblib.dump(topic_model, args.out / "topics.joblib")
    train = make_loader(torch, tokenizer, groups["train"], topic_model, args, train=True)
    validation = make_loader(torch, tokenizer, groups["val"], topic_model, args)
    model = classifier(torch, encoder, args.variant, args.topics).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best_score = -1.0
    history = []
    checkpoint = args.out / "best.pt"
    for epoch in range(1, args.epochs + 1):
        run_epoch(torch, model, train, device, optimizer)
        probabilities = run_epoch(torch, model, validation, device)
        score, threshold = choose_threshold([f.label for f in groups["val"]], probabilities)
        history.append({"epoch": epoch, "val_macro_f1": score, "threshold": threshold})
        if score > best_score:
            best_epoch, best_score, best_threshold = epoch, score, threshold
            torch.save(model.state_dict(), checkpoint)
        print(f"epoch {epoch}, validation macro-F1 {score:.4f}", flush=True)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    test = make_loader(torch, tokenizer, groups["test"], topic_model, args)
    probabilities = run_epoch(torch, model, test, device)
    predictions = [int(p >= best_threshold) for p in probabilities]
    results = metrics([f.label for f in groups["test"]], predictions)
    with (args.out / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["docdb_family_id", "label", "probability", "prediction"])
        for family, prob, pred in zip(groups["test"], probabilities, predictions):
            writer.writerow([family.family_id, family.label, prob, pred])
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = {"settings": config, "input_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
              "split_counts": {k: len(v) for k, v in groups.items()}, "backbone_commit":
              getattr(encoder.config, "_commit_hash", None), "versions": {"torch": torch.__version__,
              "transformers": transformers.__version__, "sklearn": sklearn.__version__},
              "validation": history, "best_epoch": best_epoch, "threshold": best_threshold,
              "test": results}
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", choices=["full", "no-topic", "single", "concat", "document"],
                        default="full", help="full gate, no gate, singles only with gate, concatenation, or whole document")
    parser.add_argument("--backbone", default="answerdotai/ModernBERT-base")
    parser.add_argument("--revision", help="optional Hugging Face backbone commit or tag")
    parser.add_argument("--offline", action="store_true", help="use only local backbone files")
    parser.add_argument("--device", help="default is CUDA if available, otherwise CPU")
    parser.add_argument("--topics", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=2, help="families per optimizer step")
    parser.add_argument("--max-length", type=int, default=512, help="shared document token cap including special tokens, also caps each window")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.topics) < 1 or args.max_length < 3 or not (0 < args.lr < math.inf):
        parser.error("epochs, batch size, topic count and learning rate must be positive, token cap at least 3")
    run(args)


if __name__ == "__main__":
    main()
