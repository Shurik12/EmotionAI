#!/usr/bin/env python3
"""Export a Russian text-emotion BERT model to TorchScript for the C++ server.

Default model: Aniemore/rubert-base-emotion-russian-cedr-m7 (MIT, 7 Russian
emotions from CEDR-M7, same label family as the WavLM audio model).

The exported module takes three int64 tensors (input_ids, attention_mask,
token_type_ids) of shape [batch, seq] and returns a float tensor [batch, 9]
with the probabilities reordered to the server's canonical unified emotion
scale. Missing classes are zero, so the C++ side does not depend on the
upstream model's label order.

Usage:
    python training/export_text_emotion.py \
        --model Aniemore/rubert-base-emotion-russian-cedr-m7 \
        --out models/text_emotion_model.pt \
        --vocab models/text_emotion_vocab.txt
"""
import argparse
import os

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Must stay in sync with src/emotionai/EmotionScale.h
CANONICAL_LABELS = [
    "anger",
    "contempt",
    "disgust",
    "enthusiasm",
    "fear",
    "happiness",
    "neutral",
    "sadness",
    "surprise",
]

ALIASES = {
    "angry": "anger",
    "hate": "anger",
    "disgusted": "disgust",
    "joy": "happiness",
    "happy": "happiness",
    "no_emotion": "neutral",
    "sad": "sadness",
    "surprised": "surprise",
}


def canonical(label: str) -> str:
    key = label.strip().lower()
    return ALIASES.get(key, key)


class CanonicalEmotionModel(torch.nn.Module):
    def __init__(self, model, src_to_canonical):
        super().__init__()
        self.model = model
        # For each canonical slot, which upstream logit to pick (-1 -> zero).
        self.register_buffer(
            "src_index",
            torch.tensor(src_to_canonical, dtype=torch.long),
            persistent=False,
        )
        self.n_canonical = len(CANONICAL_LABELS)

    def forward(self, input_ids, attention_mask, token_type_ids):
        logits = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).logits
        probs = torch.softmax(logits, dim=-1)
        out = probs.new_zeros((probs.shape[0], self.n_canonical))
        for canon_idx, src_idx in enumerate(self.src_index.tolist()):
            if src_idx >= 0:
                out[:, canon_idx] = probs[:, src_idx]
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="Aniemore/rubert-base-emotion-russian-cedr-m7",
        help="HuggingFace model id or local directory",
    )
    parser.add_argument("--out", default="models/text_emotion_model.pt")
    parser.add_argument("--vocab", default="models/text_emotion_vocab.txt")
    parser.add_argument("--max-length", type=int, default=512)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model)
    model.eval()

    id2label = model.config.id2label
    src_idx_for_canonical = []
    for label in CANONICAL_LABELS:
        found = -1
        for idx, src_label in id2label.items():
            if canonical(src_label) == label:
                found = int(idx)
                break
        src_idx_for_canonical.append(found)

    mapped = {
        CANONICAL_LABELS[i]: id2label.get(src_idx_for_canonical[i]) if src_idx_for_canonical[i] >= 0 else None
        for i in range(len(CANONICAL_LABELS))
    }
    print("Upstream id2label:", id2label)
    print("Canonical mapping:", mapped)

    wrapper = CanonicalEmotionModel(model, src_idx_for_canonical).eval()

    examples = [
        "Какой же сегодня прекрасный день, братья",
        "Не хочу в школу, всё надоело",
        "Только попробуй еще раз так сделать!",
    ]
    with torch.no_grad():
        for text in examples:
            enc = tokenizer(
                text,
                max_length=args.max_length,
                truncation=True,
                return_tensors="pt",
            )
            out = wrapper(
                enc["input_ids"],
                enc["attention_mask"],
                enc.get("token_type_ids", torch.zeros_like(enc["input_ids"])),
            )
            best = int(out.argmax(dim=-1).item())
            print(f"  {text!r} -> {CANONICAL_LABELS[best]} ({out[0, best].item():.3f})")

        traced = torch.jit.trace(
            wrapper,
            (
                torch.ones((1, 16), dtype=torch.long),
                torch.ones((1, 16), dtype=torch.long),
                torch.zeros((1, 16), dtype=torch.long),
            ),
            strict=False,
        )
        # Verify dynamic sequence lengths after tracing.
        for length in (5, 16, 96):
            ids = torch.randint(5, 1000, (1, length), dtype=torch.long)
            mask = torch.ones_like(ids)
            types = torch.zeros_like(ids)
            eager = wrapper(ids, mask, types)
            ts = traced(ids, mask, types)
            if not torch.allclose(eager, ts, atol=1e-4):
                raise RuntimeError(f"traced output mismatch at length {length}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    traced.save(args.out)
    os.makedirs(os.path.dirname(args.vocab) or ".", exist_ok=True)
    tokenizer.save_vocabulary(os.path.dirname(args.vocab) or ".")
    # save_vocabulary writes vocab.txt into the directory; normalise the name.
    saved_vocab = os.path.join(os.path.dirname(args.vocab) or ".", "vocab.txt")
    if os.path.abspath(saved_vocab) != os.path.abspath(args.vocab):
        os.replace(saved_vocab, args.vocab)
    print(f"Saved TorchScript model to {args.out}")
    print(f"Saved WordPiece vocab to {args.vocab}")


if __name__ == "__main__":
    main()
