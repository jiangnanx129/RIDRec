import os
import argparse
import pickle
import torch
import numpy as np
from typing import List


def read_id2title(path: str):
    m = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "::" in line:
                sid, title = line.split("::", 1)
            else:
                parts = line.split(maxsplit=1)
                sid, title = parts[0], (parts[1] if len(parts) > 1 else "")
            try:
                oid = int(sid)
            except ValueError:
                continue
            m[oid] = title.strip()
    return m


def chunked(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def embed_with_sbert(
    texts: List[str],
    model_name: str,
    batch_size: int,
    device: str = "cuda"
):
    from sentence_transformers import SentenceTransformer

    need_prefix = any(kw in model_name.lower() for kw in ["e5", "multilingual-e5"])
    if need_prefix:
        texts = [f"passage: {t}" for t in texts]

    normalize = "e5" in model_name.lower()

    model = SentenceTransformer(model_name, device=device)
    embs = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize
    )
    return embs.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description="Generate embeddings using various open-source models.")
    parser.add_argument("--id2name", required=True, help="Path to id2name.txt")
    parser.add_argument("--out", required=True, help="Output .pickle file (e.g., emb.pickle)")
    parser.add_argument("--model", required=True, choices=[
        "BAAI/bge-large-en-v1.5",
        "intfloat/e5-mistral-7b-instruct",
        "sentence-transformers/all-mpnet-base-v2",
        "intfloat/multilingual-e5-large",
        "sentence-transformers/LaBSE",
        "sentence-transformers/sentence-t5-base"
    ], help="Model name from Hugging Face")
    parser.add_argument("--batch", type=int, default=256, help="Batch size (adjust for GPU memory)")
    parser.add_argument("--missing_token", default="[NO TITLE]", help="Placeholder for empty titles")

    args = parser.parse_args()

    id2title = read_id2title(args.id2name)
    if not id2title:
        raise SystemExit("Error: id2name file is empty or invalid.")

    original_ids = sorted(id2title.keys())
    titles = [
        id2title[oid].strip() if id2title[oid].strip() else args.missing_token
        for oid in original_ids
    ]

    
    device = "cuda:2" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    embeddings = embed_with_sbert(
        texts=titles,
        model_name=args.model,
        batch_size=args.batch,
        device=device
    )

    with open(args.out, "wb") as f:
        pickle.dump(embeddings, f, protocol=pickle.HIGHEST_PROTOCOL)

    map_path = os.path.splitext(args.out)[0] + ".idmap.tsv"
    with open(map_path, "w", encoding="utf-8") as f:
        for idx, orig_id in enumerate(original_ids):
            f.write(f"{idx}\t{orig_id}\n")

    print(f"Embeddings saved to: {args.out} | Shape: {embeddings.shape}")
    print(f"ID mapping saved to: {map_path}")


if __name__ == "__main__":
    main()