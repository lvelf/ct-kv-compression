"""Versioned MMLU split selection and answer-span encoding."""
import hashlib
import json
import random
import unicodedata


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def canonical_rows(task, split, rows):
    result = []
    for index, row in enumerate(rows):
        question = row["question"].strip()
        choices = [choice.strip() for choice in row["choices"]]
        answer = row["answer"]
        if (row["subject"] != task or not normalize(question)
                or len(choices) != 4
                or not all(map(normalize, choices))
                or not isinstance(answer, int) or not 0 <= answer < 4):
            raise ValueError(f"Invalid MMLU row: {task}/{split}/{index}")
        result.append(dict(id=f"{task}/{split}/{index}", question=question,
                           choices=choices, answer=answer))
    return result


def make_manifest(task, seed, revision, splits, shots=16):
    test = canonical_rows(task, "test", splits["test"])
    if not test:
        raise ValueError(f"Empty test split for {task}")
    # Question-only matching also catches reordered or edited distractors.
    held_out = {normalize(row["question"]) for row in test}
    pool, seen, excluded = [], set(), {}
    for split in ("dev", "validation"):
        for row in canonical_rows(task, split, splits[split]):
            question = normalize(row["question"])
            if question in held_out:
                excluded[row["id"]] = "matches_test_question"
            elif question in seen:
                excluded[row["id"]] = "duplicate_pool_question"
            else:
                pool.append(row)
                seen.add(question)
    if len(pool) < shots:
        raise ValueError(f"{task}: only {len(pool)} eligible demonstrations for {shots} shots")
    rng = random.Random(int(digest([task, seed]), 16))
    demos = rng.sample(pool, shots)
    assert not held_out.intersection(normalize(row["question"]) for row in demos)
    return {
        "task": task, "seed": seed, "dataset_revision": revision,
        "demo_ids": [row["id"] for row in demos],
        "eval_ids": [row["id"] for row in test],
        "demo_sha256": digest(demos), "eval_sha256": digest(test),
        "eligible_demo_count": len(pool), "excluded_demo_rows": excluded,
        "repeated_test_questions": len(test) - len(held_out),
    }, demos, test


def encode_candidates(tokenizer, row):
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"]))
    prompt = f"Question: {row['question']}\n{options}\nAnswer:"
    query = tokenizer.encode(prompt, add_special_tokens=False)
    candidates = []
    for choice in row["choices"]:
        tokens = tokenizer.encode(f"{prompt} {choice}", add_special_tokens=False)
        if tokens[:len(query)] != query:
            # Preserve the identical prompt for every option if a BPE merge crosses the boundary.
            tokens = query + tokenizer.encode(f" {choice}", add_special_tokens=False)
        if not query or len(tokens) <= len(query):
            raise ValueError(f"Empty prompt or continuation for {row['id']}")
        candidates.append((tokens, len(query), len(tokens)))
    return candidates


def encode_demos(tokenizer, demos):
    separator = tokenizer.encode("\n\n", add_special_tokens=False)
    if tokenizer.bos_token_id is None or not separator:
        raise ValueError("Expected a BOS token and a nonempty demonstration separator")
    encoded = []
    for row in demos:
        tokens, start, end = encode_candidates(tokenizer, row)[row["answer"]]
        encoded.append((tokens + separator, start, end))
    return [tokenizer.bos_token_id], encoded
