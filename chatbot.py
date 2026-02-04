#!/usr/bin/env python3
"""Minimal local chatbot (no external deps).

Features:
- Simple intent rules (greetings, help, exit)
- Bag-of-words cosine similarity over a tiny FAQ
- Fallback response when uncertain
"""

import math
import re
from dataclasses import dataclass
from typing import List, Tuple


TOKEN_RE = re.compile(r"[a-zA-Z0-9']+")


@dataclass
class Example:
    question: str
    answer: str


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


def build_vocab(examples: List[Example]) -> List[str]:
    vocab_set = set()
    for ex in examples:
        vocab_set.update(tokenize(ex.question))
    return sorted(vocab_set)


def vectorize(text: str, vocab: List[str]) -> List[float]:
    tokens = tokenize(text)
    counts = {t: 0 for t in vocab}
    for t in tokens:
        if t in counts:
            counts[t] += 1
    return [counts[t] for t in vocab]


def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def best_match(user_text: str, examples: List[Example], vocab: List[str]) -> Tuple[Example, float]:
    user_vec = vectorize(user_text, vocab)
    best_ex = examples[0]
    best_score = -1.0
    for ex in examples:
        ex_vec = vectorize(ex.question, vocab)
        score = cosine(user_vec, ex_vec)
        if score > best_score:
            best_score = score
            best_ex = ex
    return best_ex, best_score


def rule_based_response(text: str) -> str | None:
    t = text.lower().strip()
    if t in {"hi", "hello", "hey", "yo"}:
        return "Hello! Ask me something or type 'help'."
    if t in {"help", "?"}:
        return "Try asking about hours, location, pricing, or support."
    if t in {"bye", "exit", "quit"}:
        return "Goodbye!"
    return None


def main() -> None:
    examples = [
        Example("what are your hours", "We are open 9am–5pm, Monday through Friday."),
        Example("where are you located", "We are located at 123 Main St, Springfield."),
        Example("do you offer support", "Yes, email support@example.com and we will help."),
        Example("what is the pricing", "Our pricing starts at $9.99 per month."),
        Example("how can i reset my password", "Click 'Forgot password' on the login page."),
    ]
    vocab = build_vocab(examples)

    print("Local Chatbot (type 'exit' to quit)")

    while True:
        user_text = input("> ").strip()
        if not user_text:
            continue

        rule = rule_based_response(user_text)
        if rule is not None:
            print(rule)
            if user_text.lower().strip() in {"bye", "exit", "quit"}:
                break
            continue

        ex, score = best_match(user_text, examples, vocab)
        if score >= 0.25:
            print(ex.answer)
        else:
            print("I’m not sure yet. Try rephrasing or ask for 'help'.")


if __name__ == "__main__":
    main()
