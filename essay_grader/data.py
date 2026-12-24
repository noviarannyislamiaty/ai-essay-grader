"""Synthetic essay generator with simulated teacher rubric scores.

Every essay is built from four latent rubric levels (1-4). The text is assembled
so that each level leaves observable traces (thesis wording, amount of evidence,
paragraphing/transitions, spelling and sentence quality). "Teacher" scores are
the latent levels with random rater disagreement, so a perfect model cannot reach
QWK = 1.0. Everything is driven by one fixed seed.
"""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from . import CRITERIA
from .prompts import PROMPTS, Prompt

MISSPELLINGS = {
    "because": "becuase", "their": "thier", "believe": "beleive", "definitely": "definately",
    "argument": "arguement", "government": "goverment", "receive": "recieve",
    "important": "importent", "different": "diffrent", "students": "studants",
    "people": "peple", "money": "mony", "would": "wuold", "which": "wich",
    "school": "scool", "think": "thnk", "really": "realy", "example": "exemple",
}

VAGUE_FILLERS = [
    "This is a very very big topic.", "It is good and it is bad.", "Everybody knows this.",
    "Things are like that sometimes.", "It is what it is.", "I like it a lot.",
]
SIMPLE_VOCAB = {"significant": "big", "beneficial": "good", "considerably": "a lot",
                "demonstrates": "shows", "consequently": "so"}


def _thesis(level: int, p: Prompt, rng: random.Random) -> str:
    r1, r2 = rng.sample(p.reasons, 2)
    if level == 4:
        return f"In this essay I argue that {p.pro} because {r1} and {r2}."
    if level == 3:
        return f"I believe that {p.pro} because {r1}."
    if level == 2:
        return f"There are many different opinions about {p.topic} and both sides have points."
    return f"{p.topic.capitalize()} is something people talk about at school."


def _body(level: int, p: Prompt, rng: random.Random) -> list[str]:
    reasons = list(p.reasons)
    rng.shuffle(reasons)
    ev = list(p.evidence)
    rng.shuffle(ev)
    if level == 4:
        return [
            f"One reason is that {reasons[0]}. Indeed, {ev[0]}, which demonstrates a significant effect.",
            f"Another reason is that {reasons[1]}. Moreover, {ev[1]}, and this is considerably beneficial.",
            f"Although {p.counter}, the evidence suggests that the benefits are greater. "
            f"{ev[2].capitalize()}.",
        ]
    if level == 3:
        return [
            f"One reason is that {reasons[0]}. For instance, {ev[0]}.",
            f"Another reason is that {reasons[1]}. {ev[1].capitalize()}.",
        ]
    if level == 2:
        return [
            f"I think {reasons[0]}. My friend told me this is true and I agree with them.",
            f"Also {reasons[1]} maybe.",
        ]
    return [rng.choice(VAGUE_FILLERS), f"{p.topic.capitalize()} is good.", rng.choice(VAGUE_FILLERS)]


def _conclusion(p: Prompt, thesis_level: int) -> str:
    if thesis_level >= 3:
        return f"In conclusion, {p.pro}, and decision makers should act on this evidence."
    return f"In conclusion, {p.topic} is an important question for everyone."


TRANSITIONS = ("First,", "Furthermore,", "However,", "In addition,", "Finally,")


def _organize(level: int, intro: str, body: list[str], conclusion: str, rng: random.Random) -> str:
    if level == 4:
        tr = ["First,", "Furthermore,", "However,"]
        paras = [intro] + [f"{t} {b[0].lower()}{b[1:]}" for t, b in zip(tr, body)] + [conclusion]
        return "\n\n".join(paras)
    if level == 3:
        mid = " ".join(body)
        return "\n\n".join([intro, f"First, {mid[0].lower()}{mid[1:]}", conclusion])
    if level == 2:
        return " ".join([intro, "Also,", *body])
    sentences = [intro, *body]
    rng.shuffle(sentences)
    return " ".join(sentences)


def _degrade_language(text: str, level: int, rng: random.Random) -> str:
    if level == 4:
        return text
    rate = {3: 0.25, 2: 0.6, 1: 0.95}[level]
    words = text.split(" ")
    out = []
    for w in words:
        core = w.strip(".,").lower()
        if core in MISSPELLINGS and rng.random() < rate:
            w = w.replace(core, MISSPELLINGS[core]).replace(core.capitalize(), MISSPELLINGS[core])
        out.append(w)
    text = " ".join(out)
    if level <= 3:
        for k, v in SIMPLE_VOCAB.items():
            text = text.replace(k, v)
    if level <= 2:
        text = text.replace(" I ", " i ").replace(". ", ". and ", 2)
        text = text.replace("Also,", "also")
    if level == 1:
        text = text.replace(". ", " ", 3).replace(" good", " good good")
        text = text.replace("\n\n", " ")
        text = text[0].lower() + text[1:]
    return text


def _latent_levels(rng: np.random.Generator) -> dict[str, int]:
    ability = rng.normal(0, 1)
    levels = {}
    for c in CRITERIA:
        z = ability + rng.normal(0, 0.75)
        levels[c] = int(np.digitize(z, [-0.9, 0.0, 0.9]) + 1)
    return levels


def _rate(level: int, rng: np.random.Generator, disagreement: float) -> int:
    if rng.random() < disagreement:
        level += rng.choice([-1, 1])
    return int(min(4, max(1, level)))


def generate_essay(levels: dict[str, int], prompt: Prompt, rng: random.Random) -> str:
    intro = _thesis(levels["thesis"], prompt, rng)
    body = _body(levels["evidence"], prompt, rng)
    concl = _conclusion(prompt, levels["thesis"])
    text = _organize(levels["organization"], intro, body, concl, rng)
    return _degrade_language(text, levels["language"], rng)


def generate_dataset(n: int = 600, seed: int = 42, disagreement: float = 0.18) -> pd.DataFrame:
    """Generate ``n`` essays with teacher scores for each rubric criterion."""
    nrng = np.random.default_rng(seed)
    prng = random.Random(seed)
    pids = sorted(PROMPTS)
    rows = []
    for i in range(n):
        pid = pids[i % len(pids)]
        levels = _latent_levels(nrng)
        essay = generate_essay(levels, PROMPTS[pid], prng)
        row = {"essay_id": f"E{i:04d}", "student_id": f"S{nrng.integers(1000, 9999)}",
               "prompt_id": pid, "essay": essay}
        for c in CRITERIA:
            row[c] = _rate(levels[c], nrng, disagreement)
        rows.append(row)
    df = pd.DataFrame(rows)
    df["total"] = df[list(CRITERIA)].sum(axis=1)
    return df
