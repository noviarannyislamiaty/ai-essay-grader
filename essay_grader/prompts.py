"""Essay prompts used by the synthetic data generator and the relevance check."""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Prompt:
    prompt_id: str
    question: str
    topic: str
    pro: str
    con: str
    reasons: tuple[str, ...]
    evidence: tuple[str, ...]
    counter: str
    keywords: tuple[str, ...] = field(default_factory=tuple)


PROMPTS: dict[str, Prompt] = {
    p.prompt_id: p
    for p in [
        Prompt(
            "four_day_week",
            "Should schools adopt a four-day school week?",
            "a four-day school week",
            "schools should adopt a four-day school week",
            "schools should keep the five-day school week",
            ("students would be less tired", "teachers would have time to plan lessons",
             "families could save money on transport"),
            ("a survey of 400 students at a pilot school found that 72 percent felt more rested",
             "according to a district report, attendance rose by 6 percent after the change",
             "for example, one rural district saved about 9 percent of its bus budget"),
            "some people worry that younger students need supervision on the extra day off",
            ("school", "week", "day", "four", "students", "teachers"),
        ),
        Prompt(
            "homework_ban",
            "Should homework be banned in primary and middle school?",
            "homework",
            "homework should be limited rather than banned",
            "homework should be banned",
            ("practice at home helps students remember lessons", "homework builds independent study habits",
             "parents can see what their children are learning"),
            ("a study of 1,200 pupils reported that short daily practice improved test scores by 8 percent",
             "according to a teacher survey, 65 percent said homework helped them spot weak areas",
             "for example, students who read for twenty minutes a night learned more new words"),
            "critics argue that too much homework causes stress and takes away family time",
            ("homework", "students", "school", "practice", "learning"),
        ),
        Prompt(
            "free_transit",
            "Should cities make public transport free for everyone?",
            "free public transport",
            "cities should make public transport free",
            "cities should keep charging fares for public transport",
            ("free buses would reduce traffic and pollution", "low-income workers would save money",
             "more people would visit local shops and services"),
            ("in one pilot city, bus ridership increased by 30 percent in the first year",
             "according to a transport report, car trips in the centre fell by 10 percent",
             "for example, a family of four could save around 80 dollars a month"),
            "opponents say free transport is expensive and could lead to overcrowded buses",
            ("transport", "public", "buses", "city", "cities", "free", "fares"),
        ),
        Prompt(
            "learn_to_code",
            "Should every student be required to learn computer programming?",
            "learning to code",
            "every student should learn basic programming",
            "programming should remain an optional subject",
            ("coding teaches logical problem solving", "many future jobs will use computers",
             "programming lets students create their own projects"),
            ("a national survey found that 58 percent of new jobs list digital skills",
             "according to a school pilot, students who coded improved in maths by 5 percent",
             "for example, students built a simple app to track the school recycling program"),
            "some argue that the timetable is already full and art or music would be cut",
            ("programming", "coding", "code", "students", "computer", "school"),
        ),
        Prompt(
            "uniforms",
            "Should school uniforms be required?",
            "school uniforms",
            "school uniforms should be required",
            "students should be free to choose their own clothes",
            ("uniforms reduce pressure to buy expensive clothes", "uniforms create a sense of community",
             "mornings become faster and simpler for families"),
            ("a survey of 300 parents found that 61 percent spent less on clothing",
             "according to one school, reports of bullying about clothes fell by half",
             "for example, students at a pilot school said they felt more like one team"),
            "others believe uniforms limit self-expression and personal identity",
            ("uniforms", "uniform", "school", "students", "clothes"),
        ),
    ]
}

_STOP = set("""a an the and or of to in for on is are be should every
do does it its this that with as by at from all their they there than""".split())


def keywords_for(prompt_id: str | None = None, prompt_text: str | None = None) -> tuple[str, ...]:
    """Return topical keywords for a known prompt id or a free-text prompt."""
    if prompt_id and prompt_id in PROMPTS:
        return PROMPTS[prompt_id].keywords
    if prompt_text:
        words = re.findall(r"[a-z]+", prompt_text.lower())
        return tuple(dict.fromkeys(w for w in words if w not in _STOP and len(w) > 3))
    return tuple()
