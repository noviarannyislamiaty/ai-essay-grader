import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from essay_grader.data import generate_dataset  # noqa: E402
from essay_grader.model import RubricScorer, train_test_split_df  # noqa: E402

STRONG = (
    "In this essay I argue that cities should make public transport free because free buses would "
    "reduce traffic and pollution and low-income workers would save money.\n\n"
    "First, one reason is that free buses would reduce traffic. Indeed, in one pilot city, bus ridership "
    "increased by 30 percent in the first year, which demonstrates a significant effect.\n\n"
    "Furthermore, according to a transport report, car trips in the centre fell by 10 percent.\n\n"
    "However, although opponents say free transport is expensive, the evidence suggests that the "
    "benefits are greater. For example, a family of four could save around 80 dollars a month.\n\n"
    "In conclusion, cities should make public transport free, and decision makers should act on this evidence."
)
WEAK = ("free public transport is something people talk about at scool everybody knows this "
        "it is good good and i thnk it is what it is becuase peple like it a lot very very much")


@pytest.fixture(scope="session")
def dataset():
    return generate_dataset(n=400, seed=7)


@pytest.fixture(scope="session")
def split(dataset):
    return train_test_split_df(dataset, 0.25, seed=7)


@pytest.fixture(scope="session")
def scorer(split):
    return RubricScorer("ridge").fit(split[0])


@pytest.fixture
def strong_essay():
    return STRONG


@pytest.fixture
def weak_essay():
    return WEAK
