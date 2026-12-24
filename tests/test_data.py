from essay_grader import CRITERIA
from essay_grader.data import generate_dataset
from essay_grader.prompts import PROMPTS, keywords_for


def test_dataset_is_deterministic():
    a, b = generate_dataset(50, seed=1), generate_dataset(50, seed=1)
    assert a.equals(b)
    assert not a.equals(generate_dataset(50, seed=2))


def test_dataset_schema_and_ranges(dataset):
    for col in ("essay_id", "student_id", "prompt_id", "essay", "total", *CRITERIA):
        assert col in dataset.columns
    for c in CRITERIA:
        assert dataset[c].between(1, 4).all()
        assert set(dataset[c].unique()) == {1, 2, 3, 4}
    assert (dataset["total"] == dataset[list(CRITERIA)].sum(axis=1)).all()
    assert set(dataset["prompt_id"]) == set(PROMPTS)


def test_higher_scored_essays_are_longer_on_average(dataset):
    lens = dataset["essay"].str.split().str.len()
    assert lens[dataset["evidence"] == 4].mean() > lens[dataset["evidence"] == 1].mean()


def test_keywords_for_free_text_prompt():
    kws = keywords_for(prompt_text="Should students wear school uniforms every day?")
    assert "uniforms" in kws and "should" not in kws
    assert keywords_for() == ()
