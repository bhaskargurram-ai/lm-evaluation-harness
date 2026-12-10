import importlib

import pytest

from lm_eval.tasks.arab_culture import utils_mcq
from lm_eval.tasks.arab_culture_completion import utils_completion


DOC = {
    "first_statement": "يقوم أحمد بتحضير الفول للإفطار",
    "options": {
        "arabic_keys": ["أ", "ب", "ج"],
        "english_keys": ["A", "B", "C"],
        "text": [
            "يتم تناول الفول مع الأرز",
            " يتم تناول الفول بالخبز",
            " يتم تناول الفول مع الفواكه",
        ],
    },
    "answer_key": {"arabic_answer_key": "ب", "english_answer_key": "B"},
    "country": "Egypt",
    "region": "Nile Valley",
}

FLAGS = ("COUNTRY", "REGION", "ARABIC")


@pytest.fixture(params=[utils_mcq, utils_completion], ids=["mcq", "completion"])
def load_utils(request, monkeypatch):
    """Re-import the task utils under a given environment; the flags are read at import."""
    module = request.param

    def _load(**env):
        for name in FLAGS:
            monkeypatch.delenv(name, raising=False)
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        return importlib.reload(module)

    yield _load
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)
    importlib.reload(module)


def test_arab_culture_default_prompt(load_utils):
    # Unset variables give the English prompt with region and country context,
    # the setting of the paper's main results table (English, l = R + C).
    utils = load_utils()
    assert (utils.COUNTRY, utils.REGION, utils.ARABIC) == (True, True, False)
    text = utils.doc_to_text(DOC)
    assert "Location: Egypt, Nile Valley" in text
    assert text.startswith("\nYou are tasked")


@pytest.mark.parametrize(
    "value, expected",
    [
        ("True", True),
        ("true", True),
        (" TRUE ", True),
        ("1", True),
        ("yes", True),
        ("False", False),
        ("false", False),
        ("0", False),
        ("no", False),
    ],
)
def test_arab_culture_env_flag_parsing(load_utils, value, expected):
    utils = load_utils(COUNTRY="False", REGION="False", ARABIC=value)
    assert utils.ARABIC is expected


def test_arab_culture_env_flag_rejects_unknown_value(load_utils):
    with pytest.raises(ValueError, match="ARABIC"):
        load_utils(ARABIC="maybe")


def test_arab_culture_explicit_settings(load_utils):
    utils = load_utils(COUNTRY="False", REGION="False", ARABIC="False")
    text = utils.doc_to_text(DOC)
    assert "Location:" not in text

    utils = load_utils(COUNTRY="False", REGION="True", ARABIC="False")
    text = utils.doc_to_text(DOC)
    assert "Location: Nile Valley" in text

    utils = load_utils(COUNTRY="True", REGION="True", ARABIC="True")
    text = utils.doc_to_text(DOC)
    assert "الموقع: مصر, وادي النيل" in text


def test_arab_culture_mcq_default_keys(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)
    utils = importlib.reload(utils_mcq)
    assert utils.doc_to_choice(DOC) == ["A", "B", "C"]
    assert utils.doc_to_target(DOC) == "B"
    assert "A. يتم تناول الفول مع الأرز\n" in utils.doc_to_text(DOC)
