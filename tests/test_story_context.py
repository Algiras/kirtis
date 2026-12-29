from kirtis.audio.phrase import contextual, phrases


def test_optional_only_when_dependent():
    hits = [{"expected": "į̃", "heard": "į", "decision": "reject", "reason": "stress_position"},
            {"expected": "laũką", "heard": "laúką", "decision": "reject", "reason": "pitch_accent"}]
    strict = {"words": hits}
    assert contextual(strict, phrases("Į lauką.")) == ["optional_unstressed", "reject"]
    assert contextual(strict, phrases("Į lauką.", [0])) == ["reject", "reject"]
    assert contextual(strict, phrases("Į, lauką.")) == ["reject", "reject"]
    assert hits[0]["decision"] == "reject"
    assert contextual({"words": []}, phrases("Į lauką.")) == ["review", "review"]


def test_question_and_link():
    assert phrases("Ar girdi?")[0]["question"] == "polar"
    assert phrases("Kur eini?")[0]["question"] == "wh"
    assert phrases("Iš gatvės.")[0]["assimilation"] == 1
    assert phrases("Iš, gatvės.")[0]["assimilation"] == 0
