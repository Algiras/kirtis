from kirtis.audio.stress_gate import evaluate_take, expectations


def test_strict_gate():
    plan = expectations("a", ["lietùs", "barbẽno"])
    assert plan["targets"][0]["stress_syllable"] == 1
    words = [dict(i=i, word=t["accented"], best_form=t["accented"], verdict="match")
             for i, t in enumerate(plan["targets"])]
    report = dict(id="a", words=words, format="ltstress-check-1")
    assert evaluate_take(plan, report)["decision"] == "accept"
    for bad in [dict(id="b"), dict(words=[]), dict(error="failed"), dict(words=words[::-1])]:
        assert evaluate_take(plan, report | bad)["decision"] == "review"
    words[0].update(best_form="líetus")
    assert evaluate_take(plan, report)["decision"] == "review"
    words[1].update(verdict="unclear")
    words[0].update(verdict="mismatch", kind="stress_position")
    assert evaluate_take(plan, report)["decision"] == "reject"
    words[0].update(kind="pitch_accent")
    assert evaluate_take(plan, report)["decision"] == "reject"


def test_unresolved_and_function_word_handling():
    plan = expectations("b", ["į̃"])
    word = dict(i=0, word="į̃", best_form="į", verdict="unclear")
    report = dict(id="b", words=[word], format="ltstress-check-1")
    assert evaluate_take(plan, report)["decision"] == "review"
    word.update(verdict="mismatch", kind="function_word")
    assert evaluate_take(plan, report)["decision"] == "reject"


def test_unmarked_word_never_passes_without_a_target():
    plan = expectations("c", ["lietus"])
    word = dict(i=0, word="lietus", best_form="lietus", verdict="match")
    report = dict(id="c", words=[word], format="ltstress-check-1")
    assert evaluate_take(plan, report)["decision"] == "review"
