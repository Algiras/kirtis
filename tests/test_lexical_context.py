"""Choosing a reading of a same-grammar homograph from a reviewed default and context cues."""

import json
from pathlib import Path

import pytest

from kirtis import KirtisEngine
from kirtis.engine import LEXICAL_HOMOGRAPHS_PATH
from kirtis.phonology import word_key

CASES = [
    # klausė: "asked" unless something is being listened to
    ("Mokytojas klausė mokinių, ar jie suprato.", "kláusė", False),
    ("„Kur eini?“ – klausė jis.", "kláusė", False),
    ("Žurnalistas klausė apie muziką ir radijo laidas.", "kláusė", False),
    ("Vakare jis klausė muzikos.", "klaũsė", True),
    ("Vaikai įdėmiai klausė senelio.", "klaũsė", True),
    ("Klausė, suglaudę ausis.", "Klaũsė", True),
    # kelių: "of roads" / "of several" unless the phrase is about knees
    ("Šalyje trūksta gerų kelių.", "kelių̃", False),
    ("Grįžo po kelių dienų.", "kelių̃", False),
    ("Knygos gulėjo ant kelių stalų.", "kelių̃", False),
    ("Ant kelių plikledis, vairuotojai turi būti atsargūs.", "kelių̃", False),
    ("Jis puolė ant kelių.", "kẽlių", True),
    ("Ji pasidėjo ant kelių žydrą krepšį.", "kẽlių", True),
    ("Gydytojas apžiūrėjo abiejų kelių traumas.", "kẽlių", True),
    ("Įbrido iki kelių.", "kẽlių", True),
    ("„Kur eini?“ – paklausė mama.", "pakláusė", False),
    ("Jis paklausė muzikos mokytojo, kada pamoka.", "pakláusė", False),
    ("Skausmo keliai ilgi.", "keliaĩ", False),
    ("Jis metė akmenį iki metro stotelės.", "metrò", False),
    ("Kiekvieno metro kaina didelė.", "mètro", True),
    ("Senelei skauda keliai.", "kẽliai", True),
    ("Audinių fermos uždaromos.", "Audìnių", True),
    ("Vaikas paklausė tėvo raginimų.", "paklaũsė", True),
    ("Aš paklausiau, kiek valandų.", "pakláusiau", False),
    ("Mes paklausėme kelio.", "pakláusėme", False),
    ("Būčiau paklausęs, bet nedrįsau.", "pakláusęs", False),
    ("Aš klausiau, kas prieš.", "kláusiau", False),
    ("Aš klausiau muzikos ir ilsėjausi.", "klaũsiau", True),
    ("Vakar klausėme, kodėl taip yra.", "kláusėme", False),
    ("Mes klausėme koncerto.", "klaũsėme", True),
    ("Jis klausė patarimo.", "kláusė", False),
    ("Visi mirštame vieni.", "mìrštame", False),
    ("Aš mirštu iš bado.", "mìrštu", False),
    ("Tai mirštantys ligoniai.", "mìrštantys", False),
    ("Prie metro stoties stovi kioskas.", "metrò", False),
    ("Važiuojame metro.", "metrò", False),
    ("Skersmuo siekia pusantro metro.", "mètro", True),
    ("Jis stovėjo metro atstumu.", "mètro", True),
    ("Lenta yra 2,5 metro ilgio.", "mètro", True),
    ("Baseinas yra 1,5 metro.", "mètro", True),
    ("Mieste yra 5 metro stotys.", "metrò", False),
    ("Vieno metro stotis uždaryta.", "metrò", False),
    ("Parduodama daug audinių.", "audinių̃", False),
    ("Ji vilkėjo audinių kailinius.", "audìnių", True),
    ("Keliai užpustyti.", "Keliaĩ", False),
    ("Mano keliai suvirpėjo iš baimės.", "kẽliai", True),
    ("Avarija įvyko abiejų kelių sankryžoje.", "kelių̃", False),
    ("Ant kelių trūksta ženklų.", "kelių̃", False),
    ("Miškas tęsiasi iki kelių.", "kelių̃", False),
    ("Jis klausė muzikos mokytojo, kada pamoka.", "kláusė", False),
    ("Vaikai įdėmiai klausė mokytojo.", "klaũsė", True),
    ("Tėvas klausė žinių per radiją.", "klaũsė", True),
    ("Vaikas atsisėdo man ant kelių ir užmigo.", "kẽlių", True),
    ("Katė nenulipa nuo kelių.", "kẽlių", True),
    ("Laukė nuo kelių iki keliolikos minučių.", "kelių̃", False),
    ("Važiavome šalutiniais keliais.", "keliaĩs", False),
    ("Persimetėme keliais žodžiais.", "keliaĩs", False),
    ("Jis klūpojo ant grindų abiem keliais.", "kẽliais", True),
    ("Eik keliais aplink bažnyčią.", "kẽliais", True),
    ("Kelyje susidarė spūstis.", "Kelyjè", False),
    ("Jam skauda kairiajame kelyje.", "kẽlyje", True),
    ("Kasmet nuo šios ligos miršta tūkstančiai.", "mìršta", False),
    ("Mieste pastatyta daug naujų statinių.", "statinių̃", False),
    ("Rūsyje stovėjo dešimt alaus statinių.", "statìnių", True),
    # An object further away than the near window, anywhere in the sentence
    ("Universitete jis klausė fizikos, chemijos, algebros paskaitų.", "klaũsė", True),
    ("Kunigas klausė išpažinčių.", "klaũsė", True),
    ("Berlyno universitete klausiau matematikos ir fizikos paskaitų.", "klaũsiau", True),
    ("Vienuolyno koplyčioje klausėme pamaldų.", "klaũsėme", True),
    ("Studentas klausė dėstytojo, kada bus kitos paskaitos.", "kláusė", False),
    ("Prieš paskaitas jis klausė draugo patarimo.", "kláusė", False),
    ("Tėvas klausė, kokį kursą pasirinkti.", "kláusė", False),
    ("Studentas klausė, kurį kursą pasirinkti.", "kláusė", False),
    ("Motina klausė sūnaus po pamaldų.", "kláusė", False),
    # "abiem keliais" is "by both routes" unless someone kneels
    ("Traukinius galima leisti abiem keliais.", "keliaĩs", False),
    ("Abiem keliais eina sunkvežimiai.", "keliaĩs", False),
    ("Atsirėmė abiem keliais į grindis.", "kẽliais", True),
    ("Trenkėsi abiem keliais į stalą.", "kẽliais", True),
    # "iki kelių mln." counts something
    ("Plotas siekia iki kelių mln. hektarų.", "kelių̃", False),
    ("Sumažėjo iki kelių tūkst. gyventojų.", "kelių̃", False),
    ("Atstumas siekia iki kelių km.", "kelių̃", False),
    ("Truko iki kelių val. per dieną.", "kelių̃", False),
]


def _engine(tmp_path: Path, **kwargs) -> KirtisEngine:  # type: ignore[no-untyped-def]
    return KirtisEngine(mode="lexicon", lexicon_db=tmp_path / "none.sqlite", **kwargs)


@pytest.mark.parametrize(("text", "expected", "by_cue"), CASES)
def test_reading_is_chosen_from_context(tmp_path: Path, text: str, expected: str, by_cue: bool) -> None:
    tok = next(t for t in _engine(tmp_path).accentuate(text).tokens if t.key == word_key(expected))
    assert tok.kirtis == expected
    assert tok.source == ("lexical_context" if by_cue else "lexical_default")
    # Only a cue settles the question; a default stays flagged for review
    assert tok.ambiguous is not by_cue
    assert tok.homograph
    assert tok.variants[0]["kirtis"] == expected
    assert tok.lemma == tok.variants[0]["lemma"]
    assert 0.5 < tok.confidence < 1.0


def test_user_lexicon_wins(tmp_path: Path) -> None:
    eng = _engine(tmp_path, user_lexicon={"klausė": "klaũsė"})
    tok = eng.accentuate("Mokytojas klausė mokinių.").tokens[1]
    assert (tok.kirtis, tok.source) == ("klaũsė", "user_lexicon")


def test_no_overrides_keeps_the_model_prediction_but_still_flags(tmp_path: Path) -> None:
    tok = _engine(tmp_path, overrides=False).accentuate("Mokytojas klausė mokinių.").tokens[1]
    assert tok.source not in ("lexical_context", "lexical_default")
    assert tok.ambiguous and tok.homograph


def test_every_entry_has_a_counted_default() -> None:
    for entry in json.loads(LEXICAL_HOMOGRAPHS_PATH.read_text(encoding="utf-8"))["entries"]:
        forms = [r["kirtis"] for r in entry["readings"]]
        assert entry["default"] in forms, entry["word"]
        right, total = entry["default_counts"]
        assert 0 < right <= total and right / total > 0.5, entry["word"]
        assert not next(r for r in entry["readings"] if r["kirtis"] == entry["default"]).get("cues"), entry["word"]


def test_a_context_word_settles_the_watchlist_entry(tmp_path: Path) -> None:
    plan = _engine(tmp_path).build_adversarial_audit(["Vakare jis klausė muzikos."])
    target = next(t for t in plan.targets if t.key == "klausė")
    assert (target.expected_kirtis, target.trap_kirtis) == ("klaũsė", "kláusė")
    assert not plan.ambiguous
