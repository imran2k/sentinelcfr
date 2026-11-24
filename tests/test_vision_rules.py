from app.vision import find_violations, item_name

PERSON = {"label": "person", "box": [0, 0, 100, 200], "confidence": 0.9}
HELMET = {"label": "helmet", "box": [30, 0, 70, 30], "confidence": 0.9}


def test_item_name_strips_negative_prefix():
    assert item_name("no_helmet") == "helmet"
    assert item_name("No-Goggles") == "goggles"


def test_negative_class_is_a_violation_even_without_person_class():
    dets = [{"label": "no_helmet", "box": [10, 10, 40, 40], "confidence": 0.8}]
    assert find_violations(dets) == [{"person": None, "missing": "helmet", "box": [10, 10, 40, 40],
                                      "confidence": 0.8}]


def test_present_ppe_is_not_a_violation():
    assert find_violations([{"label": "helmet", "box": [0, 0, 10, 10], "confidence": 0.9}]) == []


def test_person_without_required_item_is_flagged():
    violations = find_violations([PERSON], required=["helmet"])
    assert [v["missing"] for v in violations] == ["helmet"]
    assert violations[0]["person"] == 0


def test_person_wearing_required_item_is_not_flagged():
    assert find_violations([PERSON, HELMET], required=["helmet"]) == []


def test_helmet_on_someone_else_does_not_count():
    far_helmet = {"label": "helmet", "box": [500, 0, 540, 30], "confidence": 0.9}
    assert len(find_violations([PERSON, far_helmet], required=["helmet"])) == 1


def test_same_item_is_reported_once_per_person():
    no_helmet = {"label": "no_helmet", "box": [30, 0, 70, 30], "confidence": 0.7}
    violations = find_violations([PERSON, no_helmet, dict(no_helmet)], required=["helmet"])
    assert len(violations) == 1 and violations[0]["person"] == 0
