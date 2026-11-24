from app.grounding import cfr_numbers, check_citations, unsupported_cfr_numbers


def test_finds_standard_numbers_in_text_and_file_names():
    assert cfr_numbers("See 29 CFR 1910.135(a)(1) and §1926.100.") == {"1910.135", "1926.100"}
    assert cfr_numbers("29_CFR_1910.136_foot.pdf") == {"1910.136"}


def test_does_not_confuse_longer_numbers():
    assert cfr_numbers("29 CFR 1910.1200 hazard communication") == {"1910.1200"}


def test_flags_numbers_missing_from_sources():
    answer = "Hard hats are required by 29 CFR 1910.135; vests by 29 CFR 1926.201."
    sources = ["(a) Each affected employee shall wear a protective helmet ... 1910.135"]
    assert unsupported_cfr_numbers(answer, sources) == ["1926.201"]


def test_no_flags_when_everything_is_supported():
    assert unsupported_cfr_numbers("Per 1910.133 ...", ["29_CFR_1910.133_eye_face.pdf"]) == []


def test_citation_check_separates_valid_and_invalid():
    sources = [{"source": "OSHA3151.pdf", "page": 12}]
    answer = "Wear goggles [OSHA3151.pdf p.12]. Also see [29_CFR_1910.999.pdf p.3]."
    assert check_citations(answer, sources) == {"valid": ["OSHA3151.pdf p.12"],
                                                "invalid": ["29_CFR_1910.999.pdf p.3"]}
