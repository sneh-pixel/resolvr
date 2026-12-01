import pytest

from resolvr.normalize import core_name, normalize_phone, normalize_text, tokens
from resolvr.similarity import jaccard, jaro_winkler, ngram_similarity, token_jaccard


class TestNormalize:
    def test_expands_abbreviations_and_strips_punctuation(self):
        assert normalize_text("Sharma Traders Pvt. Ltd.") == "sharma traders private limited"

    def test_strips_accents(self):
        assert tokens("Café Résumé") == ["cafe", "resume"]

    @pytest.mark.parametrize(
        "raw",
        ["Sharma Traders Pvt. Ltd.", "SHARMA TRADERS PRIVATE LIMITED", "Sharma Traders & Co"],
    )
    def test_core_name_drops_legal_boilerplate(self, raw):
        assert core_name(raw) == "sharma traders"

    def test_core_name_never_returns_empty(self):
        assert core_name("The Company") == "the company"

    @pytest.mark.parametrize("raw", ["+91 98250 12345", "09825012345", "98250-12345"])
    def test_phone_formats_collapse_to_ten_digits(self, raw):
        assert normalize_phone(raw) == "9825012345"

    def test_short_phone_kept_as_digits(self):
        assert normalize_phone("ext 123") == "123"


class TestSimilarity:
    def test_jaro_winkler_textbook_value(self):
        # Classic example from Winkler (1990).
        assert jaro_winkler("martha", "marhta") == pytest.approx(0.961, abs=1e-3)

    def test_jaro_winkler_bounds(self):
        assert jaro_winkler("same", "same") == 1.0
        assert jaro_winkler("", "x") == 0.0
        assert jaro_winkler("abc", "xyz") == 0.0

    def test_trigram_tolerates_one_typo(self):
        typo = ngram_similarity("lotus pharma", "lotsu pharma")
        unrelated = ngram_similarity("lotus pharma", "galaxy steel")
        assert typo >= 0.5
        assert unrelated < 0.1

    def test_trigram_empty_is_zero(self):
        assert ngram_similarity("", "abc") == 0.0

    def test_token_jaccard_ignores_order(self):
        assert token_jaccard("steel shah", "shah steel") == 1.0

    def test_jaccard_of_two_empty_sets_is_zero(self):
        assert jaccard(set(), set()) == 0.0
