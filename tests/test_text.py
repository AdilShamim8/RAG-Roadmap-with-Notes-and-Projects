"""Tests for text normalization and token analysis."""

from __future__ import annotations

from rag_engineering.text import (
    basic_token_count,
    collapse_whitespace,
    detect_language_hint,
    normalize_text,
    normalize_unicode,
    strip_boilerplate,
    tokenize,
)


class TestUnicode:
    def test_nfc_composes_decomposed_accents(self):
        decomposed = "cafe\u0301"  # e + combining acute
        assert normalize_unicode(decomposed) == "café"

    def test_bengali_survives_normalization(self):
        bn = "আমি বাংলায় গান গাই"
        assert normalize_text(bn) == bn

    def test_idempotent(self):
        t = "Hello   world\n\n\n\nnext"
        once = normalize_text(t)
        assert normalize_text(once) == once


class TestBoilerplate:
    def test_cookie_banner_lines_removed(self):
        text = "Intro paragraph.\nAccept all cookies\nSkip to main content\nReal content."
        out = strip_boilerplate(text)
        assert "cookies" not in out.lower()
        assert "Real content." in out
        assert "Intro paragraph." in out

    def test_page_numbers_removed(self):
        assert "Page 12" not in strip_boilerplate("Page 12\nbody")

    def test_normal_sentences_kept(self):
        assert "share the results" in strip_boilerplate("share the results with the team")


class TestWhitespace:
    def test_collapses_runs(self):
        assert collapse_whitespace("a    b\t\tc") == "a b c"

    def test_max_two_blank_lines(self):
        assert collapse_whitespace("a\n\n\n\n\nb") == "a\n\nb"

    def test_strips_outer(self):
        assert collapse_whitespace("  \n hi \n ") == "hi"


class TestTokenize:
    def test_lowercases_and_splits(self):
        assert tokenize("The Quick, brown-fox!") == ["the", "quick", "brown", "fox"]

    def test_keeps_accents_and_digits(self):
        assert tokenize("café 42 naïve") == ["café", "42", "naïve"]

    def test_bengali_tokens_extracted(self):
        toks = tokenize("আমি Python শিখি")
        assert "python" in toks and "আমি" in toks


class TestTokenCount:
    def test_approximation(self):
        n = basic_token_count("abcdefgh")  # 8 chars -> ~2 tokens
        assert n == 2

    def test_minimum_one(self):
        assert basic_token_count("") == 1


class TestLanguageHint:
    def test_english(self):
        assert detect_language_hint("This is English text") == "en"

    def test_bengali(self):
        assert detect_language_hint("এটি বাংলা লেখা") == "bn"

    def test_mixed_biased_bengali(self):
        assert detect_language_hint("বাংলা টেক্সট with a few English words here") == "bn"

    def test_no_letters(self):
        assert detect_language_hint("1234 !!!") is None
