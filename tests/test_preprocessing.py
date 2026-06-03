"""
Tests for src/preprocessing/cleaner.py
Run: pytest tests/test_preprocessing.py -v
"""
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.cleaner import clean_text, clean_batch, is_duplicate


# ── Rule 1: Remove URLs ───────────────────────────────────────────────────────
class TestURLRemoval:
    def test_removes_https_url(self):
        result = clean_text("Check this link https://www.gtbank.com for more info")
        assert "https" not in result
        assert "gtbank.com" not in result

    def test_removes_http_url(self):
        result = clean_text("Visit http://support.bank.ng to raise a complaint today")
        assert "http" not in result

    def test_removes_www_url(self):
        result = clean_text("Go to www.accessbank.com and log your issue now")
        assert "www" not in result

    def test_keeps_text_around_url(self):
        result = clean_text("I love this app https://example.com it works perfectly fine")
        assert "love" in result
        assert "works" in result


# ── Rule 2: Remove HTML ───────────────────────────────────────────────────────
class TestHTMLRemoval:
    def test_removes_br_tags(self):
        result = clean_text("Transaction failed<br>Please try again later now")
        assert "<br>" not in result

    def test_removes_html_entities(self):
        result = clean_text("Amount: &#8358;5,000 was debited but I received nothing at all")
        assert "&#" not in result

    def test_removes_amp_entity(self):
        result = clean_text("Terms &amp; conditions apply to this transfer please read carefully")
        assert "&amp;" not in result


# ── Rule 5: Preserve abbreviations ───────────────────────────────────────────
class TestAbbreviationPreservation:
    def test_otp_preserved_uppercase(self):
        result = clean_text("I never received the OTP on my phone after waiting 30 minutes")
        assert "OTP" in result

    def test_bvn_preserved(self):
        result = clean_text("My BVN verification keeps failing every single time I try")
        assert "BVN" in result

    def test_ussd_preserved(self):
        result = clean_text("The USSD code is not working on my network right now")
        assert "USSD" in result

    def test_atm_preserved(self):
        result = clean_text("ATM swallowed my card and I am still waiting for a refund")
        assert "ATM" in result

    def test_pos_preserved(self):
        result = clean_text("POS transaction declined even though money left my account already")
        assert "POS" in result

    def test_kyc_preserved(self):
        result = clean_text("KYC update is stuck and I cannot complete my verification process")
        assert "KYC" in result

    def test_nin_preserved(self):
        result = clean_text("NIN linkage is not working and I have been trying for two weeks")
        assert "NIN" in result

    def test_abbreviations_not_lowercased(self):
        result = clean_text("The OTP and BVN and USSD all failed at the same time today")
        assert "otp" not in result
        assert "bvn" not in result


# ── Rule 6: Lowercase non-protected text ─────────────────────────────────────
class TestLowercasing:
    def test_regular_text_lowercased(self):
        result = clean_text("This Application Is Terrible And Crashes Every Single Time")
        assert "application" in result
        assert "terrible" in result

    def test_pidgin_words_lowercased_but_kept(self):
        result = clean_text("This app dey give me wahala every time I open am")
        assert "dey" in result
        assert "wahala" in result


# ── Rule 7: Repeated characters ──────────────────────────────────────────────
class TestRepeatedChars:
    def test_long_repetition_collapsed(self):
        result = clean_text("This bank is sooooooo terrible I cannot use it anymore")
        assert "sooooooo" not in result
        # Should be collapsed to 2 chars max
        assert "soo" in result

    def test_short_repetition_unchanged(self):
        result = clean_text("This app is so bad I cannot even open it successfully")
        assert "so" in result  # 'so' = 2 chars, unchanged


# ── Rule 9: Minimum length ────────────────────────────────────────────────────
class TestMinimumLength:
    def test_very_short_returns_none(self):
        assert clean_text("Bad") is None

    def test_short_after_cleaning_returns_none(self):
        # URL + 3 char word → after cleaning, too short
        assert clean_text("https://x.com lol") is None

    def test_valid_length_passes(self):
        result = clean_text("This app is really not working for me at all")
        assert result is not None

    def test_none_input_returns_none(self):
        assert clean_text(None) is None  # type: ignore

    def test_empty_string_returns_none(self):
        assert clean_text("") is None


# ── Whitespace normalisation ──────────────────────────────────────────────────
class TestWhitespace:
    def test_multiple_spaces_collapsed(self):
        result = clean_text("I     cannot     login     to     my    account    at all")
        assert "  " not in result

    def test_leading_trailing_stripped(self):
        result = clean_text("   This app is very good and I like it a lot   ")
        assert result == result.strip()

    def test_newlines_collapsed(self):
        result = clean_text("App crashed\n\n\nLost my money\n\nBad experience overall")
        assert "\n\n" not in result


# ── Batch cleaning ────────────────────────────────────────────────────────────
class TestBatchCleaning:
    def test_basic_batch(self):
        records = [
            {"raw_text": "I never received the OTP for my login attempt yesterday"},
            {"raw_text": "ATM swallowed my card and nobody is responding to my complaint"},
            {"raw_text": "Bad"},   # too short — should be dropped
        ]
        cleaned, n_short, n_dup = clean_batch(records)
        assert len(cleaned) == 2
        assert n_short == 1
        assert n_dup == 0

    def test_duplicates_dropped(self):
        text = "I never received the OTP for my login attempt on Tuesday"
        records = [{"raw_text": text}, {"raw_text": text}]
        cleaned, n_short, n_dup = clean_batch(records)
        assert len(cleaned) == 1
        assert n_dup == 1

    def test_clean_text_key_added(self):
        records = [{"raw_text": "The USSD code has not been working for three days running now"}]
        cleaned, _, _ = clean_batch(records)
        assert "clean_text" in cleaned[0]
        assert "USSD" in cleaned[0]["clean_text"]

    def test_empty_input(self):
        cleaned, n_short, n_dup = clean_batch([])
        assert cleaned == []
        assert n_short == 0
        assert n_dup == 0


# ── Duplicate detection ───────────────────────────────────────────────────────
class TestDuplicateDetection:
    def test_seen_text_flagged(self):
        seen = {"this app is terrible and crashes every day without warning"}
        assert is_duplicate("this app is terrible and crashes every day without warning", seen) is True

    def test_unseen_text_not_flagged(self):
        seen = {"something else entirely different from this text here"}
        assert is_duplicate("this app is terrible and crashes every day without warning", seen) is False
