"""Single language mapping: app code -> per-engine values.

`auto` means let the engine detect; its fallback language is English (`en`).
"""

from __future__ import annotations

from dataclasses import dataclass

FALLBACK_LANGUAGE = "en"


@dataclass(frozen=True)
class LanguageSpec:
    code: str
    label: str
    whisper: str | None   # value passed to Whisper; None = auto-detect
    sherpa: str | None    # sherpa Qwen3 stream option; None = auto-detect
    apple: str | None     # BCP-47 locale; None = system locale
    fallback: str | None = None


LANGUAGES: dict[str, LanguageSpec] = {
    "auto": LanguageSpec(
        code="auto",
        label=f"auto (fallback: {FALLBACK_LANGUAGE})",
        whisper=None,
        sherpa=None,
        apple=None,
        fallback=FALLBACK_LANGUAGE,
    ),
    "en": LanguageSpec("en", "English", "en", "English", "en-US"),
    "zh": LanguageSpec("zh", "Chinese", "zh", "Chinese", "zh-CN"),
    "ja": LanguageSpec("ja", "Japanese", "ja", "Japanese", "ja-JP"),
}

VALID_LANGUAGES: tuple[str, ...] = tuple(LANGUAGES)


def get_language(code: str) -> LanguageSpec | None:
    return LANGUAGES.get(code)


def fallback_language(code: str) -> str | None:
    spec = LANGUAGES.get(code)
    return spec.fallback if spec else None


def whisper_language(code: str | None) -> str | None:
    if code in (None, "", "auto"):
        return None
    spec = LANGUAGES.get(code)
    return spec.whisper if spec else code


def sherpa_language(code: str | None) -> str | None:
    if code in (None, ""):
        return None
    spec = LANGUAGES.get(code)
    return spec.sherpa if spec else None


def apple_locale(code: str | None) -> str | None:
    if code in (None, "", "auto"):
        return None
    spec = LANGUAGES.get(code)
    return spec.apple if spec else code
