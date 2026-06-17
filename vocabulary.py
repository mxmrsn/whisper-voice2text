"""Vocabulary and command layer for the whisper dictation utility.

Whisper has no native way to restrict its output to a fixed word list, so this
module provides two complementary, data-driven post-processing layers:

1. Custom-term correction (`apply_corrections`) -- deterministic alias mapping
   that rewrites common mishearings of domain words / product names
   (e.g. "jewel ex" -> "Joule X") to their canonical spelling. The same terms
   are also offered as `hotwords` to soft-bias the decoder up front.

2. Command matching (`match_command`) -- fuzzy-matches a whole utterance against
   an allowed command set, returning the canonical command only when the match
   clears a similarity threshold. This is how "Command mode" effectively limits
   the dictionary: anything not close to a known command is rejected.

Both layers read JSON files from the per-user data directory, created with
sensible defaults on first run, so terms and commands can be edited without
touching code.
"""
import json
import logging
import os
import re

# Defaults are seeded with the project's known domain vocabulary. Users can edit
# the generated JSON files to add their own terms, mishearings, and commands.
DEFAULT_VOCAB = {
    "terms": ["Joule X", "mJoule", "TRL", "Profrac"],
    "corrections": {
        # canonical -> list of known mishearings (matched case-insensitively)
        "Joule X": ["jewel x", "jewel ex", "joule ex", "joule 10", "jewel 10", "jule x"],
        "mJoule": ["m joule", "milli joule", "millijoule", "em joule"],
        "TRL": ["t r l", "t. r. l.", "turl"],
        "Profrac": ["pro frac", "pro-frac", "profract", "pro fract"],
    },
}

DEFAULT_COMMANDS = {
    # Minimum similarity (0-100) for an utterance to count as a command.
    "threshold": 80,
    "commands": [
        "new paragraph",
        "new line",
        "delete that",
        "scratch that",
        "select all",
        "copy that",
        "period",
        "comma",
        "question mark",
        "new document",
    ],
}


def _load_json_or_default(path, default, logger):
    """Load a JSON file, writing the default to disk if it is missing or invalid."""
    if os.path.exists(path):
        try:
            # utf-8-sig tolerates a BOM added by Windows editors (e.g. Notepad).
            with open(path, "r", encoding="utf-8-sig") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Could not read %s (%s); using defaults.", path, e)

    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(default, f, indent=2)
        logger.info("Created default %s", path)
    except OSError as e:
        logger.warning("Could not write %s: %s", path, e)
    return default


class VocabularyManager:
    """Loads custom vocabulary + commands and applies the two filtering layers."""

    def __init__(self, data_dir, logger=None):
        self.log = logger or logging.getLogger("whisper")
        self.vocab_path = os.path.join(data_dir, "vocab.json")
        self.commands_path = os.path.join(data_dir, "commands.json")

        self.terms = []
        self.aliases = {}          # mishearing (lowercased) -> canonical
        self.commands = []
        self.command_threshold = DEFAULT_COMMANDS["threshold"]

        self.reload()

    def reload(self):
        """(Re)load vocab.json and commands.json from disk."""
        vocab = _load_json_or_default(self.vocab_path, DEFAULT_VOCAB, self.log)
        self.terms = list(vocab.get("terms", []))
        self.aliases = {}
        for canonical, variants in vocab.get("corrections", {}).items():
            for variant in variants:
                key = variant.lower().strip()
                if key:
                    self.aliases[key] = canonical

        commands = _load_json_or_default(self.commands_path, DEFAULT_COMMANDS, self.log)
        self.commands = list(commands.get("commands", []))
        self.command_threshold = commands.get("threshold", DEFAULT_COMMANDS["threshold"])

        self.log.info(
            "Vocabulary loaded: %d terms, %d aliases, %d commands (threshold=%d)",
            len(self.terms), len(self.aliases), len(self.commands), self.command_threshold,
        )

    # -- Layer 1: bias + correction (dictation mode) ------------------------ #
    def hotwords(self, mode="dictation"):
        """Return a hotwords string to soft-bias the decoder, or None.

        In command mode the commands themselves are added so the model leans
        toward producing them.
        """
        words = list(self.terms)
        if mode == "command":
            words += self.commands
        return " ".join(words) if words else None

    def apply_corrections(self, text):
        """Rewrite known mishearings to their canonical spelling.

        Longer variants are applied first so multi-word phrases win over their
        sub-words; matching is case-insensitive and word-boundary aware.
        """
        if not text or not self.aliases:
            return text
        result = text
        for variant in sorted(self.aliases, key=len, reverse=True):
            pattern = r"\b" + re.escape(variant) + r"\b"
            result = re.sub(pattern, self.aliases[variant], result, flags=re.IGNORECASE)
        return result

    # -- Layer 2: command matching (command mode) --------------------------- #
    def match_command(self, text):
        """Return the canonical command nearest to `text`, or None if no command
        clears the similarity threshold."""
        if not text or not self.commands:
            return None
        try:
            from rapidfuzz import fuzz, process
        except ImportError:
            self.log.warning("rapidfuzz not installed; command matching disabled.")
            return None

        query = text.strip().lower().strip(".!?,")
        choices = {cmd.lower(): cmd for cmd in self.commands}
        best = process.extractOne(query, list(choices.keys()), scorer=fuzz.WRatio)
        if best and best[1] >= self.command_threshold:
            canonical = choices[best[0]]
            self.log.info("Command matched: %r -> %r (score=%.0f)", text, canonical, best[1])
            return canonical
        self.log.info("No command matched for %r (best=%s)", text, best)
        return None
