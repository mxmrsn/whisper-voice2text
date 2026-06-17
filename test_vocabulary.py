"""Quick functional checks for the vocabulary / command layer.

Run with:  python test_vocabulary.py
Uses a temporary data dir so it never touches the real config.
"""
import logging
import tempfile

from vocabulary import VocabularyManager

logging.basicConfig(level=logging.WARNING)


def main():
    tmp = tempfile.mkdtemp()
    vm = VocabularyManager(tmp)

    passed = failed = 0

    def check(label, got, expected):
        nonlocal passed, failed
        ok = got == expected
        passed += ok
        failed += not ok
        mark = "PASS" if ok else "FAIL"
        print(f"[{mark}] {label}\n        got={got!r} expected={expected!r}")

    # -- Layer 1: custom-term correction (dictation) --
    check("jewel ex -> Joule X",
          vm.apply_corrections("turn on the jewel ex please"),
          "turn on the Joule X please")
    check("pro frac -> Profrac",
          vm.apply_corrections("the pro frac unit"),
          "the Profrac unit")
    check("multi-word wins (millijoule)",
          vm.apply_corrections("set to millijoule mode"),
          "set to mJoule mode")
    check("case-insensitive (Jewel 10)",
          vm.apply_corrections("Jewel 10 is ready"),
          "Joule X is ready")
    check("no false positive on normal text",
          vm.apply_corrections("the quick brown fox"),
          "the quick brown fox")

    # -- Layer 2: command matching --
    check("exact command",
          vm.match_command("new paragraph"),
          "new paragraph")
    check("fuzzy/near command",
          vm.match_command("new paragraf"),
          "new paragraph")
    check("trailing punctuation tolerated",
          vm.match_command("select all."),
          "select all")
    check("non-command rejected",
          vm.match_command("please buy some milk at the store"),
          None)

    # -- hotwords composition --
    dictation_hw = vm.hotwords("dictation")
    command_hw = vm.hotwords("command")
    check("dictation hotwords excludes commands",
          "new paragraph" in (command_hw or "") and "new paragraph" not in (dictation_hw or ""),
          True)

    print(f"\n{passed} passed, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
