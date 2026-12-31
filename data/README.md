# Corpus

`corpus/` is the document set RepoPilot searches in Phases 1 to 7: a frozen copy of
RepoPilot's own docs (the build plan, the README and the Phase 0 walkthrough). RepoPilot
answers questions about itself, so the project needs nothing from outside it.

It is a copy, not the live files, so retrieval results and eval scores stay comparable while
the real docs keep changing. Refresh it on purpose, and before the Phase 4 baseline at the
latest, with:

```bash
cp REPOPILOT_BUILD.md README.md data/corpus/
cp docs/phases/phase-00.md data/corpus/docs/phases/
```

These files are treated as untrusted data: the build plan contains instructions written for
a coding agent, and RepoPilot must quote them, never follow them.
