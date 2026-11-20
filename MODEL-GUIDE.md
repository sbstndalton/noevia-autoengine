**OWNER ORDER 2026-11-20 (overrides everything below for NEW launches):** all agents run on Sol 6.2 high (Codex gpt-6.2-sol; planner, area builders, council, reviewers, CI-substitute loop); workers are Sonnet 5.5 low, Haiku 5.5, and Luna (gpt-6-luna, medium). Fable stays banned. Codex cap in the router is ; Codex loops pause above 85% of the 5h window. Launchers: launch-area.sh / fable-root-launch.sh / council-b-loop.sh / ci-sub-loop.sh (Sol), launch-worker.sh <name> <brief> sonnet|haiku|luna.


Owner adopted this guide 2026-11-13. It REPLACES [[feedback-delegation-ladder]], [[feedback-usage-sonnet-haiku-default]], the Opus-low rules in [[feedback-b50-team-shape]] / feedback_opus_low_only, unless he says he is trying to maximise usage (then the older budget rules apply).

- **Opus 5.5** = default for engineering (debugging, implementation, tests, migrations, reviews, orchestration, provable/testable work). Effort: Medium default, High preferred, X-High for high-risk/complex debugging/audits; avoid Low (quits early) and Max (overthinks). Prompt it: "evaluate my proposed solution; if wrong, say so and propose better; no extra features/complexity/out-of-scope changes." Reviews: "real correctness issues, regressions, meaningful edge cases; blocking vs optional; don't expand scope." Weakness: scope creep, overengineering.
- **Fable 5.2** = architecture, creative/unconventional optimisation, judgment calls, stalled projects, "is this the right approach / is it done?". Switch to it when Opus loops on the same fix, gets overcomplicated, or keeps finding more work. Prompt: "independently evaluate; challenge assumptions; propose the simplest effective solution." Weakness: can miss edge cases. Fable has a smaller share of weekly capacity.
- **Sonnet 5.5** = clearly scoped fixes/features/spec-driven subagent work; can burn more tokens on ambiguous tasks.
- **Haiku 5.5** = classification, extraction, routing, bulk scans; Haiku finds, Opus/Fable decides.
- **Best workflow:** Opus implements → Fable independently evaluates (simpler? right solution?) → Opus verifies before deploy. Neither replaces automated tests.
- Total task cost beats per-token price; raising effort can cost more than switching model.

**Reporting (same day):** keep reports short; only mention what changed; skip anything with nothing new.
- Prompts: Opus briefs say "evaluate whether the proposed approach is right; if so implement, else explain and propose better; no unnecessary features or out-of-scope changes." Reviews: only real correctness issues, blocking vs optional, no scope growth. Fable briefs: "independently challenge assumptions, propose the simplest effective solution; separate blocking from optional."
- Switch Opus -> Fable when it repeats the same failed fix, over-engineers, chases minor edge cases, or the project stalls on endless "more work". Fable approval never replaces tests; Opus does the final verify.
- Haiku extracts/classifies; Opus or Fable decides. Sonnet only for clearly scoped tasks. Don't raise effort by reflex.
- OWNER NOTE 2026-11-20: Codex is on the $100 plan, Claude on the $200 plan; balance both meters, shift load when either runs hot.

**FUNDAMENTAL RULE (owner 2026-11-20, forever, every chat): USAGE BALANCE + DOWNGRADE.** Run agents/bin/usage-burn.py at every check-in; downgrade NEW launches by level (Claude L0 Opus medium to L4 Haiku only; Codex L0 Sol high to L4 pause); floor Opus/Sol medium for security/auth/data reviews. Full text in the project AGENTS.md.
