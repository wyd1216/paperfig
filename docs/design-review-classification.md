# Classification module — design review

Generated alongside the centralised-colors / opinionated-default-figure-set refactor.
This file lists improvement opportunities that were intentionally **not** implemented
in this round in order to keep the change set focused. Pick them up incrementally.

## High value

1. **True multiclass one-vs-rest plots.** `multiclass_roc_ovr` / `multiclass_pr_ovr`
   currently route through the binary `roc` / `pr_curve` plot fns and use a
   `requires.min_classes: 3` guard so they cleanly skip on binary data. A real
   implementation should iterate every class as positive and emit one curve per
   class, sharing colours via `assign_group_colors`.
2. **Per-figure caption auto-injection.** The Jinja report already renders metric
   tables; with a small extension it could also produce a one-sentence caption
   describing the headline number (e.g. "AUC 0.91 (95% CI 0.85–0.95) on the test
   split"). Currently captions are static strings in YAML.
3. **Schema validation for `PlotResult.metrics`.** Each plot type returns a free-
   form dict. Define a TypedDict per type (or a Pydantic model) so the report
   template can fail fast on missing keys instead of producing empty cells.
4. **Contract test for plot fns.** Add `tests/test_plots_contract.py` that calls
   every registered plot fn against the example dataset and asserts:
   `result.fig is a Figure`, `result.metrics` is JSON-serialisable, no files are
   written, no global state is mutated.
5. **Manifest JSON Schema.** `manifest.json` is a public artefact (downstream
   tools read it). A JSON Schema next to the runner would document the contract
   and enable CI validation.

## Medium value

6. **`paperfig classification report`** subcommand that re-renders `report.md`
   from an existing `manifest.json` without re-running figures (useful when only
   the template changes).
7. **`figure_sets@figure_set: default` discoverability.** Add `paperfig
   classification list-figure-sets` and `... show-figure-set <name>` commands.
8. **Smarter `highlight_group` auto-pick.** "First sorted alphabetically" is a
   stable but arbitrary choice. Consider picking the model with the best
   `roc_auc` on the test split (with explicit override always winning).
9. **Confidence intervals in tables.** ROC table already emits 95% CI; PR/AP
   should do the same via bootstrap, controlled by `show_ci` like ROC.
10. **Group-name → display-label mapping.** Right now the model name in YAML
    drives both the data filter and the legend text. Add an optional
    `style.group_labels: { ensemble: "Ensemble (ours)" }` to keep filenames
    technical and legend labels presentable.

## Low value / cleanup

11. **`utils.filter_dataframe` empty-result behaviour** could be moved up: today
    the runner checks `sub_df.empty` separately. A `strict` flag on the helper
    would centralise the policy.
12. **Style sheet caching.** `use_style` is a context manager; for a 30-figure
    set this re-applies the rcParams 30 times. Apply once per `run()`.
13. **Drop the `output.formats` list per-figure override.** It is configurable
    but never used in the default set; the per-run override is sufficient.
14. **Replace `__HIGHLIGHT_GROUP__` sentinel with OmegaConf custom resolver.**
    Register a `${oc.select:highlight_group}` resolver so the YAML reads more
    naturally. Slightly more magic in exchange for less runtime substitution.
