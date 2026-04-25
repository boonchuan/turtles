# Contributing

This is a working-paper companion repository. Comments, criticism, and pull requests are welcome.

## What's most useful right now

The paper is at v0.5 and explicitly invites feedback before the empirical companion paper is written. The places where outside input is most valuable:

- **Calibration choices.** The half-spread estimator is Corwin-Schultz (2012). If you've worked with Roll, Abdi-Ranaldo, or Hasbrouck-style estimators on the same data and have views on which is more appropriate for the kind of bar data this pipeline consumes, please open an issue.
- **Impact functional form.** The default is linear in (notional / ADV); square-root is also implemented. The literature is genuinely contested on this. Empirical evidence on which form fits the asset classes you care about is welcome.
- **Cost decomposition framing.** The four channels (spread, impact, queue, adverse) are not the only possible carve-up. If you have a principled reason to merge, split, or reorder them, please raise it.
- **Faith manual fixtures.** The current Gate B fixtures are derived from published rule specifications. If you have direct access to the Faith book and can transcribe additional worked examples into the JSON fixture format, this materially strengthens the agent's validation.
- **Real depth-of-book data.** The `RealBookSource` interface is implemented and tested but the loader for any specific venue's recorded data is not. If you have venue-specific loaders, contributions welcome.

## What's NOT useful right now

- Adding more strategies. This is a pipeline for executing the Turtle rules; new strategies belong in a separate project that consumes this one as a library.
- Optimisation that breaks the validation gates. The streaming driver is intentionally O(N²) for correctness; the equivalence gate is what licenses any speedup, not benchmark numbers.
- Real-money trading code. This is a research pipeline. There is no order-entry layer to a real venue, and there shouldn't be one in this repository.

## How to contribute

1. Fork the repo, make a branch, write the change with tests.
2. Run `PYTHONPATH=src:. python3 -m pytest tests/ -v` and confirm all 117 tests pass.
3. Open a PR with a clear description of what changed and why. If the change touches the agent or the cost decomposition, link it to a specific gate test.

## Reporting bugs

Issues with reproducible test cases get priority. The bar for "reproducible" is: the test case can be added to the test suite as a failing test before the fix is merged.

## On the working paper itself

If you have substantive comments on the working paper rather than the code — methodology, framing, citation gaps — please post them on the SSRN page rather than here. SSRN comments are public and citable; GitHub issues are better for code-level feedback.
