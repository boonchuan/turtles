# Turtles — Reproducible Pipeline for Execution-Cost Decomposition

[![tests](https://img.shields.io/badge/tests-117%20passing-brightgreen)](#tests)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![status](https://img.shields.io/badge/status-working%20paper%20v0.5-orange)](#paper)

Open-source pipeline for measuring execution costs in trend-following strategies, applied to the Turtle Trading System of Dennis and Eckhardt (1983).

The pipeline holds the strategy fixed and varies the execution layer across three regimes — frictionless, parametric cost model, and matching-engine simulation — with a four-channel cost decomposition that attributes the gross-to-net wedge to spread, impact, queue priority, and adverse selection.

## Paper

This repository accompanies the working paper:

> **Are the Turtles Still Beating the Market? A Cost-Decomposition Pipeline for Trend-Following Strategies.**
> Lim Boon Chuan, Independent Researcher, Singapore. April 2026.

A PDF of the working paper is included in this repository at [`paper/working_paper_v0.5.pdf`](paper/working_paper_v0.5.pdf). The paper is also available on SSRN.

**Status.** v0.5. The empirical results in the paper are generated on a synthetic multi-regime panel and demonstrate the pipeline's behaviour. The empirical companion paper, in preparation, will report results on real futures and crypto data using the same machinery. Comments and criticism on the methodology are explicitly welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## What this pipeline does

The same agent and execution layers run in three distinct modes — backtest, walk-forward simulation, and live (replayed or real-time) — through a single architecture.

The Turtle agent emits parent orders deterministically from the bar stream. Three execution regimes consume the same parent-order stream:

1. **Frictionless** — fills at the next-bar open with no costs (the literature-default benchmark).
2. **Parametric** — closed-form commission, half-spread, and linear/sqrt impact, with per-symbol calibration via Corwin-Schultz (2012).
3. **Matching engine** — discrete-event price-time-priority order book with a pluggable book source (parametric reconstruction, real depth-of-book, or hybrid).

Every fill carries a four-channel cost decomposition (spread, impact, queue, adverse selection). The four channels sum to the realised wedge against the frictionless reference price within numerical tolerance. This invariant is enforced as a gate test.

## Headline result on synthetic data

| Metric         | Frictionless | Parametric | Matching Engine |
|----------------|-------------:|-----------:|----------------:|
| Sharpe         |        1.41  |      1.11  |           0.97  |
| Max drawdown   |       −5.3%  |    −21.6%  |          −35.4% |
| Net PnL        |     $55.08M  |   $41.71M  |        $34.32M  |

Cost decomposition (matching-engine regime):

| Channel        |          Cost |  Share |
|----------------|--------------:|-------:|
| Spread         |        $6.17M |  45.0% |
| Impact         |         $0.00 |   0.0% |
| Queue          |         $0.00 |   0.0% |
| Adverse        |        $7.54M |  55.0% |
| Total          |       $13.71M | 100.0% |

The matching engine reveals an additional $7.54M of adverse-selection cost that the parametric model is structurally blind to. **These numbers are produced on synthetic data** — see the paper for the data-generating process, and see [`calibrated_three_regime_run.py`](calibrated_three_regime_run.py) for reproduction.

Queue cost is correctly zero because the Turtle policy is aggressive (marketable orders take liquidity rather than queueing for it). The slot is preserved on the fill record for future passive-policy work.

## Quick start

```bash
git clone https://github.com/boonchuan/turtles.git
cd turtles
pip install pandas numpy pyarrow pytest

# Run the full test suite (117 tests, ~16 seconds)
PYTHONPATH=src:. python3 -m pytest tests/

# Reproduce the headline figures from the paper
python3 calibrated_three_regime_run.py

# Live-mode demonstration: replays a panel at high wall-clock speed
python3 live_mode_demo.py
```

## Repository layout

```
turtles/
  src/turtles/
    agent/           # System 1, System 2, ATR, pyramiding, stops, exits
    execution/       # frictionless and parametric executors
    engine/          # matching engine, book, parametric & real sources, pluggable policy
    pipeline/        # PnL, equity, metrics, cost decomposition, calibration
    io/              # canonical schemas, CSV ingestion, manifest with SHA-256
    streaming/       # bar stream abstraction, streaming driver
  tests/             # 117 tests across 9 files
    fixtures/faith/  # JSON fixtures for Gate B (Faith manual replication)
  paper/
    working_paper_v0.5.pdf
  demo_run.py
  comparison_run.py
  three_regime_run.py
  calibrated_three_regime_run.py
  live_mode_demo.py
```

## Validation gates

All gates that are implementable on synthetic data pass.

| Gate | What it checks | Where |
|------|----------------|-------|
| **A** | Schema and agent behaviour | `tests/test_agent.py` |
| **B** | Faith manual replication via JSON fixtures | `tests/test_faith_replication.py` |
| **C** | Engine replay against recorded session (deferred — needs real data) | not yet implementable |
| **D** | Cost monotonicity across regimes | `tests/test_parametric.py`, `calibrated_three_regime_run.py` |
| **E** | Decomposition channels sum to the realised wedge | `tests/test_decompose.py` |
| **Streaming-batch equivalence** | Streaming driver produces identical orders to batch engine | `tests/test_streaming.py` |

Gate B caught a real bug during development (an off-by-one in the agent's warmup gate that would have silently skipped the first valid breakout). The fix was committed before any headline result was reported. This is the discipline the repository is structured to enforce.

## Tests

```bash
PYTHONPATH=src:. python3 -m pytest tests/
```

```
tests/test_agent.py ..................                                   [ 15%]
tests/test_book_source.py ................                               [ 29%]
tests/test_calibration.py ............                                   [ 39%]
tests/test_decompose.py ..........                                       [ 47%]
tests/test_engine.py ...............                                     [ 60%]
tests/test_faith_replication.py .......                                  [ 66%]
tests/test_ingest.py ............                                        [ 76%]
tests/test_parametric.py .......                                         [ 82%]
tests/test_streaming.py ....................                             [100%]

============================= 117 passed in 15.79s =============================
```

## Three modes, one agent

| Mode             | Driver                                    | When to use |
|------------------|-------------------------------------------|-------------|
| **Backtest**     | `TurtleEngine.run`                        | Headline historical results, optimised batch run |
| **Walk-forward** | `StreamingDriver` + `WalkForwardBarStream`| Inspecting state mid-run, adaptive-agent research |
| **Live (replayed)** | `StreamingDriver` + `ReplayedLiveBarStream` | Validating live-mode logic deterministically |
| **Live (real)**  | `StreamingDriver` + your own `BarStream`  | Production paper-trading or live trading |

To wire a real exchange feed, implement a `BarStream` that yields `BarEvent` objects from your data source. The driver, agent, and execution layers stay unchanged.

## Wiring a real depth-of-book source

```python
from turtles.engine.book_source import RealBookSource, HybridBookSource, ParametricBookSource
from turtles.engine.parametric_book import ParametricBookConfig
from turtles.engine.matching_engine import MatchingEngineConfig, execute_matching_engine

# Load your recorded book panel into the canonical schema
# Expected columns: timestamp_utc, side ('bid'|'ask'), level (int), price, size
book_panels = {"BTCUSD": load_my_book_panel()}

real = RealBookSource(book_panels)
param = ParametricBookSource(
    ParametricBookConfig(half_spread_price=0.5),
    half_spread_by_symbol={"BTCUSD": 0.25},   # from calibration
)
hybrid = HybridBookSource(real=real, parametric=param)

cfg = MatchingEngineConfig(book_source=hybrid, venue="bitfinex")
fills = execute_matching_engine(parent_orders, panels, cfg)

# Each fill's .venue records which backend produced it: "bitfinex:real" or "bitfinex:parametric"
```

## What's intentionally NOT in this repository

- Real-money order-entry code. This is a research pipeline; there is no production trading layer.
- Vendor-specific data loaders for futures or FX. The `RealBookSource` interface is implemented; loaders for specific venues are scope for follow-on work.
- An adaptive or "agentic" execution policy. The pluggable `ExecutionPolicy` abstraction is in place; the only implementation is the mechanical `MarketableLimitAtTouch` that the paper uses.

## Citing

If you use this pipeline, please cite both the working paper and the software. See [CITATION.cff](CITATION.cff).

```bibtex
@misc{lim2026turtles,
  title={Are the Turtles Still Beating the Market? A Cost-Decomposition
         Pipeline for Trend-Following Strategies},
  author={Lim, Boon Chuan},
  year={2026},
  note={Working Paper v0.5, Independent Researcher, Singapore},
  howpublished={Available at SSRN and \url{https://github.com/boonchuan/turtles}}
}
```

## License

MIT. See [LICENSE](LICENSE).

## Contact

Issues and pull requests via this repository. For substantive comments on the working paper itself, please use the SSRN comment system so they are public and citable.

Lim Boon Chuan, Independent Researcher, Singapore.
