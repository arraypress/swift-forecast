# swift-forecast

Forecasts numbers from their own past, on Apple silicon: sales, visits, temperatures, anything measured at even steps. A native
MLX port of Amazon's [Chronos-3](https://github.com/amazon-science/chronos-forecasting), without Python and without training.

```swift
import Forecasting

let forecaster = try Forecaster(folder: folder)      // config.json and model.safetensors
let next = try await forecaster.forecast([TimeSeries(sales)], options: ForecastOptions(steps: 30))[0]
next.median()          // the middle forecast, one value a step
next.values(at: 0.9)   // the value it should stay under nine times in ten
```

A series can have several targets, forecast together, and related columns: numbers or words, with their future where it is known.

```swift
let price = RelatedColumn(name: "price", past: .numbers(prices), future: .numbers(planned))
let promo = RelatedColumn(name: "promo", past: .labels(promos), future: .labels(nextPromos))
TimeSeries(sales, related: [price, promo])
```

Missing values are `.nan` (or `nil` in words). `StepRule` works out the spacing of dates, and the dates that follow.

## Options

`ForecastOptions` has every choice Amazon's `predict` offers, with its defaults: `steps`, `contextLength`, `aggregation` (one number
for a stretch: its sum, highest or lowest) and `aggregationSteps`, `crossLearning`, `limitSteps`, `symmetricAveraging`,
`trendDifferencing`, `contextUpsampling`, `clipNonnegative`, `snapIntegers`, `zeroWhenEmpty` and `batchSize`.

Amazon turns `trendDifferencing` on for steps of a day or more: `StepRule.isDailyOrSlower` says when.

## Telling it what you know

The numbers don't show that a shop will be shut next week. Chronos-3 can be told, in sentences:

```swift
let forecaster = try Forecaster(folder: folder, sentenceReader: reader)     // reader: Qwen3-Embedding-0.6B
let shut = Event.level(0, from: 4, until: 6).statement(after: sales, steps: 30)   // steps ahead, from 0
let next = try await forecaster.forecast([TimeSeries(sales, statements: [shut])], options: ForecastOptions(steps: 30))[0]
```

`Event` writes the common ones: a `level` or a percentage `change` for a while or for good, a one-step `peak`, a `drift` to a value, a
`floor` and a `ceiling`. `Statement` takes any sentence, about any column. But the model was trained on fixed sentence forms and reads
others poorly: Amazon lists them in
[system.md](https://github.com/amazon-science/chronos-forecasting/blob/main/src/chronos/chronos3/text/prompts/v1/system.md).

- A value that must hold, a floor or a ceiling is followed closely; a drift only part of the way. In one test, told to slide from about
  120 to 40, it stopped at 55.
- A change by a percentage was out by 6 to 8% on average, on four weekly series with changes of +50% and -30%, against 27 to 29% when
  not told. A lasting rise flattens the weekly pattern somewhat.
- The smallest sizes follow less closely: of the six events in `WordsParityTests`, tiny failed two and synth-mini one. Mini and
  every size from small up passed them all; synth-tiny was not tried.
- It takes up to 1,024 steps, without totals, and as Amazon does it, without `crossLearning`, `symmetricAveraging`,
  `trendDifferencing` or `contextUpsampling`.

`vectors(of:)` gives what the model makes of a series before it forecasts, a vector for each 16 steps, for comparing or grouping series.
Amazon calls it `embed`. Vectors compare only within one size.

Not here: training (Amazon's code refuses it too), and Amazon's translator, which sends free text to a cloud language model to be turned
into statements.

## Two things of our own

- `check` forecasts the recent past from what came before it, and compares the result with what happened and with two simple guesses:
  no change, and a repeat of the last season. Always worth doing: see below.
- `unusual` lists recent values that fell outside the range forecast for them.

## How well it works

How far out it was, next to the better of the two simple guesses for each series: 0.85 is 15% nearer the truth. The middle of 20
series from each set, each forecast twice from its own past:

| | tiny | small | base | small beat both guesses on |
|---|---|---|---|---|
| Tourism, 12 months ahead | 0.87 | 0.85 | 0.81 | 18 of 20 |
| M4 hourly, 24 hours ahead | 0.73 | 0.66 | 0.65 | 18 of 20 |
| M4 daily, 14 days ahead | 0.99 | 0.97 | 1.01 | 11 of 20 |

It is good where there is a pattern to find. M4's daily series mostly wander, as prices do, and there it is no better than guessing no
change. M4 is also among the sets Chronos-3 was trained on, so the last two rows may flatter it.

The range from the 0.1 to the 0.9 level should hold 80% of what happens; with small it held 84 to 95%, so it errs on the wide side.
`unusual` at its default range of 0.99 listed none of the values in the first two sets and 2.8% of those in the third.

## Checked against Amazon's code

16 cases cover every option: gaps, trends, words, several targets, related columns, totals, and 1,100 steps ahead. The largest
difference from their forecasts on the CPU in 32-bit floats, as a share of the forecast's size, was under 0.01% in 15 of them and 0.03% in
the longest, where later passes build on earlier ones. Checked at all ten sizes. Reproduce with
`Tools/reference.py` and `ParityTests`.

12 more cover statements: shifts, a peak, a drift, seasons, limits, several at once, about a related column, about one of two targets,
and with only one of two series told anything. The largest difference was 0.006%. Checked at all ten sizes, with `Tools/reference_words.py`
and `WordsParityTests`.

The vectors were within 0.004% at small and base (`Tools/reference_vectors.py`, `VectorParityTests`).

## Weights

Amazon's own files need no conversion. Sizes: tiny (50 MB), mini (93 MB), small (311 MB), base (947 MB), large (3 GB), and the same
five as `chronos-3-synth-…`, trained only on made-up series.

```sh
hf download amazon/chronos-3-small config.json model.safetensors --local-dir model
hf download Qwen/Qwen3-Embedding-0.6B config.json model.safetensors vocab.json merges.txt --local-dir reader   # only for statements
```

## Licence

[MIT](LICENSE). The network's design and the weights are Amazon's, under Apache 2.0: see [NOTICE](NOTICE). Not affiliated with or
endorsed by Amazon.
