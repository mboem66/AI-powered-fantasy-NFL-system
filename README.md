# Fantasy Football Capstone

[GitHub repository](https://github.com/mboem66/AI-powered-fantasy-NFL-system)

A Python project for predicting weekly fantasy football performance and explaining
start/sit decisions through a future web app. The submitted task breakdown in
`docs/proposal/` is the project scope.

## Initial decisions

- Historical seasons: **2021-2025**; update season: **2026**.
- Prediction positions: **QB, RB, WR, TE**.
- Scoring: **full PPR**. Scoring constants are recorded in `config/project.toml`.
- Source: **nflverse**, accessed through its Python package **nflreadpy**.
- Storage: compressed **Parquet** for source tables and later model datasets.

## Planned timeline

Estimated durations for each task:

| Task | Focus | Estimated duration |
| --- | --- | --- |
| Task 1 | NFL Data Collection and Feature Engineering | 2 weeks |
| Task 2 | Machine Learning Fantasy Point Prediction | 2-3 weeks |
| Task 3 | Deep Learning Sequential Prediction | 3-4 weeks |
| Task 4 | Explainable Start/Sit Recommendation System | 3 weeks |
| Task 5 | RAG and LLM Fantasy Football Assistant | 3 weeks |
| Task 6 | Boom/Bust and Risk Prediction | 1 week |

## Folder structure

```text
Capstone Project/
|-- config/project.toml       Seasons, positions, and scoring settings
|-- config/columns.toml       Columns retained for each source dataset
|-- src/fantasy_football/
|   |-- config.py             Load settings and resolve project paths
|   |-- data/                 Task 1: download and prepare data
|   |-- features/             Pregame averages, usage trends, and matchup features
|   |-- modeling/             Tasks 2, 3, 6: training and evaluation
|   |-- recommendations/      Task 4: start/sit and explanations
|   `-- rag/                  Task 5: retrieval and grounded answers
|-- app/                      Future web application
|-- data/
|   |-- raw/                  Source tables, organized by dataset and season
|   |-- processed/            Cleaned tables and player-week features
|   `-- manifests/            Download reports with timestamps and schemas
|-- artifacts/                Local model evaluation results
|-- notebooks/                Exploration; reusable logic belongs in src/
|-- tests/                    Automated correctness checks
|-- docs/                     Task checklist, sources, and column guide
|-- .vscode/                  Local interpreter and test settings
`-- pyproject.toml            Python dependencies and package configuration
```

The project structure separates data processing, feature engineering, modeling,
recommendations, and retrieval into dedicated folders.

## Task 1: NFL Data Collection and Feature Engineering

Completed work includes the data download pipeline, Parquet storage, column
selection, and the historical player-game table described below.

### Data collection

The initial pipeline collected **29 Parquet files**, covering player statistics,
team statistics, schedules, rosters, snap counts, and player/team reference data.
The active historical range is **2021-2025**. Schedules and rosters for **2026** were also
available at the initial download. The pipeline supports current-season refreshes
as new results become available and records download outcomes for review.

### Column selection

Each dataset was reduced to fields relevant to the project. Redundant fields,
such as weekday when the game date is already present, were removed. Player
statistics retain a broader set of offensive production and advanced metrics to
support later feature engineering.

| Dataset | Original columns | Retained columns |
| --- | ---: | ---: |
| Schedules | 46 | **21** |
| Player statistics | 150 | **65** |
| Team statistics | 138 | **38** |
| Rosters | 36 | **11** |
| Player reference | 39 | **7** |
| Team reference | 16 | **5** |
| Snap counts | 16 | **11** |

Column selection preserved all row counts across the 29 files and reduced local
storage from approximately **9.5 MB to 4.4 MB**. The retained fields are defined in
[the column configuration](config/columns.toml)

### Historical player-game dataset

Combined regular-season **QB, RB, WR, and TE** statistics with game information
and available snap counts into one Parquet dataset. Each row represents one
player in one game. Full-PPR points were calculated and checked against nflverse.

### Recent performance and upcoming games

Added previous-game PPR points and three-game averages for PPR points, targets,
carries, and offensive snap percentage. Opponent context includes recent points
allowed to the player's position. Features use earlier games only.
Usage trends show changes in targets, carries, and snap share from the most recent
appearance compared with the preceding two appearances.

Upcoming-game records include active players with recent offensive participation.
One update command refreshes
the data and rebuilds both historical and upcoming-game datasets.

## Task 2: Machine Learning Comparison

Added recent passing-attempt, passing-yard, and passing-touchdown averages.
Trained Linear Regression, Random Forest, and XGBoost on 2021-2023 player-game records
and compared them with a recent-PPR-average baseline on the same eligible 2024
records. Results include MAE, RMSE, and R-squared overall and by position,
training times, and predicted versus actual points.

Added season-to-date averages for PPR, targets, carries, snap share, and passing
attempts/yards/touchdowns, plus a count of prior appearances that season. These
use earlier games only and reset each NFL season. Separate experiments compared
the original setup, expanded training history, and expanded history with these
new features on identical 2024 validation records.

Selected **Linear Regression** after comparing the models and additional local
experiments. The fixed setup was retrained on **2021-2024** and evaluated on the
held-out **2025** season (5,332 eligible player-game records).

| Model | 2025 MAE | 2025 RMSE | 2025 R-squared |
| --- | ---: | ---: | ---: |
| Recent-average baseline | 4.867 | 6.821 | 0.274 |
| Linear Regression | **4.533** | **6.214** | **0.397** |

Added a saved production model with its preprocessing and training cutoff.
Production training uses completed history, including available current-season
games. Dated CSV and Parquet outputs contain predicted full-PPR points for eligible
players in each team's next unstarted game. The final test and earlier comparisons
are preserved separately from these weekly prediction runs.

## Task 3: Deep Learning Sequential Prediction

Implemented an LSTM that uses each player's season-to-date game sequence.
Saved training curves, model comparisons, and dated weekly predictions alongside
the Linear Regression workflow. Both models remain available to use.

Training used 2021-2023, with early stopping on 2024 and a separate retrospective
2025 comparison. Results were mixed: the LSTM improved validation MAE but did not
outperform Linear Regression on overall retrospective MAE. The final model choice
for the web app remains open.

## Task 4: Explainable Start/Sit Recommendations

Added local Qwen player outlooks using saved LSTM projections, recent performance,
usage, matchup context, and dated availability information. Two-player comparisons
show the higher projection separately from Qwen's recommendation and supporting
evidence, ready for integration into the future web app.

Added experimental scoring ranges and pairwise scoring probabilities from historical
LSTM errors, with a separate retrospective evaluation. Integrated Gradients shows
how inputs contribute relative to a reference prediction. These estimates do not
measure the probability of playing, and feature contributions are not causal claims.

## Task 5: Retrieval-Augmented Fantasy Assistant (First Stage)

Added versioned player-week records from saved LSTM forecasts, performance and usage
statistics, matchup context, availability reports, and matching player outlooks.
The terminal assistant filters evidence by player and week, retrieves relevant
passages, and uses local Qwen to answer with source references. Reports preserve
the question, evidence, answer, and source timestamps for review. This first stage
uses local keyword retrieval. Added CBS Sports and FOX Sports RSS summaries with
publisher links, publication dates, exact player matching, and pregame time checks.
News remains separate from numerical forecasts and structured availability decisions;
missing reports do not imply that a player is healthy.
Added terminal conversations with saved player/week context and follow-up questions.
Start/sit questions use the existing Task 4 comparison workflow; ambiguous references
require a player name, and each turn checks saved sources again.

## Task 6: Boom/Bust and Risk Prediction

Added experimental scoring probabilities alongside saved LSTM projections. A boom
or bust is above or below the projection by more than the larger of **5 PPR points
or 30%**. Results also show the chance of reaching **10, 15, and 20 PPR**, providing
shared targets for comparing players with different projections.

Estimates use historical LSTM errors grouped by position and projection level,
with development on 2024 and retrospective evaluation on 2025. Separate weekly
outputs preserve the original forecasts. Risk figures are available to player
outlooks, two-player comparisons, and the fantasy assistant. These are scoring
estimates, not probabilities of playing or guarantees of individual performance.

Added calibrated 80% prediction intervals using out-of-sample 2025 LSTM errors,
grouped by position and projected scoring level. Archived 2026 forecasts provide
retrospective coverage and interval-width checks, including subgroup diagnostics.
New forecasts save their interval calibration and timestamp for separate prospective
evaluation. Player profiles show the range and its measured coverage; 80% is a
population target, not a guarantee for an individual player.

## Local Web App

Added a Streamlit dashboard with saved LSTM projections, player profiles and outlooks,
two-player comparisons, and the local fantasy assistant. Multiple named teams can
save starters and bench players, with an optional second FLEX slot. The app also
shows NFL statistical leaders, team offense/defense rankings, and saved prediction
results. Dark/light appearance and a scrolling saved-news feed complete the interface.
The full-week dashboard retains each player-game's latest saved pregame LSTM forecast
across snapshots, with timestamps and access to its original supporting evidence.
