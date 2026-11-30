# Local web application

The Streamlit foundation displays saved LSTM forecasts with season, week, snapshot,
player search, and position selection. Shared saved-data access lives in
`src/fantasy_football/web/`; modeling and recommendations retain their existing modules.

The interface reads completed forecast snapshots and displays their dates. Opening
the app does not run training, refresh data, or request an AI response.
