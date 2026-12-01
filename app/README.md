# Local web application

The Streamlit app provides an overview, locally saved teams, player profiles,
comparisons, assistant conversations, NFL statistics, and prediction results.
All pages offer a full-week view combining the latest saved pregame
LSTM forecast for each player-game. A single-snapshot view remains available.
Profiles and assistant answers use each player's source snapshot, keeping supporting
evidence tied to that run. Comparisons support different source snapshots; games
already started receive numerical comparisons rather than new start/sit advice.
Chat displays clean answer text, with audit details in a closed expander.
Shared saved-data access and page modules live in
`src/fantasy_football/web/`; modeling and recommendations retain their existing modules.

The interface reads completed forecast snapshots and displays their dates. Opening
the app does not run training, refresh data, or request an AI response.
Teams and conversations stay in ignored local storage. Appearance can switch between
dark and light, and the news footer displays dated, previously downloaded headlines.
