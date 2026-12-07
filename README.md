# Sankranthi / Pongal sentiment briefing

Generate a qualitative, state-by-state South India festival briefing with
LangChain and Gemini. It covers cultural practices, seasonally relevant crops,
rural liquidity, consumer sectors, and a comparative matrix for Andhra Pradesh,
Telangana, Tamil Nadu, Karnataka, and Kerala.

## Setup

Install the requirements in your virtual environment:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Add a Gemini API key to the project `.env` file:

```text
GEMINI_API_KEY=your_api_key
```

Alternatively, set `GEMINI_API_KEY` or `GOOGLE_API_KEY` in the environment.
Never commit a real API key.

## Generate a report

```powershell
.\venv\Scripts\python.exe main.py
```

The default output is structured JSON at `sankranthi_pongal_<year>.json`.
Override the season,
output path, or model if needed:

```powershell
.\venv\Scripts\python.exe main.py --year 2027 --output reports\pongal.json --model gemini-3.8-flash
```

The generated report is qualitative, not a live-data forecast. Verify actual
monsoon and harvest conditions, commodity prices, travel bookings, and
entertainment schedules against current official or industry data before using
it for investment or operational decisions.
