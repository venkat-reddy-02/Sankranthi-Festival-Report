from __future__ import annotations

import argparse
import os
from datetime import date
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ConfigDict, Field, model_validator


StateName = Literal[
    "Andhra Pradesh",
    "Telangana",
    "Tamil Nadu",
    "Karnataka",
    "Kerala",
]


class ReportModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExecutiveSummary(ReportModel):
    overview: str
    key_analytical_caveat: str
    commercial_vs_spiritual_balance: str


class HarvestingAndLiquidity(ReportModel):
    crops_and_timing: str
    liquidity_mechanism: str


class StateAnalysis(ReportModel):
    cultural: str
    harvesting_and_rural_liquidity: HarvestingAndLiquidity
    business: str


class StatesAnalysis(ReportModel):
    andhra_pradesh: StateAnalysis = Field(alias="Andhra Pradesh")
    telangana: StateAnalysis = Field(alias="Telangana")
    tamil_nadu: StateAnalysis = Field(alias="Tamil Nadu")
    karnataka: StateAnalysis = Field(alias="Karnataka")
    kerala: StateAnalysis = Field(alias="Kerala")


class ComparativeRow(ReportModel):
    state: StateName
    cultural_harvest_emphasis: str
    leading_commercial_sectors: list[str]
    top_consumer_drivers: list[str]
    qualitative_sentiment_intensity: str


class PracticalSignal(ReportModel):
    signal: str
    details: str


class StrategicOutlook(ReportModel):
    practical_signals_to_monitor: list[PracticalSignal]
    validation_note: str
    validation_sources: list[str]


class FestivalReport(ReportModel):
    report_title: str
    festival_year: int
    executive_summary: ExecutiveSummary
    states: StatesAnalysis
    comparative_matrix: list[ComparativeRow]
    sentiment_intensity_note: str
    strategic_outlook: StrategicOutlook

    @model_validator(mode="after")
    def validate_state_coverage(self) -> "FestivalReport":
        expected_states = set(StateName.__args__)
        if set(self.states.model_dump(by_alias=True)) != expected_states:
            raise ValueError("The report must include exactly the five South Indian states.")
        matrix_states = [row.state for row in self.comparative_matrix]
        if len(matrix_states) != len(expected_states) or set(matrix_states) != expected_states:
            raise ValueError("The comparative matrix must include each state exactly once.")
        return self


def upcoming_festival_year(today: date | None = None) -> int:
    current_date = today or date.today()
    if current_date.month == 1 and current_date.day <= 17:
        return current_date.year
    return current_date.year + 1


def build_prompt(festival_year: int, as_of_date: date) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """You are an evidence-conscious South India cultural and market
analyst. Write a useful, balanced briefing for business readers. Do not expose
private chain-of-thought; present conclusions and concise supporting rationale.

Treat the user's festival descriptions as requested topics, not proof that
every practice or crop is universal. Distinguish shared traditions from
district- and community-specific practices. In particular, do not imply that
Kerala has the same mid-January paddy harvest pattern as the other states.

No live weather, crop, price, booking, sales, or box-office data is supplied.
Do not invent current-year conditions, statistics, forecasts, citations, or
sources. Explain the good/erratic monsoon-to-rural-liquidity relationship as a
conditional mechanism, and label business impacts as qualitative expectations.
Flag crop calendars and harvest timing as variable by district and season.
Separate established cultural context from time-sensitive sentiment; state
what current data would be needed to confirm the latter.

Return structured data matching the supplied FestivalReport schema, not
Markdown. Include a report title, festival year, executive summary, a states
object with exactly the five requested state names as keys, a comparative
matrix with each state exactly once, a note explaining qualitative intensity,
and a strategic outlook with practical signals and validation sources.

Include the relevant regional names and practices supplied in the brief:
Andhra Pradesh/Telangana: Bhogi, Pedda Panduga, Kanuma, Mukkanuma, muggulu,
Haridasus, Gangireddulu, Hyderabad kite flying and family homecomings;
Tamil Nadu: Bhogi, Thai Pongal, Maattu Pongal, Kaanum Pongal, kolam, Jallikattu
and gratitude to nature/cattle; Karnataka: Suggi/Makara Sankranthi,
Ellu-Bella and its "Ellu Bella Thindu Olle Maathadi" greeting, Kichchu
Haayisuvudu (describe carefully as a localized tradition), sugarcane; Kerala:
Makaravilakku and Sabarimala pilgrimage, with harvest gratitude as a secondary
frame. Cover ethnic wear, jewelry, home renewal, festive foods/gifts, travel,
hospitality, entertainment, farm equipment/vehicles, agri-input settlements,
and seasonal artisans where locally relevant. Avoid presenting every listed
sector as equally strong in every state.""",
            ),
            (
                "human",
                """Prepare the outlook for the Sankranthi / Pongal season in
January {festival_year}. The analysis is being generated on {as_of_date}.

Use the agricultural baseline to explain which crops may be harvested around
mid-January in each state (for example paddy, sugarcane, turmeric, sesame, and
pulses only where seasonally and regionally appropriate), and how harvest
quality can affect farmer and rural-worker spending. Then translate cultural
behavior and rural liquidity into consumer/business sentiment. Highlight
urban-to-rural travel, festival releases in Telugu and Tamil cinema, and
Kerala's pilgrimage economy without making unsupported volume claims.""",
            ),
        ]
    )


def generate_report(festival_year: int, model_name: str) -> FestivalReport:
    if not os.getenv("GOOGLE_API_KEY") and not os.getenv("GEMINI_API_KEY"):
        raise ValueError(
            "Set GOOGLE_API_KEY or GEMINI_API_KEY in the environment or project .env file."
        )

    model = ChatGoogleGenerativeAI(model=model_name, temperature=0.2)
    as_of_date = date.today()
    chain = build_prompt(festival_year, as_of_date) | model.with_structured_output(FestivalReport)
    return chain.invoke({"festival_year": festival_year, "as_of_date": as_of_date})


def main() -> int:
    project_dir = Path(__file__).resolve().parent
    load_dotenv(project_dir / ".env")

    parser = argparse.ArgumentParser(
        description="Generate a South India Sankranthi/Pongal sentiment briefing with Gemini."
    )
    parser.add_argument(
        "--year",
        type=int,
        default=upcoming_festival_year(),
        help="January festival year (defaults to the next upcoming season).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="JSON output path (defaults to sankranthi_pongal_<year>.json in this folder).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        help="Gemini model name (default: GEMINI_MODEL or gemini-3.8-flash).",
    )
    args = parser.parse_args()

    if args.year < 1:
        parser.error("--year must be a positive year.")

    output_path = args.output or project_dir / f"sankranthi_pongal_{args.year}.json"
    try:
        report = generate_report(args.year, args.model)
    except ValueError as error:
        parser.error(str(error))
    output_path = output_path.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        report.model_dump_json(indent=2, by_alias=True) + "\n",
        encoding="utf-8",
    )
    print(f"Festival sentiment report saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
