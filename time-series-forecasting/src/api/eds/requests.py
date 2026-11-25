from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EnergyDataRequest(BaseModel):
    model_config = ConfigDict(
        strict=True, # ensure no accidental conversions
        extra="forbid") # reject unexpected fields

    start: date = date(2026, 1, 1)
    end: date | Literal["now"] = "now"
    price_areas: list[Literal["DK1", "DK2", "DE", "NO2", "SE3", "SE4"]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_dates(self):
        if isinstance(self.end, date) and self.end <= self.start:
            raise ValueError("End date must be later than start date.")

        return self