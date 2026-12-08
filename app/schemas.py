from pydantic import BaseModel, ConfigDict, Field


class Property(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    MedInc: float = Field(gt=0, le=50)
    HouseAge: float = Field(ge=0, le=150)
    AveRooms: float = Field(gt=0, le=200)
    AveBedrms: float = Field(gt=0, le=50)
    Population: float = Field(gt=0, le=100000)
    AveOccup: float = Field(gt=0, le=2000)
    Latitude: float = Field(ge=32.0, le=42.5)
    Longitude: float = Field(ge=-125.0, le=-114.0)


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[Property] = Field(min_length=1, max_length=50)
