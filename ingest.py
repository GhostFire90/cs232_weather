from dataclasses import dataclass

import polars as pl
import numpy as np

@dataclass
class IngestedWeatherData:
    lf: pl.LazyFrame
    cols: list[str]

    def __init__(self, file_path: str  = r"open-meteo-47.70N122.08W14m.csv", cols: list[str]=[
        "precipitation (mm)",
        "relative_humidity_2m (%)",
        "temperature_2m (°C)",
        "soil_moisture_0_to_7cm (m³/m³)",
        "cloud_cover (%)",
    ]):
        self.lf = pl.scan_csv(file_path, skip_rows=3).with_columns(
            pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M").sort_by(by="time")
        )
        self.cols = cols.copy()

    def monthly_averages(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            *[pl.mean(c) for c in self.cols]
        )
    def monthly_maxs(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            *[pl.max(c) for c in self.cols]
        )
    def monthly_mins(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            *[pl.min(c) for c in self.cols]
        )
    def monthly_stds(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            *[pl.std(c) for c in self.cols]
        )

