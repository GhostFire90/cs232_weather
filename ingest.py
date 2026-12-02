from dataclasses import dataclass

import polars as pl
import numpy as np

@dataclass
class IngestedWeatherData:
    lf: pl.LazyFrame
    def __init__(self, file_path: str  = r"open-meteo-47.70N122.08W14m.csv"):
        self.lf = pl.scan_csv(file_path, skip_rows=3).with_columns(
            pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M").sort_by(by="time")
        )

    def monthly_averages(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            pl.mean("precipitation (mm)"),
            pl.mean("relative_humidity_2m (%)"),
            pl.mean("temperature_2m (°C)"),
            pl.mean("soil_moisture_0_to_7cm (m³/m³)"),
            pl.mean("cloud_cover (%)"),
        )
    def monthly_maxs(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            pl.max("precipitation (mm)"),
            pl.max("relative_humidity_2m (%)"),
            pl.max("temperature_2m (°C)"),
            pl.max("soil_moisture_0_to_7cm (m³/m³)"),
            pl.max("cloud_cover (%)"),
        )
    def monthly_mins(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            pl.min("precipitation (mm)"),
            pl.min("relative_humidity_2m (%)"),
            pl.min("temperature_2m (°C)"),
            pl.min("soil_moisture_0_to_7cm (m³/m³)"),
            pl.min("cloud_cover (%)"),
        )
    def monthly_stds(self) -> pl.LazyFrame:
        return self.lf.group_by_dynamic(index_column="time", every="1mo").agg(
            pl.std("precipitation (mm)"),
            pl.std("relative_humidity_2m (%)"),
            pl.std("temperature_2m (°C)"),
            pl.std("soil_moisture_0_to_7cm (m³/m³)"),
            pl.std("cloud_cover (%)"),
        )

