"""Dagster data pipeline for Galaxy Zoo data ingestion and processing."""

import dagster as dg

from galaxygan.pipelines.assets import (
    galaxy_zoo_catalog,
    download_galaxy_images,
    preprocessed_dataset,
    dataset_statistics,
)
from galaxygan.pipelines.resources import DataPipelineResources


# Define asset groups
galaxy_data_assets = dg.load_assets_from_modules(
    [__import__("galaxygan.pipelines.assets", fromlist=["assets"])],
    group_name="galaxy_data",
)

# Define jobs
process_galaxy_data_job = dg.define_asset_job(
    name="process_galaxy_data",
    selection=[
        "galaxy_zoo_catalog",
        "download_galaxy_images",
        "preprocessed_dataset",
        "dataset_statistics",
    ],
    description="Full data pipeline: catalog → download → preprocess → stats",
)

# Define schedules
daily_data_refresh = dg.ScheduleDefinition(
    job=process_galaxy_data_job,
    cron_schedule="0 2 * * *",  # 2 AM daily
    description="Daily refresh of galaxy data",
)


# Dagster definitions
defs = dg.Definitions(
    assets=[
        galaxy_zoo_catalog,
        download_galaxy_images,
        preprocessed_dataset,
        dataset_statistics,
    ],
    jobs=[process_galaxy_data_job],
    schedules=[daily_data_refresh],
    resources={
        "config": DataPipelineResources(),
    },
)
