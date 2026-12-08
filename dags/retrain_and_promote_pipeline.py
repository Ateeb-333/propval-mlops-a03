import logging
from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, get_current_context, task
from airflow.task.trigger_rule import TriggerRule


@dag(schedule="@daily", start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
     catchup=False, max_active_runs=1,
     default_args={"retries": 2, "retry_delay": timedelta(seconds=30)})
def retrain_and_promote_pipeline():
    @task
    def validate_training_data():
        from include.ml.operations import ingest
        return ingest(get_current_context()["run_id"])

    @task
    def train_random_forest(training):
        from include.ml.operations import candidate
        return candidate(training, "random_forest")

    @task
    def train_hist_gradient_boosting(training):
        from include.ml.operations import candidate
        return candidate(training, "hist_gb")

    @task.branch
    def choose_champion(forest, boosting):
        from include.ml.operations import METADATA, promotion_decision, read_json
        _, approved, reason = promotion_decision([forest, boosting], read_json(METADATA))
        logging.info("%s", reason)
        return "promote_challenger" if approved else "keep_current_champion"

    @task
    def promote_challenger(forest, boosting):
        from include.ml.operations import promote
        return promote([forest, boosting])

    @task
    def keep_current_champion():
        from include.ml.operations import METADATA, read_json
        logging.info("Keeping champion v%s; floor 0.78 and delta 0.005 required",
                     read_json(METADATA)["model_version"])

    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary():
        from include.ml.operations import METADATA, read_json
        logging.info("Active champion: %s", read_json(METADATA))

    training = validate_training_data()
    forest = train_random_forest(training)
    boosting = train_hist_gradient_boosting(training)
    decision = choose_champion(forest, boosting)
    paths = [promote_challenger(forest, boosting), keep_current_champion()]
    decision >> paths >> log_pipeline_summary()


retrain_and_promote_pipeline()
