from datetime import datetime, timedelta, timezone

from airflow.sdk import dag, get_current_context, task


@dag(schedule="0 */6 * * *", start_date=datetime(2026, 1, 1, tzinfo=timezone.utc),
     catchup=False, max_active_runs=1,
     default_args={"retries": 2, "retry_delay": timedelta(seconds=30)})
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model():
        from include.ml.operations import check_scoring
        check_scoring()

    @task
    def run_batch_inference():
        from include.ml.operations import score
        return score(get_current_context()["run_id"])

    @task
    def save_batch_predictions(result):
        from include.ml.operations import save_predictions
        return save_predictions(result, get_current_context()["run_id"])

    @task
    def compute_monitoring_stats(result):
        from include.ml.operations import monitor
        return monitor(result)

    result = run_batch_inference()
    check_inputs_and_model() >> result
    save_batch_predictions(result)
    compute_monitoring_stats(result)


batch_scoring_pipeline()
