from airflow.sdk import dag, task
from datetime import datetime


@dag(start_date=datetime(2026, 4, 1), schedule="@daily")
def my_dag():

    @task
    def training_model(accuracy: int):
        return accuracy
    
    @task.branch
    def choose_best_model(accuracies: list[int]):
        if max(accuracies) > 2:
            return "accurate"
        return "innacurate"


    @task.bash
    def accurate():
        return "echo accurate"
    
    @task.bash
    def innacurate():
        return "echo innacurate"
    
    accuracies = training_model.expand(accuracy=[1, 2, 3])
    choose_best_model(accuracies) >> [accurate(), innacurate()]
    
my_dag()