from django.apps import AppConfig


class PredictorConfig(AppConfig):
    name = "predictor"

    def ready(self):
        from .ml_service import service
        service.load()
