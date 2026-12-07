from django.urls import path

from .views import Health, Predict

urlpatterns = [path("health/", Health.as_view()), path("predict/", Predict.as_view())]
