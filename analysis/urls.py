from django.urls import path

from . import views

urlpatterns = [
    path("", views.home, name="home"),
    path("analyze/", views.create_analysis, name="create_analysis"),
    path("analysis/<int:pk>/", views.analysis_detail, name="analysis_detail"),
    path("analysis/<int:pk>/ask/", views.ask, name="ask"),
    path("api/analyze/", views.api_analyze, name="api_analyze"),
    path("api/analysis/<int:pk>/ask/", views.api_ask, name="api_ask"),
]
