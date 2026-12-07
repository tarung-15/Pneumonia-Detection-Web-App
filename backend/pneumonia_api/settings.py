"""Loopback research service configuration."""
import os
import secrets

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY") or secrets.token_urlsafe(48)
DEBUG = False
ALLOWED_HOSTS = ["localhost", "127.0.0.1", "[::1]"]
ROOT_URLCONF = "pneumonia_api.urls"
WSGI_APPLICATION = "pneumonia_api.wsgi.application"
INSTALLED_APPS = ["corsheaders", "rest_framework", "predictor.apps.PredictorConfig"]
MIDDLEWARE = ["django.middleware.security.SecurityMiddleware",
              "corsheaders.middleware.CorsMiddleware",
              "django.middleware.common.CommonMiddleware"]
CORS_ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]
MAX_REQUEST_BYTES = 10 * 1024**2 + 65536
DATA_UPLOAD_MAX_MEMORY_SIZE = MAX_REQUEST_BYTES
FILE_UPLOAD_MAX_MEMORY_SIZE = MAX_REQUEST_BYTES
FILE_UPLOAD_HANDLERS = ["django.core.files.uploadhandler.MemoryFileUploadHandler"]
REST_FRAMEWORK = {"DEFAULT_AUTHENTICATION_CLASSES": [],
                  "UNAUTHENTICATED_USER": None,
                  "DEFAULT_RENDERER_CLASSES": ["rest_framework.renderers.JSONRenderer"],
                  "DEFAULT_THROTTLE_RATES": {"inference": "12/min"}, "NUM_PROXIES": 0}
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "no-referrer"
