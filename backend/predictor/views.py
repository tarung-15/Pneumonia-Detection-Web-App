from django.conf import settings
from django.core.exceptions import SuspiciousOperation
from PIL import Image
from rest_framework.parsers import MultiPartParser
from rest_framework.response import Response
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from ml_pipeline.images import MAX_BYTES

from .ml_service import service


class Health(APIView):
    def get(self, request):
        ready = service.model is not None
        return Response({"ready": ready, "model": "DenseNet121",
                         "detail": None if ready else service.message},
                        headers={"Cache-Control": "no-store"})


class Predict(APIView):
    parser_classes = [MultiPartParser]
    throttle_classes = [ScopedRateThrottle]
    throttle_scope = "inference"

    def post(self, request):
        if request.META.get("REMOTE_ADDR") not in {"127.0.0.1", "::1"}:
            return Response({"detail": "Local research endpoint."}, status=403)
        try:
            size = int(request.META.get("CONTENT_LENGTH") or 0)
        except ValueError:
            size = 0
        if size <= 0:
            return Response({"detail": "A valid request length is required."}, status=400)
        if size > settings.MAX_REQUEST_BYTES:
            return Response({"detail": "Upload limit is 10 MiB."}, status=413)
        try:
            files = request.FILES
            if set(request.data) != {"image"} or set(files) != {"image"} or len(files.getlist("image")) != 1:
                return Response({"detail": "Send one image field."}, status=400)
        except SuspiciousOperation:
            return Response({"detail": "Invalid upload."}, status=400)
        image = files["image"]
        if image.size > MAX_BYTES:
            return Response({"detail": "Upload limit is 10 MiB."}, status=413)
        if image.content_type not in {"image/png", "image/jpeg"}:
            return Response({"detail": "Choose a PNG or JPEG image."}, status=415)
        if service.model is None:
            return Response({"detail": service.message}, status=503)
        if not service.lock.acquire(blocking=False):
            return Response({"detail": "Inference is busy. Retry shortly."}, status=503)
        try:
            result = service.predict(image.read(MAX_BYTES + 1))
        except (ValueError, OSError, Image.DecompressionBombError):
            return Response({"detail": "Invalid or unsupported PNG/JPEG image."}, status=400)
        finally:
            service.lock.release()
        return Response(result, headers={"Cache-Control": "no-store"})
