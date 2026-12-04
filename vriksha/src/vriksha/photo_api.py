"""CPU photo-check API for the private Android build."""

import argparse
import hashlib
import json
import os
import re
import time
import warnings
from http import HTTPStatus
from wsgiref.simple_server import make_server

import numpy as np
from PIL import Image

from .catalog import CROPS
from .leaf_diagnostic import target_crop
from .models import Predictor, decode_image, quality_issue

MAX_UPLOAD = 3 * 1024 * 1024
PILOT_TOKEN = re.compile(r"[a-f0-9]{64}")
RESEARCH_ROUTE = "/v1/research/photo-check"
PUBLIC_PHOTO_ROUTE = "/v1/app/photo-check"
PUBLIC_PREDICTION_ROUTE = "/v1/app/classify"
PUBLIC_PREPARE_ROUTE = "/v1/app/prepare"
PUBLIC_CROPS = CROPS.keys() | {"rice", "chilli", "cassava"}


def retake_reason(image, *, check_sharpness=False):
    if min(image.size) < 100:
        return "Move closer so the leaf and its marks fill more of the photo."
    if quality_issue(image):
        return "Take another photo in even light with the marks in focus."
    if check_sharpness:
        gray = image.convert("L")
        # Do not create detail by upscaling a small photo or crop.
        gray.thumbnail((256, 256), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float32)
        laplacian = (
            pixels[:-2, 1:-1] + pixels[2:, 1:-1] + pixels[1:-1, :-2] + pixels[1:-1, 2:]
            - 4 * pixels[1:-1, 1:-1]
        )
        if laplacian.var() < 200:
            return "The leaf looks blurry. Move closer and keep the marks in focus."
    return None


def checked_photo(data, box=None, *, crop=None):
    image = decode_image(data)
    selected = target_crop(image, box, margin=0) if box is not None else image
    return image, retake_reason(selected, check_sharpness=crop == "tomato")


def leaf_suggestions(image, detector):
    return [
        {"box": box, "closeup_reason": retake_reason(target_crop(image, box, margin=0), check_sharpness=True)}
        for box in detector(image)
    ]


def photo_result(predictor, data, crop=None, box=None, release=None):
    """Check the visible region and return an outcome without exposing research scores."""
    if crop is not None and crop not in CROPS:
        raise ValueError("Unsupported crop")
    image, issue = checked_photo(data, box, crop=crop)
    condition = None
    if issue:
        status, reason = "retake", issue
    elif release:
        from .tomato_policy import accepted_condition

        condition = accepted_condition(predictor, image, crop, release)
        if condition:
            status = "identified"
            reason = (
                "The checked leaf shows no visible symptoms of the supported conditions."
                if condition["id"].endswith("___healthy")
                else "The checked leaf shows signs consistent with this condition."
            )
        else:
            status, reason = "uncertain", "This photo could not support a reliable condition suggestion."
    else:
        # Run the saved predictor in its existing view configuration. Field
        # qualification is needed before any predicted condition is returned.
        predictor.probabilities(image)
        status = "uncertain"
        reason = "The photo passed the quality checks. Disease suggestions are off in this pilot."
    return {"status": status, "reason": reason, "model_version": predictor.version, "condition": condition,
            "check_mode": "qualified" if release else "photo_quality_only",
            "policy_version": release["version"] if release else None}


def research_result(research, data, crop, box, view, detector=None):
    from .research import MODEL_ENCODER, OPTIONAL_MODEL_ENCODER

    image = decode_image(data)

    def result(status, reason, ranked=None):
        return {"status": status, "reason": reason, "condition": None, "policy_version": None,
                "check_mode": "research", "model_version": research.version if research else None,
                "photo_view": view, "crop": crop, "research_predictions": ranked or []}

    if not crop:
        return result("crop_required", "Choose the crop before checking the photo.")
    if view not in {"original", "closeup"}:
        raise ValueError("Choose the original or close-up photo")
    if box is not None and view == "closeup":
        raise ValueError("A close-up is checked without an original selection")
    tomato = crop == "tomato"
    selected = target_crop(image, box, margin=0) if tomato and box is not None else image
    issue = retake_reason(selected, check_sharpness=tomato)
    if issue:
        return result("retake", issue)
    optional_available = crop in OPTIONAL_MODEL_ENCODER and research is not None and crop in research.heads
    if crop not in MODEL_ENCODER and not optional_available:
        return result("unsupported", "The photo passed the quality checks. Classification is unavailable for this crop.")
    if tomato and view == "original" and box is None:
        reply = result("selection_required", "Tap the tomato leaf you want to check.")
        if detector is not None:
            try:
                reply["leaf_suggestions"] = leaf_suggestions(image, detector)
            except (OSError, ValueError, RuntimeError):
                return result("unavailable", "Leaf detection is unavailable. Try again or take a close-up.")
        return reply
    if research is None:
        return result("unavailable", "Check that the research models are loaded, then retry.")
    try:
        model_view = target_crop(image, box, margin=.10) if tomato and box is not None else image
        ranked = research.rank(crop, model_view)
    except (OSError, ValueError, RuntimeError):
        return result("unavailable", "The research model could not check this photo. Try again.")
    return result("ranked", "The model can be wrong on unfamiliar conditions.", ranked)


def public_photo_result(data, crop, box, view, detector, *, models=None, manual_preview=False):
    if crop not in PUBLIC_CROPS or view not in {"original", "closeup"}:
        raise ValueError("Choose a crop and photo view")
    if box is not None and view == "closeup":
        raise ValueError("A close-up is checked without an original selection")
    image, issue = checked_photo(data, box, crop=crop)
    reply = {"check_mode": "photo_quality_only", "condition": None, "policy_version": None,
             "crop": crop, "photo_view": view}
    if models is not None:
        from .public_predictions import MIN_SCORE, VERSION, suggest

        reply.update(check_mode="suggestions", suggestion_version=VERSION)
    if issue is not None:
        return {**reply, "status": "retake", "reason": issue}
    if crop == "tomato" and view == "original" and box is None and detector is not None:
        try:
            matches = detector(image) if manual_preview else leaf_suggestions(image, detector)
        except (OSError, ValueError, RuntimeError):
            if manual_preview:
                return {**reply, "status": "selection_required", "reason": "Frame the leaf you want to check."}
            return {**reply, "status": "unavailable",
                    "reason": "Leaf detection is unavailable. Take a close-up or try again."}
        if manual_preview:
            if len(matches) != 1:
                return {**reply, "status": "selection_required", "reason": "Frame the leaf you want to check."}
        else:
            return {**reply, "status": "selection_required", "reason": "Tap the tomato leaf you want to check.",
                    "leaf_suggestions": matches}
    if models is not None:
        if crop not in MIN_SCORE or crop not in models.heads:
            return {**reply, "status": "unsupported",
                    "reason": "The photo passed the quality checks. Classification is unavailable for this crop."}
        try:
            model_view = target_crop(image, box, margin=.10) if box is not None else image
            match = suggest(models, crop, model_view)
        except (OSError, ValueError, RuntimeError):
            return {**reply, "status": "unavailable", "reason": "Try the photo check again."}
        if match is None:
            return {**reply, "status": "uncertain", "reason": "This photo could not support a reliable condition suggestion."}
        return {**reply, "status": "suggested", "suggestion": match, "reason": "A possible match was found."}
    return {**reply, "status": "photo_passed", "reason": "The photo passed the quality checks."}


def create_app(
    predictor, pilot_tokens=None, release=None, *, research=None, research_tokens=None,
    research_detector=None, public_photo_checks=False, public_detector=None, public_models=None,
):
    """Build a WSGI application with the predictor loaded once per worker."""
    def app(environ, start_response):
        def respond(status, body, headers=()):
            content = json.dumps(body).encode("utf-8")
            start_response(
                f"{status.value} {status.phrase}",
                [("Content-Type", "application/json"), ("Content-Length", str(len(content))),
                 ("Cache-Control", "no-store"), *headers],
            )
            return [content]

        path = environ["PATH_INFO"]
        method = environ["REQUEST_METHOD"]
        if path == "/health" and method == "GET":
            health = {"status": "ok", "model_version": predictor.version,
                      "policy_version": release["version"] if release else None,
                      "check_mode": "qualified" if release else "photo_quality_only"}
            if public_models is not None:
                from .public_predictions import MIN_SCORE, VERSION

                health["suggestion_version"] = VERSION
                health["suggestion_crops"] = sorted(MIN_SCORE)
            return respond(HTTPStatus.OK, health)
        if path == PUBLIC_PREPARE_ROUTE and public_models is not None:
            if method != "POST":
                return respond(HTTPStatus.METHOD_NOT_ALLOWED, {"reason": "Use POST."}, [("Allow", "POST")])
            crop = environ.get("HTTP_X_CROP")
            if crop not in public_models.heads or environ.get("CONTENT_LENGTH") not in (None, "", "0"):
                return respond(HTTPStatus.BAD_REQUEST, {"reason": "Choose one supported crop without a photo."})
            try:
                public_models.prepare(crop)
            except (OSError, ValueError, RuntimeError):
                return respond(HTTPStatus.SERVICE_UNAVAILABLE, {"reason": "Crop preparation did not finish."})
            return respond(HTTPStatus.OK, {"status": "ready"})
        is_research = path == RESEARCH_ROUTE and research_tokens is not None
        is_prediction = path == PUBLIC_PREDICTION_ROUTE and public_models is not None
        is_public = (path == PUBLIC_PHOTO_ROUTE and public_photo_checks) or is_prediction
        if path != "/v1/photo-check" and not (is_research or is_public):
            return respond(HTTPStatus.NOT_FOUND, {"reason": "Route not found."})
        if method != "POST":
            return respond(HTTPStatus.METHOD_NOT_ALLOWED, {"reason": "Use POST."}, [("Allow", "POST")])
        tokens = None if is_public else research_tokens if is_research else pilot_tokens
        if tokens is not None:
            scheme, _, token = environ.get("HTTP_AUTHORIZATION", "").partition(" ")
            expires_at = 0
            if scheme.lower() == "bearer" and PILOT_TOKEN.fullmatch(token):
                digest = hashlib.sha256(token.encode("ascii")).hexdigest()
                expires_at = tokens.get(digest, 0)
            if expires_at <= time.time():
                return respond(HTTPStatus.UNAUTHORIZED, {"reason": "Enter a valid pilot access code."},
                               [("WWW-Authenticate", 'Bearer realm="Vriksha pilot"')])
        if environ.get("CONTENT_TYPE", "").partition(";")[0] not in {"image/jpeg", "image/png", "image/webp"}:
            return respond(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"reason": "Use a JPEG, PNG, or WebP photograph."})
        try:
            size = int(environ.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= MAX_UPLOAD:
                return respond(HTTPStatus.BAD_REQUEST, {"reason": "Use a photograph no larger than 3 MiB."})
            selected = environ.get("HTTP_X_LEAF_BOX")
            box = json.loads(selected) if selected is not None else None
            if selected is not None and not isinstance(box, list):
                raise ValueError("Use four normalized box coordinates")
            data = environ["wsgi.input"].read(size)
            if len(data) != size:
                raise ValueError("The photograph upload was incomplete.")
            crop = environ.get("HTTP_X_CROP")
            if is_public:
                result = public_photo_result(data, crop, box, environ.get("HTTP_X_PHOTO_VIEW"), public_detector,
                                             models=public_models if is_prediction else None,
                                             manual_preview=path in {PUBLIC_PHOTO_ROUTE, PUBLIC_PREDICTION_ROUTE} and
                                             environ.get("HTTP_X_LEAF_FRAMING") == "manual")
            elif is_research:
                result = research_result(research, data, crop, box, environ.get("HTTP_X_PHOTO_VIEW"), research_detector)
            else:
                result = photo_result(predictor, data, crop, box, release)
        except (ValueError, TypeError):
            return respond(HTTPStatus.BAD_REQUEST, {"reason": "Check the photo and leaf selection, then try again."})
        return respond(HTTPStatus.OK, result)
    return app


def load_token_digests(variable):
    digests = json.loads(os.environ[variable])
    if not isinstance(digests, dict) or any(
        not PILOT_TOKEN.fullmatch(digest) or type(expiry) is not int or expiry <= 0
        for digest, expiry in digests.items()
    ):
        raise ValueError("Invalid pilot access configuration")
    return digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--model", choices=("teacher", "dinov3-small"), default="teacher")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--server", choices=("development", "waitress"), default="development")
    parser.add_argument("--http-threads", type=int, default=1)
    parser.add_argument("--pilot-auth", action="store_true")
    parser.add_argument("--qualification-report")
    parser.add_argument("--qualification-sha256")
    parser.add_argument("--research-manifest")
    parser.add_argument("--research-sha256", default=os.environ.get("VRIKSHA_RESEARCH_SHA256"))
    parser.add_argument("--research-detector")
    parser.add_argument("--public-detector")
    parser.add_argument("--public-models")
    args = parser.parse_args()
    if args.http_threads < 1:
        parser.error("--http-threads must be positive")
    if args.server == "development" and args.host != "127.0.0.1":
        parser.error("The development server only listens on loopback. Use --server waitress.")
    pilot_tokens = None
    if args.pilot_auth:
        try:
            pilot_tokens = load_token_digests("VRIKSHA_PILOT_TOKEN_DIGESTS")
        except (KeyError, ValueError):
            parser.error("Set VRIKSHA_PILOT_TOKEN_DIGESTS to an object mapping SHA-256 digests to Unix expiry times.")
    public_photo_checks = os.environ.get("VRIKSHA_PUBLIC_PHOTO_CHECKS") == "1"
    public_predictions = public_photo_checks and os.environ.get("VRIKSHA_PUBLIC_PREDICTIONS") == "1"
    if args.model == "dinov3-small":
        from .dinov3_pilot import DeferredDinoV3Pilot, DinoV3Pilot

        if public_predictions and not (args.qualification_report or args.qualification_sha256):
            predictor = DeferredDinoV3Pilot(args.bundle)
        else:
            predictor = DinoV3Pilot(args.bundle)
    else:
        predictor = Predictor(args.bundle)
    release = None
    if args.qualification_report or args.qualification_sha256:
        from .tomato_policy import load_release

        try:
            if args.model != "dinov3-small" or not (args.qualification_report and args.qualification_sha256):
                raise ValueError("A DINOv3 model, report, and pinned digest are required")
            release = load_release(args.qualification_report, args.qualification_sha256, predictor)
        except (OSError, KeyError, TypeError, ValueError):
            warnings.warn("Qualification integrity check failed. Serving photo checks only.", stacklevel=2)
    research = research_tokens = None
    if args.research_manifest or args.research_sha256:
        from .research import ResearchModels

        try:
            research_tokens = load_token_digests("VRIKSHA_RESEARCH_TOKEN_DIGESTS")
        except (KeyError, ValueError):
            parser.error("Set VRIKSHA_RESEARCH_TOKEN_DIGESTS to an object mapping SHA-256 digests to Unix expiry times.")
        if pilot_tokens is not None and pilot_tokens.keys() & research_tokens.keys():
            parser.error("Use separate pilot and research access codes.")
        try:
            if not (args.research_manifest and args.research_sha256):
                raise ValueError("The research manifest and its pinned hash are required")
            research = ResearchModels(args.research_manifest, args.research_sha256)
        except (OSError, KeyError, TypeError, ValueError):
            warnings.warn("Research model integrity check failed. No research predictions will be returned.", stacklevel=2)
    research_detector = None
    if args.research_detector:
        if research_tokens is None:
            parser.error("--research-detector requires authenticated research checks")
        from .leaf_proposals import LeafProposals

        research_detector = LeafProposals(args.research_detector)
    public_detector = None
    if public_photo_checks and args.public_detector:
        from .leaf_proposals import LeafProposals

        public_detector = LeafProposals(args.public_detector)
    public_models = None
    if public_predictions:
        from .public_predictions import BUNDLE_SHA256
        from .research import ResearchModels

        if not (public_detector and args.public_models):
            parser.error("Public suggestions require the leaf detector and pinned model bundle")
        # The immutable Lambda image checks encoder weight hashes during its build.
        public_models = ResearchModels(args.public_models, BUNDLE_SHA256, verify_encoder_weights=False)
    app = create_app(
        predictor, pilot_tokens, release, research=research, research_tokens=research_tokens,
        research_detector=research_detector, public_photo_checks=public_photo_checks, public_detector=public_detector,
        public_models=public_models,
    )
    if args.server == "waitress":
        from waitress import serve

        serve(
            app, host=args.host, port=args.port, threads=args.http_threads,
            max_request_body_size=MAX_UPLOAD, max_request_header_size=16 * 1024,
            channel_timeout=30,
        )
        return
    with make_server(args.host, args.port, app) as server:
        print(f"Listening on {server.server_address[0]}:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
