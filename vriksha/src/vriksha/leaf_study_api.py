"""Serve the local Android tomato leaf study on loopback."""

import argparse
import json
from http import HTTPStatus
from wsgiref.simple_server import make_server

from .dinov3_pilot import DinoV3Pilot
from .leaf_diagnostic import target_crop
from .leaf_proposals import LeafProposals
from .models import decode_image, leaf_candidate
from .photo_api import MAX_UPLOAD, create_app, leaf_suggestions, retake_reason


def create_study_app(predictor, detector, research=None):
    photo_check = create_app(predictor)

    def app(environ, start_response):
        path = environ["PATH_INFO"]
        zoomed = path == "/v1/zoomed-leaf-check"
        crop = environ.get("HTTP_X_CROP")
        tomato_photo = path == "/v1/photo-check" and crop == "tomato"
        if path != "/v1/leaf-proposals" and not zoomed and not tomato_photo:
            return photo_check(environ, start_response)

        def respond(status, body, headers=()):
            result = json.dumps(body).encode("utf-8")
            start_response(f"{status.value} {status.phrase}", [
                ("Content-Type", "application/json"), ("Content-Length", str(len(result))),
                ("Cache-Control", "no-store"), *headers,
            ])
            return [result]

        if environ["REQUEST_METHOD"] != "POST":
            return respond(HTTPStatus.METHOD_NOT_ALLOWED, {"reason": "Use POST."}, [("Allow", "POST")])
        if crop != "tomato":
            return respond(HTTPStatus.BAD_REQUEST, {"reason": "The leaf study is available for tomato."})
        if environ.get("CONTENT_TYPE", "").partition(";")[0] not in {"image/jpeg", "image/png", "image/webp"}:
            return respond(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"reason": "Use a JPEG, PNG, or WebP photo."})
        try:
            size = int(environ.get("CONTENT_LENGTH") or 0)
            if not 0 < size <= MAX_UPLOAD:
                raise ValueError("The photo is too large or empty")
            data = environ["wsgi.input"].read(size)
            if len(data) != size:
                raise ValueError("The upload is incomplete")
            image = decode_image(data)
            selected = image
            box_header = environ.get("HTTP_X_LEAF_BOX")
            if zoomed or (tomato_photo and box_header is not None):
                selected = target_crop(image, json.loads(box_header or "null"), margin=0)
        except (TypeError, ValueError):
            return respond(HTTPStatus.BAD_REQUEST, {"reason": "Check the photo size and leaf selection."})

        if zoomed or tomato_photo:
            # Check the source pixels before the predictor resizes its input.
            issue = retake_reason(selected, check_sharpness=True)
            if issue is None and research is not None:
                leaf = target_crop(image, json.loads(box_header), margin=0.10) if box_header else leaf_candidate(image)
                return respond(HTTPStatus.OK, {
                    "status": "uncertain", "check_mode": "tomato_research",
                    "research_prediction": research(leaf), "model_version": research.version,
                    "condition": None, "policy_version": None,
                })
            if issue is None:
                predictor.probabilities(selected if zoomed else image)
            return respond(HTTPStatus.OK, {
                "status": "retake" if issue else "uncertain",
                "reason": issue or ("The zoomed leaf passed the quality checks." if zoomed else "The photo passed the quality checks."),
                "model_version": predictor.version, "check_mode": "photo_quality_only",
                "condition": None, "policy_version": None,
            })
        return respond(HTTPStatus.OK, {"suggestions": leaf_suggestions(image, detector)})

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--detector", required=True)
    parser.add_argument("--research-head")
    parser.add_argument("--port", type=int, default=8877)
    args = parser.parse_args()
    research = None
    if args.research_head:
        from .tomato_research import TomatoResearch

        research = TomatoResearch(args.research_head)
    app = create_study_app(DinoV3Pilot(args.bundle), LeafProposals(args.detector), research)
    with make_server("127.0.0.1", args.port, app) as server:
        print(f"Tomato leaf study listening on 127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
