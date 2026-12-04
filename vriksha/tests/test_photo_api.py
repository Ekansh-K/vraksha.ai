import hashlib
import io
import json
from types import SimpleNamespace
from wsgiref.util import setup_testing_defaults

from PIL import Image, ImageFilter
import numpy as np
import pytest

from vriksha.photo_api import PUBLIC_PHOTO_ROUTE, PUBLIC_PREDICTION_ROUTE, PUBLIC_PREPARE_ROUTE, RESEARCH_ROUTE, create_app
from vriksha.catalog import CATALOG
from vriksha.leaf_study_api import create_study_app
from vriksha.tomato_policy import RECIPE, implementation_hashes, load_release


def request(app, data, box=None, crop=None, authorization=None, path="/v1/photo-check", view=None, manual=False):
    environ = {}
    setup_testing_defaults(environ)
    environ.update(
        PATH_INFO=path, REQUEST_METHOD="POST", CONTENT_TYPE="image/jpeg",
        CONTENT_LENGTH=str(len(data)), **{"wsgi.input": io.BytesIO(data)},
    )
    if box is not None:
        environ["HTTP_X_LEAF_BOX"] = json.dumps(box)
    if crop is not None:
        environ["HTTP_X_CROP"] = crop
    if authorization is not None:
        environ["HTTP_AUTHORIZATION"] = authorization
    if view is not None:
        environ["HTTP_X_PHOTO_VIEW"] = view
    if manual:
        environ["HTTP_X_LEAF_FRAMING"] = "manual"
    statuses = []
    body = app(environ, lambda status, _: statuses.append(status))
    return statuses[0], json.loads(b"".join(body))


def test_research_route_checks_codes_and_only_ranks_the_selected_crop(monkeypatch):
    monkeypatch.setattr("vriksha.photo_api.time.time", lambda: 100)
    current, expired, pilot = ("Bearer " + letter * 64 for letter in "abc")

    def digest(code):
        return hashlib.sha256(code.split()[1].encode()).hexdigest()

    calls = []

    def rank(crop, image):
        calls.append((crop, image.size))
        return [{"id": crop, "crop": crop, "name": "Test label"}]

    image = Image.new("RGB", (400, 300), "black")
    image.paste("white", (0, 0, 200, 300))
    original = io.BytesIO()
    image.save(original, "JPEG")
    blurred = io.BytesIO()
    image.filter(ImageFilter.GaussianBlur(8)).save(blurred, "JPEG")
    predictor = SimpleNamespace(version="test", probabilities=lambda _: [1.0])
    research = SimpleNamespace(version="research-test", rank=rank, heads={})
    codes = {digest(current): 101, digest(expired): 100}
    detections = []
    clear_leaf = [.25, 0, .75, 1]
    small_leaf = [.1, .2, .2, .35]

    def detect(image):
        detections.append(image.size)
        return [clear_leaf, small_leaf]

    app = create_app(
        predictor, {digest(pilot): 101}, research=research,
        research_tokens=codes, research_detector=detect,
    )

    def study(crop=None, box=None, auth=current, data=original.getvalue(), view="original", app=app):
        return request(app, data, box, crop, auth, RESEARCH_ROUTE, view)

    for auth in (None, expired, pilot):
        assert study("tomato", auth=auth)[0] == "401 Unauthorized"
    assert detections == []
    assert study()[1]["status"] == "crop_required"
    preview = study("tomato")[1]
    assert preview["status"] == "selection_required"
    assert preview["leaf_suggestions"][0] == {"box": clear_leaf, "closeup_reason": None}
    assert preview["leaf_suggestions"][1]["box"] == small_leaf
    assert "Move closer" in preview["leaf_suggestions"][1]["closeup_reason"]
    assert preview["research_predictions"] == [] and calls == []
    assert study("tomato", data=blurred.getvalue())[1]["status"] == "retake"
    assert study("tomato", data=blurred.getvalue(), view="closeup")[1]["status"] == "retake"
    assert study("chilli")[1]["status"] == "unsupported"
    assert study("pepper")[1]["status"] == "unsupported"
    assert study("tomato", [.25, 0, .75, 1], view="closeup")[0] == "400 Bad Request"
    for crop in ("tomato", "potato", "maize", "rice"):
        status, body = study(crop, [.25, 0, .75, 1])
        assert status == "200 OK" and body["status"] == "ranked"
        assert body["condition"] is body["policy_version"] is None
        assert body["model_version"] == "research-test"
        assert body["research_predictions"][0]["crop"] == crop
    assert calls == [("tomato", (240, 300)), *[(crop, (400, 300)) for crop in ("potato", "maize", "rice")]]
    assert study("tomato", view="closeup")[1]["status"] == "ranked"
    research.heads["pepper"] = object()
    status, pepper = study("pepper")
    assert status == "200 OK" and pepper["status"] == "ranked"
    assert pepper["condition"] is None and pepper["research_predictions"][0]["crop"] == "pepper"
    assert study("chilli")[1]["status"] == "unsupported"
    assert study("cassava")[1]["status"] == "unsupported"
    no_model = create_app(predictor, research_tokens=codes)
    assert study("rice", app=no_model)[1]["status"] == "unavailable"
    assert study("rice", app=create_app(predictor))[0] == "404 Not Found"
    normal = request(app, original.getvalue(), crop="tomato", authorization=pilot)[1]
    assert normal["condition"] is None and "research_predictions" not in normal
    assert "leaf_suggestions" not in normal and detections == [(400, 300)]


def test_public_suggestions_withhold_the_top_label_without_promoting_an_alternative():
    image = Image.new("RGB", (400, 300), "black")
    image.paste("white", (0, 0, 200, 300))
    output = io.BytesIO()
    image.save(output, "JPEG")
    data = output.getvalue()
    labels = ["Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___healthy"]
    scores = np.array([.65, .30, .05])
    calls = []

    def score(crop, region):
        calls.append((crop, region.size))
        return scores

    models = SimpleNamespace(
        heads={"tomato": SimpleNamespace(labels=labels)}, scores=score,
        match=lambda crop, label: {"id": label, "crop": crop, "name": "Bacterial spot"},
    )
    predictor = SimpleNamespace(version="test")
    box = [.25, 0, .75, 1]
    app = create_app(predictor, {}, public_photo_checks=True,
                     public_detector=lambda _: [box], public_models=models)

    def check(crop="tomato", view="original", selected=None, path=PUBLIC_PREDICTION_ROUTE, handler=app):
        return request(handler, data, selected, crop, path=path, view=view)

    assert check(handler=create_app(predictor))[0] == "404 Not Found"
    assert check(path=RESEARCH_ROUTE)[0] == "404 Not Found"
    assert check(path="/v1/photo-check")[0] == "401 Unauthorized"
    assert check(path=PUBLIC_PHOTO_ROUTE, selected=box)[1]["status"] == "photo_passed"
    def preview(handler, photo=data):
        return request(handler, photo, crop="tomato", path=PUBLIC_PHOTO_ROUTE, view="original", manual=True)[1]

    assert preview(app)["status"] == "photo_passed"
    multiple = create_app(predictor, {}, public_photo_checks=True,
                          public_detector=lambda _: [box, box], public_models=models)
    result = preview(multiple)
    assert result["status"] == "selection_required" and "leaf_suggestions" not in result
    blurry = io.BytesIO()
    image.filter(ImageFilter.GaussianBlur(12)).save(blurry, "JPEG")
    assert preview(multiple, blurry.getvalue())["status"] == "retake"
    assert check()[1]["status"] == "selection_required"
    assert check("chilli")[1]["status"] == "unsupported"
    assert not calls

    result = check(selected=box)[1]
    assert result["status"] == "suggested" and result["condition"] is None
    assert result["suggestion"]["id"] == labels[0]
    assert calls == [("tomato", (240, 300))]
    single = request(app, data, crop="tomato", path=PUBLIC_PREDICTION_ROUTE, view="original", manual=True)[1]
    assert single["suggestion"]["id"] == labels[0]
    assert calls[-1] == ("tomato", (400, 300))
    assert request(multiple, data, crop="tomato", path=PUBLIC_PREDICTION_ROUTE,
                   view="original", manual=True)[1]["status"] == "selection_required"
    for values in ([.40, .55, .05], [.45, .30, .25]):
        scores[:] = values
        result = check(view="closeup")[1]
        assert result["status"] == "uncertain" and "suggestion" not in result


def test_public_preparation_loads_only_the_selected_supported_crop_without_a_photo():
    prepared = []
    predictor = SimpleNamespace(version="test")
    models = SimpleNamespace(heads={"tomato": object()}, prepare=prepared.append)
    app = create_app(predictor, {}, public_photo_checks=True, public_models=models)

    assert request(app, b"image", crop="tomato", path=PUBLIC_PREPARE_ROUTE)[0] == "400 Bad Request"
    assert request(app, b"", crop="unknown", path=PUBLIC_PREPARE_ROUTE)[0] == "400 Bad Request"
    assert not prepared
    assert request(app, b"", crop="tomato", path=PUBLIC_PREPARE_ROUTE) == ("200 OK", {"status": "ready"})
    assert prepared == ["tomato"]
    assert request(create_app(predictor, {}), b"", crop="tomato", path=PUBLIC_PREPARE_ROUTE)[0] == "404 Not Found"


def test_public_photo_checks_keep_pilot_and_research_private():
    def unexpected(*_):
        pytest.fail("Public photo checks must not run disease inference")

    image = Image.new("RGB", (400, 300), "black")
    image.paste("white", (0, 0, 200, 300))
    output = io.BytesIO()
    image.save(output, "JPEG")
    data = output.getvalue()
    soft = io.BytesIO()
    image.filter(ImageFilter.GaussianBlur(8)).save(soft, "JPEG")
    predictor = SimpleNamespace(version="test", probabilities=unexpected)
    research = SimpleNamespace(version="test", rank=unexpected)
    box = [.25, 0, .75, 1]
    app = create_app(
        predictor, {}, research=research, research_tokens={},
        public_photo_checks=True, public_detector=lambda _: [box],
    )

    def check(crop, *, path=PUBLIC_PHOTO_ROUTE, photo=data, view="original", selected=None):
        return request(app, photo, selected, crop, path=path, view=view)

    assert request(create_app(predictor), data, crop="tomato", path=PUBLIC_PHOTO_ROUTE)[0] == "404 Not Found"
    assert check("tomato", path="/v1/photo-check")[0] == "401 Unauthorized"
    assert check("tomato", path=RESEARCH_ROUTE)[0] == "401 Unauthorized"
    status, leaf_choices = check("tomato")
    assert status == "200 OK" and leaf_choices["status"] == "selection_required"
    assert leaf_choices["leaf_suggestions"] == [{"box": box, "closeup_reason": None}]
    status, selected = check("tomato", selected=box)
    assert status == "200 OK" and selected["status"] == "photo_passed"
    assert check("tomato", photo=soft.getvalue())[1]["status"] == "retake"
    assert check("tomato", view="closeup", selected=box)[0] == "400 Bad Request"
    assert check("unknown")[0] == "400 Bad Request"
    for crop in ("tomato", "potato", "maize", "pepper", "rice", "chilli", "cassava"):
        status, result = check(crop, view="closeup")
        assert status == "200 OK" and result["status"] == "photo_passed"
        assert result["check_mode"] == "photo_quality_only" and result["condition"] is None
        assert result["policy_version"] is None and "research_predictions" not in result


def test_leaf_study_proposals_are_tomato_only_and_flag_small_targets():
    path = "/v1/leaf-proposals"
    predictor = SimpleNamespace(version="test")
    calls = []
    box = [.1, .2, .2, .35]
    app = create_study_app(predictor, lambda decoded: calls.append(decoded.size) or [box])
    image = Image.new("RGB", (300, 200), "grey")
    exif = image.getexif()
    exif[274] = 6
    output = io.BytesIO()
    image.save(output, format="JPEG", exif=exif)
    data = output.getvalue()

    assert request(create_app(predictor), data, crop="tomato", path=path)[0] == "404 Not Found"
    assert request(app, data, crop="potato", path=path)[0] == "400 Bad Request"
    assert request(app, b"invalid image", crop="tomato", path=path)[0] == "400 Bad Request"
    status, body = request(app, data, crop="tomato", path=path)
    assert status == "200 OK"
    assert body == {"suggestions": [{"box": box, "closeup_reason": "Move closer so the leaf and its marks fill more of the photo."}]}
    assert calls == [(200, 300)]


def test_leaf_study_checks_native_crop_then_passes_crop_to_predictor():
    path = "/v1/zoomed-leaf-check"
    calls = []
    predictor = SimpleNamespace(version="test", probabilities=lambda image: calls.append(image.size))
    app = create_study_app(predictor, lambda _: pytest.fail("Zoom checks do not need a detector"))
    image = Image.new("RGB", (400, 300), "black")
    image.paste("white", (0, 0, 200, 300))
    output = io.BytesIO()
    image.save(output, format="JPEG")
    data = output.getvalue()

    assert request(create_app(predictor), data, crop="tomato", path=path)[0] == "404 Not Found"
    assert request(app, data, crop="tomato", path=path)[0] == "400 Bad Request"
    assert request(app, data, [.2, 0, 1.1, 1], "tomato", path=path)[0] == "400 Bad Request"
    assert request(app, data, [.2, .2, .25, .25], "tomato", path=path)[1]["status"] == "retake"
    assert calls == []
    status, result = request(app, data, [.25, 0, .75, 1], "tomato", path=path)
    assert status == "200 OK"
    assert result["status"] == "uncertain" and result["condition"] is None
    assert calls == [(200, 300)]

    blur = io.BytesIO()
    image.filter(ImageFilter.GaussianBlur(8)).save(blur, format="JPEG")
    for route, box in (("/v1/photo-check", None), (path, [.25, 0, .75, 1])):
        status, result = request(app, blur.getvalue(), box, "tomato", path=route)
        assert status == "200 OK" and result["status"] == "retake"
        assert "blurry" in result["reason"] and result["condition"] is None
    assert calls == [(200, 300)]


def test_local_research_prediction_does_not_become_a_qualified_condition():
    class Research:
        version = "study-test"

        def __call__(self, image):
            assert image.size == (240, 300)
            return {"id": "Tomato___Bacterial_spot", "name": "Bacterial spot"}

    predictor = SimpleNamespace(version="test", probabilities=lambda _: pytest.fail("Unexpected pilot inference"))
    app = create_study_app(predictor, None, Research())
    image = Image.new("RGB", (400, 300), "black")
    image.paste("white", (0, 0, 200, 300))
    output = io.BytesIO()
    image.save(output, format="JPEG")
    zone = [.25, 0, .75, 1]
    path = "/v1/zoomed-leaf-check"

    status, result = request(app, output.getvalue(), zone, "tomato", path=path)
    assert status == "200 OK"
    assert result["check_mode"] == "tomato_research" and result["status"] == "uncertain"
    assert result["condition"] is None and result["policy_version"] is None
    assert result["research_prediction"]["id"] == "Tomato___Bacterial_spot"
    assert result["model_version"] == "study-test"
    _, retake = request(app, output.getvalue(), [.2, .2, .25, .25], "tomato", path=path)
    assert retake["status"] == "retake" and "research_prediction" not in retake
    assert request(app, output.getvalue(), zone, "potato", path=path)[0] == "400 Bad Request"


def test_quality_gate_checks_the_selection_and_keeps_class_scores_private():
    calls = []
    app = create_app(SimpleNamespace(version="test", probabilities=lambda image: calls.append(image.size) or [1.0]))
    image = Image.new("RGB", (400, 300), "black")
    image.paste("white", (0, 0, 200, 300))
    output = io.BytesIO()
    image.save(output, format="JPEG")
    data = output.getvalue()

    status, result = request(app, data, crop="tomato")
    assert status == "200 OK"
    assert result["status"] == "uncertain"
    assert result["condition"] is None
    assert result["check_mode"] == "photo_quality_only"
    assert "research_top3" not in result
    assert calls == [(400, 300)]

    blur = io.BytesIO()
    image.filter(ImageFilter.GaussianBlur(8)).save(blur, format="JPEG")
    for box in (None, [.25, 0, .75, 1]):
        status, result = request(app, blur.getvalue(), box, "tomato")
        assert status == "200 OK"
        assert result["status"] == "retake" and "blurry" in result["reason"]
        assert result["condition"] is None
    assert calls == [(400, 300)]

    for box in ([.55, 0, .95, 1], [.2, .2, .25, .25]):
        status, result = request(app, data, box)
        assert status == "200 OK"
        assert result["status"] == "retake"
    assert calls == [(400, 300)]

    assert request(app, data, [0, 0, 1.1, 1])[0] == "400 Bad Request"
    assert request(app, data, crop="unsupported")[0] == "400 Bad Request"
    assert request(app, b"invalid image")[0] == "400 Bad Request"


def test_pilot_access_checks_tokens_before_processing_photos(monkeypatch):
    monkeypatch.setattr("vriksha.photo_api.time.time", lambda: 100)
    valid_token = "a" * 64
    expired_token = "b" * 64
    tokens = {
        hashlib.sha256(valid_token.encode()).hexdigest(): 101,
        hashlib.sha256(expired_token.encode()).hexdigest(): 100,
    }
    app = create_app(SimpleNamespace(version="test"), tokens)

    for authorization in (None, "Basic a", "Bearer " + "c" * 64, "Bearer " + expired_token):
        assert request(app, b"invalid image", authorization=authorization)[0] == "401 Unauthorized"
    assert request(app, b"invalid image", authorization="Bearer " + valid_token)[0] == "400 Bad Request"


def test_tomato_release_checks_digest_hint_and_joint_prediction(tmp_path):
    labels = sorted(CATALOG)
    scores = np.zeros(len(labels))
    predicted = labels.index("Tomato___Bacterial_spot")
    scores[predicted] = 20
    predictor = SimpleNamespace(version="test", bundle_sha256="abc", labels=labels, logits=lambda _: scores)
    report = tmp_path / "qualification.json"
    report.write_text(json.dumps({"tomato_release": {
        "recipe": RECIPE, "qualified": True, "bundle_sha256": "abc", "labels": labels,
        "implementation_sha256": implementation_hashes(), "review_reference": "test fixture",
        "temperature": 1., "threshold": .9,
    }}))
    release = load_release(report, hashlib.sha256(report.read_bytes()).hexdigest(), predictor)
    with pytest.raises(ValueError, match="deployment digest"):
        load_release(report, "different", predictor)

    image = Image.new("RGB", (400, 300), "black")
    image.paste("white", (0, 0, 200, 300))
    output = io.BytesIO()
    image.save(output, format="JPEG")
    data = output.getvalue()
    app = create_app(predictor, release=release)
    _, accepted = request(app, data, crop="tomato")
    assert accepted["condition"]["id"] == labels[predicted]
    assert accepted["status"] == "identified"
    assert request(app, data)[1]["status"] == "uncertain"
    assert request(app, data, crop="potato")[1]["condition"] is None
    scores[labels.index("Potato___Early_blight")] = 21
    assert request(app, data, crop="tomato")[1]["condition"] is None
