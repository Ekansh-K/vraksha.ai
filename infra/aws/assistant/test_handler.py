import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from threading import Lock
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
import wave

import handler


TEST_CODE = "a" * 64
DIGEST = hashlib.sha256(TEST_CODE.encode()).hexdigest()
SARVAM_REQUEST = handler.sarvam_request


def wav(frames=8000, channel_count=1):
    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams((channel_count, 2, 16000, 0, "NONE", "not compressed"))
        writer.writeframes(bytes(frames * 2 * channel_count))
    return output.getvalue()


def request(route, data, code=TEST_CODE, language="en-IN"):
    if isinstance(data, bytes):
        body, content, encoded = base64.b64encode(data).decode(), "audio/wav", True
    else:
        body, content, encoded = json.dumps(data), "application/json", False
    return {
        "rawPath": "/v1/assistant/" + route,
        "requestContext": {"http": {"method": "POST"}},
        "headers": {
            "Content-Type": content, "Authorization": f"Bearer {code}",
            "X-Vriksha-Language": language,
        },
        "body": body,
        "isBase64Encoded": encoded,
    }


class ConditionalCheckFailedException(Exception):
    pass


class AtomicTable:
    meta = SimpleNamespace(client=SimpleNamespace(exceptions=SimpleNamespace(
        ConditionalCheckFailedException=ConditionalCheckFailedException,
    )))

    def __init__(self):
        self.counts = {}
        self.lock = Lock()

    def update_item(self, **kwargs):
        if kwargs["ConditionExpression"] != "attribute_not_exists(#count) OR #count < :limit":
            raise AssertionError("The reservation must be conditional")
        field = kwargs["ExpressionAttributeNames"]["#count"]
        key = (kwargs["Key"]["tester"], field)
        values = kwargs["ExpressionAttributeValues"]
        with self.lock:
            count = self.counts.get(key, 0)
            if count >= values[":limit"]:
                raise ConditionalCheckFailedException()
            self.counts[key] = count + values[":one"]
            return {"Attributes": {field: self.counts[key]}}


class AssistantTests(unittest.TestCase):
    def setUp(self):
        self.table = AtomicTable()
        self.enterContext(patch.object(handler, "usage_table", return_value=self.table))
        self.enterContext(patch.dict(os.environ, {"ASSISTANT_ENABLED": "true"}))
        self.codes = {DIGEST: {"id": "tester-1", "expires": time.time() + 600}}
        self.enterContext(patch.object(handler, "tester_codes", return_value=self.codes))
        self.provider = self.enterContext(patch.object(handler, "sarvam_request"))

    def test_chat_in_all_five_languages_preserves_uncertain_result(self):
        self.provider.return_value = {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": '{"reply":"Try a clearer photo.","action":"crop_check"}'},
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2},
        }
        for language in handler.LANGUAGES:
            with self.subTest(language=language):
                response = handler.lambda_handler(request("chat", {
                    "language": language, "question": "What next?",
                    "result": {"crop": "tomato", "status": "uncertain", "condition": "misleading label"},
                }), None)
                self.assertEqual(response["statusCode"], 200)
                self.assertEqual(json.loads(response["body"])["action"], "crop_check")
                path, payload = self.provider.call_args.args
                self.assertEqual(path, "/v1/chat/completions")
                self.assertEqual(payload["model"], "sarvam-105b-conversations")
                self.assertIn(handler.LANGUAGES[language], payload["messages"][0]["content"])
                context = json.loads(payload["messages"][-1]["content"])["app_result"]
                self.assertEqual(context, {"crop": "tomato", "status": "uncertain"})

    def test_navigation_marker_is_hidden_from_reply(self):
        for marker in ('{action: crop_check}', '{"action":"crop_check"}', '{action: crop_check} {crop: tomato}'):
            with self.subTest(marker=marker):
                self.provider.return_value = {"choices": [{
                    "finish_reason": "stop", "message": {"content": json.dumps({
                        "reply": "Choose one leaf. " + marker, "action": "crop_check",
                    })},
                }]}
                response = handler.lambda_handler(request("chat", {
                    "language": "en-IN", "question": "How do I check a leaf?",
                }), None)
                self.assertEqual(response["statusCode"], 200)
                self.assertEqual(json.loads(response["body"]), {
                    "reply": "Choose one leaf.", "action": "crop_check",
                })

    def test_malformed_provider_chat_is_rejected(self):
        self.provider.return_value = {"choices": [{
            "finish_reason": "stop", "message": {"content": '{"reply":"Hi","action":"delete"}'},
        }]}
        response = handler.lambda_handler(request("chat", {"language": "en-IN", "question": "Hi"}), None)
        self.assertEqual(response["statusCode"], 502)

    def test_malformed_reply_recovers_once_and_reserves_both_calls(self):
        self.provider.side_effect = [
            {"choices": [{"finish_reason": "length", "message": {"content": '{"reply":"unfinished'}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content":
                '{"reply":"Take one clear leaf photo.","action":"crop_check","crop":"tomato"}'}}]},
        ]
        response = handler.lambda_handler(request("chat", {"language": "te-IN", "question": "Check my tomato"}), None)
        self.assertEqual(response["statusCode"], 200)
        self.assertEqual(json.loads(response["body"])["crop"], "tomato")
        self.assertEqual(self.provider.call_count, 2)
        self.assertEqual(self.table.counts[("tester-1", "chat")], 2)
        self.assertLessEqual(self.provider.call_args.kwargs["timeout"], 20)

    def test_reply_retry_obeys_quota(self):
        self.table.counts[("tester-1", "chat")] = handler.LIMITS["chat"] - 1
        self.provider.return_value = {"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}
        response = handler.lambda_handler(request("chat", {"language": "en-IN", "question": "Help"}), None)
        self.assertEqual(response["statusCode"], 429)
        self.assertEqual(self.provider.call_count, 1)

    def test_reply_retry_stops_before_lambda_deadline(self):
        self.provider.return_value = {"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}
        with self.assertRaises(handler.ApiError):
            handler.chat({}, {}, tester="tester-1", deadline=time.monotonic() + 4)
        self.assertEqual(self.provider.call_count, 1)

    def test_spoken_crop_check_routes_to_its_photo_page(self):
        self.provider.return_value = {"choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps({
                "reply": "Please upload a clear tomato leaf photo.",
                "action": "crop_check", "crop": "tomato",
            })},
        }]}
        response = handler.lambda_handler(request("chat", {
            "language": "en-IN", "question": "I have a tomato crop. I want to check why it has no tomatoes.",
            "page": "home",
        }), None)
        self.assertEqual(response["statusCode"], 200)
        self.assertEqual(json.loads(response["body"])["crop"], "tomato")
        payload = self.provider.call_args.args[1]
        self.assertEqual(json.loads(payload["messages"][-1]["content"])["current_page"], "home")
        self.assertIn("crop", payload["response_format"]["json_schema"]["schema"]["required"])

    def test_page_help_has_selected_crop_and_rejects_arbitrary_context(self):
        self.provider.return_value = {"choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps({
                "reply": "Move the corners around one leaf.", "action": "none", "crop": "tomato",
            })},
        }]}
        response = handler.lambda_handler(request("chat", {
            "language": "en-IN", "question": "What should I do here?", "page": "framing", "crop": "tomato",
        }), None)
        self.assertEqual(response["statusCode"], 200)
        self.assertNotIn("crop", json.loads(response["body"]))
        latest = json.loads(self.provider.call_args.args[1]["messages"][-1]["content"])
        self.assertEqual(latest["current_page"], "framing")
        self.assertEqual(latest["selected_crop"], "tomato")
        for extra in ({"page": "invented"}, {"crop": []}, {"crop": "apple"}):
            response = handler.lambda_handler(request("chat", {
                "language": "en-IN", "question": "Help", **extra,
            }), None)
            self.assertEqual(response["statusCode"], 400)

    def test_unknown_provider_crop_is_rejected(self):
        self.provider.return_value = {"choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps({
                "reply": "Open photo.", "action": "crop_check", "crop": "apple",
            })},
        }]}
        response = handler.lambda_handler(request("chat", {"language": "en-IN", "question": "Check my plant"}), None)
        self.assertEqual(response["statusCode"], 502)

    def test_provider_auth_failure_logs_only_status_and_known_code(self):
        self.provider.side_effect = SARVAM_REQUEST
        error = HTTPError(
            "https://api.sarvam.ai", 403, "Forbidden", {},
            io.BytesIO(b'{"error":{"code":"invalid_api_key_error","message":"private details"}}'),
        )
        with (
            patch.dict(os.environ, {"SARVAM_API_KEY": "fixture"}),
            patch.object(handler.HTTP, "open", side_effect=error),
            self.assertLogs(handler.LOG, level="INFO") as logs,
        ):
            response = handler.lambda_handler(request("chat", {"language": "en-IN", "question": "Hi"}), None)
        self.assertEqual(response["statusCode"], 502)
        self.assertEqual(json.loads(response["body"]), {"error": "provider_error"})
        record = json.loads(logs.records[0].getMessage())
        self.assertEqual(record["provider_status"], 403)
        self.assertEqual(record["provider_reason"], "invalid_api_key_error")
        self.assertNotIn("private details", logs.output[0])

    def test_only_valid_audio_uses_transcription_allowance(self):
        self.provider.return_value = {"transcript": "Open crop check"}
        for audio, status in [(wav(channel_count=2), 400), (wav(frames=320001), 413), (wav()[:-1], 400)]:
            response = handler.lambda_handler(request("transcribe", audio), None)
            self.assertEqual(response["statusCode"], status)
        self.provider.assert_not_called()
        response = handler.lambda_handler(request("transcribe", wav(), language="ml-IN"), None)
        self.assertEqual(json.loads(response["body"]), {"transcript": "Open crop check"})
        self.assertIn(b"ml-IN", self.provider.call_args.args[1])
        self.assertEqual(self.table.counts, {("tester-1", "transcribe"): 1})

    def test_speech_returns_binary_wav(self):
        clip = wav()
        self.provider.return_value = {"audios": [base64.b64encode(clip).decode()]}
        response = handler.lambda_handler(request("speak", {"language": "ta-IN", "text": "வணக்கம்"}), None)
        self.assertTrue(response["isBase64Encoded"])
        self.assertEqual(response["headers"]["content-type"], "audio/wav")
        self.assertEqual(base64.b64decode(response["body"]), clip)

    def test_invalid_expired_and_disabled_requests_spend_nothing(self):
        payload = {"language": "en-IN", "text": "Hi"}
        wrong = handler.lambda_handler(request("speak", payload, code="b" * 64), None)
        self.codes[DIGEST]["expires"] = 0
        expired = handler.lambda_handler(request("speak", payload), None)
        with patch.dict(os.environ, {"ASSISTANT_ENABLED": "false"}):
            disabled = handler.lambda_handler(request("speak", payload), None)
        for response, error in [(wrong, "invalid_code"), (expired, "expired_code"), (disabled, "assistant_disabled")]:
            self.assertEqual(json.loads(response["body"])["error"], error)
        self.assertEqual(self.table.counts, {})
        self.provider.assert_not_called()

    def test_concurrent_reservations_stop_exactly_at_limit(self):
        self.table.counts[("tester-1", "speak")] = handler.LIMITS["speak"] - 1
        self.provider.return_value = {"audios": [base64.b64encode(wav()).decode()]}
        event = request("speak", {"language": "en-IN", "text": "Hi"})
        with ThreadPoolExecutor(max_workers=4) as pool:
            responses = list(pool.map(lambda _: handler.lambda_handler(event, None), range(8)))
        self.assertEqual([item["statusCode"] for item in responses].count(200), 1)
        self.assertEqual([item["statusCode"] for item in responses].count(429), 7)
        self.provider.assert_called_once()

    def test_previous_limits_leave_room_without_resetting_usage(self):
        for route, previous_limit in {"transcribe": 12, "chat": 24, "speak": 10}.items():
            with self.subTest(route=route):
                self.table.counts[("tester-1", route)] = previous_limit
                self.assertEqual(handler.reserve_usage("tester-1", route), previous_limit + 1)
                self.assertEqual(self.table.counts[("tester-1", route)], previous_limit + 1)


if __name__ == "__main__":
    unittest.main()
