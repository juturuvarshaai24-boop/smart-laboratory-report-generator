"""Unit tests for the Streamlit frontend's FastAPI client."""

from __future__ import annotations

import unittest
from unittest.mock import Mock

import requests

from frontend.api_client import (
    APIClient,
    APIHTTPError,
    APIResponseError,
    APIUnavailableError,
)


class APIClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.session = Mock()
        self.client = APIClient(
            base_url="http://api.example.test",
            timeout_seconds=2.5,
            session=self.session,
        )

    def _response(self, status_code: int, payload: object) -> Mock:
        response = Mock()
        response.status_code = status_code
        response.text = ""
        response.json.return_value = payload
        self.session.request.return_value = response
        return response

    def test_health_returns_json_object(self) -> None:
        expected = {"status": "healthy", "model_status": "loaded"}
        self._response(200, expected)

        self.assertEqual(self.client.health(), expected)
        self.session.request.assert_called_once_with(
            "GET",
            "http://api.example.test/health",
            json=None,
            timeout=2.5,
        )

    def test_connection_error_reports_backend_unavailable(self) -> None:
        self.session.request.side_effect = requests.ConnectionError("refused")

        with self.assertRaises(APIUnavailableError):
            self.client.health()

    def test_http_error_preserves_status_and_detail(self) -> None:
        response = self._response(503, {})
        response.text = "Model unavailable"

        with self.assertRaises(APIHTTPError) as raised:
            self.client.health()

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(raised.exception.detail, "Model unavailable")

    def test_invalid_json_response_is_rejected(self) -> None:
        response = self._response(200, {})
        response.json.side_effect = ValueError("invalid JSON")

        with self.assertRaises(APIResponseError):
            self.client.health()

    def test_timeout_reports_backend_unavailable(self) -> None:
        self.session.request.side_effect = requests.Timeout("timed out")

        with self.assertRaises(APIUnavailableError):
            self.client.health()

    def test_prediction_preserves_existing_request_contract(self) -> None:
        expected = {
            "prediction": 1,
            "result": "leakage_detected",
            "leakage_probability": 0.8,
            "decision_threshold": 0.5,
        }
        self._response(200, expected)
        features = {"PS1__mean": 12.0}

        self.assertEqual(self.client.predict(features), expected)
        self.session.request.assert_called_once_with(
            "POST",
            "http://api.example.test/predict",
            json={"features": features},
            timeout=2.5,
        )


if __name__ == "__main__":
    unittest.main()
