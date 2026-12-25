"""Static Docker/provisioning contract and synthetic collector HTTP tests."""

import json
import unittest
from pathlib import Path

import httpx
import yaml

from scripts.smoke_observability import (
    COUNTERS,
    DASH_UID,
    DS_UID,
    RULE_NAMES,
    alert_inventory,
    collect_prometheus,
    single_value,
    target_ready,
    verify_dashboard,
    verify_grafana,
)

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy/observability"


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def vector(value):
    return {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [{"metric": {}, "value": [123456.0, str(value)]}],
        },
    }


class ConfigTests(unittest.TestCase):
    def test_collectors_loopback_nonroot_and_pinned(self):
        services = read_yaml(ROOT / "compose.observability.yaml")["services"]
        self.assertEqual(set(services), {"prometheus", "grafana"})
        expected = {
            "prometheus": ("prom/prometheus:v3.13.7", "127.0.0.1:19090:9090"),
            "grafana": ("grafana/grafana:13.4.1-ubuntu", "127.0.0.1:13000:3000"),
        }
        for name, service in services.items():
            with self.subTest(service=name):
                self.assertEqual(service["image"], expected[name][0])
                self.assertEqual(service["ports"], [expected[name][1]])
                self.assertNotIn(service["user"].split(":")[0], ("0", "root"))
                self.assertTrue(service["read_only"])
                self.assertEqual(service["cap_drop"], ["ALL"])
                self.assertEqual(service["security_opt"], ["no-new-privileges:true"])
                for mount in service["volumes"]:
                    if isinstance(mount, dict):
                        self.assertTrue(mount["read_only"])
                        self.assertTrue(
                            mount["source"].startswith("./deploy/observability/")
                        )
                        self.assertFalse(mount["bind"]["create_host_path"])

    def test_secrets_mount_only_to_intended_services(self):
        config = read_yaml(ROOT / "compose.observability.yaml")
        self.assertEqual(
            config["secrets"],
            {
                "metrics_token": {
                    "file": "${HOME}/.recommendiq/observability-secrets/metrics_token"
                },
                "grafana_admin_password": {
                    "file": "${HOME}/.recommendiq/observability-secrets/grafana_admin_password"
                },
            },
        )
        self.assertEqual(
            config["services"]["prometheus"]["secrets"][0]["source"], "metrics_token"
        )
        grafana = config["services"]["grafana"]
        self.assertEqual(grafana["secrets"][0]["source"], "grafana_admin_password")
        self.assertEqual(grafana["environment"]["GF_AUTH_ANONYMOUS_ENABLED"], "false")
        self.assertNotIn("GF_SECURITY_ADMIN_PASSWORD", grafana["environment"])
        self.assertEqual(set(config["volumes"]), {"prometheus_data", "grafana_data"})

    def test_prometheus_scrape_private_target(self):
        configuration = read_yaml(DEPLOY / "prometheus/prometheus.yml")
        self.assertEqual(configuration["global"]["scrape_interval"], "5s")
        scrape = configuration["scrape_configs"][0]
        self.assertEqual(scrape["static_configs"], [{"targets": ["api:8000"]}])
        self.assertEqual(scrape["metrics_path"], "/metrics")
        self.assertEqual(
            scrape["http_headers"]["X-API-Key"]["files"], ["/run/secrets/metrics_token"]
        )
        self.assertFalse(scrape["follow_redirects"])

    def test_alert_inventory(self):
        rules = read_yaml(DEPLOY / "prometheus/alerts.yml")["groups"][0]["rules"]
        self.assertEqual({rule["alert"] for rule in rules}, RULE_NAMES)
        self.assertTrue(all("expr" in rule and "for" in rule for rule in rules))

    def test_dashboard_targets_and_layout(self):
        data = json.loads((DEPLOY / "grafana/dashboards/serving.json").read_text())
        self.assertEqual(data["uid"], DASH_UID)
        self.assertEqual(len(data["panels"]), 10)
        seen = set()
        cells = set()
        for panel in data["panels"]:
            self.assertNotIn(panel["id"], seen)
            seen.add(panel["id"])
            self.assertEqual(panel["datasource"]["uid"], DS_UID)
            self.assertTrue(
                all(
                    t["datasource"]["uid"] == DS_UID and t["expr"]
                    for t in panel["targets"]
                )
            )
            grid = panel["gridPos"]
            self.assertLessEqual(grid["x"] + grid["w"], 24)
            covered = {
                (x, y)
                for x in range(grid["x"], grid["x"] + grid["w"])
                for y in range(grid["y"], grid["y"] + grid["h"])
            }
            self.assertFalse(cells & covered)
            cells |= covered
        source = read_yaml(DEPLOY / "grafana/provisioning/datasources/prometheus.yml")[
            "datasources"
        ][0]
        self.assertEqual(source["uid"], DS_UID)
        self.assertEqual(source["url"], "http://prometheus:9090")
        provider = read_yaml(
            DEPLOY / "grafana/provisioning/dashboards/recommendiq.yml"
        )["providers"][0]
        self.assertEqual(provider["options"]["path"], "/etc/grafana/dashboards")


class CollectorTests(unittest.TestCase):
    def test_vector_validation(self):
        self.assertEqual(single_value(vector(42)), 42.0)
        for value in ("NaN", "+Inf", "-Inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                single_value(vector(value))
        bad = vector(1)
        bad["data"]["result"].append(bad["data"]["result"][0])
        with self.assertRaises(ValueError):
            single_value(bad)

    def test_collect_metrics_query_prefix_and_scope(self):
        calls = []

        def handler(request):
            calls.append(request.url.path)
            expression = request.url.params["query"]
            self.assertIn('job="recommendiq"', expression)
            self.assertIn("sum(recommendiq_", expression)
            return httpx.Response(200, json=vector(3))

        with httpx.Client(
            base_url="http://127.0.0.1:13000", transport=httpx.MockTransport(handler)
        ) as client:
            prefix = f"/api/datasources/proxy/uid/{DS_UID}"
            metrics = collect_prometheus(client, prefix)
        self.assertEqual(metrics, dict.fromkeys(COUNTERS, 3.0))
        self.assertEqual(calls, [prefix + "/api/v1/query"] * len(COUNTERS))

    def test_target_health_requires_expected_target(self):
        target = {
            "labels": {"job": "recommendiq"},
            "health": "up",
            "scrapeUrl": "http://api:8000/metrics",
            "lastError": "",
        }
        response = {"status": "success", "data": {"activeTargets": [target]}}
        self.assertTrue(target_ready(response))
        target["health"] = "down"
        self.assertFalse(target_ready(response))
        target["health"] = "up"
        target["scrapeUrl"] = "http://other:8000/metrics"
        self.assertFalse(target_ready(response))

    def test_rule_health_and_names(self):
        rules = [
            {"name": n, "type": "alerting", "health": "ok", "state": "inactive"}
            for n in RULE_NAMES
        ]
        response = {
            "status": "success",
            "data": {"groups": [{"name": "recommendiq-serving", "rules": rules}]},
        }
        self.assertEqual(set(alert_inventory(response)), RULE_NAMES)
        rules[0]["health"] = "err"
        with self.assertRaises(ValueError):
            alert_inventory(response)

    def test_grafana_dashboard_and_datasource_verification(self):
        dashboard = json.loads((DEPLOY / "grafana/dashboards/serving.json").read_text())

        def handler(request):
            if request.url.path == "/api/health":
                payload = {"database": "ok", "version": "13.4.1"}
            elif request.url.path == f"/api/datasources/uid/{DS_UID}":
                payload = {
                    "uid": DS_UID,
                    "type": "prometheus",
                    "access": "proxy",
                    "url": "http://prometheus:9090",
                }
            elif request.url.path == f"/api/dashboards/uid/{DASH_UID}":
                payload = {"dashboard": dashboard, "meta": {"provisioned": True}}
            else:
                self.fail("Unexpected Grafana request.")
            return httpx.Response(200, json=payload)

        with httpx.Client(
            base_url="http://127.0.0.1:13000", transport=httpx.MockTransport(handler)
        ) as client:
            info = verify_grafana(client, dashboard)
        self.assertEqual(info["panels"], 10)
        with self.assertRaises(ValueError):
            verify_dashboard(
                {"dashboard": dashboard, "meta": {"provisioned": False}}, dashboard
            )


if __name__ == "__main__":
    unittest.main()
