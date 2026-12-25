"""Static Compose safeguards and isolated container inspection contract tests."""

import unittest
from copy import deepcopy
from pathlib import Path

import yaml

from scripts.smoke_container import validate_isolation

ROOT = Path(__file__).resolve().parents[1]


class ContainerPackagingTests(unittest.TestCase):
    def setUp(self):
        self.mounts = [
            {"Type": "bind", "Destination": "/bundle", "RW": False},
            {"Type": "tmpfs", "Destination": "/tmp", "RW": True},
        ]
        self.ports = {
            "8000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18000"}],
            "8501/tcp": [{"HostIp": "127.0.0.1", "HostPort": "18501"}],
        }

    def verify(self, **changes):
        values = {
            "mounts": self.mounts,
            "ports": self.ports,
            "dashboard_mounts": [],
            "api_readonly": True,
            "ui_readonly": True,
            "users": ("10001:10001", "10001:10001"),
        }
        validate_isolation(**(values | changes))

    def test_valid_isolation(self):
        self.verify()

    def test_writable_model_mount_rejected(self):
        mounts = deepcopy(self.mounts)
        mounts[0]["RW"] = True
        with self.assertRaises(ValueError):
            self.verify(mounts=mounts)

    def test_public_port_rejected(self):
        ports = deepcopy(self.ports)
        ports["8000/tcp"][0]["HostIp"] = "0.0.0.0"
        with self.assertRaises(ValueError):
            self.verify(ports=ports)

    def test_extra_persistent_mount_rejected(self):
        mounts = [
            *self.mounts,
            {"Type": "bind", "Destination": "/training", "RW": False},
        ]
        with self.assertRaises(ValueError):
            self.verify(mounts=mounts)

    def test_dashboard_model_mount_rejected(self):
        with self.assertRaises(ValueError):
            self.verify(dashboard_mounts=self.mounts)

    def test_root_user_rejected(self):
        with self.assertRaises(ValueError):
            self.verify(users=("root", "10001:10001"))

    def test_writable_rootfs_rejected(self):
        with self.assertRaises(ValueError):
            self.verify(api_readonly=False)

    def test_compose_local_contract(self):
        config = yaml.safe_load((ROOT / "compose.recommendiq.yaml").read_text())
        api, ui = config["services"]["api"], config["services"]["dashboard"]
        self.assertEqual(api["ports"], ["127.0.0.1:18000:8000", "127.0.0.1:18501:8501"])
        self.assertEqual(ui["network_mode"], "service:api")
        self.assertEqual(ui["depends_on"]["api"]["condition"], "service_healthy")
        self.assertEqual(len(api["volumes"]), 1)
        self.assertIs(api["volumes"][0]["read_only"], True)
        self.assertIs(api["volumes"][0]["bind"]["create_host_path"], False)
        self.assertNotIn("volumes", ui)
        self.assertNotIn("ports", ui)
        for service in (api, ui):
            self.assertTrue(service["read_only"])
            self.assertEqual(service["cap_drop"], ["ALL"])
            self.assertIn("no-new-privileges:true", service["security_opt"])
            self.assertIn(":?", service["environment"]["RECOMMENDIQ_BUNDLE_SHA256"])

    def test_dockerfiles_locked_and_non_root(self):
        for name in ("api", "dashboard"):
            filename = ROOT / "deploy" / f"Dockerfile.{name}"
            code = filename.read_text()
            ignore = filename.with_name(filename.name + ".dockerignore").read_text()
            with self.subTest(name=name):
                self.assertIn("uv sync", code)
                self.assertIn("--locked", code)
                self.assertIn("--no-dev", code)
                self.assertIn("USER 10001:10001", code)
                self.assertTrue(any(line == "**" for line in ignore.splitlines()))
                self.assertNotIn("!models", ignore)
                self.assertNotIn("!data", ignore)
                self.assertNotIn("!reports", ignore)


if __name__ == "__main__":
    unittest.main()
