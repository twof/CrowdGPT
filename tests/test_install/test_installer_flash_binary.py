"""Flash is only offered where a Burn binary exists for this platform.

The burn-latest release only had the Linux binary, but the installer offered Flash on Windows with an
NVIDIA card, so the install stopped with a 404 halfway through.

    python -m unittest discover -s tests -p test_installer_flash_binary.py -v
"""
from __future__ import annotations

import io
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import installer


def _api(os_name="Windows", root=None):
    api = object.__new__(installer.InstallerAPI)
    api.os_name, api.arch = os_name, "amd64" if os_name == "Windows" else "x86_64"
    root = Path(root or tempfile.mkdtemp())
    api.installed_app_dir = root / "app"
    api.repo_dir = root / "repo"
    return api


def _http_error(code):
    return urllib.error.HTTPError("https://example.invalid", code, "x", {}, io.BytesIO())


class BurnAssetPublished(unittest.TestCase):
    def setUp(self):
        env = {k: v for k, v in os.environ.items() if k not in ("CROWDGPT_BURN_BIN", "CROWDGPT_BURN_URL")}
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start(); self.addCleanup(p.stop)

    def opener(self, *, error=None):
        op = mock.Mock()
        if error is not None:
            op.open.side_effect = error
        return mock.patch.object(installer.urllib.request, "build_opener", return_value=op), op

    def test_missing_asset_404_means_no_binary(self):
        patch, op = self.opener(error=_http_error(404))
        with patch:
            self.assertFalse(_api()._burn_binary_available())
        req = op.open.call_args[0][0]
        self.assertEqual(req.get_method(), "HEAD")
        self.assertTrue(req.full_url.endswith("/burn-latest/crowdgpt-burn-windows-x86_64.exe"))

    def test_release_redirect_means_published(self):
        patch, _ = self.opener(error=_http_error(302))
        with patch:
            self.assertTrue(_api("Linux")._burn_binary_available())

    def test_network_trouble_does_not_hide_flash(self):
        patch, _ = self.opener(error=OSError("offline"))
        with patch:
            self.assertTrue(_api()._burn_binary_available())

    def test_local_binary_skips_the_network(self):
        with tempfile.TemporaryDirectory() as d:
            api = _api(root=d)
            api.installed_app_dir.mkdir(parents=True)
            (api.installed_app_dir / "crowdgpt-burn.exe").write_bytes(b"x")
            patch, op = self.opener(error=_http_error(404))
            with patch:
                self.assertTrue(api._burn_binary_available())
            op.open.assert_not_called()

    def test_url_override_counts_as_available(self):
        patch, op = self.opener(error=_http_error(404))
        with mock.patch.dict(os.environ, {"CROWDGPT_BURN_URL": "https://example.invalid/b.exe"}), patch:
            self.assertTrue(_api()._burn_binary_available())
        op.open.assert_not_called()

    def test_the_answer_is_cached(self):
        patch, op = self.opener(error=_http_error(404))
        with patch:
            api = _api()
            api._burn_binary_available(); api._burn_binary_available()
        self.assertEqual(op.open.call_count, 1)


class FlashOffer(unittest.TestCase):
    def test_windows_nvidia_without_binary_is_not_offered(self):
        api = _api()
        with mock.patch.object(api, "_find_nvidia_smi", return_value="nvidia-smi.exe", create=True), \
             mock.patch.object(api, "_burn_binary_available", return_value=False, create=True):
            self.assertFalse(api._flash_supported())

    def test_windows_nvidia_with_binary_is_offered(self):
        api = _api()
        with mock.patch.object(api, "_find_nvidia_smi", return_value="nvidia-smi.exe", create=True), \
             mock.patch.object(api, "_burn_binary_available", return_value=True, create=True):
            self.assertTrue(api._flash_supported())

    def test_no_gpu_never_asks_github(self):
        api = _api("Linux")
        check = mock.Mock(return_value=True)
        with mock.patch.object(installer, "which", return_value=None), \
             mock.patch.object(api, "_linux_has_amd_gpu", return_value=False, create=True), \
             mock.patch.object(api, "_burn_binary_available", check, create=True):
            self.assertFalse(api._flash_supported())
        check.assert_not_called()


class EverythingMode(unittest.TestCase):
    def test_everything_skips_burn_with_a_warning_when_there_is_no_binary(self):
        api = _api(); logs = []
        api.log = lambda msg, level="info": logs.append((msg, level))
        with mock.patch.object(api, "_burn_binary_available", return_value=False, create=True), \
             mock.patch.object(api, "install_burn") as inst:
            self.assertFalse(api._install_burn_if_published())
        inst.assert_not_called()
        self.assertTrue(any(level == "warn" and "Burn" in msg for msg, level in logs), logs)

    def test_everything_installs_burn_when_published(self):
        api = _api(); api.log = lambda *a, **k: None
        with mock.patch.object(api, "_burn_binary_available", return_value=True, create=True), \
             mock.patch.object(api, "install_burn") as inst:
            self.assertTrue(api._install_burn_if_published())
        inst.assert_called_once()


class FullOffer(unittest.TestCase):
    def test_nvidia_plus_integrated_radeon_keeps_full(self):
        api = _api()
        with mock.patch.object(api, "_find_nvidia_smi", return_value=None, create=True), \
             mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon(TM) Graphics", "NVIDIA GeForce RTX 3060"], create=True), \
             mock.patch.object(api, "_detect_amd_rocm_target", return_value=None, create=True):
            self.assertTrue(api._amd_rocm_supported())

    def test_nvidia_smi_keeps_full(self):
        api = _api()
        with mock.patch.object(api, "_find_nvidia_smi", return_value="nvidia-smi.exe", create=True), \
             mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon(TM) Graphics"], create=True), \
             mock.patch.object(api, "_detect_amd_rocm_target", return_value=None, create=True):
            self.assertTrue(api._amd_rocm_supported())

    def test_unsupported_radeon_alone_still_blocks_full(self):
        api = _api()
        with mock.patch.object(api, "_find_nvidia_smi", return_value=None, create=True), \
             mock.patch.object(api, "_wmi_gpu_names", return_value=["AMD Radeon(TM) Graphics"], create=True), \
             mock.patch.object(api, "_detect_amd_rocm_target", return_value=None, create=True):
            self.assertFalse(api._amd_rocm_supported())


if __name__ == "__main__":
    unittest.main()
