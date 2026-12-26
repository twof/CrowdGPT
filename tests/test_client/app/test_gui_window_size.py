"""startup() sizes and centres the window, except on Linux Wayland where the compositor owns the geometry.

On a tiling compositor (Hyprland, Sway) the window is tiled to the screen, but a resize() from the client
made Qt draw at 1040x800 inside the larger tile, leaving the rest of the window empty.

    python -m unittest discover -s tests -p test_gui_window_size.py -v
"""
import os
import sys
import types
import unittest
from unittest import mock

from support.stub_client import client

gui = client.gui


class StartupWindowSize(unittest.TestCase):
    def run_startup(self, platform, env):
        win = mock.Mock()
        fake = types.SimpleNamespace(screens=[types.SimpleNamespace(width=1920, height=1080)], windows=[win])
        with mock.patch.object(gui.webviewlib, "webview", fake), \
             mock.patch.object(sys, "platform", platform), \
             mock.patch.dict(os.environ, env, clear=True), \
             mock.patch.object(gui.threading, "Thread"), \
             mock.patch.object(gui.win_icon, "apply_windows_icon"):
            gui.startup()
        return win

    def test_wayland_leaves_the_size_to_the_compositor(self):
        win = self.run_startup("linux", {"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1"})
        win.resize.assert_not_called()
        win.move.assert_not_called()

    def test_wayland_display_alone_counts_as_wayland(self):
        win = self.run_startup("linux", {"WAYLAND_DISPLAY": "wayland-1"})
        win.resize.assert_not_called()

    def test_x11_still_sizes_and_centres(self):
        win = self.run_startup("linux", {"XDG_SESSION_TYPE": "x11", "DISPLAY": ":0"})
        win.resize.assert_called_once_with(1040, 800)
        win.move.assert_called_once_with(440, 140)

    def test_forced_xcb_on_wayland_still_sizes(self):
        win = self.run_startup("linux", {"XDG_SESSION_TYPE": "wayland", "WAYLAND_DISPLAY": "wayland-1",
                                         "QT_QPA_PLATFORM": "xcb"})
        win.resize.assert_called_once_with(1040, 800)

    def test_windows_still_sizes_and_centres(self):
        win = self.run_startup("win32", {})
        win.resize.assert_called_once_with(1040, 800)
        win.move.assert_called_once_with(440, 140)


if __name__ == "__main__":
    unittest.main()
