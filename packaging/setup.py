"""A ctypes library is interpreter independent but platform specific."""

import platform
from pathlib import Path
import re
import subprocess
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel


class NativeWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        target = super().get_tag()[2]
        if sys.platform == "darwin":
            # A universal Python can build a single-architecture Blood binary.
            binary = Path("blood_sklearn/stats.dylib")
            info = subprocess.check_output(["otool", "-l", binary], text=True)
            major, minor = re.search(r"minos (\d+)\.(\d+)", info).groups()
            target = f"macosx_{major}_{minor}_{platform.machine()}"
        return "py3", "none", target


setup(cmdclass={"bdist_wheel": NativeWheel})
