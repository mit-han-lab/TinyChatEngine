"""Exercise GNU Make header discovery and preflight with a real C++ compiler.

Run on Linux/macOS with: python3 -m unittest discover -s llm/tests -p test_json_build.py -v
"""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(shutil.which("make") and shutil.which("g++"), "requires GNU Make and g++")
class JsonBuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tinychat-json-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.llm = self.root / "llm"
        (self.llm / "make").mkdir(parents=True)
        (self.llm / "src").mkdir()
        shutil.copyfile(ROOT / "llm/Makefile", self.llm / "Makefile")
        shutil.copyfile(ROOT / "llm/make/json.mk", self.llm / "make/json.mk")
        (self.llm / "src/probe.cc").write_text("int probe() { return 42; }\n")
        (self.llm / "print.mk").write_text("print-json:\n\t@printf '%s\\n' '$(JSON_CXXFLAGS)'\n")
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = {**os.environ, "PATH": str(self.bin) + os.pathsep + os.environ["PATH"]}
        for name in ("JSON_INCLUDE_DIR", "JSON_CXXFLAGS", "JSON_BREW_PREFIX", "MAKEFLAGS", "MFLAGS", "CXXFLAGS", "CPPFLAGS", "CPATH", "CPLUS_INCLUDE_PATH"):
            self.env.pop(name, None)
        self.script("pkg-config", "exit 1\n")
        self.script("brew", "exit 1\n")

    def script(self, name, body):
        path = self.bin / name
        path.write_text("#!/bin/sh\n" + body)
        path.chmod(0o755)
        return path

    def header(self, parent):
        directory = self.llm / parent
        (directory / "nlohmann").mkdir(parents=True)
        # A minimal header isolates discovery from system headers in these tests.
        # A separate real-header smoke check validates the installed dependency.
        (directory / "nlohmann/json.hpp").write_text("#pragma once\n")
        return directory

    def make(self, *args, success=True, isolate=True):
        command = ["make", "--no-print-directory", "DISABLE_CUDA=1"]
        if isolate:
            command += ["CXX=g++ -nostdinc"]
        result = subprocess.run(command + list(args), cwd=self.llm, env=self.env, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        if success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def test_bundled_header_without_package_managers(self):
        self.header("json/single_include")
        self.make("check-json")

    def test_explicit_include_directory_with_spaces(self):
        directory = self.header("custom installation/include")
        self.make("check-json", "JSON_INCLUDE_DIR=" + str(directory))

    def test_explicit_path_takes_precedence_over_bundled(self):
        self.header("json/single_include")
        result = self.make("check-json", "JSON_INCLUDE_DIR=/missing-header", success=False)
        self.assertIn("Cannot preprocess nlohmann/json.hpp", result.stderr)

    def test_pkg_config_discovers_custom_prefix(self):
        directory = self.header("package/include")
        self.script("pkg-config", "printf '%s\\n' '-I" + str(directory) + "'\n")
        self.make("check-json")

    def test_homebrew_discovers_prefix_without_version_path(self):
        self.header("brew-prefix/include")
        self.script("brew", "printf '%s\\n' '" + str(self.llm / "brew-prefix") + "'\n")
        self.make("check-json")

    def test_pkg_config_precedes_homebrew(self):
        directory = self.header("package/include")
        self.script("pkg-config", "printf '%s\\n' '-I" + str(directory) + "'\n")
        self.script("brew", "echo unexpected-brew-call >&2; exit 1\n")
        result = self.make("check-json")
        self.assertNotIn("unexpected-brew-call", result.stderr)

    def test_missing_header_fails_with_recovery_instructions(self):
        result = self.make("check-json", success=False)
        self.assertIn("git submodule update --init --recursive llm/json", result.stderr)
        self.assertIn("JSON_INCLUDE_DIR=/path/to/include", result.stderr)

    def test_clean_still_works_without_header(self):
        self.make("clean")

    def test_parallel_build_checks_before_compilation(self):
        result = self.make("-j4", "build/transformer/src/probe.o", success=False)
        self.assertIn("Cannot preprocess", result.stderr)
        self.assertFalse((self.llm / "build/transformer/src/probe.o").exists())

    def test_preflight_does_not_force_object_rebuild(self):
        self.header("json/single_include")
        target = "build/transformer/src/probe.o"
        self.make("-j4", target)
        before = (self.llm / target).stat().st_mtime_ns
        self.make("-j4", target)
        self.assertEqual(before, (self.llm / target).stat().st_mtime_ns)

    def test_default_goal_remains_all(self):
        result = self.make("-f", "Makefile", "-f", "print.mk", "-pn", "print-json")
        self.assertIn(".DEFAULT_GOAL := all", result.stdout)

    def test_compiler_system_include_path_remains_available(self):
        result = self.make("-f", "Makefile", "-f", "print.mk", "print-json")
        self.assertEqual(result.stdout.splitlines()[-1], "")


if __name__ == "__main__":
    unittest.main()
