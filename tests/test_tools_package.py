"""tools/ has to be found before any installed package of the same name: the Colab notebook imports wmgen.c3.n1, which uses it."""
import unittest

import tools


class ToolsPackageTest(unittest.TestCase):
    def test_is_a_package_of_its_own(self):
        self.assertIsNotNone(getattr(tools, "__file__", None), "without tools/__init__.py any package named tools goes first")


if __name__ == "__main__":
    unittest.main()
