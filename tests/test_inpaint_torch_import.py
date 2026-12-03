"""The Torch-backed inpainters recover when Torch is installed after import.

A module is imported as soon as it is discovered, which can happen before the
worker's package manager has installed the ``torch`` it declares. The run after
that install must work; before, the module kept a ``torch`` of ``None`` and
failed with ``'NoneType' object has no attribute 'from_numpy'``.
"""

import unittest
from unittest.mock import patch

import numpy as np

from ballontranslator.modules.base import torch_available
from ballontranslator.modules.inpaint import inpaint_default


@unittest.skipUnless(torch_available(), 'PyTorch is not installed')
class TorchImportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.saved = inpaint_default.torch

    def tearDown(self) -> None:
        inpaint_default.torch = self.saved

    def test_a_latched_missing_torch_is_imported_on_use(self) -> None:
        inpaint_default.torch = None
        self.assertIsNotNone(inpaint_default._torch())
        self.assertIs(inpaint_default.torch, inpaint_default._torch())

    def test_a_missing_torch_reports_what_to_install(self) -> None:
        inpaint_default.torch = None
        missing = ModuleNotFoundError('PyTorch is required by the selected module')
        with patch.object(inpaint_default, 'require_torch', side_effect=missing):
            with self.assertRaises(ModuleNotFoundError) as raised:
                inpaint_default._torch()
        self.assertIn('PyTorch', str(raised.exception))

    def test_a_preprocess_run_after_the_install_works(self) -> None:
        inpainter = inpaint_default.AOTInpainter()
        inpainter.device = 'cpu'
        inpainter.inpaint_size = 1024
        image = np.zeros((96, 128, 3), np.uint8)
        mask = np.zeros((96, 128), np.uint8)
        mask[32:64, 40:88] = 255
        inpaint_default.torch = None
        tensors = inpainter.inpaint_preprocess(image, mask)
        self.assertIsNotNone(inpaint_default.torch)
        self.assertEqual(tuple(tensors[0].shape), (1, 3, 128, 128))


if __name__ == '__main__':
    unittest.main()
