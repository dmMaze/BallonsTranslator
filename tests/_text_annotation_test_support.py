import unittest

from qtpy import QtCore
from qtpy.QtGui import QFontDatabase
from qtpy.QtWidgets import QApplication


class TextAnnotationTestCase(unittest.TestCase):
    """Set up Qt for annotation tests that render sesame marks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])
        # Searching every installed font for U+FE45 can exhaust file handles
        # on Qt's Windows offscreen backend, breaking later glyph measurements.
        if not hasattr(QtCore, 'QChar') or not hasattr(QFontDatabase, 'addApplicationFallbackFontFamily'):
            return
        script = QtCore.QChar.Script.Script_Common
        families = QFontDatabase.families()
        for family in ('Noto Sans CJK SC', 'Noto Sans SC'):
            if family not in families:
                continue
            if family not in QFontDatabase.applicationFallbackFontFamilies(script):
                QFontDatabase.addApplicationFallbackFontFamily(script, family)
                cls.addClassCleanup(
                    QFontDatabase.removeApplicationFallbackFontFamily, script, family
                )
            break
