import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from qtpy import QT6
from qtpy.QtCore import QCoreApplication, QEvent, Qt
from qtpy.QtGui import QFont, QTextCharFormat, QTextCursor, QTextDocument
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QApplication

from ballontranslator.ui import shared_widget as SW
from ballontranslator.ui.canvas import Canvas
from ballontranslator.ui.mainwindow import MainWindow
from ballontranslator.ui.text_engine.annotations import (
    load_rich_text_html,
    to_rich_text_html,
)
from ballontranslator.ui.text_engine.formatting.panel import (
    FontFamilyComboBox,
    FontFormatPanel,
    FontWeightComboBox,
)
from ballontranslator.ui.text_engine.item import TextBlkItem
from ballontranslator.utils import config as C
from ballontranslator.utils import shared
from ballontranslator.utils.fontformat import (
    FontFormat,
    FontWeight,
    font_weight_from_qt,
    font_weight_to_qt,
)
from ballontranslator.utils.font_registry import FontEntry, FontFace, FontRegistry, build_font_registry
from ballontranslator.utils.textblock import TextBlock
from ballontranslator.utils.text_effects import SyntheticBoldEffect, TextEffectStack


def get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class FontWeightPersistenceTest(unittest.TestCase):

    def test_qt5_project_weights_normalize_to_css_scale(self):
        self.assertIs(FontFormat(font_weight=25).font_weight, FontWeight.Light)
        self.assertIs(FontFormat(font_weight=75).font_weight, FontWeight.Bold)

        block = TextBlock(font_weight=25)

        self.assertIs(block.font_weight, FontWeight.Light)

    def test_legacy_bold_migrates_without_overriding_explicit_weight(self):
        self.assertIs(
            FontFormat(bold=True).font_weight,
            FontWeight.Bold,
        )
        self.assertIs(
            FontFormat(bold=True, font_weight=FontWeight.Light).font_weight,
            FontWeight.Light,
        )
        self.assertIs(
            TextBlock(bold=True).font_weight,
            FontWeight.Bold,
        )
        self.assertIs(
            TextBlock(bold=True, font_weight=25).font_weight,
            FontWeight.Light,
        )

    def test_serialized_format_drops_legacy_migration_fields(self):
        serialized = FontFormat(bold=True).to_serializable_dict()

        self.assertEqual(serialized['font_weight'], int(FontWeight.Bold))
        self.assertNotIn('bold', serialized)
        self.assertNotIn('deprecated_attributes', serialized)

    def test_every_weight_round_trips_across_qt_boundaries(self):
        for weight in FontWeight:
            with self.subTest(weight=weight):
                self.assertIs(
                    font_weight_from_qt(font_weight_to_qt(weight, qt6=True)),
                    weight,
                )
                self.assertIs(
                    font_weight_from_qt(font_weight_to_qt(weight, qt6=False)),
                    weight,
                )

    def test_rich_text_writes_standard_css_and_round_trips(self):
        for weight in FontWeight:
            with self.subTest(weight=weight):
                document = QTextDocument()
                document.setPlainText('x')
                cursor = QTextCursor(document)
                cursor.select(QTextCursor.SelectionType.Document)
                char_format = QTextCharFormat()
                char_format.setFontWeight(
                    QFont.Weight(font_weight_to_qt(weight, qt6=QT6))
                )
                cursor.mergeCharFormat(char_format)

                html = to_rich_text_html(document)

                self.assertIn(
                    f'font-weight:{int(weight)}', html.replace(' ', '')
                )
                restored = QTextDocument()
                load_rich_text_html(restored, html)
                restored_cursor = QTextCursor(restored)
                restored_cursor.select(
                    QTextCursor.SelectionType.Document
                )
                self.assertIs(
                    font_weight_from_qt(
                        restored_cursor.charFormat().fontWeight()
                    ),
                    weight,
                )

    def test_legacy_qt5_rich_text_keeps_bold_weight(self):
        html = (
            '<html><head><meta name="qrichtext" content="1" />'
            '</head><body><span style="font-weight:600">x</span>'
            '</body></html>'
        )
        restored = QTextDocument()

        load_rich_text_html(restored, html)

        cursor = QTextCursor(restored)
        cursor.select(QTextCursor.SelectionType.Document)
        self.assertIs(
            font_weight_from_qt(cursor.charFormat().fontWeight()),
            FontWeight.Bold,
        )


class FontWeightUiTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls) -> None:
        cls.app = get_app()

    def setUp(self) -> None:
        self.old_active_format = C.active_format
        self.old_canvas = getattr(SW, 'canvas', None)
        self.old_font_registry = shared.FONT_REGISTRY
        SW.canvas = SimpleNamespace(selected_text_items=lambda: [])

    def tearDown(self) -> None:
        # Destroy transient panels before another test replaces formatting globals.
        self.doCleanups()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        C.active_format = self.old_active_format
        SW.canvas = self.old_canvas
        shared.FONT_REGISTRY = self.old_font_registry

    def _make_panel(self) -> FontFormatPanel:
        with patch.object(
            shared,
            'register_view_widget',
            lambda *_args: None,
            create=True,
        ):
            panel = FontFormatPanel(self.app)
        self.addCleanup(panel.deleteLater)
        return panel

    def test_enter_reapplies_displayed_family_to_mixed_item(self) -> None:
        family = 'DejaVu Sans'
        alternate = 'DejaVu Serif'
        entries = [FontEntry(name, name, name, 'system') for name in (family, alternate)]
        shared.FONT_REGISTRY = FontRegistry(system_entries=entries)
        block = TextBlock([0, 0, 300, 100], translation='ABCD')
        block._bounding_rect = [0, 0, 300, 100]
        block.font_family = family
        block.rich_text = (
            f'<span style="font-family:{family}">ABC</span>'
            f'<span style="font-family:{alternate};font-style:italic">D</span>'
        )
        item = TextBlkItem(block)
        self.addCleanup(item.deleteLater)
        panel = self._make_panel()
        panel.global_format = FontFormat()
        panel.set_textblk_item(item)
        panel.show()
        combo = panel.familybox
        combo.setFocus()
        self.app.processEvents()

        def families() -> list[str]:
            cursor = QTextCursor(item.document())
            result = []
            for pos in range(1, 5):
                cursor.setPosition(pos)
                result.append(cursor.charFormat().font().family())
            return result

        mixed = [family, family, family, alternate]
        # A saved family can also be displayed while excluded from the list.
        for visible, key in ((entries, Qt.Key.Key_Return), (entries[1:], Qt.Key.Key_Enter)):
            with self.subTest(key=key):
                panel.update_font_entries(visible)
                self.assertEqual(families(), mixed)
                self.assertEqual(combo.currentText(), family)
                self.assertFalse(combo.completer().popup().isVisible())
                QTest.keyClick(panel.windowHandle(), key)
                self.assertEqual(families(), [family] * 4)
                cursor = QTextCursor(item.document())
                cursor.movePosition(QTextCursor.MoveOperation.End)
                self.assertTrue(cursor.charFormat().fontItalic())
                item.document().undo()
                self.assertEqual(families(), mixed)

    def test_selector_exposes_all_supported_weights(self):
        selector = FontWeightComboBox()
        self.addCleanup(selector.deleteLater)

        self.assertEqual(
            [selector.itemData(index) for index in range(selector.count())],
            [int(weight) for weight in FontWeight],
        )
        self.assertIs(selector.weight(), FontWeight.Normal)

    def test_selector_shows_detected_weights_bold_and_current_weight(self):
        selector = FontWeightComboBox()
        self.addCleanup(selector.deleteLater)

        selector.update_weights([300, 500], FontWeight.Black)

        self.assertEqual(
            [selector.itemData(index) for index in range(selector.count())],
            [300, 500, 700, 900],
        )
        self.assertIs(selector.weight(), FontWeight.Black)

    def test_family_selection_preserves_requested_weight(self):
        panel = self._make_panel()
        active = FontFormat(font_family='Example', font_weight=FontWeight.Light)
        panel.global_format = active
        panel.set_active_format(active)
        entry = FontEntry(
            'Example Book',
            'Example Book',
            'Example Book',
            'custom',
            weights=[250],
        )
        panel.familybox.update_font_entries([entry])

        panel.familybox.setCurrentIndex(0)
        panel.familybox.activated.emit(0)

        self.assertEqual(active.font_family, 'Example Book')
        self.assertIs(active.font_weight, FontWeight.Light)
        self.assertEqual(
            [
                panel.fontWeightBox.itemData(index)
                for index in range(panel.fontWeightBox.count())
            ],
            [200, 300, 700],
        )

    def test_explicit_weight_change_removes_old_unsupported_weight(self):
        panel = self._make_panel()
        entry = FontEntry(
            'Example', 'Example', 'Example', 'custom',
            weights=[300, 500],
        )
        shared.FONT_REGISTRY = FontRegistry(custom_entries=[entry])
        active = FontFormat(
            font_family='Example',
            font_weight=FontWeight.Black,
        )
        panel.global_format = active
        panel.set_active_format(active)
        panel.update_font_entries([entry])

        self.assertGreaterEqual(
            panel.fontWeightBox.findData(int(FontWeight.Black)),
            0,
        )

        panel.on_font_weight_changed('font_weight', FontWeight.Medium)

        self.assertIs(active.font_weight, FontWeight.Medium)
        self.assertEqual(
            [
                panel.fontWeightBox.itemData(index)
                for index in range(panel.fontWeightBox.count())
            ],
            [300, 500, 700],
        )

    def test_picker_group_changes_storage_face_with_weight(self):
        panel = self._make_panel()
        faces = [
            FontFace(
                'Example Light', 'Example Light', 'Example Light',
                'Light', 300,
            ),
            FontFace(
                'Example Bold', 'Example Bold', 'Example Bold',
                'Bold', 700,
            ),
        ]
        entry = FontEntry(
            'Example', 'Example', 'Example Light', 'custom',
            weights=[300, 700], faces=faces, is_pseudo_group=True,
        )
        shared.FONT_REGISTRY = FontRegistry(custom_entries=[entry])
        active = FontFormat(
            font_family='Example Light', font_weight=FontWeight.Light,
        )
        panel.global_format = active
        panel.familybox.update_font_entries([entry])
        panel.set_active_format(active)

        panel.on_font_weight_changed('font_weight', FontWeight.Bold)

        self.assertEqual(active.font_family, 'Example Bold')
        self.assertIs(active.font_weight, FontWeight.Bold)

    def test_picker_group_face_and_weight_use_one_document_edit(self):
        faces = [
            FontFace(
                'DejaVu Sans', 'Example Light', 'DejaVu Sans',
                'Light', 300,
            ),
            FontFace(
                'DejaVu Serif', 'Example Bold', 'DejaVu Serif',
                'Bold', 700,
            ),
        ]
        entry = FontEntry(
            'Example', 'Example', 'DejaVu Sans', 'custom',
            weights=[300, 700], faces=faces, is_pseudo_group=True,
        )
        shared.FONT_REGISTRY = FontRegistry(custom_entries=[entry])
        block = TextBlock([0, 0, 300, 100])
        block._bounding_rect = [0, 0, 300, 100]
        block.translation = 'AB'
        block.font_family = 'DejaVu Sans'
        block.font_weight = FontWeight.Light
        item = TextBlkItem(block)
        self.addCleanup(item.deleteLater)
        item.startEdit()
        cursor = item.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        item.setTextCursor(cursor)

        panel = self._make_panel()
        panel.global_format = FontFormat()
        panel.textblk_item = item
        panel.familybox.update_font_entries([entry])
        active = item.get_fontformat()
        panel.set_active_format(active)
        pushed_steps = []
        item.push_undo_stack.connect(
            lambda count, formatting: pushed_steps.append(
                (count, formatting)
            )
        )

        with patch(
            'ballontranslator.ui.text_engine.formatting.commands.'
            'restore_canvas_view_focus'
        ):
            panel.on_font_weight_changed(
                'font_weight', FontWeight.Bold
            )

        self.assertEqual(len(pushed_steps), 1)
        self.assertGreater(pushed_steps[0][0], 0)
        self.assertTrue(pushed_steps[0][1])
        self.assertEqual(active.font_family, 'DejaVu Serif')
        self.assertIs(active.font_weight, FontWeight.Bold)
        formatted = QTextCursor(item.document())
        formatted.select(QTextCursor.SelectionType.Document)
        self.assertEqual(formatted.charFormat().font().family(), 'DejaVu Serif')
        self.assertIs(
            font_weight_from_qt(formatted.charFormat().fontWeight()),
            FontWeight.Bold,
        )

        item.document().undo()
        restored = QTextCursor(item.document())
        restored.select(QTextCursor.SelectionType.Document)
        self.assertEqual(restored.charFormat().font().family(), 'DejaVu Sans')
        self.assertIs(
            font_weight_from_qt(restored.charFormat().fontWeight()),
            FontWeight.Light,
        )

    def _sample_weight_registry(self, combined: bool) -> FontRegistry:
        styles = {'Light': 300, 'Bold': 700, 'Heavy': 950, 'Ultra': 950}
        families = ['Sample' + style for style in styles]
        if combined:
            families.append('Sample')
        database = SimpleNamespace(
            styles=lambda f: list(styles) if f == 'Sample' else [f[6:]],
            weight=lambda f, s: styles[s],
            isScalable=lambda *_: True,
        )
        with patch(
            'ballontranslator.utils.font_registry._system_font_names',
            side_effect=lambda db, f, s: [
                {'name_id': 1, 'value': f}, {'name_id': 16, 'value': 'Sample'},
            ],
        ):
            registry = build_font_registry(database, [], families)
            registry.entries()
        return registry

    def test_group_selection_preserves_each_fragments_weight(self) -> None:
        panel = self._make_panel()
        panel.global_format = FontFormat()
        combo = panel.familybox
        for combined in (True, False):
            shared.FONT_REGISTRY = registry = self._sample_weight_registry(combined)
            block = TextBlock([0, 0, 300, 100], translation='AB')
            block._bounding_rect = [0, 0, 300, 100]
            block.font_family = 'Other'
            block.rich_text = ('<span style="font-family:Other;font-weight:300">A</span>'
                               '<span style="font-family:Other;font-weight:700">B</span>')
            item = TextBlkItem(block)
            self.addCleanup(item.deleteLater)
            panel.set_textblk_item(item)
            panel.update_font_entries(registry.entries())
            with patch('ballontranslator.ui.text_engine.formatting.commands.restore_canvas_view_focus'):
                combo.setCurrentIndex(0)
                combo.activated.emit(0)
            cursor = QTextCursor(item.document())
            for pos, style, weight in ((1, 'Light', FontWeight.Light), (2, 'Bold', FontWeight.Bold)):
                cursor.setPosition(pos)
                font = cursor.charFormat().font()
                self.assertEqual(font.family(), 'Sample' if combined else 'Sample' + style)
                self.assertEqual(font_weight_from_qt(font.weight()), weight)
            item.document().undo()
            for pos in (1, 2):
                cursor.setPosition(pos)
                self.assertEqual(cursor.charFormat().font().family(), 'Other')

    def test_named_weights_switch_concrete_family_and_undo_together(self) -> None:
        base = 'Sample'
        shared.FONT_REGISTRY = registry = self._sample_weight_registry(combined=True)
        entries = registry.entries()
        block = TextBlock([0, 0, 300, 100], translation='AB')
        block._bounding_rect = [0, 0, 300, 100]
        block.font_family = 'SampleUltra'
        block.font_weight = FontWeight.Black
        item = TextBlkItem(block)
        self.addCleanup(item.deleteLater)
        item.startEdit()
        cursor = item.textCursor()
        cursor.select(QTextCursor.SelectionType.Document)
        item.setTextCursor(cursor)
        panel = self._make_panel()
        panel.global_format = FontFormat()
        panel.textblk_item = item
        panel.familybox.update_font_entries(entries)
        active = item.get_fontformat()
        panel.set_active_format(active)
        selector = panel.fontWeightBox
        self.assertEqual(panel.familybox.count(), 1)
        self.assertEqual(panel.familybox.currentText(), base)
        self.assertEqual(selector.currentText(), 'Ultra')
        self.assertEqual(panel.familybox.current_storage_family(), 'SampleUltra')
        heavy = selector.findText('Heavy')
        self.assertGreaterEqual(heavy, 0)
        self.assertEqual(selector.itemData(heavy), int(FontWeight.Black))
        with patch('ballontranslator.ui.text_engine.formatting.commands.restore_canvas_view_focus'):
            selector.setCurrentIndex(heavy)
            selector.activated.emit(heavy)
        self.assertEqual(active.font_family, 'SampleHeavy')
        self.assertIs(active.font_weight, FontWeight.Black)
        panel.update_font_entries(registry.entries())
        self.assertEqual(selector.currentText(), 'Heavy')
        self.assertEqual(panel.familybox.current_storage_family(), 'SampleHeavy')
        html = to_rich_text_html(item.document())
        restored = QTextDocument()
        load_rich_text_html(restored, html)
        self.assertEqual(QTextCursor(restored).charFormat().font().family(), 'SampleHeavy')
        item.document().undo()
        self.assertEqual(QTextCursor(item.document()).charFormat().font().family(), 'SampleUltra')

        # A saved base at the shared weight has no explicit face selection.
        panel.set_active_format(FontFormat(font_family=base, font_weight=FontWeight.Black))
        self.assertEqual(selector.currentText(), selector.tr('Black'))
        self.assertEqual(panel.familybox.current_storage_family(), base)
        panel.global_format = active = FontFormat(font_family='Other')
        panel.textblk_item = None
        panel.set_active_format(active)
        panel.familybox.on_fontfamily_edited('SampleUltra')
        panel.familybox.apply_fontfamily()
        self.assertEqual(active.font_family, 'SampleUltra')
        self.assertEqual(active.font_weight, FontWeight.Normal)

    def test_editable_family_resolves_display_name_and_rejects_unknowns(self):
        combo = FontFamilyComboBox()
        self.addCleanup(combo.deleteLater)
        entry = FontEntry(
            'Example Sans', 'Example Display', 'Example Sans', 'custom',
            aliases={'예제 산스'},
        )
        shared.FONT_REGISTRY = FontRegistry(custom_entries=[entry])
        combo.update_font_entries([entry])
        changes = []
        combo.param_changed.connect(lambda _name, value: changes.append(value))

        combo.setEditText('예제 산스')
        combo.apply_fontfamily()

        self.assertEqual(changes, ['Example Sans'])

        combo.set_current_family('Missing Legacy Font')
        combo.apply_fontfamily()
        combo.setEditText('Made Up Font')
        combo.apply_fontfamily()

        # Restoring an existing family is not a new user change, and an
        # invalid edit must not reapply it either.
        self.assertEqual(changes, ['Example Sans'])
        self.assertEqual(combo.currentText(), 'Missing Legacy Font')

    def test_bold_shortcut_toggles_native_weight_without_changing_synthetic_bold(self) -> None:
        panel = self._make_panel()
        effects = TextEffectStack(effects=(
            SyntheticBoldEffect(shape='rect', x=0.1, y=0.2),
        ))
        active = FontFormat(font_weight=FontWeight.Light, text_effects=effects)
        panel.global_format = active
        panel.set_active_format(active)
        panel.show()
        owner = SimpleNamespace(textPanel=SimpleNamespace(formatpanel=panel))

        for expected in (FontWeight.Bold, FontWeight.Normal):
            MainWindow.shortcutBold(owner)
            self.assertIs(active.font_weight, expected)
            self.assertIs(panel.fontWeightBox.weight(), expected)
            self.assertEqual(active.text_effects, effects)

        panel.hide()
        MainWindow.shortcutBold(owner)
        self.assertIs(active.font_weight, FontWeight.Normal)

    def test_bold_toggle_preserves_text_selection_and_native_undo(self) -> None:
        SW.canvas = Canvas()
        self.addCleanup(SW.canvas.deleteLater)
        self.addCleanup(SW.canvas.gv.deleteLater)
        block = TextBlock([0, 0, 300, 100], translation='AB')
        block._bounding_rect = [0, 0, 300, 100]
        block.fontformat.text_effects = TextEffectStack(effects=(SyntheticBoldEffect(shape='ellipse'),))
        item = TextBlkItem(block)
        self.addCleanup(item.deleteLater)
        item.startEdit()
        cursor = item.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)
        panel = self._make_panel()
        panel.global_format = FontFormat()
        panel.set_textblk_item(item)

        with patch('ballontranslator.ui.text_engine.formatting.commands.restore_canvas_view_focus'):
            panel.toggle_bold()

        self.assertEqual(item.textCursor().selectedText(), 'A')
        self.assertIs(font_weight_from_qt(item.textCursor().charFormat().fontWeight()), FontWeight.Bold)
        second = QTextCursor(item.document())
        second.setPosition(1)
        second.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        self.assertIs(font_weight_from_qt(second.charFormat().fontWeight()), FontWeight.Normal)
        self.assertEqual(item.fontformat.text_effects.synthetic_bold.shape, 'ellipse')
        item.document().undo()
        first = QTextCursor(item.document())
        first.setPosition(0)
        first.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
        self.assertIs(font_weight_from_qt(first.charFormat().fontWeight()), FontWeight.Normal)
        item.document().redo()
        self.assertIs(font_weight_from_qt(first.charFormat().fontWeight()), FontWeight.Bold)

    def test_explicit_weight_change_resolves_a_hidden_group_face(self):
        faces = [
            FontFace(
                'Example Light', 'Example Light', 'Example Light',
                'Light', 300,
            ),
            FontFace(
                'Example Bold', 'Example Bold', 'Example Bold',
                'Bold', 700,
            ),
        ]
        entry = FontEntry(
            'Example', 'Example', 'Example Light', 'custom',
            weights=[300, 700], faces=faces, is_pseudo_group=True,
        )
        shared.FONT_REGISTRY = FontRegistry(custom_entries=[entry])
        panel = self._make_panel()
        active = FontFormat(
            font_family='Example Light',
            font_weight=FontWeight.Light,
        )
        panel.global_format = active
        panel.set_active_format(active)

        panel.on_font_weight_changed('font_weight', FontWeight.Bold)

        self.assertEqual(active.font_family, 'Example Bold')
        self.assertIs(active.font_weight, FontWeight.Bold)

    def test_explicit_weight_change_canonicalizes_hidden_weight_family(self):
        base = FontEntry(
            'Example', 'Example', 'Example', 'system', weights=[300, 500]
        )
        light = FontEntry(
            'Example Light', 'Example Light', 'Example Light', 'system',
            weights=[300],
        )
        registry = FontRegistry(system_entries=[base, light])
        shared.FONT_REGISTRY = registry
        panel = self._make_panel()
        active = FontFormat(
            font_family='Example Light',
            font_weight=FontWeight.Light,
        )
        panel.global_format = active
        panel.familybox.update_font_entries(registry.entries())
        panel.set_active_format(active)

        self.assertEqual(
            [
                panel.fontWeightBox.itemData(index)
                for index in range(panel.fontWeightBox.count())
            ],
            [300, 500, 700],
        )

        panel.on_font_weight_changed('font_weight', FontWeight.Medium)

        self.assertEqual(active.font_family, 'Example')
        self.assertIs(active.font_weight, FontWeight.Medium)

    def test_weight_family_is_preserved_when_base_is_filtered_out(self):
        base = FontEntry(
            'Example', 'Example', 'Example', 'system', weights=[300, 500]
        )
        light = FontEntry(
            'Example Light', 'Example Light', 'Example Light', 'system',
            weights=[300],
        )
        registry = FontRegistry(system_entries=[base, light])
        shared.FONT_REGISTRY = registry
        panel = self._make_panel()
        active = FontFormat(
            font_family='Example Light',
            font_weight=FontWeight.Light,
        )
        panel.global_format = active
        panel.familybox.update_font_entries(
            registry.entries(excluded=['Example'])
        )
        panel.set_active_format(active)

        self.assertEqual(
            [
                panel.fontWeightBox.itemData(index)
                for index in range(panel.fontWeightBox.count())
            ],
            [300, 700],
        )

        panel.on_font_weight_changed('font_weight', FontWeight.Medium)

        self.assertEqual(active.font_family, 'Example Light')
        self.assertIs(active.font_weight, FontWeight.Medium)
        self.assertEqual(
            [
                panel.fontWeightBox.itemData(index)
                for index in range(panel.fontWeightBox.count())
            ],
            [300, 500, 700],
        )

    def test_selected_text_receives_only_the_new_weight(self):
        block = TextBlock([0, 0, 300, 100])
        block._bounding_rect = [0, 0, 300, 100]
        block.translation = 'AB'
        item = TextBlkItem(block)
        self.addCleanup(item.deleteLater)
        item.startEdit()
        cursor = item.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
        item.setTextCursor(cursor)

        item.setFontWeight(
            FontWeight.Black,
            set_selected=True,
            restore_cursor=True,
        )

        first = QTextCursor(item.document())
        first.setPosition(0)
        first.setPosition(1, QTextCursor.MoveMode.KeepAnchor)
        second = QTextCursor(item.document())
        second.setPosition(1)
        second.setPosition(2, QTextCursor.MoveMode.KeepAnchor)
        self.assertIs(
            font_weight_from_qt(first.charFormat().fontWeight()),
            FontWeight.Black,
        )
        self.assertIs(
            font_weight_from_qt(second.charFormat().fontWeight()),
            FontWeight.Normal,
        )

if __name__ == '__main__':
    unittest.main()
