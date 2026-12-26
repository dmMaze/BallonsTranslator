import re
import unicodedata
from bisect import bisect_right
from functools import lru_cache
from typing import List, NamedTuple, Optional, Tuple, Union

from qtpy.QtCore import QPointF, QRectF, QSizeF, Qt
from qtpy.QtGui import (
    QAbstractTextDocumentLayout,
    QBrush,
    QFont,
    QGlyphRun,
    QPainter,
    QTextBlock,
    QTextCharFormat,
    QTextDocument,
    QTextLayout,
    QTextLine,
    QTextOption,
    QTransform,
)

from ballontranslator.utils import shared as C
from ballontranslator.utils.config import pcfg
from ballontranslator.utils.fontformat import FontFormat, TextAlignment, VerticalAlignment
from .annotations import (
    FONT_FEATURES_AVAILABLE,
    emphasis_values,
    letter_spacing_value,
    text_combine_upright_ranges,
)
from .cache import KeyedLruCache
from .koharu_unicode import is_chinese_script_text, vertical_orientation
from .layout import (
    CharFontFormat,
    SceneTextLayout,
    _block_cursor_position,
    normalized_koharu_char_format,
    paint_context_without_selection_ranges,
)
from .rendering.emphasis import (
    draw_emphasis_marks,
    emphasis_ink_bounds,
    emphasis_margins,
)
from .rendering.glyph import (
    STROKE_ALIGNMENT_RANGE_LENGTH,
    draw_slanted_line,
    glyph_geometry,
    stroke_alignment_format,
)
from .rendering.indexing import (
    _grapheme_count,
    _grapheme_ranges,
    _utf16_char_at,
    _utf16_length,
    _utf16_slice,
)
from .rendering.tate_chu_yoko import (
    TateChuYokoRun,
    normalize_tate_chu_yoko_text,
    tate_chu_yoko_ink_bounds,
    tate_chu_yoko_natural_bounds,
    tate_chu_yoko_transform,
)
from .rendering.ruby import (
    RubyBlockMetrics,
    RubyPlacement,
    RubyUnitMetrics,
    clear_horizontal_ruby_layout,
    draw_ruby_placement,
    ruby_placement,
    ruby_side_margins,
    vertical_ruby_metrics,
)

PUNSET_HALF = {chr(i) for i in range(0x21, 0x7F)}

# JLREQ Appendix A and UAX #50 supply the Japanese punctuation classes.
# The alternate Roman mode retains the existing CLREQ colon/semicolon policy.
PUNSET_PAUSEORSTOP = {
    '。', '．', '，', '、', '：', '；', '！', '‼', '？', '⁇', '⁈', '⁉',
}
PUNSET_ALIGNCENTER = {'·', '・', '‧', '●', '•'}
# ASCII stops share the fullwidth placement convention, but not compact spacing.
PUNSET_ALIGNTOPRIGHT = PUNSET_PAUSEORSTOP | set('!?.,')
# ‶ pairs with either 〟 or ″ as the closing mark.
PUNSET_BRACKETL = {'「', '『', '“', '‘', '‶', '〝', '（', '《', '〈', '【', '〖', '〔', '［', '｛', '〘', '〚', '｟', '⦅', '«', '('}
PUNSET_BRACKETR = {'」', '』', '”', '’', '〟', '〞', '″', '）', '》', '〉', '】', '〗', '〕', '］', '｝', '〙', '〛', '｠', '⦆', '»', ')'}
PUNSET_BRACKET = PUNSET_BRACKETL.union(PUNSET_BRACKETR)
PUNSET_COMPACT = PUNSET_PAUSEORSTOP.union(PUNSET_BRACKET)

PUNSET_INSEPARABLE_REPEAT = {'—', '―', '‥', '…', '⋯'}
PUNSET_NONBRACKET = {
    '⸺', '…', '⋯', '～', '-', '–', '—', '＿', '﹏', '~',
    '〜', '‐', '゠', 'ー', '〰', '‑', '‒', '－', 'ｰ', '⸻', '⹀',
}
PUNSET_JAPANESE_SIDEWAYS = {'：', '；'}
_KOHARU_CENTRED_VERTICAL = frozenset((
    '‐', '〜', '゠', '–', '!', '?', '！', '？', '‼', '⁇', '⁈', '⁉',
    '・', '：', '；', '—', '―', '…', '‥', '·', '⋯', '～',
))
_KOHARU_CHINESE_STOPS = frozenset('，、。．')
_KOHARU_LATIN_BRACKETS = frozenset('()[]{}')
# Orientation additions must not change bearing or compact-spacing classes.
PUNSET_VERNEEDROTATE = (
    PUNSET_NONBRACKET
    | PUNSET_BRACKET
    | PUNSET_HALF
    | PUNSET_INSEPARABLE_REPEAT
    | set('＜＝＞‹›｢｣')
) - set('!?.,')
PUNSET_STANDARD_VERTICAL_ROMAN = (
    (PUNSET_VERNEEDROTATE - PUNSET_HALF)
    | PUNSET_NONBRACKET
    | PUNSET_JAPANESE_SIDEWAYS
    | set('()[]{}_<=>:;')
)
_STANDARD_SHAPED_ROTATION_CHARS = ''.join(
    sorted(PUNSET_STANDARD_VERTICAL_ROMAN)
)
_SHAPED_ROTATION_CHARS = ''.join(sorted(PUNSET_VERNEEDROTATE))
# The shared glyph cache owns full paths at layout-specific offsets. Vertical
# settlement needs only normalized bounds reusable across documents and lines.
LINE_INK_BOUNDS_CACHE_MAX_ENTRIES = 2048
_LINE_INK_BOUNDS_CACHE: KeyedLruCache[tuple, QRectF] = KeyedLruCache(
    LINE_INK_BOUNDS_CACHE_MAX_ENTRIES
)
# Layout-only format IDs share the private rendering range and are never saved.
TATE_CHU_YOKO_LAYOUT_FORMAT_PROPERTY = 0x100000 + 1243
_TATE_CHU_YOKO_WIDTH_FEATURES = {2: 'hwid', 3: 'twid', 4: 'qwid'}
_TATE_CHU_YOKO_HALF_WIDTH_PUNCTUATION_FEATURE = 'halt'

PUNSET_ROTATE_ALIGNL = {'」', '』', '”', '’', '〟', '〞', '″'}
PUNSET_ROTATE_ALIGNR = {'「', '『', '“', '‘', '‶', '〝'}

Dingbats_vertical_aligncenter = r'\u2700-\u275A\u2761-\u2767\u2776-\u27BF'
Miscellaneous_Symbols_Pattern = r'\u2600-\u26FF'  # align center in vertical mode

vertical_force_aligncentel_pattern = re.compile('[' + Dingbats_vertical_aligncenter + Miscellaneous_Symbols_Pattern + r'⁁⁂⁇⁈⁉⁊⁋⁎※⁑⁒⁕⁖⁘⁙⁛⁜‼‽]')


class _KoharuLine(QTextLine):
    """Keep Qt's text positions and expose the vertical glyph to every ink consumer.

    >>> issubclass(_KoharuLine, QTextLine)
    True
    """

    def __init__(self, line: QTextLine, glyph: int, size: float) -> None:
        super().__init__(line)
        self.glyph = glyph
        self.size = size

    def glyphRuns(self, from_: int = -1, length: int = -1) -> List[QGlyphRun]:
        runs = super().glyphRuns(from_, length)
        for run in runs:
            raw = run.rawFont()
            if self.size > 0 and raw.pixelSize() != self.size:
                raw.setPixelSize(self.size)
                run.setRawFont(raw)
            if self.glyph and len(runs) == 1 and from_ <= self.textStart() and len(run.glyphIndexes()) == 1:
                run.setGlyphIndexes([self.glyph])
        return runs


def koharu_vertical_groups(block: QTextBlock) -> Tuple[Tuple[Tuple[int, int, str], ...], set]:
    """Merge authored cells with itemize.rs's automatic TCY and upright words.

    >>> doc = QTextDocument('甲12乙!?')
    >>> koharu_vertical_groups(doc.firstBlock())[0]
    ((1, 2, ''), (4, 2, ''))
    """
    from .rendering.indexing import _utf16_boundaries

    text = block.text()
    offsets = _utf16_boundaries(text)
    groups = list(text_combine_upright_ranges(block))
    occupied = {pos for start, length, _ in groups for pos in range(start, start + length)}
    upright = set()
    for match in re.finditer(r'[!?！？]{2,3}|[A-Za-z0-9]+', text):
        word = match.group()
        start, end = offsets[match.start()], offsets[match.end()]
        if any(pos in occupied for pos in range(start, end)):
            continue
        if word[0] in '!?！？' or (word.isdigit() and len(word) <= 2):
            groups.append((start, end - start, ''))
        elif not word.isdigit() and (len(word) == 1 or word.isupper()):
            before = text[:match.start()].rstrip(' ')[-1:]
            after = text[match.end():].lstrip(' ')[:1]
            if not any('!' <= ch <= '~' and ch not in '!?' for ch in (before, after)):
                upright.update(range(start, end))
    return tuple(sorted(groups)), upright


def koharu_vertical_cell(fmt: CharFontFormat, text: str, upright: bool) -> Tuple[float, int, bool]:
    """Resolve a grapheme's advance, alternate glyph and direction together."""
    char = text[0]
    if char.isspace():
        return fmt.space_width, 0, False
    orientation = vertical_orientation(char)
    transformed = orientation in ('Tr', 'Tu') or char in '!?！？…‥⋯'
    alternate = fmt.vertical_glyph(char) if transformed else 0
    if upright or char in '!?！？' or '\ufe0f' in text or '\u20e3' in text:
        rotate = False
    elif orientation == 'Tr' or char in '…‥⋯':
        rotate = not alternate
    else:
        rotate = orientation == 'R'
    glyph = fmt.koharu_glyph_metrics(char, alternate)
    if glyph is None:
        return (fmt.font_metrics.horizontalAdvance(text) if rotate else fmt.em_px), 0, rotate
    advance = glyph.horizontal_advance if rotate else glyph.vertical_advance
    return advance, alternate, rotate


def _is_hangul(char: str) -> bool:
    """Identify Hangul bases, including decomposed and compatibility jamo.

    >>> _is_hangul('아'), _is_hangul('ᄋ'), _is_hangul('。')
    (True, True, False)
    """
    code = ord(char[0]) if char else 0
    return (
        0xAC00 <= code <= 0xD7A3
        or 0x1100 <= code <= 0x11FF
        or 0x3130 <= code <= 0x318F
        or 0xA960 <= code <= 0xA97F
        or 0xD7B0 <= code <= 0xD7FF
        or 0xFFA0 <= code <= 0xFFDC
    )


def _koharu_centred_character(
    text: str,
    char_index: int,
    char: str,
    chinese: bool,
) -> bool:
    """Mirror Koharu ``arrange::centred`` for one UTF-16 glyph cluster."""
    if not char:
        return False
    if chinese and char[0] in _KOHARU_CHINESE_STOPS:
        return True
    if char[0] == '.' and (
        _utf16_char_at(text, char_index + 1) == '.'
        or (char_index > 0
            and _utf16_char_at(text, char_index - 1) == '.')
    ):
        return True
    return char[0] in _KOHARU_CENTRED_VERTICAL


@lru_cache(maxsize=512)
def _is_non_fullwidth_roman(char: str) -> bool:
    """Return whether a glyph follows the item-wide Roman orientation.

    >>> _is_non_fullwidth_roman('A')
    True
    >>> _is_non_fullwidth_roman('Ａ')
    False
    """
    if char in PUNSET_HALF:
        return True
    if unicodedata.east_asian_width(char) in {'F', 'W'}:
        return False
    name = unicodedata.name(char, '')
    return name.startswith('LATIN ') or name.startswith('ROMAN NUMERAL ')


def _inseparable_punctuation_run(
    text: str,
    start: int,
) -> Optional[Tuple[int, int]]:
    """Return the UTF-16 start and columns of a repeated punctuation run.

    >>> _inseparable_punctuation_run(' ……', 0)
    (1, 2)
    >>> _inseparable_punctuation_run('—…', 0) is None
    True
    """
    text_length = _utf16_length(text)
    run_start = start
    while run_start < text_length:
        char = _utf16_char_at(text, run_start)
        if not char.isspace():
            break
        run_start += 2 if ord(char) > 0xFFFF else 1
    if run_start >= text_length:
        return None
    mark = _utf16_char_at(text, run_start)
    if mark not in PUNSET_INSEPARABLE_REPEAT:
        return None
    columns = 0
    offset = run_start
    while offset < text_length and _utf16_char_at(text, offset) == mark:
        columns += 1
        offset += 1
    if columns < 2:
        return None
    return run_start, columns


def _single_glyph_character(
    line: QTextLine,
    candidates: str,
) -> Optional[str]:
    """Return the encoded candidate matching a one-glyph shaped line.

    >>> _single_glyph_character(QTextLine(), '「') is None
    True
    """
    if not line.isValid():
        return None
    shaped = [
        (run, int(glyph_index))
        for run in line.glyphRuns()
        for glyph_index in run.glyphIndexes()
    ]
    if len(shaped) != 1 or shaped[0][1] == 0:
        return None
    run, glyph_index = shaped[0]
    raw_font = run.rawFont()
    if not raw_font.isValid():
        return None
    for char, candidate_index in zip(
        candidates,
        raw_font.glyphIndexesForString(candidates),
    ):
        if int(candidate_index) == glyph_index:
            return char
    return None


def _uncached_line_ink_bounds(
    line: QTextLine,
    space_shift: float = 0.0,
    start: Optional[int] = None,
    length: Optional[int] = None,
) -> QRectF:
    """Return shaped vector ink for one range normalized to the line origin.

    >>> callable(_uncached_line_ink_bounds)
    True
    """
    if start is None:
        start = line.textStart()
    if length is None:
        length = line.textLength()
    return glyph_geometry(
        line,
        start,
        length,
        QPointF(-line.x() - space_shift, -line.y()),
        QTransform(),
        0.0,
    ).bounds


def _line_ink_cache_key(
    line: QTextLine,
    space_shift: float,
    start: Optional[int] = None,
    length: Optional[int] = None,
) -> Optional[tuple]:
    """Describe exact shaped ink independently of line placement.

    >>> _line_ink_cache_key(QTextLine(), 0.0) is None
    True
    """
    if not line.isValid():
        return None
    if start is None:
        start = line.textStart()
    if length is None:
        length = line.textLength()
    origin_x = line.x() + space_shift
    origin_y = line.y()
    signature = []
    for run in line.glyphRuns(start, length):
        raw_font = run.rawFont()
        font_key = (type(raw_font), raw_font)
        try:
            hash(font_key)
        except (RuntimeError, TypeError, ValueError):
            return None
        signature.append((
            font_key,
            tuple(int(index) for index in run.glyphIndexes()),
            tuple(
                (
                    position.x() - origin_x,
                    position.y() - origin_y,
                )
                for position in run.positions()
            ),
        ))
    return tuple(signature)


def _line_ink_bounds(
    line: QTextLine,
    space_shift: float = 0.0,
    start: Optional[int] = None,
    length: Optional[int] = None,
) -> QRectF:
    """Return exact normalized ink without retaining live Qt layouts.

    >>> LINE_INK_BOUNDS_CACHE_MAX_ENTRIES > 0
    True
    """
    cache_key = _line_ink_cache_key(line, space_shift, start, length)
    if cache_key is None:
        return _uncached_line_ink_bounds(
            line, space_shift, start, length
        )
    cached = _LINE_INK_BOUNDS_CACHE.get_or_create(
        cache_key,
        _uncached_line_ink_bounds,
        line,
        space_shift,
        start,
        length,
    )
    return QRectF(cached)


class _PlainColumnLayout(NamedTuple):
    """Keep scalar placement inputs, never native QTextLine/QTextLayout handles."""

    key: tuple
    line_ranges: Tuple[Tuple[int, int], ...]
    line_y: Tuple[float, ...]
    advance: float
    shrink_height: float
    char_offsets: Tuple[Tuple[float, ...], ...]
    line_spaces: Tuple[Tuple[int, int, Tuple[float, ...], int], ...]
    char_records: Tuple[Tuple[int, Tuple[Tuple[str, Union[float, str]], ...]], ...]
    draw_offsets: Optional[Tuple[Tuple[float, float], ...]] = None


class VerticalTextDocumentLayout(SceneTextLayout):
    def __init__(self, doc: QTextDocument, fontformat: FontFormat):
        super().__init__(doc, fontformat)

        self.line_spaces_lst = []
        self.min_height = 0
        self.layout_left = 0
        self.has_selection = False

        self.need_ideal_width = True
        self.per_char_records = []
        self.text_combine_ranges = []
        self._tate_chu_yoko_runs: dict[Tuple[int, int], TateChuYokoRun] = {}
        self._ruby_metrics: List[RubyBlockMetrics] = []
        self._base_ink_bounds = QRectF()
        self._annotation_ink_bounds = QRectF()
        self._cursor_update_rect = QRectF()
        self._resize_layout_max_width = None
        self._resize_layout_available_height = None
        self._resize_layout_padding = None
        self._selection_geometry_cache = {}
        self._plain_column_cache: dict[int, _PlainColumnLayout] = {}
        self._plain_column_context: Optional[tuple] = None
        self._plain_column_reused: set[int] = set()
        self._plain_column_stroke_format = stroke_alignment_format()

    def _plain_column_formats(self, layout: QTextLayout) -> Optional[tuple]:
        formats = layout.formats()
        if not formats:
            return ()
        # The renderer's transparent alignment outline changes raster policy,
        # not column flow. Every other transient format keeps full Qt layout.
        if len(formats) != 1:
            return None
        entry = formats[0]
        if (
            entry.start != 0 or entry.length != STROKE_ALIGNMENT_RANGE_LENGTH
            or entry.format != self._plain_column_stroke_format
        ):
            return None
        return ((entry.start, entry.length, QTextCharFormat(entry.format)),)

    def _plain_column_key(
        self, block: QTextBlock, text: str, additional_formats: tuple,
    ) -> tuple:
        number = block.blockNumber()
        return (
            QTextBlock(block), block.revision(), text,
            block.blockFormat(), block.charFormat(),
            QFont(block.layout().font()),
            tuple(self.block_qcharfmt_lst[number]),
            tuple(self._block_fragment_ends[number]),
            additional_formats,
        )

    def _reuse_plain_column(self, block: QTextBlock, text: str) -> bool:
        """Place an unchanged single column from its original scalar inputs.

        >>> callable(VerticalTextDocumentLayout._reuse_plain_column)
        True
        """
        cached = self._plain_column_cache.get(block.blockNumber())
        if cached is None or self.render_delegate is not None or self.has_flow:
            return False
        # Transient outline ranges can make Qt announce a whole-document edit
        # for one changed character. Validate actual block inputs and live lines
        # rather than discarding the unchanged columns in that reported range.
        layout = block.layout()
        additional_formats = self._plain_column_formats(layout)
        if (
            layout.preeditAreaText() or additional_formats is None
            or layout.lineCount() != len(cached.line_ranges)
            or cached.key != self._plain_column_key(block, text, additional_formats)
        ):
            return False
        for number, (start, length) in enumerate(cached.line_ranges):
            line = layout.lineAt(number)
            if (
                not line.isValid() or line.textStart() != start
                or line.textLength() != length
            ):
                return False

        margin = self._effect_padding
        if block == self.document().firstBlock():
            self.x_offset_lst = [self.max_width - margin]
            self.y_offset_lst = []
        x_offset = self.x_offset_lst[-1]
        x_offset -= cached.advance
        # Reset absolute positions before the normal alignment/growth pass.
        # Translating old positions would accumulate Qt's fixed-point rounding.
        for number, ypos in enumerate(cached.line_y):
            layout.lineAt(number).setPosition(QPointF(x_offset, ypos))

        self.text_combine_ranges.append(())
        self._ruby_metrics.append(RubyBlockMetrics.empty())
        self.layout_left = x_offset
        self.shrink_width = max(
            self.max_width - self.layout_left - margin + 0.01,
            self.shrink_width,
        )
        self.shrink_height = max(
            cached.shrink_height + 0.01 - margin, self.shrink_height,
        )
        self.x_offset_lst.append(x_offset)
        self.y_offset_lst.append([list(offsets) for offsets in cached.char_offsets])
        self.line_spaces_lst.append([
            [trailing, leading, list(offsets), position]
            for trailing, leading, offsets, position in cached.line_spaces
        ])
        self.per_char_records.append({
            position: dict(record) for position, record in cached.char_records
        })
        self._plain_column_reused.add(block.blockNumber())
        return True

    def needs_vertical_rotation(self, char: str) -> bool:
        rotation_chars = (
            PUNSET_STANDARD_VERTICAL_ROMAN
            if self.fontformat.standard_vertical_roman_alignment
            else PUNSET_VERNEEDROTATE
        )
        return (
            char in rotation_chars
            or (
                not self.fontformat.standard_vertical_roman_alignment
                # ASCII is fully classified above; only extend to other Latin.
                and char not in PUNSET_HALF
                and _is_non_fullwidth_roman(char)
            )
        )

    def _line_orientation_char(
        self,
        line: QTextLine,
        source_char: str,
        text: str,
    ) -> str:
        """Use an encoded substitute glyph's existing punctuation rule."""
        if line.textLength() <= 1:
            return source_char
        if (
            self.needs_vertical_rotation(source_char)
            or _grapheme_count(text.strip()) <= 1
        ):
            return source_char
        candidates = (
            _STANDARD_SHAPED_ROTATION_CHARS
            if self.fontformat.standard_vertical_roman_alignment
            else _SHAPED_ROTATION_CHARS
        )
        return _single_glyph_character(line, candidates) or source_char

    def centers_vertical_glyph(self, char: str) -> bool:
        if char in PUNSET_PAUSEORSTOP:
            return self.fontformat.standard_vertical_roman_alignment
        if (
            self.fontformat.standard_vertical_roman_alignment
            and _is_non_fullwidth_roman(char)
        ):
            return True
        return (
            char in PUNSET_ALIGNCENTER
            or vertical_force_aligncentel_pattern.match(char) is not None
        )

    @property
    def align_right(self):
        return False

    def _translate_columns(self, x_shift: float) -> float:
        """Translate every settled vertical-layout x coordinate together."""
        if abs(x_shift) <= 1e-9:
            return 0.0
        applied_shift: Optional[float] = None
        block = self.document().firstBlock()
        while block.isValid():
            layout = block.layout()
            for line_number in range(layout.lineCount()):
                line = layout.lineAt(line_number)
                position = line.position()
                before = position.x()
                line_shift = (
                    x_shift
                    if applied_shift is None
                    else applied_shift
                )
                position.setX(before + line_shift)
                line.setPosition(position)
                if applied_shift is None:
                    # Keep every derived coordinate on QTextLine's actual
                    # 26.6 fixed-point movement, not the requested float.
                    applied_shift = line.position().x() - before
            block = block.next()
        if applied_shift is None:
            applied_shift = x_shift
        self.x_offset_lst = [
            x_offset + applied_shift for x_offset in self.x_offset_lst
        ]
        self.layout_left += applied_shift
        return applied_shift

    def _column_content_width(self) -> float:
        if not self.x_offset_lst:
            return 0.0
        return max(0.0, self.x_offset_lst[0] - self.layout_left)

    def _alignment_column_shift(self) -> float:
        if self.has_flow:
            return 0.0
        slack = max(0.0, self.available_width - self._column_content_width())
        if self.fontformat.alignment == TextAlignment.Left:
            target_left = self._effect_padding
        elif self.fontformat.alignment == TextAlignment.Center:
            target_left = self._effect_padding + slack / 2
        else:
            target_left = self._effect_padding + slack
        return target_left - self.layout_left

    def apply_alignment(self) -> bool:
        """Translate settled columns without reshaping or resizing the box."""
        if self.has_flow:
            return False
        x_shift = self._alignment_column_shift()
        if abs(x_shift) <= 1e-9:
            return False
        self._begin_layout_generation()
        self._selection_geometry_cache.clear()
        self._translate_columns(x_shift)
        self._refresh_base_ink_bounds()
        self._refresh_annotation_ink_bounds()
        return True

    def spacing_change_height_growth(
        self,
        selection_start: int,
        selection_end: int,
        value: float,
    ) -> float:
        """Return height needed to keep a tight single column from wrapping.

        Multi-column blocks retain their fixed-area reflow behavior. This
        narrowly covers point-like vertical items whose current content was
        squeezed to exactly one column.

        >>> callable(VerticalTextDocumentLayout.spacing_change_height_growth)
        True
        """
        if selection_end <= selection_start:
            return 0.0

        column_x = None
        maximum_bottom = self._effect_padding
        spacing_delta = 0.0
        final_line_delta = 0.0
        final_positive_spacing = 0.0
        block = self.document().firstBlock()
        while block.isValid():
            block_number = block.blockNumber()
            text = block.text()
            text_length = _utf16_length(text)
            text_layout = block.layout()
            for line_number in range(text_layout.lineCount()):
                line = text_layout.lineAt(line_number)
                if not line.isValid() or line.textLength() <= 0:
                    continue
                if column_x is None:
                    column_x = line.x()
                elif abs(line.x() - column_x) > 1e-6:
                    return 0.0

                _trailing, leading, offsets, line_position = (
                    self.line_spaces_lst[block_number][line_number]
                )
                if offsets:
                    maximum_bottom = max(maximum_bottom, offsets[-1])
                char_position = min(
                    line_position + leading,
                    text_length - 1,
                )
                document_position = block.position() + char_position
                if char_position < 0:
                    continue

                char_format = self.get_char_fontfmt(
                    block_number, char_position
                )
                old_value = char_format.letter_spacing
                record = self._line_record(block, line_number)
                spacing_unit = record.get(
                    'text_combine_height',
                    (char_format.em_px if self.koharu_plan is not None
                     else char_format.tbr.height()),
                )
                final_line_delta = 0.0
                final_positive_spacing = max(
                    spacing_unit * (old_value - 1.0), 0.0
                )
                if not (
                    selection_start <= document_position < selection_end
                ):
                    continue

                line_delta = spacing_unit * (value - old_value)
                spacing_delta += line_delta
                final_line_delta = line_delta
            block = block.next()

        available_bottom = self.available_height + self._effect_padding
        # The final glyph's positive trailing advance never forces another
        # line, so it is existing slack rather than required fit height.
        unused_height = max(
            0.0,
            available_bottom - maximum_bottom + final_positive_spacing,
        )
        growth = max(
            0.0,
            spacing_delta - final_line_delta - unused_height,
        )
        # Match minSize()'s guard against Qt's fractional metric rounding.
        return 0.0 if growth <= 1e-6 else growth + 0.01

    def invalidate_native_metrics(self) -> None:
        """Discard columns shaped before a font database change."""
        self._plain_column_cache.clear()
        self.reLayoutEverything()

    def reLayout(self) -> None:
        self._begin_layout_generation()
        doc = self.document()
        option = doc.defaultTextOption()
        device = self.paintDevice()
        device_metrics = (
            None if device is None else
            (device, device.logicalDpiX(), device.logicalDpiY(), device.devicePixelRatioF())
        )
        context = (
            doc.blockCount(), QFont(doc.defaultFont()),
            self.available_height, self._effect_padding,
            self.line_spacing, self.linespacing_type,
            self.layout_letter_spacing(),
            self.fontformat.standard_vertical_roman_alignment,
            pcfg.compact_vertical_punctuation_spacing,
            option.alignment(), option.textDirection(), option.flags(),
            option.useDesignMetrics(), option.tabStopDistance(),
            tuple((tab.position, tab.type, tab.delimiter) for tab in option.tabs()),
            device_metrics,
        )
        if context != self._plain_column_context:
            self._plain_column_cache.clear()
            self._plain_column_context = context
        self._plain_column_reused.clear()
        self._selection_geometry_cache.clear()
        doc_margin = self._effect_padding
        for _ in self.flow_layout_passes(vertical=True):
            self.min_height = 0
            self.layout_left = 0
            self.line_spaces_lst = []
            self.per_char_records = []
            self.text_combine_ranges = []
            self._tate_chu_yoko_runs.clear()
            self._ruby_metrics = []
            self.shrink_height = 0
            self.shrink_width = 0
            self.text_padding = 0
            block = doc.firstBlock()
            while block.isValid():
                self.layoutBlock(block)
                block = block.next()

        enlarged = False
        x_shift = 0
        if self.layout_left < doc_margin and not self.has_flow and self.allow_frame_growth:
            x_shift = doc_margin - self.layout_left
            self.max_width += x_shift
            self.available_width = self.max_width - 2*doc_margin
            enlarged = True
        if self.min_height - doc_margin > self.available_height and not self.has_flow and self.allow_frame_growth:
            self.available_height = self.min_height - doc_margin
            self.max_height = self.available_height + doc_margin * 2
            enlarged = True
        if enlarged:
            self._emit_size_enlarged()
        self._translate_columns(x_shift)
        self._translate_columns(self._alignment_column_shift())
        self.updateDrawOffsets()
        self._align_column_ink()
        self._refresh_base_ink_bounds()
        self._refresh_annotation_ink_bounds()
        # A contour layout cannot seed the rectangular resize shortcut after disabling it.
        self._resize_layout_max_width = self.max_width if not self.has_flow else None
        self._resize_layout_available_height = self.available_height
        self._resize_layout_padding = self._effect_padding
        self.documentSizeChanged.emit(QSizeF(self.max_width, self.max_height))

    def _align_column_ink(self) -> None:
        """Align column ink while keeping caret and whitespace cells attached.

        >>> callable(VerticalTextDocumentLayout._align_column_ink)
        True
        """
        alignment = self.fontformat.vertical_alignment
        # Koharu slots already bake inline alignment into each column's top.
        if self.koharu_plan is not None:
            return
        # Overset columns remain editable and must follow the selected alignment.
        if not self.has_flow and alignment == VerticalAlignment.Top:
            return
        columns: dict[float, list[tuple[QTextBlock, int]]] = {}
        bounds: dict[float, QRectF] = {}
        block = self.document().firstBlock()
        while block.isValid():
            layout = block.layout()
            for number in range(layout.lineCount()):
                source = layout.lineAt(number)
                x = source.x()
                columns.setdefault(x, []).append((block, number))
                placement = self.vertical_line_placement(block, number)
                if placement is not None:
                    line, offset, orientation = placement
                    ink = glyph_geometry(line, line.textStart(), line.textLength(), offset, orientation, 0.).bounds
                    if not ink.isEmpty():
                        bounds[x] = bounds.get(x, QRectF()).united(ink)
            block = block.next()
        fraction = int(alignment) / 2
        if not self.has_flow:
            anchor = self._effect_padding + self.available_height * fraction
        else:
            # Iterate in document order so empty columns still consume their band.
            anchor = self._flow_anchor([bounds[x].height() if x in bounds else 0. for x in columns])
        for x, entries in columns.items():
            ink = bounds.get(x)
            if ink is None:
                if not self.has_flow:
                    continue
                block, number = entries[0]
                shift = anchor - block.layout().lineAt(number).y()
            else:
                shift = anchor - ink.top() - ink.height() * fraction
            for block, number in entries:
                line = block.layout().lineAt(number)
                before = line.y()
                line.setPosition(QPointF(x, before + shift))
                actual = line.y() - before
                offsets = self.line_spaces_lst[block.blockNumber()][number][2]
                offsets[:] = [value + actual for value in offsets]
        if self.flow_overflow and self.flow_line > len(self.flow_slots) and bounds:
            # The planned slots omit overflow columns; align the full group.
            left = min(ink.left() for ink in bounds.values())
            right = max(ink.right() for ink in bounds.values())
            slack = self.available_width - (right - left)
            target = self._effect_padding + slack / 2
            self._translate_columns(target - left)

    def reLayoutForResize(self):
        """Translate a width-only resize; height changes still reflow columns."""
        if (
            self.has_flow
            or self._resize_layout_max_width is None
            or self.available_height
            != self._resize_layout_available_height
            or self._effect_padding != self._resize_layout_padding
        ):
            self.reLayout()
            return
        width_shift = self.max_width - self._resize_layout_max_width
        if width_shift == 0:
            self.documentSizeChanged.emit(
                QSizeF(self.max_width, self.max_height)
            )
            return
        if self.available_width + 1e-9 < self._column_content_width():
            # The normal path enforces the content's minimum column width.
            self.reLayout()
            return

        column_shift = self._alignment_column_shift()
        if abs(column_shift) > 1e-9:
            self._begin_layout_generation()
            self._translate_columns(column_shift)
            self._refresh_base_ink_bounds()
            self._refresh_annotation_ink_bounds()
        self._resize_layout_max_width = self.max_width
        self.documentSizeChanged.emit(QSizeF(self.max_width, self.max_height))

    def updateDrawOffsets(self) -> None:
        if self._is_painting_stroke and len(self._draw_offset) > 0:
            return
        self._draw_offset.clear()
        doc = self.document()
        block = doc.firstBlock()
        custom_rendering = self.render_delegate is not None
        koharu_metrics = self.koharu_plan is not None
        if koharu_metrics:
            chinese = is_chinese_script_text(doc.toPlainText())
        else:
            chinese = False

        while block.isValid():
            blk_no = block.blockNumber()
            cached = self._plain_column_cache.get(blk_no)
            if (
                not custom_rendering and blk_no in self._plain_column_reused
                and cached is not None and cached.draw_offsets is not None
            ):
                # Normalized ink/font offsets are independent of the column's
                # final x coordinate. Only this pass's validated reuse qualifies.
                self._draw_offset.append([
                    list(offsets) for offsets in cached.draw_offsets
                ])
                block = block.next()
                continue
            _draw_offsets = []
            self._draw_offset.append(_draw_offsets)
            hangul_baselines = {}

            layout = block.layout()
            blk_text = block.text()
            has_text_combine = bool(self.text_combine_ranges[blk_no])
            utf16_indexing = (
                custom_rendering
                or has_text_combine
                or _utf16_length(blk_text) != len(blk_text)
            )
            blk_text_len = (
                _utf16_length(blk_text) if utf16_indexing else len(blk_text)
            )

            line_spaces_lst = self.line_spaces_lst[blk_no]
            char_records = self.per_char_records[blk_no]

            for ii in range(layout.lineCount()):
                xy_offsets = [0, 0]
                _draw_offsets.append(xy_offsets)

                line = layout.lineAt(ii)
                if line.textLength() == 0:
                    continue
                if self.is_tate_chu_yoko_line(block, ii):
                    # The run-level transform performs all cell alignment.
                    continue
                num_rspaces, num_lspaces, _, line_pos  = line_spaces_lst[ii]
                char_idx = min(line_pos + num_lspaces, blk_text_len - 1)
                if char_idx < 0:
                    continue

                char = (
                    _utf16_char_at(blk_text, char_idx)
                    if utf16_indexing
                    else blk_text[char_idx]
                )
                cfmt = self.get_char_fontfmt(blk_no, char_idx)
                cell_height = cfmt.tbr.height()
                record = char_records.get(char_idx, {})
                # IME preedit can leave punctuation metrics without a settled column width.
                line_width = record.get('line_width', -1)
                if line_width < 0:
                    line_width = cfmt.tbr.width()
                char = record.get('orientation_char', char)
                base_width = record.get('base_width', line_width)
                left_margin = record.get('left_margin', 0.0)
                compact_advance = record.get('compact_punctuation_advance')
                compact_leading_trim = record.get(
                    'compact_punctuation_leading_trim', 0.0
                )

                space_shift = 0
                if num_lspaces > 0:
                    space_shift = num_lspaces * cfmt.space_width
                if koharu_metrics:
                    font_metrics = cfmt.koharu_metrics()
                    glyph_metrics = cfmt.koharu_glyph_metrics(char, record.get('vertical_glyph', 0))
                    slot_width = float(record.get('koharu_slot_width', 0.0))
                    if (
                        font_metrics is not None
                        and glyph_metrics is not None
                        and slot_width > 0.0
                    ):
                        column_centre = line.x() + slot_width * 0.5
                        pen = line.y() + space_shift
                        ascent = font_metrics.ascent
                        descent = font_metrics.descent
                        centre = (ascent - descent) * 0.5
                        ink = glyph_metrics.ink
                        centred = _koharu_centred_character(
                            blk_text, char_idx, char, chinese,
                        )
                        middle = chinese and bool(
                            char and char[0] in _KOHARU_CHINESE_STOPS
                        )
                        if record.get('sideways'):
                            bracket = bool(
                                char and char[0] in _KOHARU_LATIN_BRACKETS
                            )
                            if ink is not None and (centred or bracket):
                                target_x = (
                                    column_centre
                                    - (ink[2] + ink[3]) * 0.5
                                )
                            else:
                                target_x = (
                                    column_centre - font_metrics.em_centre
                                )
                            target_y = pen
                            # The orientation transform rotates around the
                            # QTextLine anchor. Solve its inverse so the glyph
                            # baseline origin lands on Koharu's (x, pen).
                            xy_offsets[0] = target_y - line.y()
                            xy_offsets[1] = (
                                line.x() - target_x - line.ascent()
                            )
                        else:
                            if ink is not None and centred:
                                ink_centre_x = (ink[0] + ink[1]) * 0.5
                                ink_centre_up = (ink[2] + ink[3]) * 0.5
                                target_x = (
                                    column_centre
                                    - ink_centre_x
                                    - ink_centre_up * font_metrics.lean
                                )
                                target_y = (
                                    pen
                                    + glyph_metrics.vertical_advance * 0.5
                                    + ink_centre_up
                                    if middle
                                    else pen + glyph_metrics.vertical_origin
                                )
                            else:
                                # vmtx/VORG supply the vertical origin; a
                                # font without vertical metrics falls back to
                                # the horizontal advance midpoint at hhea
                                # ascent. HarfBuzz's offsets negate both axes.
                                target_x = (
                                    column_centre
                                    - glyph_metrics.horizontal_advance * 0.5
                                    - centre * font_metrics.lean
                                )
                                target_y = (
                                    pen + glyph_metrics.vertical_origin
                                )
                            xy_offsets[0] = target_x - line.x()
                            xy_offsets[1] = (
                                target_y - line.y() - line.ascent()
                            )
                        continue
                # Whitespace owns vertical cells, never horizontal ink
                # centering, even if its raw font exposes a glyph outline.
                ink_start = line.textStart() + num_lspaces
                ink_length = max(
                    0,
                    line.textLength() - num_lspaces - num_rspaces,
                )

                if self.needs_vertical_rotation(char):
                    char = (
                        _utf16_char_at(blk_text, char_idx)
                        if utf16_indexing
                        else blk_text[char_idx]
                    )
                    if char.isalpha() and _is_non_fullwidth_roman(char):
                        xoff = 0
                        yoff = (
                            -line.ascent()
                            - (base_width - cfmt.font_metrics.capHeight()) / 2
                        )

                    else:   # () （）
                        non_bracket_br = _line_ink_bounds(
                            line, space_shift, ink_start, ink_length
                        )
                        yoff = (
                            -non_bracket_br.top()
                            - non_bracket_br.height()
                        )
                        if compact_leading_trim > 0:
                            # A half-cell trim can exceed the font's actual
                            # leading bearing; never move bracket ink above it.
                            xoff = max(
                                -compact_leading_trim, -non_bracket_br.left()
                            )
                        elif char in PUNSET_BRACKETL:
                            if ii == 0:
                                xoff = -non_bracket_br.left()
                            else:
                                xoff = 0
                        else:
                            xoff = -non_bracket_br.left()

                        if char in PUNSET_ROTATE_ALIGNL:
                            yoff = yoff
                        elif char in PUNSET_ROTATE_ALIGNR:
                            yoff -= base_width - non_bracket_br.height()
                        else:
                            yoff -= (
                                base_width - non_bracket_br.height()
                            ) / 2
                    yoff -= left_margin

                else:
                    standard_roman = (
                        self.fontformat.standard_vertical_roman_alignment
                        and not koharu_metrics
                        and _is_non_fullwidth_roman(char)
                    )
                    if standard_roman:
                        tight_rect = _line_ink_bounds(
                            line, space_shift, ink_start, ink_length
                        )
                        xoff = (
                            -tight_rect.left()
                            + (base_width - tight_rect.width()) / 2
                        )
                        yoff = (
                            -tight_rect.top()
                            + (
                                (
                                    compact_advance
                                    if compact_advance is not None
                                    else cell_height
                                )
                                - tight_rect.height()
                            ) / 2
                        )
                    else:
                        act_rect = _line_ink_bounds(
                            line, space_shift, ink_start, ink_length
                        )
                        if self.centers_vertical_glyph(char):
                            xoff = (
                                -act_rect.left()
                                + (base_width - act_rect.width()) / 2
                            )
                            yoff = (
                                -act_rect.top()
                                + (
                                    (
                                        compact_advance
                                        if compact_advance is not None
                                        else cell_height
                                    )
                                    - act_rect.height()
                                ) / 2
                            )
                        elif char in PUNSET_ALIGNTOPRIGHT:
                            # CLREQ's Mainland convention places stop marks at
                            # the upper-right of their full character frame.
                            xoff = (
                                -act_rect.left()
                                + base_width
                                - act_rect.width()
                            )
                            yoff = -act_rect.top()
                        else:
                            yoff = min(
                                cfmt.br.top() - cfmt.tbr.top(),
                                -cfmt.tbr.top() - line.ascent(),
                            )
                            xoff = (
                                -act_rect.left()
                                + (base_width - act_rect.width()) / 2
                            )

                        if _is_hangul(char):
                            # Use the shaped advance to preserve bearings even
                            # when leading spaces have another font or size.
                            start_x = self._line_cursor_x(line, ink_start)
                            end_x = self._line_cursor_x(line, ink_start + ink_length)
                            xoff = (
                                (base_width - abs(end_x - start_x)) / 2
                                - min(start_x, end_x) + line.x() + space_shift
                            )
                            # A larger font must not shift smaller syllables
                            # sharing its column. These metric fonts are read-only.
                            baseline = hangul_baselines.setdefault(
                                (line.x(), cfmt.font), {'shift': 0.0, 'offsets': []}
                            )
                            baseline['shift'] = max(
                                baseline['shift'], -act_rect.top() - yoff
                            )
                            baseline['offsets'].append(xy_offsets)

                    xoff += left_margin

                    if num_lspaces > 0:
                        xoff -= space_shift
                        yoff += space_shift

                xy_offsets[0], xy_offsets[1] = xoff, yoff
            # Equal fonts share a correction within their column, keeping the
            # original baseline differences. Flow and Ruby units stay unchanged.
            for baseline in hangul_baselines.values():
                for offsets in baseline['offsets']:
                    offsets[1] += baseline['shift']
            if cached is not None and not custom_rendering:
                self._plain_column_cache[blk_no] = cached._replace(
                    draw_offsets=tuple(tuple(offsets) for offsets in _draw_offsets),
                )
            block = block.next()

    def _line_record(
        self,
        block: QTextBlock,
        line_number: int,
    ) -> dict:
        layout = block.layout()
        line = layout.lineAt(line_number)
        if not line.isValid():
            return {}
        block_number = block.blockNumber()
        if not 0 <= block_number < len(self.per_char_records):
            return {}
        _trailing, leading, _offsets, line_position = self.line_spaces_lst[
            block_number
        ][line_number]
        # Column metrics belong to the visible run after native leading spaces.
        char_position = min(
            line_position + leading, max(0, block.length() - 2),
        )
        return self.per_char_records[block_number].get(char_position, {})

    def is_tate_chu_yoko_line(
        self,
        block: QTextBlock,
        line_number: int,
    ) -> bool:
        """Return whether one vertical layout line is a combined run."""
        return 'text_combine_height' in self._line_record(block, line_number)

    @staticmethod
    def _line_cursor_x(line: QTextLine, position: int) -> float:
        value = line.cursorToX(position)
        if isinstance(value, (tuple, list)):
            value = value[0]
        return float(value)

    def _vertical_line_cells(
        self,
        block: QTextBlock,
        line_number: int,
    ) -> List[Tuple[int, int, float, float, bool]]:
        """Return logical cells using the line's settled vertical boundaries.

        Cells use block-local UTF-16 ranges. The final boolean distinguishes
        whitespace whose geometry Qt does not paint at its vertical position.

        >>> callable(VerticalTextDocumentLayout._vertical_line_cells)
        True
        """
        layout = block.layout()
        line = layout.lineAt(line_number)
        if not line.isValid() or line.textLength() <= 0:
            return []
        trailing, leading, offsets, line_position = self.line_spaces_lst[
            block.blockNumber()
        ][line_number]
        text_length = line.textLength()
        if line_position + text_length > _utf16_length(block.text()):
            return []

        # An all-whitespace QTextLine reports the same run as both leading
        # and trailing. Keep one cell per authored code unit.
        if leading >= text_length and trailing >= text_length:
            count = min(text_length, max(0, len(offsets) - 1))
            return [
                (
                    line_position + index,
                    line_position + index + 1,
                    offsets[index],
                    offsets[index + 1],
                    True,
                )
                for index in range(count)
            ]

        cells = []
        leading = min(leading, text_length)
        trailing = min(trailing, text_length - leading)
        required_boundaries = leading + trailing + 2
        if len(offsets) < required_boundaries:
            return []

        for index in range(leading):
            cells.append((
                line_position + index,
                line_position + index + 1,
                offsets[index],
                offsets[index + 1],
                True,
            ))

        content_start = line_position + leading
        content_length = text_length - leading - trailing
        content_top = offsets[leading]
        content_bottom = offsets[leading + 1]
        if trailing:
            content_bottom -= self._line_record(
                block, line_number
            ).get('ruby_trailing_gap', 0.0)
        if content_length > 0:
            content = _utf16_slice(
                block.text(), content_start, content_length
            )
            graphemes = _grapheme_ranges(content)
            if graphemes:
                run_height = max(content_bottom - content_top, 0.0)
                cell_height = run_height / len(graphemes)
                char = _utf16_char_at(block.text(), content_start)
                char = self._line_record(block, line_number).get(
                    'orientation_char', char
                )
                if (len(graphemes) > 1 and self.koharu_plan is None
                        and self.needs_vertical_rotation(char)):
                    char_format = self.get_char_fontfmt(
                        block.blockNumber(), content_start
                    )
                    if char_format is not None:
                        natural_height = char_format.punc_rect(char)[0].width()
                        cell_height = min(cell_height, natural_height)
                for index, (start, end) in enumerate(graphemes):
                    bottom = (
                        content_bottom
                        if index == len(graphemes) - 1
                        else content_top + (index + 1) * cell_height
                    )
                    cells.append((
                        content_start + start,
                        content_start + end,
                        content_top + index * cell_height,
                        bottom,
                        False,
                    ))
            else:
                cells.append((
                    content_start,
                    content_start + content_length,
                    content_top,
                    content_bottom,
                    False,
                ))

        trailing_start = content_start + content_length
        boundary_index = leading + 1
        for index in range(trailing):
            cells.append((
                trailing_start + index,
                trailing_start + index + 1,
                offsets[boundary_index + index],
                offsets[boundary_index + index + 1],
                True,
            ))
        return cells

    def _vertical_line_width(
        self,
        block: QTextBlock,
        line_number: int,
    ) -> float:
        _trailing, leading, _offsets, line_position = self.line_spaces_lst[
            block.blockNumber()
        ][line_number]
        char_position = min(
            line_position + leading,
            max(0, _utf16_length(block.text()) - 1),
        )
        # Empty blocks have no character-format fragment, but layoutBlock()
        # still records the real width of their editable column.
        record = self.per_char_records[block.blockNumber()].get(
            char_position, {}
        )
        line_width = record.get('line_width')
        if line_width is not None:
            return max(0.0, line_width)
        char_format = self.get_char_fontfmt(
            block.blockNumber(), char_position
        )
        if char_format is None:
            return max(0.0, self.block_ideal_width[block.blockNumber()])
        return max(0.0, char_format.tbr.width())

    @staticmethod
    def _line_has_selection(
        block: QTextBlock,
        line: QTextLine,
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> bool:
        line_start = line.textStart()
        line_end = line_start + line.textLength()
        for selection in context.selections:
            if not selection.cursor.hasSelection():
                continue
            start = selection.cursor.selectionStart() - block.position()
            end = selection.cursor.selectionEnd() - block.position()
            if line_start < end and line_end > start:
                return True
        return False

    @staticmethod
    def _selection_foreground_context(
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> QAbstractTextDocumentLayout.PaintContext:
        copied = QAbstractTextDocumentLayout.PaintContext()
        copied.clip = QRectF(context.clip)
        copied.cursorPosition = context.cursorPosition
        copied.palette = context.palette
        selections = []
        for selection in context.selections:
            foreground_selection = QAbstractTextDocumentLayout.Selection()
            foreground_selection.cursor = selection.cursor
            foreground_selection.format = QTextCharFormat(selection.format)
            foreground_selection.format.clearBackground()
            selections.append(foreground_selection)
        # Qt exposes PaintContext.selections as a copied list on some
        # bindings, so mutating the getter silently loses every selection.
        copied.selections = selections
        return copied

    def _vertical_selection_backgrounds(
        self,
        block: QTextBlock,
        line_number: int,
        context: QAbstractTextDocumentLayout.PaintContext,
        cells: List[Tuple[int, int, float, float, bool]],
    ) -> List[Tuple[QRectF, QBrush]]:
        if not cells:
            return []
        line = block.layout().lineAt(line_number)
        width = self._vertical_line_width(block, line_number)
        backgrounds = []
        for selection in context.selections:
            if not selection.cursor.hasSelection():
                continue
            selection_start = selection.cursor.selectionStart()
            selection_end = selection.cursor.selectionEnd()
            brush = selection.format.background()
            if brush.style() == Qt.BrushStyle.NoBrush:
                continue
            for start, end, top, bottom, _is_space in cells:
                absolute_start = block.position() + start
                absolute_end = block.position() + end
                if (
                    selection_start < absolute_end
                    and selection_end > absolute_start
                ):
                    backgrounds.append((
                        QRectF(line.x(), top, width, bottom - top),
                        brush,
                    ))
        return backgrounds

    def tate_chu_yoko_cell_rect(
        self,
        block: QTextBlock,
        line_number: int,
    ) -> Optional[QRectF]:
        """Return the untransformed vertical cell reserved for a run."""
        record = self._line_record(block, line_number)
        cell_width = record.get('text_combine_width')
        cell_height = record.get('text_combine_height')
        if cell_width is None or cell_height is None:
            return None
        line = block.layout().lineAt(line_number)
        if 'koharu_slot_width' in record:
            left = line.x() + (record['koharu_slot_width'] - cell_width) * .5
            return QRectF(left, line.y(), cell_width, cell_height)
        base_width = record.get('base_width', cell_width)
        left_margin = record.get('left_margin', 0.0)
        line_width = record.get('line_width', base_width)
        cell_left = (
            line.x() + left_margin + (base_width - cell_width) / 2
        )
        if cell_width <= line_width:
            # Use an occupied annotation-side margin before Tate ink overhangs.
            cell_left = max(
                line.x(),
                min(cell_left, line.x() + line_width - cell_width),
            )
        return QRectF(
            cell_left,
            line.y(),
            cell_width,
            cell_height,
        )

    def annotation_ink_bounds(self) -> QRectF:
        """Return cached Tate-chu-yoko, Ruby, and emphasis ink."""
        return QRectF(self._annotation_ink_bounds)

    def base_ink_bounds(self) -> QRectF:
        """Return cached ink for base lines with non-native orientation."""
        return QRectF(self._base_ink_bounds)

    def _refresh_base_ink_bounds(self) -> None:
        """Cache vertical ink that can extend beyond the logical frame.

        Bubble flow keeps its frame even when upright columns overflow. Normal
        layout grows its frame, but rotated lines and Hangul can still overhang.

        >>> callable(VerticalTextDocumentLayout._refresh_base_ink_bounds)
        True
        """
        bounds = QRectF()
        block = self.document().firstBlock()
        while block.isValid():
            text_layout = block.layout()
            block_text = block.text()
            for line_number in range(text_layout.lineCount()):
                placement = self.vertical_line_placement(block, line_number)
                if placement is None:
                    continue
                line, offset, orientation = placement
                if not self.has_flow and orientation.isIdentity() and not _is_hangul(
                    _utf16_slice(
                        block_text, line.textStart(), line.textLength()
                    ).lstrip()
                ):
                    continue
                candidate = glyph_geometry(
                    line,
                    line.textStart(),
                    line.textLength(),
                    offset,
                    orientation,
                    0.0,
                ).bounds
                if candidate.isEmpty():
                    continue
                bounds = (
                    QRectF(candidate)
                    if bounds.isEmpty()
                    else bounds.united(candidate)
                )
            block = block.next()
        self._base_ink_bounds = bounds

    def _vertical_ruby_base_cell(
        self,
        block: QTextBlock,
        metric: RubyUnitMetrics,
    ) -> QRectF:
        layout = block.layout()
        local_start = metric.unit.start - block.position()
        local_end = metric.unit.end - block.position()
        base_bounds = QRectF()
        first_line = layout.lineForTextPosition(local_start)
        last_line = layout.lineForTextPosition(max(local_start, local_end - 1))
        if not first_line.isValid() or not last_line.isValid():
            return base_bounds
        for line_number in range(
            first_line.lineNumber(), last_line.lineNumber() + 1
        ):
            line = layout.lineAt(line_number)
            line_start = line.textStart()
            line_end = line_start + line.textLength()
            if line_start >= local_end or line_end <= local_start:
                continue
            # Qt can attach unannotated whitespace to the same native line.
            cells = [
                cell for cell in self._vertical_line_cells(block, line_number)
                if cell[0] < local_end and cell[1] > local_start
            ]
            if not cells:
                continue
            top = min(cell[2] for cell in cells)
            bottom = max(cell[3] for cell in cells)
            char_format = self.get_char_fontfmt(
                block.blockNumber(), max(local_start, line_start)
            )
            base_width = (
                self._vertical_line_width(block, line_number)
                if char_format is None
                else char_format.tbr.width()
            )
            line_width = self._vertical_line_width(block, line_number)
            record = self._line_record(block, line_number)
            column_base_width = record.get('base_width', line_width)
            left_margin = record.get('left_margin', 0.0)
            rect = QRectF(
                line.x()
                + left_margin
                + (column_base_width - base_width) / 2,
                top,
                base_width,
                bottom - top,
            )
            base_bounds = (
                rect
                if base_bounds.isEmpty()
                else base_bounds.united(rect)
            )
        return base_bounds

    def _vertical_ruby_unit_cell(
        self,
        block: QTextBlock,
        metric: RubyUnitMetrics,
    ) -> QRectF:
        base_bounds = self._vertical_ruby_base_cell(block, metric)
        edge = metric.base_gap / 2
        return base_bounds.adjusted(
            0.0, -edge, 0.0, edge
        ) if not base_bounds.isEmpty() else base_bounds

    def _vertical_ruby_placements(
        self,
        block: QTextBlock,
        context: Optional[QAbstractTextDocumentLayout.PaintContext] = None,
    ) -> Tuple[RubyPlacement, ...]:
        if block.blockNumber() >= len(self._ruby_metrics):
            return ()
        angle = float(getattr(self.render_delegate, 'glyph_slant_angle', 0.0))
        placements = []
        block_metrics = self._ruby_metrics[block.blockNumber()]
        for metric in block_metrics:
            cell = self._vertical_ruby_unit_cell(block, metric)
            if cell.isEmpty():
                continue
            placements.append(ruby_placement(
                block,
                metric.container,
                metric.unit,
                cell,
                vertical=True,
                context=context,
                glyph_slant_angle=angle,
                format_index=block_metrics.format_index,
                inline_offset=metric.annotation_center_offset,
            ))
        return tuple(placements)

    def _refresh_annotation_ink_bounds(self) -> None:
        """Measure paint overflow after final line placement.

        >>> callable(VerticalTextDocumentLayout._refresh_annotation_ink_bounds)
        True
        """
        bounds = QRectF()
        block = self.document().firstBlock()
        while block.isValid():
            text_layout = block.layout()
            has_ruby = (
                block.blockNumber() < len(self._ruby_metrics)
                and bool(self._ruby_metrics[block.blockNumber()])
            )
            for line_number in range(text_layout.lineCount()):
                cell = self.tate_chu_yoko_cell_rect(block, line_number)
                if cell is None and not has_ruby:
                    continue
                placement = self.vertical_line_placement(
                    block, line_number
                )
                if placement is None:
                    continue
                line, offset, orientation = placement
                ruby_margins = ruby_side_margins(
                    block,
                    line,
                    self._ruby_metrics[block.blockNumber()],
                    vertical=True,
                )
                candidates = [
                    emphasis_ink_bounds(
                        block,
                        line,
                        vertical=True,
                        offset=offset,
                        orientation=orientation,
                        side_offsets=ruby_margins,
                    ),
                ]
                if cell is not None:
                    candidates.extend((
                        cell,
                        tate_chu_yoko_ink_bounds(line, cell),
                    ))
                for candidate in candidates:
                    if candidate.isEmpty():
                        continue
                    bounds = (
                        QRectF(candidate)
                        if bounds.isEmpty()
                        else bounds.united(candidate)
                    )
            for placement in self._vertical_ruby_placements(block):
                candidate = placement.ink_bounds
                if not candidate.isEmpty():
                    bounds = (
                        QRectF(candidate)
                        if bounds.isEmpty()
                        else bounds.united(candidate)
                    )
            block = block.next()
        self._annotation_ink_bounds = bounds

    def _ruby_hit_test(self, point: QPointF) -> Optional[int]:
        block = self.document().firstBlock()
        while block.isValid():
            if block.blockNumber() >= len(self._ruby_metrics):
                block = block.next()
                continue
            angle = float(getattr(
                self.render_delegate, 'glyph_slant_angle', 0.0
            ))
            block_metrics = self._ruby_metrics[block.blockNumber()]
            for metric in block_metrics:
                cell = self._vertical_ruby_unit_cell(block, metric)
                if cell.isEmpty():
                    continue
                placement = ruby_placement(
                    block,
                    metric.container,
                    metric.unit,
                    cell,
                    vertical=True,
                    glyph_slant_angle=angle,
                    format_index=block_metrics.format_index,
                    inline_offset=metric.annotation_center_offset,
                )
                base_cell = self._vertical_ruby_base_cell(block, metric)
                annotation_hit = placement.ink_bounds.contains(point)
                gap_hit = (
                    placement.cell.contains(point)
                    and not base_cell.contains(point)
                )
                if not annotation_hit and not gap_hit:
                    continue
                boundaries = []
                layout = block.layout()
                local_start = metric.unit.start - block.position()
                local_end = metric.unit.end - block.position()
                first_line = layout.lineForTextPosition(local_start)
                last_line = layout.lineForTextPosition(
                    max(local_start, local_end - 1)
                )
                for line_number in range(
                    first_line.lineNumber(), last_line.lineNumber() + 1
                ):
                    for start, end, top, bottom, _is_space in (
                        self._vertical_line_cells(block, line_number)
                    ):
                        if start < local_end and end > local_start:
                            boundaries.extend(((top, start), (bottom, end)))
                if boundaries:
                    _distance, local = min(
                        (abs(point.y() - y), position)
                        for y, position in boundaries
                    )
                    return block.position() + local
                return placement.unit.start
            block = block.next()
        return None

    def _paint_ruby_selection_backgrounds(
        self,
        painter: QPainter,
        block: QTextBlock,
        context: QAbstractTextDocumentLayout.PaintContext,
    ) -> None:
        if block.blockNumber() >= len(self._ruby_metrics):
            return
        for selection in context.selections:
            if not selection.cursor.hasSelection():
                continue
            brush = selection.format.background()
            if brush.style() == Qt.BrushStyle.NoBrush:
                continue
            for metric in self._ruby_metrics[block.blockNumber()].contained(
                selection.cursor.selectionStart(),
                selection.cursor.selectionEnd(),
            ):
                cell = self._vertical_ruby_unit_cell(block, metric)
                if not cell.isEmpty():
                    painter.fillRect(cell, brush)

    def _tate_chu_yoko_hit_position(
        self,
        line: QTextLine,
        transform: QTransform,
        cell: QRectF,
        point: QPointF,
    ) -> int:
        """Map one horizontal cell back to its ordinary text cursor.

        >>> callable(VerticalTextDocumentLayout._tate_chu_yoko_hit_position)
        True
        """
        line_start = line.textStart()
        line_end = line_start + line.textLength()
        start_x = transform.map(
            QPointF(self._line_cursor_x(line, line_start), line.y())
        ).x()
        end_x = transform.map(
            QPointF(self._line_cursor_x(line, line_end), line.y())
        ).x()
        if line.textLength() == 1:
            # Its visible ink is centered independently of Qt's asymmetric
            # advance, so the editable split belongs at the cell midpoint.
            before_midpoint = point.x() <= cell.center().x()
            if start_x > end_x:
                before_midpoint = not before_midpoint
            return line_start if before_midpoint else line_end
        if start_x <= end_x:
            if point.x() <= start_x:
                return line_start
            if point.x() >= end_x:
                return line_end
        else:
            if point.x() >= start_x:
                return line_start
            if point.x() <= end_x:
                return line_end
        inverse, invertible = transform.inverted()
        if not invertible:
            return line_start
        position = line.xToCursor(
            inverse.map(point).x(),
            QTextLine.CursorBetweenCharacters,
        )
        if cell.left() <= min(start_x, end_x) and max(start_x, end_x) <= cell.right():
            return position
        # Ink centering can put a trailing-space caret beyond the cell. Match
        # source_cursor_rect(), which clamps those end carets to its edges.
        candidates = (
            (position, transform.map(QPointF(
                self._line_cursor_x(line, position), line.y()
            )).x()),
            (line_start, start_x),
            (line_end, end_x),
        )
        return min(candidates, key=lambda candidate: abs(
            point.x() - min(cell.right(), max(cell.left(), candidate[1]))
        ))[0]

    def _tate_chu_yoko_hit_test(
        self,
        point: QPointF,
    ) -> Optional[int]:
        """Hit-test visible overhang without widening its layout column."""
        block = self.document().firstBlock()
        while block.isValid():
            text_layout = block.layout()
            for line_number in range(text_layout.lineCount()):
                cell = self.tate_chu_yoko_cell_rect(block, line_number)
                if cell is None or not cell.contains(point):
                    continue
                placement = self.vertical_line_placement(
                    block, line_number
                )
                if placement is None:
                    continue
                source_line = text_layout.lineAt(line_number)
                line, _offset, transform = placement
                position = self._tate_chu_yoko_hit_position(
                    line, transform, cell, point
                )
                trailing = self.line_spaces_lst[block.blockNumber()][line_number][0]
                return block.position() + min(
                    position, source_line.textStart() + source_line.textLength() - trailing
                )
            block = block.next()
        return None

    def vertical_line_placement(
        self,
        block: QTextBlock,
        line_number: int,
    ) -> Optional[Tuple[QTextLine, QPointF, QTransform]]:
        """Return the established glyph placement for annotation painters."""
        text_layout = block.layout()
        line = text_layout.lineAt(line_number)
        if not line.isValid() or line.textLength() <= 0:
            return None
        text_combine_cell = self.tate_chu_yoko_cell_rect(block, line_number)
        if text_combine_cell is not None:
            line = self._tate_chu_yoko_runs.get(
                (block.blockNumber(), line.textStart()), line
            )
            return (
                line,
                QPointF(),
                tate_chu_yoko_transform(line, text_combine_cell),
            )
        block_number = block.blockNumber()
        block_text = block.text()
        block_text_length = _utf16_length(block_text)
        _, leading_spaces, _, line_position = self.line_spaces_lst[
            block_number
        ][line_number]
        char_offset = min(
            line_position + leading_spaces,
            block_text_length - 1,
        )
        if char_offset < 0:
            return line, QPointF(), QTransform()
        char = _utf16_char_at(block_text, char_offset)
        record = self._line_record(block, line_number)
        char = record.get('orientation_char', char)
        x_offset, y_offset = self._draw_offset[block_number][line_number]
        orientation = QTransform()
        if 'sideways' in record:
            line = _KoharuLine(line, record['vertical_glyph'], record['em_px'])
            rotate = record['sideways']
        else:
            rotate = self.needs_vertical_rotation(char)
        if rotate:
            line_x, line_y = line.x(), line.y()
            orientation = QTransform(
                0,
                1,
                0,
                -1,
                0,
                0,
                line_y + line_x,
                line_y - line_x,
                1,
            )
        return line, QPointF(x_offset, y_offset), orientation

    def source_cursor_rect(self, cursor_position: int):
        """Return the caret owned by the vertical source layout."""
        block = self.document().firstBlock()
        while block.isValid():
            cpos = _block_cursor_position(block, cursor_position)
            if cpos >= 0:
                layout = block.layout()
                if block.blockNumber() < len(self._ruby_metrics):
                    metric = self._ruby_metrics[
                        block.blockNumber()
                    ].containing(cursor_position)
                    if metric is not None:
                        start = metric.unit.start - block.position()
                        end = metric.unit.end - block.position()
                        cell = self._vertical_ruby_unit_cell(block, metric)
                        if not cell.isEmpty() and cpos in (start, end):
                            y = cell.top() if cpos == start else cell.bottom()
                            return QRectF(cell.left(), y, cell.width(), 2.0)
                line = layout.lineForTextPosition(cpos)
                if not line.isValid():
                    return QRectF()
                line_number = line.lineNumber()
                text_combine_cell = self.tate_chu_yoko_cell_rect(
                    block, line_number
                )
                trailing = self.line_spaces_lst[block.blockNumber()][line_number][0]
                combined_end = line.textStart() + line.textLength() - trailing
                if text_combine_cell is not None and (not trailing or cpos < combined_end):
                    placement = self.vertical_line_placement(
                        block, line_number
                    )
                    if placement is None:
                        return QRectF()
                    line, _offset, transform = placement
                    cursor_x = self._line_cursor_x(line, cpos)
                    mapped_x = transform.map(
                        QPointF(cursor_x, line.y())
                    ).x()
                    mapped_x = min(
                        max(mapped_x, text_combine_cell.left()),
                        text_combine_cell.right(),
                    )
                    return QRectF(
                        mapped_x - 1.0,
                        text_combine_cell.top(),
                        2.0,
                        text_combine_cell.height(),
                    )
                position = line.position()
                cells = self._vertical_line_cells(block, line_number)
                y = position.y()
                if cells:
                    y = cells[-1][3]
                    for start, end, top, bottom, _is_space in cells:
                        if cpos <= start:
                            y = top
                            break
                        if cpos <= end:
                            y = bottom
                            break
                return QRectF(
                    position.x(),
                    y,
                    self._vertical_line_width(block, line_number),
                    2.0,
                )
            block = block.next()
        return QRectF()

    def adjacent_column_cursor_position(
        self,
        cursor_position: int,
        horizontal_direction: int,
        preferred_y: float,
    ) -> Optional[int]:
        """Return the caret position in the adjacent visual column.

        ``horizontal_direction`` is negative for the column to the left and
        positive for the column to the right. The caller keeps ``preferred_y``
        stable across repeated moves, matching Qt's horizontal line navigation.

        >>> callable(VerticalTextDocumentLayout.adjacent_column_cursor_position)
        True
        """
        if horizontal_direction not in (-1, 1):
            raise ValueError('horizontal_direction must be -1 or 1')

        block = self.document().findBlock(cursor_position)
        if not block.isValid():
            return None
        layout = block.layout()
        line = layout.lineForTextPosition(
            cursor_position - block.position()
        )
        if not line.isValid():
            return None
        current_x = line.x()
        line_number = line.lineNumber()
        step = 1 if horizontal_direction < 0 else -1

        target_block = block
        target_line_number = line_number + step
        target_line = QTextLine()
        while target_block.isValid():
            target_layout = target_block.layout()
            while 0 <= target_line_number < target_layout.lineCount():
                candidate = target_layout.lineAt(target_line_number)
                x_delta = candidate.x() - current_x
                if x_delta * horizontal_direction > 1e-6:
                    target_line = candidate
                    break
                target_line_number += step
            if target_line.isValid():
                break
            target_block = (
                target_block.next()
                if horizontal_direction < 0
                else target_block.previous()
            )
            if target_block.isValid():
                target_layout = target_block.layout()
                target_line_number = (
                    0
                    if horizontal_direction < 0
                    else target_layout.lineCount() - 1
                )

        if not target_line.isValid():
            return None
        target_center_x = (
            target_line.x()
            + self._vertical_line_width(
                target_block, target_line_number
            ) / 2
        )
        return self._source_hit_test(
            QPointF(target_center_x, preferred_y)
        )

    def draw(self, painter: QPainter, context: QAbstractTextDocumentLayout.PaintContext) -> None:
        doc = self.document()
        self._observe_paint_context(context)
        self.deferred_cursor_position = context.cursorPosition
        painter.save()
        block = doc.firstBlock()
        cursor_block = None
        context_sel = context.selections
        has_selection = False
        render_delegate = self.render_delegate
        custom_rendering = render_delegate is not None
        if len(context_sel) > 0:
            has_selection = True

        while block.isValid():
            blk_no = block.blockNumber()
            layout = block.layout()
            blk_text = block.text()
            utf16_indexing = (
                custom_rendering
                or bool(self.text_combine_ranges[blk_no])
                or _utf16_length(blk_text) != len(blk_text)
            )
            blk_text_len = (
                _utf16_length(blk_text) if utf16_indexing else len(blk_text)
            )
            line_spaces_lst = self.line_spaces_lst[blk_no]
            uniform_block_drawn = (
                custom_rendering
                and render_delegate.draw_uniform_block(
                    painter, block, context
                )
            )

            if _block_cursor_position(block, context.cursorPosition) >= 0:
                cursor_block = block

            self._paint_ruby_selection_backgrounds(
                painter, block, context
            )

            for ii in range(layout.lineCount()):
                line = layout.lineAt(ii)
                if line.textLength() == 0:
                    continue
                num_rspaces, num_lspaces, _, line_pos  = line_spaces_lst[ii]
                char_idx = min(line_pos + num_lspaces, blk_text_len - 1)
                if char_idx < 0:
                    if custom_rendering:
                        if not uniform_block_drawn:
                            render_delegate.draw_vertical_line(
                                painter, block, ii, context
                            )
                    else:
                        line.draw(painter, QPointF(0, 0))
                    continue

                xoff, yoff = self._draw_offset[blk_no][ii]
                intersects = has_selection and self._line_has_selection(
                    block, line, context
                )
                line_context = context
                selection_backgrounds = ()
                is_combined = self.is_tate_chu_yoko_line(block, ii)
                if intersects:
                    cells = self._vertical_line_cells(block, ii)
                    if is_combined:
                        cells = [cell for cell in cells if cell[4]]
                    selection_backgrounds = (
                        self._vertical_selection_backgrounds(
                            block, ii, context, cells
                        )
                    )
                    space_ranges = [
                        (start, end)
                        for start, end, _top, _bottom, is_space in cells
                        if is_space
                    ]
                    line_context = paint_context_without_selection_ranges(
                        self.document(),
                        block,
                        context,
                        space_ranges,
                    )
                    if not is_combined:
                        line_context = self._selection_foreground_context(
                            line_context
                        )

                if custom_rendering:
                    if not uniform_block_drawn:
                        render_delegate.draw_vertical_line(
                            painter,
                            block,
                            ii,
                            line_context,
                            background_overlays=selection_backgrounds,
                        )
                    placement = self.vertical_line_placement(block, ii)
                    if placement is not None:
                        placed_line, offset, orientation = placement
                        draw_emphasis_marks(
                            painter,
                            block,
                            placed_line,
                            context,
                            vertical=True,
                            offset=offset,
                            orientation=orientation,
                            side_offsets=ruby_side_margins(
                                block,
                                placed_line,
                                self._ruby_metrics[block.blockNumber()],
                                vertical=True,
                            ),
                        )
                    continue
                placement = self.vertical_line_placement(block, ii)
                if self.is_tate_chu_yoko_line(block, ii):
                    if placement is not None:
                        placed_line, offset, orientation = placement
                        draw_slanted_line(
                            painter,
                            block,
                            placed_line,
                            offset,
                            orientation,
                            0.0,
                            line_context,
                            self._report_render_failure,
                            background_overlays=selection_backgrounds,
                        )
                elif (
                    placement is not None
                    and intersects
                ):
                    placed_line, offset, orientation = placement
                    draw_slanted_line(
                        painter,
                        block,
                        placed_line,
                        offset,
                        orientation,
                        0.0,
                        line_context,
                        self._report_render_failure,
                        self._selection_geometry_cache,
                        (self.layout_generation, blk_no, ii),
                        background_overlays=selection_backgrounds,
                    )
                elif placement is not None and self.koharu_plan is not None:
                    placed_line, offset, orientation = placement
                    draw_slanted_line(
                        painter,
                        block,
                        placed_line,
                        offset,
                        orientation,
                        0.0,
                        line_context,
                        self._report_render_failure,
                    )
                elif placement is not None and not placement[2].isIdentity():
                    _placed_line, offset, orientation = placement
                    inverse, _invertible = orientation.inverted()
                    painter.setTransform(orientation, True)
                    line.draw(painter, offset)
                    painter.setTransform(inverse, True)
                else:
                    line.draw(painter, QPointF(xoff, yoff))

                if placement is not None:
                    placed_line, offset, orientation = placement
                    draw_emphasis_marks(
                        painter,
                        block,
                        placed_line,
                        context,
                        vertical=True,
                        offset=offset,
                        orientation=orientation,
                        side_offsets=ruby_side_margins(
                            block,
                            placed_line,
                            self._ruby_metrics[block.blockNumber()],
                            vertical=True,
                        ),
                    )

            for ruby_annotation in self._vertical_ruby_placements(
                block, context
            ):
                draw_ruby_placement(painter, ruby_annotation)
            block = block.next()

        if self.foreground_pixmap is not None:
            painter.drawPixmap(0, 0, self.foreground_pixmap)

        if not self.defer_cursor_paint:
            cursor_rect = QRectF()
            if cursor_block is not None:
                cursor_rect = self.source_cursor_rect(
                    context.cursorPosition
                )
            if not cursor_rect.isEmpty():
                painter.setCompositionMode(
                    QPainter.CompositionMode.RasterOp_NotDestination
                )
                painter.fillRect(cursor_rect, painter.pen().brush())
            if self.has_selection != has_selection:
                dirty_rect = QRectF(
                    0, 0, self.max_width, self.max_height
                )
            elif cursor_rect != self._cursor_update_rect:
                dirty_rect = cursor_rect.united(
                    self._cursor_update_rect
                )
            else:
                dirty_rect = QRectF()
            self._cursor_update_rect = QRectF(cursor_rect)
            if not dirty_rect.isEmpty():
                if C.USE_PYSIDE6:
                    self.update.emit()
                else:
                    self.update.emit(dirty_rect)
            self.has_selection = has_selection
        painter.restore()

    def _source_hit_test(self, point: QPointF) -> int:
        """Resolve a point already expressed in source-layout coordinates.

        >>> callable(VerticalTextDocumentLayout._source_hit_test)
        True
        """
        ruby_hit = self._ruby_hit_test(point)
        if ruby_hit is not None:
            return ruby_hit
        text_combine_hit = self._tate_chu_yoko_hit_test(point)
        if text_combine_hit is not None:
            return text_combine_hit
        blk = self.document().firstBlock()
        x, y = point.x(), point.y()
        off = 0
        while blk.isValid():
            blk_no = blk.blockNumber()
            rect_right = self.x_offset_lst[blk_no]
            rect_left = self.x_offset_lst[blk_no + 1]
            if rect_left <= x and rect_right >= x:
                layout = blk.layout()
                for line_number in range(layout.lineCount()):
                    line = layout.lineAt(line_number)
                    if line.x() > x:
                        continue
                    cells = self._vertical_line_cells(
                        blk, line_number
                    )
                    if not cells:
                        continue
                    line_top = min(cell[2] for cell in cells)
                    line_bottom = max(cell[3] for cell in cells)
                    if line_top > y:
                        off = min(off, cells[0][0])
                    elif line_bottom < y:
                        off = max(off, cells[-1][1])
                    else:
                        for start, end, top, bottom, _is_space in cells:
                            if top <= y <= bottom:
                                off = start if y - top < bottom - y else end
                                break
                        break
                break
            blk = blk.next()
        return blk.position() + off

    def hitTest(self, point: QPointF, accuracy: Qt.HitTestAccuracy) -> int:
        return self._source_hit_test(self.map_input_point(point))

    def _prepare_tate_chu_yoko_layout_formats(
        self,
        block: QTextBlock,
        block_text: str,
        ranges: Tuple[Tuple[int, int, str], ...],
    ) -> dict[int, List[QTextLayout.FormatRange]]:
        """Apply transient W3C tate-chu-yoko shaping to one block.

        >>> callable(VerticalTextDocumentLayout._prepare_tate_chu_yoko_layout_formats)
        True
        """
        layout = block.layout()
        previous = layout.formats()
        formats = [
            entry
            for entry in previous
            if not bool(entry.format.property(
                TATE_CHU_YOKO_LAYOUT_FORMAT_PROPERTY
            ))
        ]
        shared_formats = tuple(formats)
        run_formats = {}
        for start, length, _group_id in ranges:
            end = start + length
            # Keep each run's overlays as they are built, so shaping does not
            # copy and scan every other TCY run's formats in this paragraph.
            run_formats[start] = [
                entry for entry in shared_formats
                if entry.start < end and entry.start + entry.length > start
            ]
            text = _utf16_slice(block_text, start, length)
            grapheme_count = _grapheme_count(text)
            feature_name = _TATE_CHU_YOKO_WIDTH_FEATURES.get(grapheme_count)
            source_ranges = self.fragment_format_ranges(
                block.blockNumber(), start, end
            ) or ((start, end, block.charFormat()),)
            for range_start, range_end, source_format in source_ranges:
                char_format = QTextCharFormat()
                if abs(letter_spacing_value(
                    source_format, self.layout_letter_spacing()
                ) - 1.0) > 1e-9:
                    char_format.setFontLetterSpacingType(
                        QFont.SpacingType.PercentageSpacing
                    )
                    char_format.setFontLetterSpacing(100.0)
                if FONT_FEATURES_AVAILABLE and grapheme_count > 1:
                    features = dict(source_format.fontFeatures())
                    width_features = (
                        *_TATE_CHU_YOKO_WIDTH_FEATURES.values(),
                        _TATE_CHU_YOKO_HALF_WIDTH_PUNCTUATION_FEATURE,
                    )
                    for width_feature in width_features:
                        features.pop(QFont.Tag.fromString(width_feature), None)
                    if feature_name is not None:
                        features[QFont.Tag.fromString(feature_name)] = 1
                    features[QFont.Tag.fromString(
                        _TATE_CHU_YOKO_HALF_WIDTH_PUNCTUATION_FEATURE
                    )] = 1
                    char_format.setFontFeatures(features)
                char_format.setProperty(
                    TATE_CHU_YOKO_LAYOUT_FORMAT_PROPERTY, True
                )
                entry = QTextLayout.FormatRange()
                entry.start = range_start
                entry.length = range_end - range_start
                entry.format = char_format
                formats.append(entry)
                run_formats[start].append(entry)
        if ranges or len(formats) != len(previous):
            layout.setFormats(formats)
        return run_formats

    def _prepare_tate_chu_yoko_line(
        self, block: QTextBlock, line: QTextLine, text: str,
        layout_formats: List[QTextLayout.FormatRange],
    ) -> QTextLine:
        """Shape an isolated TCY run without changing document text or positions.

        >>> callable(VerticalTextDocumentLayout._prepare_tate_chu_yoko_line)
        True
        """
        # Native composition positions include transient preedit text. Keep Qt's
        # layout authoritative until it commits instead of hiding the preedit.
        if block.layout().preeditAreaText():
            return line
        start = line.textStart()
        text_length = _utf16_length(text)
        end = start + text_length
        normalized_text = normalize_tate_chu_yoko_text(text)

        # Shape narrow and full-width forms in the same isolated context,
        # including bidi caret boundaries. The run maps its local indices back
        # to this block; earlier text is not copied into the shaping layout.
        normalized = QTextLayout(
            normalized_text, self.document().defaultFont(), self.paintDevice()
        )
        formats = []
        for range_start, range_end, char_format in self.fragment_format_ranges(
            block.blockNumber(), start, end
        ):
            entry = QTextLayout.FormatRange()
            entry.start = range_start - start
            entry.length = range_end - range_start
            entry.format = char_format
            formats.append(entry)
        for source in layout_formats:
            range_start = max(start, source.start)
            range_end = min(end, source.start + source.length)
            if range_start < range_end:
                entry = QTextLayout.FormatRange()
                entry.start = range_start - start
                entry.length = range_end - range_start
                entry.format = source.format
                formats.append(entry)
        normalized.setFormats(formats)
        normalized.beginLayout()
        shaped_line = normalized.createLine()
        shaped_line.setLineWidth(1_000_000.0)
        normalized.endLayout()
        run = TateChuYokoRun(normalized, start)
        self._tate_chu_yoko_runs[(block.blockNumber(), start)] = run
        return run

    def layoutBlock(self, block: QTextBlock) -> None:
        doc = self.document()
        koharu_metrics = self.koharu_plan is not None
        compact_punctuation = (
            pcfg.compact_vertical_punctuation_spacing and not koharu_metrics
        )

        blk_text = block.text()
        if self._reuse_plain_column(block, blk_text):
            return
        self._plain_column_cache.pop(block.blockNumber(), None)
        block.clearLayout()
        self._prepare_koharu_letter_spacing_formats(block)
        clear_horizontal_ruby_layout(block)
        doc_margin = self._effect_padding
        line_y_offset = doc_margin
        if self.has_flow:
            line_y_offset += self.flow_rect(self.flow_line).top()
        blk_char_yoffset = []
        blk_line_spaces = []

        block_no = block.blockNumber()
        custom_rendering = self.render_delegate is not None
        if koharu_metrics:
            text_combine_ranges, upright = koharu_vertical_groups(block)
        else:
            text_combine_ranges = text_combine_upright_ranges(block)
        self.text_combine_ranges.append(text_combine_ranges)
        text_combine_formats = self._prepare_tate_chu_yoko_layout_formats(
            block, blk_text, text_combine_ranges
        )
        ruby_metrics = vertical_ruby_metrics(
            block,
            self.needs_vertical_rotation,
            self.layout_letter_spacing(),
        )
        self._ruby_metrics.append(ruby_metrics)
        inline_unit_boundaries = None
        ruby_base_leading = {}
        ruby_base_trailing = {}
        for metric in ruby_metrics:
            if metric.extra <= 1e-6:
                continue
            unit_start = metric.unit.start - block.position()
            unit_end = metric.unit.end - block.position()
            half_gap = metric.base_gap / 2
            ruby_base_leading[unit_start] = half_gap
            ruby_base_trailing[unit_end] = half_gap
            for boundary in metric.base_opportunity_ends:
                local_boundary = unit_start + boundary
                ruby_base_leading[local_boundary] = half_gap
                ruby_base_trailing[local_boundary] = half_gap
        text_combine_lengths = {
            start: length for start, length, _group_id in text_combine_ranges
        }
        utf16_indexing = (
            custom_rendering
            or bool(text_combine_ranges)
            or _utf16_length(blk_text) != len(blk_text)
        )
        blk_text_len = (
            _utf16_length(blk_text) if utf16_indexing else len(blk_text)
        )
        if blk_text_len != 0:
            block_width = self.block_ideal_width[block_no]
        else:
            empty_format = block.charFormat()
            if self.koharu_active:
                empty_format = normalized_koharu_char_format(
                    empty_format, vertical=True
                )
            block_width = CharFontFormat(
                empty_format, self.layout_letter_spacing()
            ).tbr.width()
        block_line_spacing, block_line_spacing_type = (
            self.block_line_spacing(block)
        )

        layout_first_block = block == doc.firstBlock()
        if layout_first_block:
            x_offset = self.max_width - doc_margin
            self.x_offset_lst = [self.max_width - doc_margin]
            self.y_offset_lst = []
        else:
            x_offset = self.x_offset_lst[-1]

        char_idx = 0
        tl = block.layout()
        has_preedit = bool(tl.preeditAreaText())
        tl.beginLayout()
        option = doc.defaultTextOption()
        option.setWrapMode(QTextOption.WrapAnywhere)
        tl.setTextOption(option)

        shrink_height = 0
        width_list = []
        line_not_set = []
        ypos_list = []
        is_first_line = block_no == 0
        char_records = {}
        line_char_ids = []
        active_ruby_metric = None
        column_overflow = False
        column_advance = 0.0

        while True:
            inseparable_run_range = None
            line = tl.createLine()
            if not line.isValid():
                break

            # Resizing a QTextLine retains ascent/descent from its first pass.
            # Choose its cells directly so neighboring fonts cannot leak in.
            text_combine_length = text_combine_lengths.get(char_idx)
            is_text_combine = text_combine_length is not None
            if is_text_combine:
                combined_text = _utf16_slice(
                    blk_text, char_idx, text_combine_length
                )
                columns = max(1, _grapheme_count(combined_text))
                line.setNumColumns(columns)
                # Qt includes trailing spaces in textLength without consuming
                # extra columns. Only visible overflow indicates that a
                # ligature pulled a following character into the combined run.
                while (
                    columns > 1 and line.textLength() > text_combine_length
                    and _utf16_slice(
                        blk_text, char_idx + text_combine_length,
                        line.textLength() - text_combine_length,
                    ).strip()
                ):
                    columns -= 1
                    line.setNumColumns(columns)
            else:
                line.setNumColumns(1)
                punctuation_run = None if koharu_metrics else _inseparable_punctuation_run(
                    blk_text, char_idx
                )
                if punctuation_run is not None:
                    if inline_unit_boundaries is None:
                        boundaries = set()
                        for start, length, _group_id in text_combine_ranges:
                            boundaries.update((start, start + length))
                        for metric in ruby_metrics:
                            boundaries.update((
                                metric.unit.start - block.position(),
                                metric.unit.end - block.position(),
                            ))
                        inline_unit_boundaries = tuple(sorted(boundaries))
                    run_start, punctuation_columns = punctuation_run
                    run_end = run_start + punctuation_columns
                    # Never merge an inseparable run across another inline
                    # annotation's layout unit.
                    boundary_index = bisect_right(
                        inline_unit_boundaries, char_idx
                    )
                    if boundary_index < len(inline_unit_boundaries):
                        run_end = min(
                            run_end,
                            inline_unit_boundaries[boundary_index],
                        )
                    columns = 1
                    # Qt may already shape the full pair as one column.
                    while (
                        run_end - run_start > 1
                        and columns < run_end - line.textStart()
                        and line.textStart() + line.textLength() < run_end
                    ):
                        columns += 1
                        line.setNumColumns(columns)
                    if (
                        run_end - run_start > 1
                        and line.textStart() + line.textLength() >= run_end
                    ):
                        inseparable_run_range = (run_start, run_end)

            available_height = self.available_height + doc_margin
            if self.has_flow:
                available_height = doc_margin + self.flow_rect(self.flow_line).bottom()
            text_len = line.textLength()
            end_char = char_idx + text_len >= blk_text_len
            if char_idx + text_len > blk_text_len:
                ypos = ypos_list[-1] if len(ypos_list) > 0 else 0
                blk_line_spaces.append([0, 0, [ypos], char_idx])
                line.setPosition(QPointF(x_offset - block_width, ypos))
                continue

            if utf16_indexing:
                text = _utf16_slice(
                    blk_text, char_idx, text_len
                ).replace('\n', '')
                num_rspaces = _utf16_length(text[len(text.rstrip()):])
                num_lspaces = _utf16_length(
                    text[:len(text) - len(text.lstrip())]
                )
            else:
                text = blk_text[char_idx: char_idx + text_len].replace('\n', '')
                num_rspaces = text_len - len(text.rstrip())
                num_lspaces = text_len - len(text.lstrip())

            if is_text_combine:
                # Qt consumes spaces after setNumColumns as part of this line.
                # During IME, native lengths also contain temporary characters
                # absent from the authored range; keep that native run intact.
                num_lspaces = 0
                num_rspaces = 0 if has_preedit else max(0, text_len - text_combine_length)
            ink_start = line.textStart() + num_lspaces
            ink_length = max(
                0,
                line.textLength() - num_lspaces - num_rspaces,
            )

            if active_ruby_metric is None and ruby_metrics:
                # A native line can start with spaces before its Ruby unit.
                active_ruby_metric = next(iter(ruby_metrics.overlapping(
                    block.position() + char_idx,
                    block.position() + ink_start + 1,
                )), None)
            ruby_metric = active_ruby_metric
            ruby_unit_start = (
                -1
                if ruby_metric is None
                else ruby_metric.unit.start - block.position()
            )
            ruby_unit_end = (
                -1
                if ruby_metric is None
                else ruby_metric.unit.end - block.position()
            )
            ruby_leading = ruby_base_leading.get(
                max(char_idx, ruby_unit_start), 0.0,
            )
            ruby_trailing = ruby_base_trailing.get(
                min(char_idx + text_len, ruby_unit_end), 0.0
            )
            ruby_space_gap = (
                ruby_trailing
                if num_rspaces and char_idx + text_len - num_rspaces == ruby_unit_end
                else 0.0
            )
            if ruby_space_gap:
                # The unit's end gap precedes unannotated trailing spaces.
                char_records.setdefault(ink_start, {})[
                    'ruby_trailing_gap'
                ] = ruby_space_gap
                ruby_trailing = 0.0
            group_ruby = (
                ruby_metric is not None
                and ruby_metric.container.ruby_type == 'group'
            )
            ruby_prefix_advance = (
                (ruby_unit_start - char_idx)
                * self.get_char_fontfmt(block_no, ruby_unit_start).space_width
                if ruby_unit_start > char_idx else 0.0
            )
            ruby_flow_extent = (
                ruby_metric.extent + ruby_prefix_advance
                if ruby_metric is not None else 0.0
            )
            if ruby_metric is not None and ruby_flow_extent > self.available_height:
                self.min_height = max(
                    self.min_height, doc_margin + ruby_flow_extent
                )
            if not self.has_flow:
                available_height = max(available_height, doc_margin + ruby_flow_extent)
            force_ruby_wrap = (
                ruby_metric is not None
                and char_idx <= ruby_unit_start
                and line_y_offset > doc_margin + 1e-6
                and line_y_offset + ruby_flow_extent
                > available_height
            )

            is_first_lbracket = False
            # _lbracket_shift = 0

            tbr_h = space_w = spacing_advance = 0
            char_idx += num_lspaces
            single_char_h = None
            text_combine_line_metrics = None
            line_base_width = block_width

            if char_idx < blk_text_len:
                cfmt = self.get_char_fontfmt(block_no, char_idx)
                line_base_width = cfmt.tbr.width()
                if inseparable_run_range is not None:
                    line_base_width = max(
                        self.get_char_fontfmt(block_no, position).tbr.width()
                        for position in range(*inseparable_run_range)
                    )
                space_shift = 0
                if num_lspaces > 0:
                    space_shift = num_lspaces * cfmt.space_width
                line_char_ids.append(char_idx)
                space_w = cfmt.space_width
                spacing_unit = cfmt.em_px if koharu_metrics else cfmt.tbr.height()
                spacing_advance = (
                    spacing_unit * (cfmt.letter_spacing - 1)
                )

                tbr_h = spacing_unit + spacing_advance
                source_char = (
                    _utf16_char_at(blk_text, char_idx)
                    if utf16_indexing
                    else blk_text[char_idx]
                )
                char = (
                    source_char
                    if is_text_combine
                    else self._line_orientation_char(
                        line, source_char, text
                    )
                )
                if char != source_char:
                    char_records.setdefault(char_idx, {})[
                        'orientation_char'
                    ] = char
                is_first_lbracket = (
                    not compact_punctuation and not koharu_metrics
                    and char_idx - num_lspaces == 0
                    and char in PUNSET_BRACKETL
                    and self.needs_vertical_rotation(char)
                )
                if is_first_lbracket:
                    _lbracket_shift = -_line_ink_bounds(
                        line, space_shift, ink_start, ink_length
                    ).left()

                if is_text_combine:
                    shaped_line = self._prepare_tate_chu_yoko_line(
                        block, line,
                        _utf16_slice(blk_text, ink_start, ink_length),
                        text_combine_formats[char_idx],
                    )
                    # Standard Roman mode keeps the shaped horizontal width;
                    # alternate mode retains the CSS-like one-em fit.
                    right_margin, left_margin = emphasis_margins(
                        block, line, vertical=True
                    )
                    text_combine_width = cfmt.em_px if koharu_metrics else cfmt.tbr.width()
                    if not koharu_metrics and self.fontformat.standard_vertical_roman_alignment:
                        text_combine_width = max(
                            text_combine_width,
                            tate_chu_yoko_natural_bounds(shaped_line).width(),
                        )
                    text_combine_height = (
                        cfmt.em_px if koharu_metrics else cfmt.tbr.height()
                    )
                    spacing_advance = 0.0
                    tbr_h = text_combine_height
                    text_combine_line_metrics = (
                        cfmt.tbr.width(),
                        right_margin,
                        left_margin,
                    )
                    char_records[char_idx] = {
                        'text_combine_height': text_combine_height,
                        'text_combine_width': text_combine_width,
                    }
                elif koharu_metrics:
                    tbr_h, glyph, sideways = koharu_vertical_cell(
                        cfmt, text.strip() or char, char_idx in upright,
                    )
                    char_records.setdefault(char_idx, {}).update(
                        vertical_glyph=glyph, sideways=sideways, em_px=cfmt.em_px,
                    )
                elif self.needs_vertical_rotation(char):
                    tbr, br = cfmt.punc_rect(char)
                    single_char_h = tbr.width()
                    tbr_h = tbr.width() * (
                        _grapheme_count(text) if utf16_indexing else text_len
                    )
                    if char.isalpha() and _is_non_fullwidth_roman(char):
                        cw2 = cfmt.punc_rect(char+char)[1].width()
                        tbr_h = br.width() - (br.width() * 2 - cw2)
                    else:
                        # Rotated punctuation keeps Qt's natural advance;
                        # joined runs subdivide that same occupied extent.
                        tbr_h = line.naturalTextWidth() - num_lspaces * space_w
                    tbr_h += spacing_advance

                # Ruby owns one max(base, annotation) unit; do not desync its
                # shared paint, cursor, and hit geometry from those metrics.
                if (
                    compact_punctuation
                    and not is_text_combine
                    and ruby_metric is None
                    and char in PUNSET_COMPACT
                    and _grapheme_count(text.strip()) == 1
                ):
                    full_advance = max(tbr_h - spacing_advance, 0.0)
                    ink_bounds = _line_ink_bounds(
                        line, space_shift, ink_start, ink_length
                    )
                    visible_ink_advance = (
                        ink_bounds.width()
                        if self.needs_vertical_rotation(char)
                        else ink_bounds.height()
                    )
                    compact_advance = min(
                        full_advance,
                        max(
                            cfmt.tbr.height() / 2,
                            visible_ink_advance,
                        ),
                    )
                    tbr_h = compact_advance + spacing_advance
                    record = char_records.setdefault(char_idx, {})
                    record['compact_punctuation_advance'] = compact_advance
                    if char in PUNSET_BRACKETL:
                        record['compact_punctuation_leading_trim'] = max(
                            full_advance - compact_advance,
                            0.0,
                        )
            elif char_idx - num_lspaces < blk_text_len:
                cfmt = self.get_char_fontfmt(block_no, char_idx - num_lspaces)
                line_base_width = cfmt.tbr.width()
                tbr_h = cfmt.tbr.height() + cfmt.font_metrics.descent()
                space_w = cfmt.space_width

            # Zero tracking may collapse a narrow rotated glyph completely,
            # but a logical cell must never advance backwards.
            tbr_h = max(tbr_h, 0.0)

            line_position_y = line_y_offset + ruby_leading
            char_yoffset_lst = [line_position_y]
            if is_first_lbracket:
                char_yoffset_lst[0] += _lbracket_shift
            for _ in range(num_lspaces):
                char_yoffset_lst.append(min(available_height - tbr_h, char_yoffset_lst[-1] + space_w))
            blk_line_spaces.append([num_rspaces, num_lspaces, char_yoffset_lst, char_idx - num_lspaces])

            char_bottom = char_yoffset_lst[-1] + tbr_h
            # The mandatory end of an empty paragraph is also its start.
            # Only wrap before a cell when the current column already has one.
            planned_break = (bool(line_not_set) and self.flow_breaks is not None and self.flow_line < len(self.flow_breaks)
                             and block.position() + char_idx >= self.flow_breaks[self.flow_line])
            out_of_vspace = (
                force_ruby_wrap or planned_break
                or (
                    not group_ruby and not koharu_metrics
                    and char_bottom + ruby_space_gap + ruby_trailing
                    - max(spacing_advance, 0)
                    > available_height
                )
            )
            cfmt = self.get_char_fontfmt(block_no, char_idx)
            if cfmt is not None:
                if text_combine_line_metrics is None:
                    right_margin, left_margin = emphasis_margins(
                        block, line, vertical=True
                    )
                    ruby_right, ruby_left = ruby_side_margins(
                        block, line, ruby_metrics, vertical=True
                    )
                    current_line_metrics = (
                        line_base_width,
                        right_margin + ruby_right,
                        left_margin + ruby_left,
                    )
                else:
                    current_line_metrics = text_combine_line_metrics
                width_list.append(current_line_metrics)
            else:
                width_list.append((-1.0, 0.0, 0.0))
            if out_of_vspace:
                column_overflow = True
                # switch to next line
                if char_idx == 0 and layout_first_block:
                    self.min_height = doc_margin + tbr_h

                line_y_offset = doc_margin
                if self.has_flow:
                    line_y_offset += self.flow_rect(self.flow_line + 1).top()
                line_position_y = line_y_offset + ruby_leading
                if ruby_metric is not None and num_lspaces:
                    char_yoffset_lst[:] = [
                        line_position_y + index * space_w
                        for index in range(num_lspaces + 1)
                    ]
                else:
                    char_yoffset_lst[-1] = line_position_y
                char_yoffset_lst.append(char_yoffset_lst[-1] + tbr_h + ruby_space_gap)
            else:
                char_yoffset_lst.append(char_bottom + ruby_space_gap)
            for _ in range(num_rspaces):
                space_bottom = char_yoffset_lst[-1] + space_w
                char_yoffset_lst.append(
                    space_bottom if ruby_metric is not None
                    else min(space_bottom, available_height)
                )
            line_bottom = char_yoffset_lst[-1] + ruby_trailing
            if ruby_metric is not None:
                self.min_height = max(self.min_height, line_bottom)
            if not out_of_vspace:
                shrink_height = max(shrink_height, line_bottom)

            ypos_list.append(line_position_y)
            line_not_set.append(line)
            if self.has_flow and out_of_vspace and len(line_not_set) == 1:
                self.flow_overflow = True  # A planned column must hold at least one unit.
            if out_of_vspace or end_char:
                if is_first_line:
                    line_spacing = self.identity_linespacing(
                        block_line_spacing_type
                    )
                else:
                    line_spacing = block_line_spacing
                end_line, end_ypos, end_metrics = (
                    line,
                    line_position_y,
                    width_list[-1],
                )
                # An overflow line carries its own metrics to the next column.
                # With no previous line, it supplies this column's width too.
                if out_of_vspace and len(width_list) > 1:
                    column_metrics = width_list[:-1]
                else:
                    column_metrics = width_list
                idea_base_width = max(
                    metrics[0] for metrics in column_metrics
                )
                if idea_base_width == -1:
                    idea_base_width = block_width
                idea_right_margin = max(
                    metrics[1] for metrics in column_metrics
                )
                idea_left_margin = max(
                    metrics[2] for metrics in column_metrics
                )
                idea_line_width = (
                    idea_base_width
                    + idea_right_margin
                    + idea_left_margin
                )

                if len(line_char_ids) == 0:
                    line_char_ids = [char_idx]
                end_char_id = line_char_ids[-1]
                flow_slot = (
                    self.flow_rect(self.flow_line)
                    if self.has_flow else None
                )
                for cidx in line_char_ids:
                    metrics_record = {
                        'line_width': idea_line_width,
                        'base_width': idea_base_width,
                        'right_margin': idea_right_margin,
                        'left_margin': idea_left_margin,
                    }
                    if flow_slot is not None and self.koharu_plan is not None:
                        metrics_record['koharu_slot_width'] = flow_slot.width()
                    char_records.setdefault(cidx, {}).update(metrics_record)
                line_char_ids = []

                column_advance = self.calculate_line_spacing(
                    idea_line_width,
                    line_spacing,
                    block_line_spacing_type,
                )
                x_offset -= column_advance
                if self.has_flow:
                    slot = flow_slot
                    x_offset = doc_margin + slot.left()
                    if not koharu_metrics and idea_line_width > slot.width() + .1:
                        self.flow_overflow = True
                    self.flow_line += 1
                    self.flow_actual_ends.append(block.position() + end_line.textStart()
                                                 + (0 if out_of_vspace else end_line.textLength()))

                for line, ypos in zip(line_not_set[:-1], ypos_list[:-1]):
                    line.setPosition(QPointF(x_offset, ypos))
                if out_of_vspace:
                    if end_char:
                        end_base_width = end_metrics[0]
                        if end_base_width == -1:
                            end_base_width = block_width
                        end_width = (
                            end_base_width
                            + end_metrics[1]
                            + end_metrics[2]
                        )
                        if not len(line_not_set) == 1:
                            x_offset -= self.calculate_line_spacing(
                                end_width,
                                block_line_spacing,
                                block_line_spacing_type,
                            )
                        if self.has_flow:
                            end_slot = self.flow_rect(self.flow_line)
                            x_offset = doc_margin + end_slot.left()
                            self.flow_line += 1
                            self.flow_actual_ends.append(block.position() + end_line.textStart() + end_line.textLength())
                            if self.koharu_plan is not None:
                                char_records.setdefault(end_char_id, {})[
                                    'koharu_slot_width'
                                ] = end_slot.width()
                        end_line.setPosition(QPointF(x_offset, end_ypos))
                        char_records.setdefault(end_char_id, {}).update({
                            'line_width': end_width,
                            'base_width': end_base_width,
                            'right_margin': end_metrics[1],
                            'left_margin': end_metrics[2],
                        })
                    else:
                        line_not_set = [end_line]
                        ypos_list = [end_ypos]
                        width_list = [end_metrics]
                        line_char_ids = [end_char_id]
                else:
                    end_line.setPosition(QPointF(x_offset, end_ypos))

                if out_of_vspace:
                    is_first_line = False

            strip_space_textlen = (
                _grapheme_count(text.lstrip())
                if utf16_indexing
                else text_len - num_lspaces
            )
            if strip_space_textlen > 1 and single_char_h is not None:
                run_height = max(line_bottom - line_y_offset, 0.0)
                cell_height = min(
                    single_char_h,
                    run_height / strip_space_textlen,
                )
                for ii in range(strip_space_textlen - 1):
                    blk_char_yoffset.append([
                        line_y_offset + ii * cell_height,
                        line_y_offset + (ii + 1) * cell_height,
                    ])
                blk_char_yoffset.append([blk_char_yoffset[-1][1], line_bottom])
            else:
                blk_char_yoffset.append([line_y_offset, line_bottom])

            line_y_offset = max(line_bottom, doc_margin)
            char_idx += text_len - num_lspaces
            if ruby_metric is not None and char_idx >= ruby_unit_end:
                active_ruby_metric = None
        tl.endLayout()

        self.layout_left = x_offset
        self.shrink_width = max(self.max_width - self.layout_left - doc_margin + 0.01, self.shrink_width)
        self.shrink_height = max(shrink_height + 0.01 - doc_margin, self.shrink_height)
        self.x_offset_lst.append(x_offset)
        self.y_offset_lst.append(blk_char_yoffset)
        self.line_spaces_lst.append(blk_line_spaces)
        self.per_char_records.append(char_records)
        if (
            not custom_rendering and not self.has_flow and 0 < blk_text_len <= 128
            and '\ufffc' not in blk_text
            and not column_overflow and not text_combine_ranges
            and not ruby_metrics and not tl.preeditAreaText()
            and 0 < tl.lineCount() == len(ypos_list)
            and all(
                emphasis_values(char_format)[0] == 'none'
                for char_format in self.block_qcharfmt_lst[block_no]
            )
            and tl.lineAt(0).textStart() == 0
            and tl.lineAt(tl.lineCount() - 1).textStart()
            + tl.lineAt(tl.lineCount() - 1).textLength() == blk_text_len
        ):
            additional_formats = self._plain_column_formats(tl)
            if additional_formats is None:
                return
            self._plain_column_cache[block_no] = _PlainColumnLayout(
                self._plain_column_key(block, blk_text, additional_formats),
                tuple(
                    (tl.lineAt(number).textStart(), tl.lineAt(number).textLength())
                    for number in range(tl.lineCount())
                ),
                tuple(ypos_list), column_advance, shrink_height,
                tuple(tuple(offsets) for offsets in blk_char_yoffset),
                tuple(
                    (trailing, leading, tuple(offsets), position)
                    for trailing, leading, offsets, position in blk_line_spaces
                ),
                tuple((position, tuple(record.items()))
                      for position, record in char_records.items()),
            )
