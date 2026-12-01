"""A stress dictionary that needs nothing but Python.

``ukrainian-word-stress`` keeps its 2.9M word forms in a marisa trie (a C
extension) and resolves heteronyms with Stanza. Neither runs under Pyodide, so
the browser demo reads the same dictionary from one packed file instead:

    install(open("stress.bin", "rb").read())

After that ``liltts.ukrainian`` restores apostrophes and places stress from
this file. Stress follows the package's own dictionary-only mode with
``on_ambiguity="first"``: a word with one stress pattern (98.7% of the forms)
gets exactly what the full package gives; a heteronym (``за́мок``/``замо́к``)
gets its first reading, because there is no parser to choose by context.

File layout (``pack``): word forms sorted by their UTF-8 bytes, in blocks of
``BLOCK``. Inside a block a form stores only what differs from the one before
it. Looking a word up is a binary search over the first form of every block
and a walk through one block, so nothing is unpacked up front and memory
stays at the size of the file.
"""

import bisect
import re
import struct

MAGIC = b"TVSTRESS1"
BLOCK = 32
_HEADER = struct.Struct("<III")       # entries, blocks, bytes of the block index


def pack(entries):
    """``entries``: iterable of ``(word, positions)`` where ``positions`` are
    the character offsets at which a stress mark is inserted (empty for a known
    word without stress data). Forms longer than 255 bytes are left out."""
    items = sorted({(word.encode("utf-8"), bytes(positions)) for word, positions in entries if len(word.encode("utf-8")) < 256})
    firsts, offsets, data = bytearray(), [], bytearray()
    previous = b""
    for index, (key, accents) in enumerate(items):
        if index % BLOCK == 0:
            firsts += bytes((len(key),)) + key
            offsets.append(len(data))
            previous = b""
        shared = 0
        while shared < min(len(key), len(previous)) and key[shared] == previous[shared]:
            shared += 1
        data += bytes((shared, len(key) - shared)) + key[shared:] + bytes((len(accents),)) + accents
        previous = key
    return MAGIC + _HEADER.pack(len(items), len(offsets), len(firsts)) + bytes(firsts) + struct.pack(f"<{len(offsets)}I", *offsets) + bytes(data)


class Lexicon:
    """Read-only view of a packed dictionary. ``word in lexicon`` is exact
    (case matters, as in the trie); ``get`` returns the stress positions,
    ``()`` for a known word without them, ``None`` for an unknown word."""

    def __init__(self, data):
        data = bytes(data)
        if data[:len(MAGIC)] != MAGIC:
            raise ValueError("not a packed stress dictionary")
        position = len(MAGIC)
        self.entries, blocks, index_size = _HEADER.unpack_from(data, position)
        position += _HEADER.size
        self._firsts, end = [], position + index_size
        while position < end:
            size = data[position]
            self._firsts.append(data[position + 1:position + 1 + size])
            position += 1 + size
        self._offsets = struct.unpack_from(f"<{blocks}I", data, position)
        self._data = memoryview(data)[position + 4 * blocks:]

    def __len__(self):
        return self.entries

    def __bool__(self):
        return self.entries > 0

    def __contains__(self, word):
        return self.get(word) is not None

    def get(self, word):
        key = word.encode("utf-8")
        block = bisect.bisect_right(self._firsts, key) - 1
        if block < 0:
            return None
        data, position = self._data, self._offsets[block]
        end = self._offsets[block + 1] if block + 1 < len(self._offsets) else len(data)
        current = b""
        while position < end:
            shared, size = data[position], data[position + 1]
            current = current[:shared] + bytes(data[position + 2:position + 2 + size])
            position += 2 + size
            count = data[position]
            if current == key:
                return tuple(data[position + 1:position + 1 + count])
            if current > key:
                return None
            position += 1 + count
        return None


# As in ukrainian_word_stress: letter runs joined by apostrophes or hyphens.
_WORD = re.compile(r"[^\W\d_]+(?:['’ʼ`-][^\W\d_]+)*")
_APOSTROPHES = str.maketrans("’ʼ`", "'''")


class DictionaryStress:
    """``Stressifier(disambiguation="dictionary", on_ambiguity="first")`` of
    ukrainian-word-stress, reading a ``Lexicon``."""

    def __init__(self, lexicon, stress_symbol="ˈ"):
        self.lexicon, self.stress_symbol = lexicon, stress_symbol

    def _positions(self, word):
        found = self.lexicon.get(word)
        if found is not None:
            return found
        candidates = [word.lower(), word.title(), word.capitalize()]
        normalized = word.translate(_APOSTROPHES)
        if normalized != word:
            candidates += [normalized, normalized.lower(), normalized.title(), normalized.capitalize()]
        for candidate in candidates:
            if candidate != word:
                found = self.lexicon.get(candidate)
                if found is not None:
                    return found
        return None

    def _word(self, word):
        """The word with its marks, or ``None`` when it is not in the dictionary."""
        positions = self._positions(word)
        if positions is None:
            return None
        for position in sorted(positions, reverse=True):
            word = word[:position] + self.stress_symbol + word[position:]
        return word

    def __call__(self, text):
        result, last = [], 0
        for match in _WORD.finditer(text):
            word = match.group()
            marked = self._word(word)
            if marked is None and "-" in word:      # an ad-hoc compound (Київ-Львів): its parts one by one
                marked = "-".join(self._word(part) or part for part in word.split("-"))
            if marked is not None:
                result += [text[last:match.start()], marked]
                last = match.end()
        result.append(text[last:])
        return "".join(result)


def install(data):
    """Make ``liltts.ukrainian`` use this dictionary for apostrophes and
    stress instead of ukrainian-word-stress. Returns the ``Lexicon``."""
    from . import ukrainian
    lexicon = Lexicon(data)
    ukrainian._lexicon = lexicon
    ukrainian._stressifier = DictionaryStress(lexicon, ukrainian.STRESS)
    return lexicon
