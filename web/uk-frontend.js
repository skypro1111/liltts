// The Ukrainian front end in JavaScript: the rules of liltts.ukrainian and the dictionary of liltts.stress_lite
// (and the part of num2words they call), so that the browser demo needs no Python. It must give exactly what
// the Python front end gives, because the model was trained on that. Where Python and JavaScript differ
// (regular-expression classes, whitespace, string indices) the Python behaviour is spelled out here; the
// comments name the Python function each part follows.
//
// Without a dictionary no stress is added and no apostrophe restored.
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.UkFrontend = api;
})(typeof self !== "undefined" ? self : globalThis, function () {
"use strict";

// --- tables: written by scripts/js_frontend_tables.py from the Python front end; do not edit by hand ---
const T = {"version": "uk-1", "acute": "\u0301", "stress": "\u02c8", "specials": ["<pad>", "<bos>", "<eos>", "<sp>", "<unk>"], "punctuation": [",", ".", "?", "!", ";", ":", "\"", "'", "(", ")", "\u2014", "\u2026"], "consonants": ["p", "p\u02b2", "p\u02d0", "p\u02b2\u02d0", "b", "b\u02b2", "b\u02d0", "b\u02b2\u02d0", "t", "t\u02b2", "t\u02d0", "t\u02b2\u02d0", "d", "d\u02b2", "d\u02d0", "d\u02b2\u02d0", "k", "k\u02b2", "k\u02d0", "k\u02b2\u02d0", "\u0261", "\u0261\u02b2", "\u0261\u02d0", "\u0261\u02b2\u02d0", "f", "f\u02b2", "f\u02d0", "f\u02b2\u02d0", "s", "s\u02b2", "s\u02d0", "s\u02b2\u02d0", "z", "z\u02b2", "z\u02d0", "z\u02b2\u02d0", "\u0283", "\u0283\u02b2", "\u0283\u02d0", "\u0283\u02b2\u02d0", "\u0292", "\u0292\u02b2", "\u0292\u02d0", "\u0292\u02b2\u02d0", "x", "x\u02b2", "x\u02d0", "x\u02b2\u02d0", "\u0266", "\u0266\u02b2", "\u0266\u02d0", "\u0266\u02b2\u02d0", "m", "m\u02b2", "m\u02d0", "m\u02b2\u02d0", "n", "n\u02b2", "n\u02d0", "n\u02b2\u02d0", "l", "l\u02b2", "l\u02d0", "l\u02b2\u02d0", "r", "r\u02b2", "r\u02d0", "r\u02b2\u02d0", "\u028b", "\u028b\u02b2", "\u028b\u02d0", "\u028b\u02b2\u02d0", "t\u0361s", "t\u0361s\u02b2", "t\u0361s\u02d0", "t\u0361s\u02b2\u02d0", "d\u0361z", "d\u0361z\u02b2", "d\u0361z\u02d0", "d\u0361z\u02b2\u02d0", "t\u0361\u0283", "t\u0361\u0283\u02b2", "t\u0361\u0283\u02d0", "t\u0361\u0283\u02b2\u02d0", "d\u0361\u0292", "d\u0361\u0292\u02b2", "d\u0361\u0292\u02d0", "d\u0361\u0292\u02b2\u02d0", "j", "j\u02d0", "w", "\u028d", "u\u032f"], "vowels": ["\u0251", "\u025b", "i", "\u026a", "u", "\u0254"], "letters": "\u0430\u0431\u0432\u0433\u0491\u0434\u0435\u0454\u0436\u0437\u0438\u0456\u0457\u0439\u043a\u043b\u043c\u043d\u043e\u043f\u0440\u0441\u0442\u0443\u0444\u0445\u0446\u0447\u0448\u0449\u044c\u044e\u044f'", "vowelLetters": "\u0430\u0435\u0454\u0438\u0456\u0457\u043e\u0443\u044e\u044f", "iotated": "\u044f\u044e\u0454\u0457", "consonantLetters": "\u0431\u0432\u0433\u0491\u0434\u0436\u0437\u043a\u043b\u043c\u043d\u043f\u0440\u0441\u0442\u0444\u0445\u0446\u0447\u0448\u0449", "clitics": ["\u0430", "\u0430\u0436", "\u0431", "\u0431\u0435\u0437", "\u0431\u0438", "\u0432", "\u0432\u043e", "\u0432\u0456\u0434", "\u0434\u043b\u044f", "\u0434\u043e", "\u0436", "\u0436\u0435", "\u0437", "\u0437\u0430", "\u0437\u043e", "\u0437\u0456", "\u0439", "\u043a", "\u043a\u0443", "\u043d\u0430", "\u043d\u0430\u0434", "\u043d\u0435", "\u043e", "\u043e\u0431", "\u043e\u0434", "\u043e\u0441\u044c", "\u043e\u0442", "\u043f\u043e", "\u043f\u0440\u0438", "\u043f\u0440\u043e", "\u043f\u0456\u0434", "\u0442\u0430", "\u0443", "\u0445\u043e\u0447", "\u0447\u0438", "\u0449\u0435", "\u0456", "\u0456\u0437"], "quotes": {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "`": "'", "\u02bc": "'", "\u02b9": "'", "\u2032": "'", "\u00b4": "\u0301", "\u201c": "\"", "\u201d": "\"", "\u201e": "\"", "\u201f": "\"", "\u00ab": "\"", "\u00bb": "\"", "\u2013": "\u2014", "\u2015": "\u2014", "\u2011": "-", "[": "(", "{": "(", "]": ")", "}": ")", "\u044b": "\u0438", "\u042b": "\u0418", "\u044d": "\u0435", "\u042d": "\u0415", "\u044a": "'", "\u042a": "'"}, "latin": {"a": "\u0430", "b": "\u0431", "c": "\u043a", "d": "\u0434", "e": "\u0435", "f": "\u0444", "g": "\u0433", "h": "\u0445", "i": "\u0456", "j": "\u0434\u0436", "k": "\u043a", "l": "\u043b", "m": "\u043c", "n": "\u043d", "o": "\u043e", "p": "\u043f", "q": "\u043a", "r": "\u0440", "s": "\u0441", "t": "\u0442", "u": "\u0443", "v": "\u0432", "w": "\u0432", "x": "\u043a\u0441", "y": "\u0456", "z": "\u0437"}, "latinPairs": {"sh": "\u0448", "ch": "\u0447", "th": "\u0442", "ph": "\u0444", "oo": "\u0443", "ee": "\u0456", "kh": "\u0445", "zh": "\u0436", "ck": "\u043a"}, "latinNames": {"a": "\u0435\u0439", "b": "\u0431\u0456", "c": "\u0441\u0456", "d": "\u0434\u0456", "e": "\u0456", "f": "\u0435\u0444", "g": "\u0434\u0436\u0456", "h": "\u0435\u0439\u0447", "i": "\u0430\u0439", "j": "\u0434\u0436\u0435\u0439", "k": "\u043a\u0435\u0439", "l": "\u0435\u043b", "m": "\u0435\u043c", "n": "\u0435\u043d", "o": "\u043e\u0443", "p": "\u043f\u0456", "q": "\u043a'\u044e", "r": "\u0430\u0440", "s": "\u0435\u0441", "t": "\u0442\u0456", "u": "\u044e", "v": "\u0432\u0456", "w": "\u0434\u0430\u0431\u043b \u044e", "x": "\u0435\u043a\u0441", "y": "\u0432\u0430\u0439", "z": "\u0437\u0435\u0434"}, "cyrillicNames": {"\u0431": "\u0431\u0435", "\u0432": "\u0432\u0435", "\u0433": "\u0433\u0435", "\u0491": "\u0491\u0435", "\u0434": "\u0434\u0435", "\u0436": "\u0436\u0435", "\u0437": "\u0437\u0435", "\u043a": "\u043a\u0430", "\u043b": "\u0435\u043b", "\u043c": "\u0435\u043c", "\u043d": "\u0435\u043d", "\u043f": "\u043f\u0435", "\u0440": "\u0435\u0440", "\u0441": "\u0435\u0441", "\u0442": "\u0442\u0435", "\u0444": "\u0435\u0444", "\u0445": "\u0445\u0430", "\u0446": "\u0446\u0435", "\u0447": "\u0447\u0435", "\u0448": "\u0448\u0430", "\u0449": "\u0449\u0430"}, "abbreviations": [["\u0442. \u0434.", "\u0442\u043e\u0449\u043e"], ["\u0442.\u0434.", "\u0442\u043e\u0449\u043e"], ["\u0442. \u043f.", "\u0442\u043e\u0449\u043e"], ["\u0442.\u043f.", "\u0442\u043e\u0449\u043e"], ["\u0456 \u0442.\u0434", "\u0456 \u0442\u0430\u043a \u0434\u0430\u043b\u0456"], ["\u043d\u0430\u043f\u0440.", "\u043d\u0430\u043f\u0440\u0438\u043a\u043b\u0430\u0434"], ["\u0434\u0438\u0432.", "\u0434\u0438\u0432\u0438\u0441\u044c"], ["\u0442\u0438\u0441.", "\u0442\u0438\u0441\u044f\u0447"], ["\u043c\u043b\u043d", "\u043c\u0456\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], ["\u043c\u043b\u0440\u0434", "\u043c\u0456\u043b\u044c\u044f\u0440\u0434\u0456\u0432"], ["\u0432\u0443\u043b.", "\u0432\u0443\u043b\u0438\u0446\u044f"], ["\u043f\u0440\u043e\u0441\u043f.", "\u043f\u0440\u043e\u0441\u043f\u0435\u043a\u0442"], ["\u0433\u0440\u043d.", "\u0433\u0440\u0438\u0432\u0435\u043d\u044c"], ["\u043a\u043e\u043f.", "\u043a\u043e\u043f\u0456\u0439\u043e\u043a"], ["\u0456\u043c.", "\u0456\u043c\u0435\u043d\u0456"], ["\u043f\u0440\u043e\u0444.", "\u043f\u0440\u043e\u0444\u0435\u0441\u043e\u0440"], ["\u0430\u043a\u0430\u0434.", "\u0430\u043a\u0430\u0434\u0435\u043c\u0456\u043a"], ["\u0440.", "\u0440\u043e\u043a\u0443"], ["\u0440\u0440.", "\u0440\u043e\u043a\u0456\u0432"], ["\u0441\u0442.", "\u0441\u0442\u043e\u043b\u0456\u0442\u0442\u044f"], ["\u0445\u0432.", "\u0445\u0432\u0438\u043b\u0438\u043d"], ["\u0441\u0435\u043a.", "\u0441\u0435\u043a\u0443\u043d\u0434"], ["\u0433\u043e\u0434.", "\u0433\u043e\u0434\u0438\u043d"], ["\u043a\u0433", "\u043a\u0456\u043b\u043e\u0433\u0440\u0430\u043c\u0456\u0432"], ["\u043a\u043c", "\u043a\u0456\u043b\u043e\u043c\u0435\u0442\u0440\u0456\u0432"]], "units": {"%": ["masculine", ["\u0432\u0456\u0434\u0441\u043e\u0442\u043e\u043a", "\u0432\u0456\u0434\u0441\u043e\u0442\u043a\u0438", "\u0432\u0456\u0434\u0441\u043e\u0442\u043a\u0456\u0432"]], "$": ["masculine", ["\u0434\u043e\u043b\u0430\u0440", "\u0434\u043e\u043b\u0430\u0440\u0438", "\u0434\u043e\u043b\u0430\u0440\u0456\u0432"]], "\u20ac": ["neuter", ["\u0454\u0432\u0440\u043e", "\u0454\u0432\u0440\u043e", "\u0454\u0432\u0440\u043e"]], "\u20b4": ["feminine", ["\u0433\u0440\u0438\u0432\u043d\u044f", "\u0433\u0440\u0438\u0432\u043d\u0456", "\u0433\u0440\u0438\u0432\u0435\u043d\u044c"]], "\u0433\u0440\u043d": ["feminine", ["\u0433\u0440\u0438\u0432\u043d\u044f", "\u0433\u0440\u0438\u0432\u043d\u0456", "\u0433\u0440\u0438\u0432\u0435\u043d\u044c"]], "\u00b0": ["masculine", ["\u0433\u0440\u0430\u0434\u0443\u0441", "\u0433\u0440\u0430\u0434\u0443\u0441\u0438", "\u0433\u0440\u0430\u0434\u0443\u0441\u0456\u0432"]]}, "ordinalEndings": {"\u0439": ["nominative", "masculine"], "\u0438\u0439": ["nominative", "masculine"], "\u0456\u0439": ["nominative", "masculine"], "\u0430": ["nominative", "feminine"], "\u044f": ["nominative", "feminine"], "\u0435": ["nominative", "neuter"], "\u0433\u043e": ["genitive", "masculine"], "\u043e\u0433\u043e": ["genitive", "masculine"], "\u0457": ["genitive", "feminine"], "\u043e\u0457": ["genitive", "feminine"], "\u043c\u0443": ["locative", "masculine"], "\u043e\u043c\u0443": ["locative", "masculine"], "\u0443": ["accusative", "feminine"], "\u044e": ["accusative", "feminine"], "\u0438\u043c": ["instrumental", "masculine"], "\u0456\u043c": ["locative", "masculine"], "\u0438\u043c\u0438": ["instrumental", "plural"], "\u0456": ["nominative", "plural"], "\u0445": ["genitive", "plural"], "\u0438\u0445": ["genitive", "plural"]}, "hard": {"nominative masculine": "\u0438\u0439", "genitive masculine": "\u043e\u0433\u043e", "dative masculine": "\u043e\u043c\u0443", "accusative masculine": "\u0438\u0439", "instrumental masculine": "\u0438\u043c", "locative masculine": "\u043e\u043c\u0443", "nominative feminine": "\u0430", "genitive feminine": "\u043e\u0457", "dative feminine": "\u0456\u0439", "accusative feminine": "\u0443", "instrumental feminine": "\u043e\u044e", "locative feminine": "\u0456\u0439", "nominative neuter": "\u0435", "genitive neuter": "\u043e\u0433\u043e", "dative neuter": "\u043e\u043c\u0443", "accusative neuter": "\u0435", "instrumental neuter": "\u0438\u043c", "locative neuter": "\u043e\u043c\u0443", "nominative plural": "\u0456", "genitive plural": "\u0438\u0445", "instrumental plural": "\u0438\u043c\u0438"}, "soft": {"nominative masculine": "\u0456\u0439", "genitive masculine": "\u044c\u043e\u0433\u043e", "dative masculine": "\u044c\u043e\u043c\u0443", "accusative masculine": "\u0456\u0439", "instrumental masculine": "\u0456\u043c", "locative masculine": "\u044c\u043e\u043c\u0443", "nominative feminine": "\u044f", "genitive feminine": "\u044c\u043e\u0457", "dative feminine": "\u0456\u0439", "accusative feminine": "\u044e", "instrumental feminine": "\u044c\u043e\u044e", "locative feminine": "\u0456\u0439", "nominative neuter": "\u0454", "genitive neuter": "\u044c\u043e\u0433\u043e", "dative neuter": "\u044c\u043e\u043c\u0443", "accusative neuter": "\u0454", "instrumental neuter": "\u0456\u043c", "locative neuter": "\u044c\u043e\u043c\u0443", "nominative plural": "\u0456", "genitive plural": "\u0456\u0445", "instrumental plural": "\u0456\u043c\u0438"}, "yearCases": {"\u0440\u0456\u043a": "nominative", "\u0440\u043e\u043a\u0443": "genitive", "\u0440\u043e\u0446\u0456": "locative", "\u0440\u043e\u043a\u043e\u043c": "instrumental", "\u0440.": "genitive", "\u0440\u0440.": "genitive"}, "orthographic": [["\u043d\u0442\u0441\u044c\u043a", "\u043d\u044c\u0441\u044c\u043a"], ["\u0441\u0442\u0441\u044c\u043a", "\u0441\u044c\u043a"], ["\u043d\u0442\u0441\u0442", "\u043d\u0441\u0442"], ["\u0441\u0442\u0447", "\u0448\u0447"], ["\u0441\u0442\u0434", "\u0437\u0434"], ["\u0441\u0442\u0441", "\u0441\u02d0"], ["^\u0437\u0448", "\u0448\u02d0"], ["\u0437\u0448", "\u0436\u0448"], ["^\u0437\u0447", "\u0448\u0447"], ["\u0437\u0447", "\u0436\u0447"], ["([\u0431\u0432\u0433\u0491\u0434])\\1", "\\1\u02d0"], ["([^\u0434]+)\u0436\u0436", "\\1\u0436\u02d0"], ["([^\u0434]+)\u0437\u0437", "\\1\u0437\u02d0"], ["([\u0439\u043a\u043b\u043c\u043d\u043f\u0440\u0441\u0442\u0444\u0445\u0446\u0447\u0448\u0449])\\1", "\\1\u02d0"], ["\u0434\u0436\u0434\u0436", "\u0434\u0436\u02d0"], ["\u0434\u0437\u0434\u0437", "\u0434\u0437\u02d0"]], "chars": [[["\u0434\u0437\u044c", "d\u0361z\u02b2"], ["\u0442\u044c\u0441", "t\u0361s\u02b2\u02d0"]], [["\u0434\u0436", "d\u0361\u0292"], ["\u0434\u0437", "d\u0361z"], ["\u0434\u0441", "d\u0361zs"], ["\u0434\u0448", "d\u0361\u0292\u0283"], ["\u0434\u0447", "d\u0361\u0292t\u0361\u0283"], ["\u0434\u0446", "d\u0361zt\u0361s"], ["\u0442\u0441", "t\u0361s"], ["\u0442\u0448", "t\u0361\u0283\u0283"], ["\u0442\u0447", "t\u0361\u0283\u02d0"], ["\u0442\u0446", "t\u0361s\u02d0"]], [["\u0430", "\u0251"], ["\u0431", "b"], ["\u0432", "\u028b"], ["\u0433", "\u0266"], ["\u0491", "\u0261"], ["\u0434", "d"], ["\u0435", "\u025b"], ["\u0454", "j\u025b"], ["\u0436", "\u0292"], ["\u0437", "z"], ["\u0438", "\u026a"], ["\u0456", "i"], ["\u0457", "ji"], ["\u0439", "j"], ["\u043a", "k"], ["\u043b", "l"], ["\u043c", "m"], ["\u043d", "n"], ["\u043e", "\u0254"], ["\u043f", "p"], ["\u0440", "r"], ["\u0441", "s"], ["\u0442", "t"], ["\u0443", "u"], ["\u0444", "f"], ["\u0445", "x"], ["\u0446", "t\u0361s"], ["\u0447", "t\u0361\u0283"], ["\u0448", "\u0283"], ["\u0449", "\u0283t\u0361\u0283"], ["\u044c", "\u02b2"], ["\u044e", "ju"], ["\u044f", "j\u0251"], ["\u02c8", "\u02c8"]]], "palatalizable": "[tdsznlrbp\u028bf\u0261mk\u0266x\u0283\u0292]", "voicedObstruent": "[bdz\u0292\u0261\u0266]", "vowel": "[\u0251\u025bi\u026au\u0254]", "voicing": [["p", "b"], ["s", "z"], ["t\u0361s\u02b2", "d\u0361z\u02b2"], ["t", "d"], ["f", "v"], ["\u0283t\u0361\u0283", "\u0292d\u0361\u0292"], ["x", "\u0266"], ["k", "\u0261"], ["\u0283", "\u0292"], ["t\u02b2", "d\u02b2"], ["s\u02b2", "z\u02b2"], ["t\u0361\u0283", "d\u0361\u0292"], ["t\u0361s", "d\u0361z"]], "numbers": {"zero": "\u043d\u0443\u043b\u044c", "ones": {"1": "\u043e\u0434\u0438\u043d", "2": "\u0434\u0432\u0430", "3": "\u0442\u0440\u0438", "4": "\u0447\u043e\u0442\u0438\u0440\u0438", "5": "\u043f'\u044f\u0442\u044c", "6": "\u0448\u0456\u0441\u0442\u044c", "7": "\u0441\u0456\u043c", "8": "\u0432\u0456\u0441\u0456\u043c", "9": "\u0434\u0435\u0432'\u044f\u0442\u044c"}, "onesFeminine": {"1": "\u043e\u0434\u043d\u0430", "2": "\u0434\u0432\u0456", "3": "\u0442\u0440\u0438", "4": "\u0447\u043e\u0442\u0438\u0440\u0438", "5": "\u043f'\u044f\u0442\u044c", "6": "\u0448\u0456\u0441\u0442\u044c", "7": "\u0441\u0456\u043c", "8": "\u0432\u0456\u0441\u0456\u043c", "9": "\u0434\u0435\u0432'\u044f\u0442\u044c"}, "tens": {"0": "\u0434\u0435\u0441\u044f\u0442\u044c", "1": "\u043e\u0434\u0438\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "2": "\u0434\u0432\u0430\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "3": "\u0442\u0440\u0438\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "4": "\u0447\u043e\u0442\u0438\u0440\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "5": "\u043f'\u044f\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "6": "\u0448\u0456\u0441\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "7": "\u0441\u0456\u043c\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "8": "\u0432\u0456\u0441\u0456\u043c\u043d\u0430\u0434\u0446\u044f\u0442\u044c", "9": "\u0434\u0435\u0432'\u044f\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u044c"}, "twenties": {"2": "\u0434\u0432\u0430\u0434\u0446\u044f\u0442\u044c", "3": "\u0442\u0440\u0438\u0434\u0446\u044f\u0442\u044c", "4": "\u0441\u043e\u0440\u043e\u043a", "5": "\u043f'\u044f\u0442\u0434\u0435\u0441\u044f\u0442", "6": "\u0448\u0456\u0441\u0442\u0434\u0435\u0441\u044f\u0442", "7": "\u0441\u0456\u043c\u0434\u0435\u0441\u044f\u0442", "8": "\u0432\u0456\u0441\u0456\u043c\u0434\u0435\u0441\u044f\u0442", "9": "\u0434\u0435\u0432'\u044f\u043d\u043e\u0441\u0442\u043e"}, "hundreds": {"1": "\u0441\u0442\u043e", "2": "\u0434\u0432\u0456\u0441\u0442\u0456", "3": "\u0442\u0440\u0438\u0441\u0442\u0430", "4": "\u0447\u043e\u0442\u0438\u0440\u0438\u0441\u0442\u0430", "5": "\u043f'\u044f\u0442\u0441\u043e\u0442", "6": "\u0448\u0456\u0441\u0442\u0441\u043e\u0442", "7": "\u0441\u0456\u043c\u0441\u043e\u0442", "8": "\u0432\u0456\u0441\u0456\u043c\u0441\u043e\u0442", "9": "\u0434\u0435\u0432'\u044f\u0442\u0441\u043e\u0442"}, "thousands": {"1": ["\u0442\u0438\u0441\u044f\u0447\u0430", "\u0442\u0438\u0441\u044f\u0447\u0456", "\u0442\u0438\u0441\u044f\u0447"], "2": ["\u043c\u0456\u043b\u044c\u0439\u043e\u043d", "\u043c\u0456\u043b\u044c\u0439\u043e\u043d\u0438", "\u043c\u0456\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], "3": ["\u043c\u0456\u043b\u044c\u044f\u0440\u0434", "\u043c\u0456\u043b\u044c\u044f\u0440\u0434\u0438", "\u043c\u0456\u043b\u044c\u044f\u0440\u0434\u0456\u0432"], "4": ["\u0442\u0440\u0438\u043b\u044c\u0439\u043e\u043d", "\u0442\u0440\u0438\u043b\u044c\u0439\u043e\u043d\u0438", "\u0442\u0440\u0438\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], "5": ["\u043a\u0432\u0430\u0434\u0440\u0438\u043b\u044c\u0439\u043e\u043d", "\u043a\u0432\u0430\u0434\u0440\u0438\u043b\u044c\u0439\u043e\u043d\u0438", "\u043a\u0432\u0430\u0434\u0440\u0438\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], "6": ["\u043a\u0432\u0456\u043d\u0442\u0438\u043b\u044c\u0439\u043e\u043d", "\u043a\u0432\u0456\u043d\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0438", "\u043a\u0432\u0456\u043d\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], "7": ["\u0441\u0435\u043a\u0441\u0442\u0438\u043b\u044c\u0439\u043e\u043d", "\u0441\u0435\u043a\u0441\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0438", "\u0441\u0435\u043a\u0441\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], "8": ["\u0441\u0435\u043f\u0442\u0438\u043b\u044c\u0439\u043e\u043d", "\u0441\u0435\u043f\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0438", "\u0441\u0435\u043f\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], "9": ["\u043e\u043a\u0442\u0438\u043b\u044c\u0439\u043e\u043d", "\u043e\u043a\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0438", "\u043e\u043a\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u0456\u0432"], "10": ["\u043d\u043e\u043d\u0456\u043b\u044c\u0439\u043e\u043d", "\u043d\u043e\u043d\u0456\u043b\u044c\u0439\u043e\u043d\u0438", "\u043d\u043e\u043d\u0456\u043b\u044c\u0439\u043e\u043d\u0456\u0432"]}, "onesOrdinals": {"1": ["\u043f\u0435\u0440\u0448\u0438\u0439", "\u043e\u0434\u043d\u043e"], "2": ["\u0434\u0440\u0443\u0433\u0438\u0439", "\u0434\u0432\u043e\u0445"], "3": ["\u0442\u0440\u0435\u0442\u0456\u0439", "\u0442\u0440\u044c\u043e\u0445"], "4": ["\u0447\u0435\u0442\u0432\u0435\u0440\u0442\u0438\u0439", "\u0447\u043e\u0442\u0438\u0440\u044c\u043e\u0445"], "5": ["\u043f'\u044f\u0442\u0438\u0439", "\u043f'\u044f\u0442\u0438"], "6": ["\u0448\u043e\u0441\u0442\u0438\u0439", "\u0448\u0435\u0441\u0442\u0438"], "7": ["\u0441\u044c\u043e\u043c\u0438\u0439", "\u0441\u0435\u043c\u0438"], "8": ["\u0432\u043e\u0441\u044c\u043c\u0438\u0439", "\u0432\u043e\u0441\u044c\u043c\u0438"], "9": ["\u0434\u0435\u0432'\u044f\u0442\u0438\u0439", "\u0434\u0435\u0432'\u044f\u0442\u0438"], "10": ["\u0434\u0435\u0441\u044f\u0442\u0438\u0439", "\u0434\u0435\u0441\u044f\u0442\u0438"], "11": ["\u043e\u0434\u0438\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u043e\u0434\u0438\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "12": ["\u0434\u0432\u0430\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0434\u0432\u0430\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "13": ["\u0442\u0440\u0438\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0442\u0440\u0438\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "14": ["\u0447\u043e\u0442\u0438\u0440\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0447\u043e\u0442\u0438\u0440\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "15": ["\u043f'\u044f\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u043f'\u044f\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "16": ["\u0448\u0456\u0441\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0448\u0456\u0441\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "17": ["\u0441\u0456\u043c\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0441\u0456\u043c\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "18": ["\u0432\u0456\u0441\u0456\u043c\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0432\u0456\u0441\u0456\u043c\u043d\u0430\u0434\u0446\u044f\u0442\u0438"], "19": ["\u0434\u0435\u0432'\u044f\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0434\u0435\u0432'\u044f\u0442\u043d\u0430\u0434\u0446\u044f\u0442\u0438"]}, "twentiesOrdinals": {"2": ["\u0434\u0432\u0430\u0434\u0446\u044f\u0442\u0438\u0439", "\u0434\u0432\u0430\u0434\u0446\u044f\u0442\u0438"], "3": ["\u0442\u0440\u0438\u0434\u0446\u044f\u0442\u0438\u0439", "\u0442\u0440\u0438\u0434\u0446\u044f\u0442\u0438"], "4": ["\u0441\u043e\u0440\u043e\u043a\u043e\u0432\u0438\u0439", "\u0441\u043e\u0440\u043e\u043a\u0430"], "5": ["\u043f'\u044f\u0442\u0434\u0435\u0441\u044f\u0442\u0438\u0439", "\u043f'\u044f\u0442\u0434\u0435\u0441\u044f\u0442\u0438"], "6": ["\u0448\u0456\u0441\u0442\u0434\u0435\u0441\u044f\u0442\u0438\u0439", "\u0448\u0456\u0441\u0442\u0434\u0435\u0441\u044f\u0442\u0438"], "7": ["\u0441\u0456\u043c\u0434\u0435\u0441\u044f\u0442\u0438\u0439", "\u0441\u0456\u043c\u0434\u0435\u0441\u044f\u0442\u0438"], "8": ["\u0432\u0456\u0441\u0456\u043c\u0434\u0435\u0441\u044f\u0442\u0438\u0439", "\u0432\u0456\u0441\u0456\u043c\u0434\u0435\u0441\u044f\u0442\u0438"], "9": ["\u0434\u0435\u0432'\u044f\u043d\u043e\u0441\u0442\u0438\u0439", "\u0434\u0435\u0432'\u044f\u043d\u043e\u0441\u0442\u0438"]}, "hundredsOrdinals": {"1": ["\u0441\u043e\u0442\u0438\u0439", "\u0441\u0442\u043e"], "2": ["\u0434\u0432\u043e\u0445\u0441\u043e\u0442\u0438\u0439", "\u0434\u0432\u043e\u0445\u0441\u043e\u0442"], "3": ["\u0442\u0440\u044c\u043e\u0445\u0441\u043e\u0442\u0438\u0439", "\u0442\u0440\u044c\u043e\u0445\u0441\u043e\u0442"], "4": ["\u0447\u043e\u0442\u0438\u0440\u044c\u043e\u0445\u0441\u043e\u0442\u0438\u0439", "\u0447\u043e\u0442\u0438\u0440\u044c\u043e\u0445\u0441\u043e\u0442"], "5": ["\u043f'\u044f\u0442\u0438\u0441\u043e\u0442\u0438\u0439", "\u043f'\u044f\u0442\u0441\u043e\u0442"], "6": ["\u0448\u0435\u0441\u0442\u0438\u0441\u043e\u0442\u0438\u0439", "\u0448\u0456\u0441\u0442\u0441\u043e\u0442"], "7": ["\u0441\u0435\u043c\u0438\u0441\u043e\u0442\u0438\u0439", "\u0441\u0456\u043c\u0441\u043e\u0442"], "8": ["\u0432\u043e\u0441\u044c\u043c\u0438\u0441\u043e\u0442\u0438\u0439", "\u0432\u0456\u0441\u0456\u043c\u0441\u043e\u0442"], "9": ["\u0434\u0435\u0432'\u044f\u0442\u0438\u0441\u043e\u0442\u0438\u0439", "\u0434\u0435\u0432'\u044f\u0442\u0441\u043e\u0442"]}, "prefixesOrdinal": {"1": "\u0442\u0438\u0441\u044f\u0447\u043d\u0438\u0439", "2": "\u043c\u0456\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439", "3": "\u043c\u0456\u043b\u044c\u044f\u0440\u0434\u043d\u0438\u0439", "4": "\u0442\u0440\u0438\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439", "5": "\u043a\u0432\u0430\u0434\u0440\u0438\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439", "6": "\u043a\u0432\u0456\u043d\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439", "7": "\u0441\u0435\u043a\u0441\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439", "8": "\u0441\u0435\u043f\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439", "9": "\u043e\u043a\u0442\u0438\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439", "10": "\u043d\u043e\u043d\u0456\u043b\u044c\u0439\u043e\u043d\u043d\u0438\u0439"}}};
// --- end of tables ---

const ACUTE = T.acute, STRESS = T.stress;
const PAD = T.specials[0], BOS = T.specials[1], EOS = T.specials[2], SP = T.specials[3], UNK = T.specials[4];
const PHONES = T.consonants.concat(T.vowels);
const SYMBOLS = T.specials.concat(T.punctuation, PHONES);
const SYMBOL_TO_ID = new Map(SYMBOLS.map((symbol, index) => [symbol, index]));
const PHONE_SET = new Set(PHONES), VOWEL_SET = new Set(T.vowels), PUNCTUATION_SET = new Set(T.punctuation);
const CLITICS = new Set(T.clitics), LETTER_SET = new Set(T.letters);


// --- Python's character classes ----------------------------------------------------------------------------------
// \w is a letter, any kind of number or the underscore; \d a decimal digit of any script; \s and str.strip() the
// Unicode white space (JavaScript's \s lacks U+001C-1F and U+0085 and adds U+FEFF); \b the edge of a \w run.
const W = "\\p{L}\\p{N}_";
const D = "\\p{Nd}";
const S = "[\\t-\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000]";
const NOT_S = S.replace("[", "[^");
const LETTER = "[\\p{L}\\p{Nl}\\p{No}]";               // [^\W\d_]
const re = (source, flags = "gu") => new RegExp(source, flags);
const STRIP_RE = re(`^${S}+|${S}+$`);
const strip = (text) => text.replace(STRIP_RE, "");
const SPACES_RE = re(`${S}+`);
const IS_ALPHA_RE = re("^\\p{L}$", "u");
const isAlpha = (char) => IS_ALPHA_RE.test(char);
const escape = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const without = (text, char) => text.split(char).join("");

// int() of a run of decimal digits: every script's digits are ten in a row from its zero.
const DIGIT_RE = re(D, "u");
function digits(text) {
  let out = "";
  for (const char of text) {
    const code = char.codePointAt(0);
    if (code >= 48 && code <= 57) { out += char; continue; }
    let zero = code;
    while (DIGIT_RE.test(String.fromCodePoint(zero - 1))) zero -= 1;
    out += String((code - zero) % 10);
  }
  return out.replace(/^0+(?=.)/, "");
}

// --- numbers (num2words, lang_UK) ----------------------------------------------------------------------------------
const N = T.numbers;
const has = (table, key) => Object.prototype.hasOwnProperty.call(table, key);
function lookup(table, key) {                             // a missing key is Python's KeyError
  if (!has(table, key)) throw new RangeError("no numeral for " + key);
  return table[key];
}
function triples(number) {                                // utils.splitbyx(str(n), 3)
  const first = number.length % 3 || 3;
  const parts = [Number(number.slice(0, first))];
  for (let i = first; i < number.length; i += 3) parts.push(Number(number.slice(i, i + 3)));
  return parts;
}
function pluralize(n, forms) {                            // Num2Word_UK.pluralize
  if (n % 100 < 10 || n % 100 > 20) return forms[n % 10 === 1 ? 0 : n % 10 > 1 && n % 10 < 5 ? 1 : 2];
  return forms[2];
}
function intWords(parts, feminine) {                      // Num2Word_UK._int2word, nominative
  if (parts.every((x) => x === 0)) return N.zero;
  const words = [];
  let i = parts.length;
  for (const x of parts) {
    i -= 1;
    if (x === 0) continue;
    const n1 = x % 10, n2 = Math.floor(x / 10) % 10, n3 = Math.floor(x / 100);
    if (n3 > 0) words.push(lookup(N.hundreds, n3));
    if (n2 > 1) words.push(lookup(N.twenties, n2));
    if (n2 === 1) words.push(lookup(N.tens, n1));
    else if (n1 > 0) words.push(lookup(i === 1 || (feminine && i === 0) ? N.onesFeminine : N.ones, n1));
    if (i > 0) words.push(pluralize(x, lookup(N.thousands, i)));
  }
  return words.join(" ");
}
function ordinalWords(number) {                           // Num2Word_UK.to_ordinal
  const parts = triples(number);
  let level = 0;
  while (parts[parts.length - 1] === 0) {
    level += 1;
    parts.pop();
    if (!parts.length) throw new RangeError("no ordinal of zero");            // IndexError in Python
  }
  const last = parts[parts.length - 1];
  const words = [];
  if (parts.length > 1) words.push(intWords(parts.slice(0, -1).concat(new Array(level + 1).fill(0)), false));
  const n1 = last % 10, n2 = Math.floor(last / 10) % 10, n3 = Math.floor(last / 100), two = n2 * 10 + n1;
  const side = level === 0 ? 0 : 1;                       // last_fragment_to_ordinal
  if (two === 0) words.push(lookup(N.hundredsOrdinals, n3)[side]);
  else if (side === 1 && last === 1) { /* "one thousandth" is just "thousandth" */ }
  else {
    const tail = two < 20 ? [lookup(N.onesOrdinals, two)] : two % 10 === 0 ? [lookup(N.twentiesOrdinals, n2)]
      : [side === 0 ? [lookup(N.twenties, n2)] : lookup(N.twentiesOrdinals, n2), lookup(N.onesOrdinals, n1)];
    if (side === 0) {
      if (n3 > 0) words.push(lookup(N.hundreds, n3));
      for (const item of tail) words.push(item[0]);
    } else {
      words.push((n3 > 0 ? lookup(N.hundredsOrdinals, n3)[1] : "") + tail.map((item) => item[1]).join(""));
    }
  }
  let output = words.join(" ");
  if (last === 1 && level > 0 && output !== "") output += " ";
  if (level > 0) output += lookup(N.prefixesOrdinal, level);
  return output;
}
function declinedOrdinal(number, grammaticalCase, gender) {      // ukrainian._ordinal
  const words = ordinalWords(number).split(SPACES_RE).filter(Boolean);
  const last = words[words.length - 1];
  const table = last.endsWith("ій") ? T.soft : last.endsWith("ий") ? T.hard : null;
  if (!table) return words.join(" ");
  const ending = has(table, `${grammaticalCase} ${gender}`) ? table[`${grammaticalCase} ${gender}`] : table["nominative masculine"];
  words[words.length - 1] = last.slice(0, -2) + ending;
  return words.join(" ");
}
// ukrainian._words: ``raw`` is a run of digits. What num2words cannot say (zero as an ordinal, 10**33 and more) is
// read digit by digit, as the chain of fallbacks there ends.
function numberWords(raw, to = "cardinal", grammaticalCase = "nominative", gender = "masculine") {
  const number = digits(raw);
  try {
    if (to === "ordinal") return declinedOrdinal(number, grammaticalCase, gender);
    return intWords(triples(number), gender === "feminine");
  } catch (error) {
    if (!(error instanceof RangeError)) throw error;
    return Array.from(raw, (digit) => intWords([Number(digits(digit))], false)).join(" ");
  }
}
function pluralForm(raw) {                                // ukrainian._plural_form
  const n = Number(digits(raw).slice(-2));
  if (n >= 11 && n <= 14) return 2;
  return n % 10 === 1 ? 0 : n % 10 >= 2 && n % 10 <= 4 ? 1 : 2;
}

// --- normalization (ukrainian.normalize) ---------------------------------------------------------------------------
const ABBREVIATIONS = new Map(T.abbreviations);
const ABBREVIATION_RE = re(`(?<![${W}'])(` + T.abbreviations.map(([key]) => key).sort((a, b) => b.length - a.length).map(escape).join("|")
                           + `)(?![${W}])`, "giu");
const TIME_RE = re(`(?<![${W}])(${D}{1,2}):(${D}{2})(?![${W}])`);
const YEAR_RE = re(`(?<![${W}])(${D}{1,4})${S}+(рік|року|році|роком|рр?\\.)(?![${W}])`);
const NUMBER_RE = re(`(?<whole>${D}{1,3}(?:[ \\xa0]${D}{3})+|${D}+)(?:[.,](?<fraction>${D}+))?`
                     + `(?:(?<dash>-)(?<ending>[а-яіїєґ]{1,3})(?![${W}]))?${S}?(?<unit>%|\\$|€|₴|°|грн(?![${W}]))?`, "giu");
const LATIN_RE = /[A-Za-z]+/g;
const CYRILLIC = "[А-Яа-яІіЇїЄєҐґˈ]";
const WORD_WITH_APOSTROPHES_RE = re(`${CYRILLIC}+(?:'${CYRILLIC}+)*`);
const SPACE_BEFORE_MARK_RE = re(`${S}+([,.?!;:…)])`);
const DASH_RE = re(`-{2,}|${S}-${S}|^-${S}`);

function yearWords(match, number, word) {
  const grammaticalCase = has(T.yearCases, word) ? T.yearCases[word] : "genitive";
  return ` ${numberWords(number, "ordinal", grammaticalCase, "masculine")} ${word.endsWith(".") ? "року" : word}`;
}
function timeWords(match, hours, minutes) {
  return ` ${numberWords(hours, "cardinal", "nominative", "feminine")} `
       + `${minutes !== "00" ? numberWords(minutes, "cardinal", "nominative", "feminine") : "нуль нуль"} `;
}
function numberText(...found) {
  const groups = found[found.length - 1];
  const whole = without(without(groups.whole, " "), "\xa0");
  if (groups.dash && groups.ending) {
    const ending = groups.ending.toLowerCase();
    const [grammaticalCase, gender] = has(T.ordinalEndings, ending) ? T.ordinalEndings[ending] : ["nominative", "masculine"];
    return " " + numberWords(whole, "ordinal", grammaticalCase, gender) + " ";
  }
  if (groups.fraction) {
    let text = `${numberWords(whole, "cardinal", "nominative", "feminine")} кома ${numberWords(groups.fraction, "cardinal", "nominative", "feminine")}`;
    if (groups.unit) text += " " + T.units[groups.unit.toLowerCase()][1][1];
    return " " + text + " ";
  }
  if (groups.unit) {
    const [gender, forms] = T.units[groups.unit.toLowerCase()];
    return ` ${numberWords(whole, "cardinal", "nominative", gender)} ${forms[pluralForm(whole)]} `;
  }
  return " " + numberWords(whole) + " ";
}
function latinWord(word) {
  if (word === word.toUpperCase() && word.length <= 5) {            // an acronym is spelled
    return Array.from(word, (c) => T.latinNames[c.toLowerCase()] || "").join(" ");
  }
  const lower = word.toLowerCase();
  let out = "";
  for (let i = 0; i < lower.length;) {
    const pair = lower.slice(i, i + 2);
    if (has(T.latinPairs, pair)) { out += T.latinPairs[pair]; i += 2; }
    else { out += T.latin[lower[i]] || ""; i += 1; }
  }
  return out;
}

function normalize(text) {
  text = text.normalize("NFD");                           // separates a combining acute from its vowel
  text = Array.from(text, (char) => (has(T.quotes, char) ? T.quotes[char] : char)).join("");
  text = text.split(ACUTE).join(STRESS);
  text = text.normalize("NFC");
  text = text.replace(/[̀-ͯ]/g, "");
  text = text.replace(/\.{3,}/g, "…");
  text = text.replace(DASH_RE, "—");
  text = text.split("№").join(" номер ").split("\u00a7").join(" параграф ").split("&").join(" і ").split("+").join(" плюс ");
  text = text.replace(ABBREVIATION_RE, (found) => (ABBREVIATIONS.has(found.toLowerCase()) ? ABBREVIATIONS.get(found.toLowerCase()) : found));
  text = text.replace(TIME_RE, timeWords);
  text = text.replace(YEAR_RE, yearWords);
  text = text.replace(NUMBER_RE, numberText);
  text = text.replace(LATIN_RE, latinWord);
  text = restoreApostrophes(text);
  text = text.replace(SPACE_BEFORE_MARK_RE, "$1");
  return strip(text.replace(SPACES_RE, " "));
}

// --- the stress dictionary (stress_lite.Lexicon, DictionaryStress) -------------------------------------------------
const MAGIC = "TVSTRESS1";
const encoder = new TextEncoder();

class Lexicon {
  constructor(data) {
    if (!(data instanceof Uint8Array)) data = new Uint8Array(data);
    for (let i = 0; i < MAGIC.length; i++) {
      if (data[i] !== MAGIC.charCodeAt(i)) throw new Error("not a packed stress dictionary");
    }
    const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
    let position = MAGIC.length;
    this.entries = view.getUint32(position, true);
    const blocks = view.getUint32(position + 4, true), indexSize = view.getUint32(position + 8, true);
    position += 12;
    this.firstAt = new Uint32Array(blocks);               // where each block's first form starts (after its length)
    for (let block = 0, end = position + indexSize; position < end; block++) {
      this.firstAt[block] = position + 1;
      position += 1 + data[position];
    }
    this.offsets = new Uint32Array(blocks + 1);
    for (let block = 0; block < blocks; block++) this.offsets[block] = view.getUint32(position + 4 * block, true);
    this.start = position + 4 * blocks;
    this.offsets[blocks] = data.length - this.start;
    this.bytes = data;
    this.current = new Uint8Array(256);
  }

  // The stress positions of a form, [] for a known form without them, null for an unknown one. Case matters.
  get(word) {
    const key = encoder.encode(word), data = this.bytes;
    let low = 0, high = this.firstAt.length;              // bisect_right over the first form of every block
    while (low < high) {
      const middle = (low + high) >> 1, at = this.firstAt[middle], size = data[at - 1];
      let order = 0;
      for (let i = 0; i < size && i < key.length && !order; i++) order = key[i] - data[at + i];
      if ((order || key.length - size) < 0) high = middle;
      else low = middle + 1;
    }
    if (low === 0) return null;
    const current = this.current;
    let position = this.start + this.offsets[low - 1], length = 0;
    const end = this.start + this.offsets[low];
    while (position < end) {
      const shared = data[position], size = data[position + 1];
      current.set(data.subarray(position + 2, position + 2 + size), shared);
      length = shared + size;
      position += 2 + size;
      const count = data[position];
      let order = 0;
      for (let i = 0; i < length && i < key.length && !order; i++) order = current[i] - key[i];
      order = order || length - key.length;
      if (order === 0) return Array.from(data.subarray(position + 1, position + 1 + count));
      if (order > 0) return null;
      position += 1 + count;
    }
    return null;
  }

  has(word) { return this.get(word) !== null; }
}

let lexicon = null;
function install(data) {
  lexicon = new Lexicon(data);
  return lexicon;
}

const CASED_RE = re("\\p{Cased}", "u");
function title(word) {                                    // str.title()
  let out = "", inside = false;
  for (const char of word) {
    out += inside ? char.toLowerCase() : char.toUpperCase();
    inside = CASED_RE.test(char);
  }
  return out;
}
function capitalize(word) {                               // str.capitalize()
  const chars = Array.from(word);
  return chars.length ? chars[0].toUpperCase() + chars.slice(1).join("").toLowerCase() : word;
}
const APOSTROPHES_RE = /[’ʼ`]/g;
function positionsOf(word) {
  let found = lexicon.get(word);
  if (found !== null) return found;
  const candidates = [word.toLowerCase(), title(word), capitalize(word)];
  const plain = word.replace(APOSTROPHES_RE, "'");
  if (plain !== word) candidates.push(plain, plain.toLowerCase(), title(plain), capitalize(plain));
  for (const candidate of candidates) {
    if (candidate === word) continue;
    found = lexicon.get(candidate);
    if (found !== null) return found;
  }
  return null;
}
function stressedWord(word) {                             // the word with its marks, or null when it is not known
  const positions = positionsOf(word);
  if (positions === null) return null;
  const chars = Array.from(word);                         // the positions count characters, not UTF-16 units
  for (const position of positions.slice().sort((a, b) => b - a)) chars.splice(position, 0, STRESS);
  return chars.join("");
}
const DICTIONARY_WORD_RE = re(`${LETTER}+(?:['’ʼ\`-]${LETTER}+)*`);
function autoStress(text) {
  if (!lexicon) return text;
  return text.replace(DICTIONARY_WORD_RE, (word) => {
    let marked = stressedWord(word);
    if (marked === null && word.includes("-")) {          // an ad-hoc compound (Київ-Львів): its parts one by one
      marked = word.split("-").map((part) => stressedWord(part) || part).join("-");
    }
    return marked === null ? word : marked;
  });
}

const NOT_SPACES_RE = re(`${NOT_S}+`);
function stressText(text) {                               // ukrainian.stress_text
  const plain = without(text, STRESS);
  if (plain === text) return autoStress(text);
  const given = text.match(NOT_SPACES_RE) || [], filled = autoStress(plain).match(NOT_SPACES_RE) || [];
  if (given.length !== filled.length) return text;       // keep the given marks, fill the words without one
  return given.map((g, i) => (g.includes(STRESS) || without(g, STRESS) !== without(filled[i], STRESS) ? g : filled[i])).join(" ");
}

function restoreWord(word) {                              // ukrainian._restore_word
  const lower = without(word.toLowerCase(), STRESS);
  if (!lexicon || !lexicon.entries || lower.includes("'") || lexicon.has(lower)) return word;
  const found = [];
  for (let i = 1; i < lower.length; i++) {
    if (T.iotated.includes(lower[i]) && T.consonantLetters.includes(lower[i - 1]) && lexicon.has(lower.slice(0, i) + "'" + lower.slice(i))) found.push(i);
  }
  if (found.length !== 1) return word;
  let letters = -1, at = 0;
  for (; at < word.length; at++) {
    if (word[at] !== STRESS && ++letters === found[0]) break;
  }
  return word.slice(0, at) + "'" + word.slice(at);
}
function restoreApostrophes(text) {
  return text.replace(WORD_WITH_APOSTROPHES_RE, restoreWord);
}

// --- letters to phones (ukrainian.word_ipa, word_phones, phrase_words) ----------------------------------------------
const ORTHOGRAPHIC = T.orthographic.map(([pattern, replacement]) => [re(pattern), replacement.replace(/\\(\d)/g, "$$$1")]);
const AFTER_VOWEL_RE = re(`(${T.vowel})ˈ`);
const SOFT_BEFORE_I_RE = re(`(${T.palatalizable})(ː?)(ˈ?)i`);
const SOFT_BEFORE_J_RE = re(`(${T.palatalizable})(ː?)j`);
const VOICING = T.voicing.map(([voiceless, voiced]) => [re(`${voiceless}(${T.voicedObstruent}+)`), voiced + "$1"]);
const HARD = "(?![ʲˈː])[\\p{L}\\p{Nl}\\p{No}]";            // [^ʲ\W\d_ˈ͡ː!]: a letter that is not one of the marks
const SOFT_DENTAL_RE = re(`([tdsznl])(${HARD})ʲ`);
const SOFT_TS_RE = re(`t͡s(${HARD})ʲ`), SOFT_DZ_RE = re(`d͡z(${HARD})ʲ`);
const CODA_V_RE = re(`(${T.vowel})ʋ(?=[bdzʒɡɦmnlrpftskxʃʋjt]|$|!)`);
const ROUND_V_RE = re("(^|[^ɑɛiɪuɔ\\u032f])ʋ(ˈ?[ɔu])");
const UNIT_RE = re("ˈ|(?:[td]\\u0361[szʃʒ]|[a-zɑɛɪɔʊɐʋɦɡʃʒʍ])[ʲː\\u032f]*");

function wordIpa(word) {
  let p = word;
  for (const [pattern, replacement] of ORTHOGRAPHIC) p = p.replace(pattern, replacement);
  p = p.split("'").join("!");
  for (const table of T.chars) {
    for (const [key, value] of table) p = p.split(key).join(value);
  }
  p = p.replace(AFTER_VOWEL_RE, "ˈ$1").replace(/ˈ+/g, "ˈ");
  // palatalization before /i/ and /j/
  p = p.replace(SOFT_BEFORE_I_RE, "$1ʲ$2$3i").replace(SOFT_BEFORE_J_RE, "$1ʲ$2").replace(/ʲːj/g, "ʲː").replace(/st͡sʲː?/gu, "sʲt͡sʲ");
  // regressive voicing assimilation
  for (;;) {
    const previous = p;
    for (const [pattern, replacement] of VOICING) p = p.replace(pattern, replacement);
    if (p === previous) break;
  }
  p = p.split("v").join("ʋ");
  // soft dentals before soft consonants
  p = p.replace(SOFT_DENTAL_RE, "$1ʲ$2ʲ").replace(/([tdsznl])t͡sʲ/gu, "$1ʲt͡sʲ").replace(/([tdsznl])d͡zʲ/gu, "$1ʲd͡zʲ");
  p = p.replace(SOFT_TS_RE, "t͡sʲ$1ʲ").replace(SOFT_DZ_RE, "d͡zʲ$1ʲ");
  p = p.split("d͡zt͡sʲ").join("d͡zʲt͡sʲ").split("t͡sd͡zʲ").join("t͡sʲd͡zʲ");
  // hushing before hissing, hissing before hushing
  p = p.split("ʒt͡sʲ").join("zʲt͡sʲ").split("t͡ʃt͡sʲ").join("t͡sʲː").split("ʃt͡sʲ").join("sʲt͡sʲ").split("ʃsʲ").join("sʲː");
  p = p.split("zʒ").join("ʒː").split("sʃ").join("ʃː").split("zt͡s").join("ʒt͡s").split("zd͡ʒ").join("ʒd͡ʒ");
  p = p.replace(/ʲʲ+/g, "ʲ");
  // /ʋ/: [u̯] in a coda (after a vowel, before a consonant or at the end), [w] before /ɔ, u/
  p = p.replace(CODA_V_RE, "$1u̯").replace(ROUND_V_RE, "$1w$2").replace(/^ʋ(?=[ptkfsʃx])/u, "ʍ");
  p = p.split("!").join("");
  return p.replace(/ʲ?ːʲ/g, "ʲː");
}

function wordPhones(word) {                               // [[phone, stress], ...] of one lowercase word
  const phones = [];
  let stressed = false;
  for (const [found] of wordIpa(word).matchAll(UNIT_RE)) {
    if (found === "ˈ") { stressed = true; continue; }
    const unit = found.replace(/[ʲː̯]/g, "") + (found.includes("ʲ") ? "ʲ" : "") + (found.includes("ː") ? "ː" : "")
               + (found.includes("̯") ? "̯" : "");
    let level = 0;
    if (VOWEL_SET.has(unit) && stressed) { level = 1; stressed = false; }
    phones.push([unit, level]);
  }
  const vowels = phones.map(([phone], index) => (VOWEL_SET.has(phone) ? index : -1)).filter((index) => index >= 0);
  if (vowels.length === 1 && !phones.some(([, level]) => level) && !CLITICS.has(without(word, STRESS))) phones[vowels[0]][1] = 1;
  return phones;
}

const WORD_BREAK_RE = re(`(?:${S}|-)+`);
const EDGE_APOSTROPHES_RE = /^'+|'+$/g;
function phraseWords(piece) {                             // the words of a text piece without punctuation
  const words = [];
  for (const raw of piece.toLowerCase().split(WORD_BREAK_RE)) {
    let word = Array.from(raw).filter((c) => LETTER_SET.has(c) || c === STRESS).join("").replace(EDGE_APOSTROPHES_RE, "");
    if (!without(word, STRESS).replace(EDGE_APOSTROPHES_RE, "")) continue;
    const first = word.indexOf(STRESS);                   // one mark per word: the first is kept
    if (first >= 0) word = word.slice(0, first + 1) + without(word.slice(first + 1), STRESS);
    const letters = without(without(word, STRESS), "'");
    if (!Array.from(T.vowelLetters).some((v) => word.includes(v)) && letters.length > 1) {      // ДТП, США: spelled
      for (const c of word) {
        if (has(T.cyrillicNames, c)) words.push(wordPhones(T.cyrillicNames[c]));
      }
      continue;
    }
    const phones = wordPhones(word);
    if (phones.length) words.push(phones);
  }
  return words;
}

// --- text to symbols (liltts.text) ----------------------------------------------------------------------------------
// The text has nothing that sounds: signs only, or no Ukrainian letters. A caller that reads long texts skips such
// a piece, so it must be able to tell this error from every other one.
class NothingToPronounce extends Error {
  constructor(message) {
    super(message);
    this.name = "NothingToPronounce";
  }
}

// Punctuation marks and the stretches of text between them, in order (text._pieces). The text is walked by code
// point, as Python walks a string.
function textPieces(text) {
  const chars = Array.from(text), pieces = [];
  let start = 0;
  const closeWord = (end) => {
    const word = strip(chars.slice(start, end).join(""));
    if (word) pieces.push(word);
  };
  chars.forEach((char, i) => {
    if (!PUNCTUATION_SET.has(char)) return;
    if (char === "'" && i > 0 && i < chars.length - 1) {
      const before = chars[i - 1], after = chars[i + 1];
      // an apostrophe inside a word belongs to its spelling
      if ((isAlpha(before) && (isAlpha(after) || after === STRESS)) || (before === STRESS && isAlpha(after))) return;
    }
    closeWord(i);
    pieces.push(char);
    start = i + 1;
  });
  closeWord(chars.length);
  return pieces;
}

// The inventory symbol for a sound of the rules, or null (text._inventory_sound).
function inventorySound(sound) {
  if (PHONE_SET.has(sound)) return sound;
  const short = without(sound, "ː");
  for (const candidate of [short, without(sound, "ʲ"), without(short, "ʲ"), without(sound, "̯")]) {
    if (SYMBOL_TO_ID.has(candidate)) return candidate;
  }
  return null;
}

// text.phonemize. ``autoStress`` is Python's auto_stress argument; a page has no environment to turn it off with,
// so it is on unless the caller says otherwise (and does nothing until a dictionary is installed).
// A private-use character a caller may put into a text: it is not spoken and changes no symbol; the result's
// ``marks`` give, for each one, the position of the first symbol of the word after it.
const MARK = "\ue000";

function wordsIn(text) {                                  // how many words the front end makes of a normalised text
  let count = 0;
  for (const piece of textPieces(text)) if (!PUNCTUATION_SET.has(piece)) count += phraseWords(piece).length;
  return count;
}

function phonemize(text, autoStress = true) {
  if (typeof text !== "string" || !strip(text)) throw new Error("the text must be a non-empty string");
  // Marks are taken out before anything reads the text; each is remembered by the number of words in front of it.
  const parts = text.split(MARK), before = [], marks = [];
  for (let k = 1; k < parts.length; k++) {
    const head = parts.slice(0, k).join("");
    before.push(strip(head) ? wordsIn(normalize(head)) : 0);
  }
  let said = 0;
  text = normalize(parts.join(""));
  if (autoStress) text = stressText(text);

  const symbols = [], ids = [], stress = [], unknown = [];
  let sounds = false;                                     // is the last symbol a sound (the unknown sound included)?
  let heard = false;                                      // has there been a sound at all?
  const append = (symbol, level, sounding) => {
    symbols.push(symbol);
    ids.push(SYMBOL_TO_ID.get(symbol));
    stress.push(level);
    sounds = sounding;
    heard = heard || sounding;
  };
  append(BOS, 0, false);
  for (const piece of textPieces(text)) {
    if (PUNCTUATION_SET.has(piece)) {
      if (symbols[symbols.length - 1] !== piece) append(piece, 0, false);
      continue;
    }
    for (const word of phraseWords(piece)) {
      while (before.length && before[0] <= said) {        // the mark stands before this word
        marks.push(symbols.length);
        before.shift();
      }
      said += 1;
      if (sounds) append(SP, 0, false);
      for (const [sound, level] of word) {
        const symbol = inventorySound(sound);
        if (symbol === null) {
          unknown.push(sound);
          append(UNK, 0, true);
        } else {
          append(symbol, VOWEL_SET.has(symbol) ? level : 0, PHONE_SET.has(symbol));
        }
      }
    }
  }
  for (let k = 0; k < before.length; k++) marks.push(symbols.length);
  append(EOS, 0, false);
  if (!heard) throw new NothingToPronounce("there is nothing to pronounce in this text");
  return { symbols, ids, stress, unknown, marks };
}

return {
  FRONTEND_VERSION: T.version, SYMBOLS, PAD, BOS, EOS, SP, UNK, STRESS, MARK,
  Lexicon, install, normalize, stressText, wordIpa, wordPhones, numberWords, phonemize, NothingToPronounce,
};
});
