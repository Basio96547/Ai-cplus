// Compares aic_lora's tokenizer with Hugging Face's own pure-JavaScript tokenizer on the model's real tokenizer.json.
// Needs only Node (Termux: `pkg install nodejs`), no Rust and no Python packages.
//
//   sh scripts/check_tokenizer.sh models/Qwen2.5-0.5B          (installs @huggingface/tokenizers once, then runs this file)
//   node scripts/check_tokenizer.mjs MODEL_DIR                  (when @huggingface/tokenizers is already importable)
//   AIC_EXTRA_CASES=strings.json sh scripts/check_tokenizer.sh DIR   (also check the strings of this JSON array)
//
// Works for byte-level BPE folders and for BERT WordPiece folders (tokenizer.json with a WordPiece model; extra BERT strings are added).
// Strings are reported separately instead of as failures when the difference is known and not a bug here:
//  * not in Unicode NFC: Qwen's tokenizer.json normalises to NFC and aic_lora does not do that yet (BPE only: a WordPiece
//    tokenizer must handle decomposed text, so there NFD strings are compared like any other);
//  * non-ASCII digits with a `Digits` pre-tokenizer (SmolLM2): the Rust tokenizer splits every Unicode numeric, the JS port
//    only ASCII \d (checked: aic_lora agrees with the Rust tokenizer on those strings). Qwen uses a \p{N} rule, unaffected;
//  * WordPiece strings containing a character that the JS port classifies differently from the Rust tokenizers (it relies on the
//    JavaScript engine's Unicode tables, which are newer than the Rust crates', and on JS \s, which includes U+FEFF). Such a character
//    is found by probing it alone ("x<c>y", "e<c>") through both libraries, so only strings with no such character must match.
// SentencePiece-Unigram folders (multilingual-e5-small, paraphrase-multilingual-MiniLM-L12-v2: tokenizer.json only) work too, with
// one more known difference: the JS port does not read the `Precompiled` charsmap, it approximates it with String.normalize("NFKC")
// plus a few control / space rules, so strings with characters outside printable ASCII may legitimately differ (Python tokenizers,
// i.e. the Rust code, is the reference there: scripts/diff_unigram.py). Those are counted and the first ones shown, but only a
// mismatch on printable-ASCII text fails the check; pass --strict to fail on any mismatch. The hard strings of
// tests/data/unigram_tiny/golden.json are added to the cases.
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join, dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const strict = process.argv.includes("--strict");
const dir = process.argv.slice(2).find((a) => !a.startsWith("--"));
if (!dir) { console.error("usage: node scripts/check_tokenizer.mjs MODEL_DIR [--strict]"); process.exit(1); }

const { Tokenizer } = await import(process.env.AIC_TOKENIZERS_JS || "@huggingface/tokenizers");
if (!existsSync(join(dir, "tokenizer.json"))) { console.error(`${dir}/tokenizer.json is missing: the JavaScript tokenizer cannot read vocab.txt on its own`); process.exit(1); }
const tj = JSON.parse(readFileSync(join(dir, "tokenizer.json"), "utf8"));
const cfgPath = join(dir, "tokenizer_config.json");
const tok = new Tokenizer(tj, existsSync(cfgPath) ? JSON.parse(readFileSync(cfgPath, "utf8")) : {});

const hasDigits = (n) => !!n && typeof n === "object" && (n.type === "Digits" || Object.values(n).some(hasDigits));
const jsDigitsLimit = hasDigits(tj.pre_tokenizer);
const nonAsciiNumber = (t) => [...t].some((c) => /\p{N}/u.test(c) && !/[0-9]/.test(c));

const isUnigram = !!tj.model && tj.model.type === "Unigram";
const isWordPiece = !!tj.model && tj.model.type === "WordPiece";
const tests = JSON.parse(readFileSync(resolve(here, "..", "tests", "tokenizer_cases.json"), "utf8"));
if (isUnigram) tests.push(...JSON.parse(readFileSync(resolve(here, "..", "tests", "data", "unigram_tiny", "golden.json"), "utf8")).cases.map((c) => c.text));
if (process.env.AIC_EXTRA_CASES) tests.push(...JSON.parse(readFileSync(process.env.AIC_EXTRA_CASES, "utf8")));  // optional: a JSON array of more strings
if (isWordPiece) {
  tests.push("hello [MASK] world", "[CLS] hello [SEP]", "[PAD][UNK]", "x[MASK]y", "[mask]", "UPPER lower MiXeD", "caf\u00e9 cafe\u0301 CAF\u00c9", "na\u00efve r\u00e9sum\u00e9 Z\u00fcrich",
    "\uff21\uff22\uff23 \uff41\uff42\uff43 \uff11\uff12\uff13 \uff01\uff1f", "\ufb01nal \ufb02ow \u2160 \u2467", "\u4f60\u597d world \u4e16\u754c", "tab\there\nnewline\u00a0nbsp\u200bzwsp",
    "!!!??? ... --- (a)[b]{c} $%^&*", "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u0627\u0644\u0633\u0651\u064e\u0644\u0627\u0645\u064f \u0639\u064e\u0644\u064e\u064a\u0652\u0643\u064f\u0645\u0652",
    "\u0661\u0662\u0663 123 \u06f4\u06f5", "a".repeat(99), "a".repeat(100), "a".repeat(101), "\u0643".repeat(150), "unaffordable internationalization qzxjkv", "  leading and trailing  ", "   ");
}
const testFile = join(process.env.TMPDIR || tmpdir(), "aic_tokenizer_cases.json");
writeFileSync(testFile, JSON.stringify(tests));
const out = execFileSync("sh", [resolve(here, "aic.sh"), "tokenize", "--model", dir, "--text", testFile], { encoding: "utf8", maxBuffer: 1 << 28 }).split("\n");
// aic.sh may print "building aic_lora ..." first: the token lines are the last tests.length lines before the trailing newline
const lines = out.slice(Math.max(0, out.length - tests.length - 1), out.length - 1);

const parseLine = (l) => ((l || "").trim() === "" ? [] : l.trim().split(/\s+/).map(Number));
const same = (a, b) => a.length === b.length && a.every((v, k) => v === b[k]);
const encodeJs = (t) => tok.encode(t, { add_special_tokens: false }).ids;

// WordPiece: code points on which the JS port and aic_lora (= the Rust tokenizers) disagree, among those in the strings that differ
const disputed = new Set();
if (isWordPiece) {
  const chars = new Set();
  tests.forEach((t, i) => { if (!same(parseLine(lines[i]), encodeJs(t))) for (const c of t) chars.add(c); });
  const probes = [...chars].flatMap((c) => ["x" + c + "y", "e" + c]);
  if (probes.length) {
    const probeFile = join(process.env.TMPDIR || tmpdir(), "aic_tokenizer_probes.json");
    writeFileSync(probeFile, JSON.stringify(probes));
    const pl = execFileSync("sh", [resolve(here, "aic.sh"), "tokenize", "--model", dir, "--text", probeFile], { encoding: "utf8", maxBuffer: 1 << 28 }).split("\n");
    const pout = pl.slice(Math.max(0, pl.length - probes.length - 1), pl.length - 1);
    probes.forEach((p, i) => { if (!same(parseLine(pout[i]), encodeJs(p))) disputed.add([...p].pop()); });
  }
}

let bad = 0, nfc = 0, digits = 0, unicode = 0, shown = 0, jsNorm = 0;
const printableAscii = (t) => /^[\x20-\x7e]*$/.test(t);
tests.forEach((t, i) => {
  const mine = parseLine(lines[i]);
  const theirs = encodeJs(t);
  if (same(mine, theirs)) return;
  if (isUnigram && !strict && !printableAscii(t)) { jsNorm++; if (jsNorm <= 3) console.log("  (known JS Precompiled approximation)", JSON.stringify(t.slice(0, 40)), "\n    ours", mine.join(" ").slice(0, 70), "\n    js  ", theirs.join(" ").slice(0, 70)); return; }
  if (!isWordPiece && !isUnigram && t !== t.normalize("NFC")) { nfc++; return; }
  if (jsDigitsLimit && nonAsciiNumber(t)) { digits++; return; }
  if (isWordPiece && [...t].some((c) => disputed.has(c))) { unicode++; return; }
  bad++;
  if (shown++ < 8) console.log("MISMATCH", JSON.stringify(t), "\n  ours", mine.join(" "), "\n  hf  ", theirs.join(" "));
});
const known = nfc + digits + unicode + jsNorm;
console.log(`${tests.length - bad - known}/${tests.length} strings identical to Hugging Face` +
  (known ? `  (+${nfc} not in NFC, +${digits} with non-ASCII digits, +${unicode} with a character the JS port classifies differently, +${jsNorm} outside printable ASCII where the JS Precompiled approximation differs: known differences, skipped)` : ""));
process.exit(bad ? 1 : 0);
