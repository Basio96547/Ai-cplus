// Compares aic_lora's tokenizer with Hugging Face's own pure-JavaScript tokenizer on the model's real tokenizer.json.
// Needs only Node (Termux: `pkg install nodejs`), no Rust and no Python packages.
//
//   sh scripts/check_tokenizer.sh models/Qwen2.5-0.5B          (installs @huggingface/tokenizers once, then runs this file)
//   node scripts/check_tokenizer.mjs MODEL_DIR                  (when @huggingface/tokenizers is already importable)
//
// Two kinds of strings are reported separately instead of as failures, because the difference is known and not a bug here:
//  * not in Unicode NFC: Qwen's tokenizer.json normalises to NFC and aic_lora does not do that yet;
//  * non-ASCII digits with a `Digits` pre-tokenizer (SmolLM2): the Rust tokenizer splits every Unicode numeric, the JS port
//    only ASCII \d (checked: aic_lora agrees with the Rust tokenizer on those strings). Qwen uses a \p{N} rule, unaffected.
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
const tj = JSON.parse(readFileSync(join(dir, "tokenizer.json"), "utf8"));
const cfgPath = join(dir, "tokenizer_config.json");
const tok = new Tokenizer(tj, existsSync(cfgPath) ? JSON.parse(readFileSync(cfgPath, "utf8")) : {});

const hasDigits = (n) => !!n && typeof n === "object" && (n.type === "Digits" || Object.values(n).some(hasDigits));
const jsDigitsLimit = hasDigits(tj.pre_tokenizer);
const nonAsciiNumber = (t) => [...t].some((c) => /\p{N}/u.test(c) && !/[0-9]/.test(c));

const isUnigram = tj.model && tj.model.type === "Unigram";
const tests = JSON.parse(readFileSync(resolve(here, "..", "tests", "tokenizer_cases.json"), "utf8"));
if (isUnigram) tests.push(...JSON.parse(readFileSync(resolve(here, "..", "tests", "data", "unigram_tiny", "golden.json"), "utf8")).cases.map((c) => c.text));
const testFile = join(process.env.TMPDIR || tmpdir(), "aic_tokenizer_cases.json");
writeFileSync(testFile, JSON.stringify(tests));
const out = execFileSync("sh", [resolve(here, "aic.sh"), "tokenize", "--model", dir, "--text", testFile], { encoding: "utf8", maxBuffer: 1 << 28 }).split("\n");
// aic.sh may print "building aic_lora ..." first: the token lines are the last tests.length lines before the trailing newline
const lines = out.slice(Math.max(0, out.length - tests.length - 1), out.length - 1);

let bad = 0, nfc = 0, digits = 0, shown = 0, jsNorm = 0;
const printableAscii = (t) => /^[\x20-\x7e]*$/.test(t);
tests.forEach((t, i) => {
  const mine = (lines[i] || "").trim() === "" ? [] : lines[i].trim().split(/\s+/).map(Number);
  const theirs = tok.encode(t, { add_special_tokens: false }).ids;
  if (mine.length === theirs.length && mine.every((v, k) => v === theirs[k])) return;
  if (isUnigram && !strict && !printableAscii(t)) { jsNorm++; if (jsNorm <= 3) console.log("  (known JS Precompiled approximation)", JSON.stringify(t.slice(0, 40)), "\n    ours", mine.join(" ").slice(0, 70), "\n    js  ", theirs.join(" ").slice(0, 70)); return; }
  if (!isUnigram && t !== t.normalize("NFC")) { nfc++; return; }
  if (jsDigitsLimit && nonAsciiNumber(t)) { digits++; return; }
  bad++;
  if (shown++ < 8) console.log("MISMATCH", JSON.stringify(t), "\n  ours", mine.join(" "), "\n  hf  ", theirs.join(" "));
});
const known = nfc + digits + jsNorm;
console.log(`${tests.length - bad - known}/${tests.length} strings identical to Hugging Face` +
  (known ? `  (+${nfc} not in NFC, +${digits} with non-ASCII digits, +${jsNorm} outside printable ASCII where the JS Precompiled approximation differs: known differences, skipped)` : ""));
process.exit(bad ? 1 : 0);
