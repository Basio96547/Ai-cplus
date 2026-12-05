# bert_tiny: BERT encoder fixture

A random-weight BertModel (vocab 64, hidden 32, 2 layers, 4 heads, intermediate 64, max_position 32, `layer_norm_eps` 1e-2,
GELU erf, absolute positions from 0, token type 0) and float64 reference outputs from `scripts/bert_reference.py`, which
shares no code with the C++ engine. The same dimensions as paraphrase-multilingual-MiniLM-L12-v2 / multilingual-e5-small
are available on demand: `python3 scripts/make_bert_fixture.py --preset minilm --out DIR`.

| file | content |
|---|---|
| `config.json` | HuggingFace BertModel config |
| `model.safetensors` | F32 weights, sentence-transformers names (`embeddings.*`, `encoder.layer.N.*`, `pooler.*`) |
| `model_prefixed.safetensors` | the same weights with a `bert.` prefix on every name |
| `expected.json` | test sequences and reference outputs, schema below |

Both weight files carry `pooler.dense.*` like real checkpoints: the encoder must ignore them. The weights are loud on purpose
(std 0.1 to 0.3, LayerNorm gamma 0.8 to 1.2, non-zero biases, position / token-type embeddings as large as word embeddings),
so a wrong position offset, token type, bias, LayerNorm, mask or pooling changes the output by 0.02 or much more
(`tests/test_bert_reference.py` checks 26 such bugs). `layer_norm_eps` is 1e-2 here (1e-12 in the real models) so that an eps not
read from config.json is caught as well (shift 0.023). The subtlest bug is the tanh approximation of GELU: it shifts the outputs by
only 4.6e-4, so compare with an absolute tolerance of 1e-4 or tighter. float32 round-off against the float64 values is about 1e-6.

## expected.json

```
{ "schema": "aic-bert-fixture/1", "preset": "tiny", "seed": 20240607, "dtype": "f32",
  "weight_files": {"model.safetensors": "", "model_prefixed.safetensors": "bert."},   file -> tensor-name prefix
  "legacy_layernorm_names": false, "digits": 10, "pooling": "mean",
  "token_type_ids": "all 0", "position_ids": "0..len-1",
  "vocab_size": 64, "hidden_size": 32, "max_len": 32,
  "cases": [ { "name": "typical",
               "ids": [0, 16, 33, 5, 2],         ids the encoder gets (<s> ... </s> included), 1 <= len <= 32, unpadded
               "pooled": [32 numbers],            sum(h * mask) / max(sum(mask), 1e-9) over the last-layer hidden states
               "pooled_l2": [32 numbers],         pooled / max(||pooled||, 1e-12)
               "hidden": [[32 numbers] x len] },  last-layer hidden states: ONLY in the first two cases
             ... ] }
```

13 cases, lengths 1 to 32, ids from 0 to 63, repeated tokens, two single-token cases (one is `[0]`: the mask must come from
the lengths, not from `id != pad_token_id`). Every sequence is run alone; a padded batch must give the same vectors (the
numpy reference shows this to 1e-12). Values are float64 rounded to 10 significant digits so the file is byte-stable across
machines (BLAS round-off is ~1e-16); entries are of order 1.

## Use

```
python3 scripts/bert_reference.py tests/data/bert_tiny --ids 0,16,33,5,2 [--normalize]   # pooled vector as JSON
python3 scripts/bert_reference.py tests/data/bert_tiny --ids-file tests/data/bert_tiny/expected.json --check-batch
python3 scripts/make_bert_fixture.py --preset tiny --out tests/data/bert_tiny            # regenerates the four data files, byte for byte
python3 tests/test_bert_reference.py [--hf]                                              # all checks; --hf: Hugging Face cross-check
```

The same CLI works on a real model directory (config.json + model.safetensors): feed it the token ids the C++ tokenizer
produces and compare with the C++ output.
