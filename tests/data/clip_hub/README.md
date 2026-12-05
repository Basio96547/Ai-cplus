config.json and preprocessor_config.json are the files of the Hugging Face repository openai/clip-vit-base-patch32
(MIT licence), as read from the Hub on 2026-12-05 through a read-only file listing / file read. They are here to test the
config readers on the real shape of those files (transformers 4.16 layout: nested text_config / vision_config with dozens of
generation keys, text eos_token_id 2, `"projection_dim" : 512` with a space before the colon, size / crop_size as plain ints).
The weights, vocab.json and merges.txt of that repository are NOT part of the tests: huggingface.co is not reachable from the
build machine, so no real pretrained weight was ever loaded.

Files of that repository (from the listing): config.json, flax_model.msgpack, merges.txt, preprocessor_config.json,
pytorch_model.bin (605 MB), special_tokens_map.json, tf_model.h5, tokenizer.json, tokenizer_config.json, vocab.json.
There is NO model.safetensors in it. laion/CLIP-ViT-B-32-laion2B-s34B-b79K (same architecture) has one.

laion_b32/ holds config.json and preprocessor_config.json of laion/CLIP-ViT-B-32-laion2B-s34B-b79K (MIT licence, read from the Hub the same
way; byte counts 4355 / 316 match the listing). That repository ships model.safetensors (605 MB) next to the tokenizer files, plain "gelu" in both
towers and the same preprocessing as the OpenAI models. Again only the two small config files are used: no weight was loaded.
