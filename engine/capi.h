#pragma once
/* Stable C API of the on-device training engine, for JNI / FFI. All data crosses as UTF-8 JSON.
 *
 *   session = aic_open(0.75, 6.0, err, sizeof err)
 *   job     = aic_train_start(session, "{\"model\":\"/sdcard/m\",\"text\":\"/sdcard/t.txt\",\"steps\":200}", cb, user)
 *   aic_job_pause(job) / aic_job_resume(job) / aic_job_cancel(job)         (any thread)
 *   aic_job_wait(job, result, sizeof result)  -> 0 ok, 1 cancelled, -1 failed (result holds {"error":"..."}), -3 buffer too small
 *   aic_job_free(job); aic_close(session)
 *
 * `cb` is called from the job's worker thread with one JSON event per call (see engine/engine.h Event):
 *   {"event":"progress","step":10,"steps":100,"loss":2.1,...}   {"event":"stage","name":"train"}
 *   {"event":"waiting","why":"charger"}  {"event":"token","text":"..."}  {"event":"log","text":"..."}
 * A session runs one job at a time. Strings returned through out-buffers are always NUL-terminated.
 */
#ifdef __cplusplus
extern "C" {
#endif

typedef struct aic_session aic_session;
typedef struct aic_job aic_job;
typedef struct aic_embedder aic_embedder;
typedef struct aic_memory aic_memory;
typedef void (*aic_event_cb)(const char* json, void* user);

#if defined(__GNUC__)
#define AIC_API __attribute__((visibility("default")))
#else
#define AIC_API
#endif

AIC_API const char* aic_version(void);
AIC_API aic_session* aic_open(double gpu_share, double slice_ms, char* err, int err_len);  /* NULL on failure */
AIC_API void aic_close(aic_session*);

/* train spec keys: model, out, adapter, text | data | sft, freeze_base, head_lr, head_l2, steps, rank, alpha, batch, seq, accum, lr, clip, seed, eval_batches,
 * log_every, pool ("mean"|"last"), thermal ("auto"|"off"|"log"), temp_soft, temp_hard, cpu_soft, cpu_hard, min_duty,
 * plugged_only, pause_above_c, min_battery_pct */
AIC_API aic_job* aic_train_start(aic_session*, const char* spec_json, aic_event_cb cb, void* user);
/* generate spec keys: model, adapter, prompt, max_new, context, temperature, seed, kv_cache */
AIC_API aic_job* aic_generate_start(aic_session*, const char* spec_json, aic_event_cb cb, void* user);

AIC_API void aic_job_pause(aic_job*);
AIC_API void aic_job_resume(aic_job*);
AIC_API void aic_job_cancel(aic_job*);
AIC_API int aic_job_wait(aic_job*, char* result_json, int len);
AIC_API void aic_job_free(aic_job*); /* cancels and waits if still running */

/* classify spec keys: model, adapter, texts (array of strings). Result: {"results":[{"text":..,"scores":[{"label":..,"p":..}]}]} */
AIC_API int aic_classify(aic_session*, const char* spec_json, char* out_json, int len);
/* {"battery":{"pct":..,"status":..,"plugged":..,"ma":..},"temps":{"gpu":..,"cpu":..,"skin":..}} ; returns 0 */
AIC_API int aic_device_status(char* out_json, int len);

/* ---- sentence embeddings and semantic memory --------------------------------------------------------------------
 * A BERT-family encoder (multilingual MiniLM / e5-small: config.json, model.safetensors, Unigram tokenizer.json) on the GPU.
 *   emb = aic_embedder_open(session, "{\"model\":\"/sdcard/e5\",\"max_len\":128}", err, sizeof err)    NULL on failure
 *   aic_embedder_embed(emb, "{\"texts\":[\"..\"],\"prefix\":\"query: \"}", out, len)   -> {"dim":384,"vectors":[[..],..]}
 *   mem = aic_memory_open(emb, "{\"path\":\"/sdcard/mem.bin\",\"query_prefix\":\"query: \",\"passage_prefix\":\"passage: \"}", err, sizeof err)
 *   aic_memory_add(mem, "{\"items\":[{\"id\":\"a\",\"text\":\"..\"}]}", out, len)          -> {"added":1,"count":N}
 *   aic_memory_search(mem, "{\"query\":\"..\",\"k\":5,\"min_score\":0.3}", out, len)   -> {"hits":[{"id","text","score"}]}
 * Embedding runs on the GPU: like aic_classify it returns -1 {"error":"busy..."} while a job (or another embedding call) holds the session.
 * Handles keep what they need alive: closing the session or the embedder first is safe, the memory still works.
 * Return codes as aic_job_wait: 0 ok, -1 failed (out holds {"error":".."}), -3 buffer too small (out holds {"error","needed"}).
 * Calls on one handle from several threads are serialised; a call that would have to wait returns "busy" instead. */
/* embedder spec keys: model, max_len (default 128, tokens per text incl. <s> </s>; longer texts are cut), rows (default 256: batch*seq of one GPU run), normalize (default true) */
AIC_API aic_embedder* aic_embedder_open(aic_session*, const char* spec_json, char* err, int err_len);
AIC_API void aic_embedder_close(aic_embedder*);
/* spec keys: texts (array of strings), prefix (prepended to every text). Result: {"dim":D,"tag":"..","vectors":[[..]]} */
AIC_API int aic_embedder_embed(aic_embedder*, const char* spec_json, char* out_json, int len);

/* memory spec keys: path (empty/absent: in memory only), query_prefix, passage_prefix, autosave (default true), batch (default 16),
 * reindex (default false: a file built with another model or prefix is refused; true: every stored text is embedded again) */
AIC_API aic_memory* aic_memory_open(aic_embedder*, const char* spec_json, char* err, int err_len);
AIC_API void aic_memory_close(aic_memory*); /* does not save: autosave (default) already wrote every change; call aic_memory_save first otherwise */
/* items: [{"id":..,"text":..}]; an existing id is replaced. Nothing changes if embedding fails. */
AIC_API int aic_memory_add(aic_memory*, const char* spec_json, char* out_json, int len);
/* spec keys: query, k (default 5), min_score (default -2 = all). Hits best first. */
AIC_API int aic_memory_search(aic_memory*, const char* spec_json, char* out_json, int len);
/* spec: {"id":".."} -> {"removed":true|false,"count":N} */
AIC_API int aic_memory_remove(aic_memory*, const char* spec_json, char* out_json, int len);
/* spec: {} -> {"count":N,"dim":D,"tag":".."} */
AIC_API int aic_memory_info(aic_memory*, char* out_json, int len);
AIC_API int aic_memory_clear(aic_memory*, char* out_json, int len);
AIC_API int aic_memory_save(aic_memory*, char* out_json, int len);

#ifdef __cplusplus
}
#endif
