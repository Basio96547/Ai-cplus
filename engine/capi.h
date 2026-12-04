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

#ifdef __cplusplus
}
#endif
