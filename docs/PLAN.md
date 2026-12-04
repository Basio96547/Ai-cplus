# خطة منصة تدريب الذكاء الاصطناعي على Adreno و Hexagon

> **حالة الوثيقة:** مسودة أولى. البحث المعمّق أُوقف لتقليل التكلفة، فالتفاصيل الخاصة بـ Qualcomm مبنية على معرفة عامة وبحثين سريعين فقط. كل نقطة عليها علامة ⚠️ يجب تأكيدها على جهاز حقيقي قبل الاعتماد عليها (القائمة في القسم 11).

## 0. القرارات المعتمدة

| القرار | الاختيار | السبب |
|---|---|---|
| اللغة | C++20 | لا توجد لغة أسرع فعلياً، وكل أدوات كوالكوم C/C++ |
| العتاد الأول | Adreno | الوحيد الذي ينفّذ backward عشرياً كاملاً بأدوات مفتوحة |
| واجهة الـ GPU | OpenCL بـ kernels خاصة بنا | الأنضج على Adreno وله سابقة (llama.cpp). Vulkan و OpenCL ML مؤجّلان |
| دور Hexagon في v1 | المسار A فقط: backbone مجمّد عبر QNN | مدعوم رسمياً وأقل مخاطرة. الـ kernels الخاصة (المسار B) في v2 |
| الوصفة الرئيسية | LoRA | أعلى قيمة على الجهاز: تخصيص نموذج كبير بذاكرة قليلة |
| وصفات v1 | supervised، fp16، head-only، LoRA | الأربع تغطي أغلب الاستخدام وتثبت صحة المحرك |
| الدقة العددية | activations بـ fp16 + أوزان رئيسية fp32 | سرعة Adreno دون فقدان دقة التحديث |
| الجهاز الأول | هاتف Snapdragon 8 Elite ‏(Adreno 830 / Hexagon v79) ⚠️ | متوفر وقوي. الحد الأدنى المدعوم: 8 Gen 2 |
| النظام | Android أولاً | حيث توجد الأجهزة. Windows و Linux لاحقاً |
| الاستيراد / الحفظ | ONNX / safetensors | صيغ مفتوحة ومدعومة من PyTorch |

**تعريف نجاح v1:** أداة على الهاتف تنفّذ شيئين:

1. تدريب LoRA لنموذج لغة صغير (SmolLM2-135M ثم 360M) كاملاً على Adreno.
2. تدريب رأس تصنيف على Adreno فوق MobileNet مجمّد يعمل على Hexagon.

كل ما عدا ذلك (باقي الأنواع الـ 14، المسار B، واجهة Kotlin) يدخل في v2.

## 0.1 التخصيص للجهازين المستهدفين: Galaxy S21 و S25 Ultra

هذا القسم يلغي سطر "الجهاز الأول" والحد الأدنى في الجدول أعلاه.

| | Galaxy S21 | Galaxy S25 Ultra |
|---|---|---|
| الشريحة | Snapdragon 888 | Snapdragon 8 Elite for Galaxy (كل المناطق) |
| GPU | Adreno 660 | Adreno 830 |
| Hexagon | Hexagon 780 (معمارية v68 ⚠️) | v79 ⚠️ |
| RAM | 8GB | 12GB (16GB في بعض النسخ) |
| CPU | ARMv8.2، NEON فقط | Oryon، NEON (بدون SVE2 ⚠️) |
| الدور | الحد الأدنى: يحدّد قيود الذاكرة والتوافق | الجهاز الرئيسي للأداء |

**مؤكَّد من صاحب المشروع:** الجهازان بمعالج Snapdragon، فالخطة تُبنى على الاثنين. (نسخ S21 بمعالج Exynos 2100 خارج النطاق: لا Adreno فيها ولا Hexagon.)

ما يتغيّر في الخطة:

1. **الحد الأدنى ينزل إلى Snapdragon 888.** الـ kernels تُكتب على OpenCL 2.0 بلا ميزات أحدث، مع فحص القدرات عند البدء واختيار نسخة الـ kernel لكل GPU.
2. **مستويان للأداء:** kernels مضبوطة لـ Adreno 830 (S25U)، ونسخة محافظة لـ Adreno 660 (S21).
3. **الذاكرة على S21 (8GB):** LoRA محدود بـ SmolLM2-135M/360M مع batch صغير و gradient accumulation. على S25U نستهدف نماذج حتى نحو 1–2B معامل بأساس مكمَّم (v2).
4. **Hexagon على S21:** المسار A فقط (QNN) ⚠️. المسار B (kernels خاصة) يقتصر على S25U لأن السابقة العملية (ggml-hexagon) تبدأ من v73.
5. **الـ CPU:** NEON فقط على الجهازين، ولا حاجة لـ SVE2/SME2.
6. **معيار نجاح v1 يُقاس على الجهازين:** الصحة والاستقرار على S21، والسرعة على S25U.

**تحديث (قرار صاحب المشروع):** الـ S21 مؤجَّل حالياً. نعمل ونختبر على S25 Ultra وحده، ويعود الـ S21 لاحقاً دون تغيير الكود لأن الـ kernels تتحقق من القدرات عند التشغيل.

## 1. الخلاصة

- **الهدف:** محرك تدريب (وليس تشغيل فقط) يعمل على شرائح Snapdragon: الـ GPU ‏(Adreno) والـ DSP/NPU ‏(Hexagon)، والـ CPU للتنسيق والاحتياط.
- **اللغة:** C++20. لا توجد لغة أسرع منها فعلياً لهذا المشروع (التفصيل في القسم 2).
- **البنية:** graph ثابت + تفاضل تلقائي وقت الترجمة (AOT autodiff) + مخطِّط ذاكرة + طبقة backends موحّدة.
- **توزيع العمل:** Adreno ينفّذ الـ backward بالأرقام العشرية (fp16/fp32). Hexagon ينفّذ الـ forward للأجزاء المجمّدة والمكمَّمة، والتدريب بالأعداد الصحيحة، ومعالجة البيانات.
- **أنواع التدريب:** كلها "وصفات" (recipes) فوق نواة واحدة، كل وصفة لها مكانها على العتاد (القسم 5).

## 2. اختيار اللغة

| اللغة | السرعة مقابل C++ | الحكم |
|---|---|---|
| C++20 | المرجع | **المختارة.** كل SDKs كوالكوم (Hexagon SDK، QNN/QAIRT، OpenCL) واجهاتها C/C++، و toolchain الـ Hexagon مبني على clang |
| C | مساوية | أقل تجريداً بلا فائدة في السرعة. تُستخدم فقط للـ ABI العام |
| Rust | مساوية (نفس LLVM) | دعم Hexagon ضعيف ⚠️ وتكلفة ربط عالية مع SDKs كوالكوم |
| Zig / Mojo / Julia | مساوية أو أقل | غير ناضجة لهذه الأهداف |

السرعة الحقيقية لا تأتي من لغة النواة بل من **الـ kernels**، وهذه تُكتب بلغات العتاد نفسه:

- **Adreno:** ‏OpenCL C (مع Vulkan compute كخيار لاحق).
- **Hexagon:** ‏HVX intrinsics و HMX، مع assembly للحلقات الحرجة فقط.
- **CPU:** ‏NEON intrinsics (و SVE2/SME2 حيث تتوفر ⚠️).

إعدادات البناء: `-O3`، ThinLTO، PGO للمسارات الساخنة، `-fno-exceptions -fno-rtti` داخل النواة، CMake + Ninja + Android NDK + Hexagon SDK toolchain.

## 3. البنية المعمارية

```
┌──────────────────────────────────────────────────────────┐
│ واجهات: C ABI ثابت │ C++ API │ Kotlin/JNI │ Python       │
├──────────────────────────────────────────────────────────┤
│ Recipes: أنواع التدريب (LoRA, QAT, Federated, ...)       │
├──────────────────────────────────────────────────────────┤
│ Trainer: حلقة التدريب، optimizers، losses، checkpoints   │
├──────────────────────────────────────────────────────────┤
│ Compiler: IR ← autodiff ← تحسينات ← تقسيم على الأجهزة    │
│           ← تخطيط الذاكرة ← خطة تنفيذ                    │
├──────────────────────────────────────────────────────────┤
│ Runtime: scheduler، ذاكرة مشتركة، حاكم حراري             │
├───────────────┬──────────────────┬───────────────────────┤
│ CPU (NEON)    │ Adreno (OpenCL)  │ Hexagon (HVX/HMX/QNN) │
└───────────────┴──────────────────┴───────────────────────┘
```

### 3.1 المترجم (Compiler) — قلب المشروع

1. **IR خاص خفيف** بصيغة SSA مع shapes ثابتة. الاستيراد من ONNX (و PyTorch عبر تصديره إلى ONNX).
2. **AOT autodiff:** الـ backward يُولَّد كـ graph عادي وقت الترجمة، لا tape وقت التشغيل. السبب: يسمح بحذف gradients الأجزاء المجمّدة كلياً، وبتخطيط الذاكرة مسبقاً، وهذا أهم شيء على الجوال.
3. **تحسينات:** حذف الـ gradients غير المطلوبة، دمج العمليات (مثل conv+bias+activation)، constant folding، عمليات in-place.
4. **التقسيم:** نموذج تكلفة يقرّر أي جزء يذهب لأي جهاز، مع احتساب تكلفة النقل بين الأجهزة.
5. **مخطِّط الذاكرة:** تحليل liveness وحجز arena واحدة مسبقاً. لا يوجد أي `malloc` داخل حلقة التدريب.

### 3.2 واجهة الـ Backend الموحّدة

كل backend ينفّذ نفس الواجهة: `Device` و `Buffer` و `Kernel` و `Queue`. إضافة عتاد جديد = ملء جدول kernels فقط، بدون لمس المترجم.

### 3.3 Runtime

- **Scheduler غير متزامن:** لا `clFinish` داخل الحلقة. تحميل البيانات والـ augmentation يجريان على CPU/HVX بالتوازي مع تدريب الـ GPU.
- **ذاكرة مشتركة zero-copy** بين CPU و GPU و DSP عبر dma-buf / AHardwareBuffer / rpcmem ⚠️.
- **حاكم حراري:** يراقب Android Thermal API ويخفّض الحمل قبل أن يخنق النظام الأداء.
- **Checkpoint ذرّي** (كتابة ثم rename) لأن Android قد يقتل العملية في أي لحظة.

## 4. دور كل عتاد

### 4.1 Adreno — المحرك الرئيسي للـ backward

- OpenCL مع kernels خاصة بنا للـ forward والـ backward، بنسختين fp16 و fp32.
- fp16 للـ activations مع loss scaling، ونسخة fp32 للأوزان الرئيسية لحماية دقة التحديث.
- تخزين الـ program binaries بعد أول ترجمة لتفادي تأخير كل تشغيل.
- خيار إضافي: OpenCL ML SDK من كوالكوم (`cl_qcom_ml_ops`). مقال كوالكوم 2021 يذكر دعم backward و weight update لكن بـ batch = 1، ولا أعرف حالته الحالية ⚠️. نعتمد على kernels خاصة بنا ونعامله كتسريع اختياري.
- مرجع عملي للأداء: backend الـ OpenCL في llama.cpp، مساهمة من كوالكوم ومضبوط على Adreno.

### 4.2 Hexagon — ثلاثة مسارات

| المسار | الطريقة | الاستخدام |
|---|---|---|
| A. QNN/HTP | graph مكمَّم جاهز، forward فقط | تشغيل الجزء المجمّد (backbone / teacher) بأقل طاقة |
| B. kernels خاصة | مكتبة skel على الـ DSP عبر FastRPC، بـ HVX و HMX | تدريب INT8، matmul، معالجة بيانات |
| C. بلا backward | تدريب forward-only فوق المسار A | يحوّل NPU "للتشغيل فقط" إلى عتاد تدريب |

- السابقة العملية للمسار B: ‏backend ‏`ggml-hexagon` في llama.cpp (يشغّل kernels عشرية خارج QNN على v73/v75/v79/v81، وأضيف له HMX matmul لاحقاً، مع حد ذاكرة نحو 3.5GB للجلسة). ندرس تصميمه قبل كتابة سطر.
- Hexagon يُبنى **بعد** استقرار Adreno؛ هو الأصعب في الأدوات والتصحيح.

### 4.3 CPU

**الـ CPU لا يُستخدم للتدريب الفعلي.** دوره ثلاثة أشياء فقط:

1. **مرجع للصحة:** يشغّل نفس العملية على مدخلات صغيرة جداً في الاختبارات لنقارن بها نتائج Adreno و Hexagon. بدونه لا نعرف إن كان الـ kernel السريع يحسب صحيحاً.
2. **التنسيق:** تحميل البيانات وإرسال الأوامر للـ GPU والـ DSP.
3. **احتياط:** لعملية نادرة غير مدعومة على العتاد، مع تحذير في السجل حتى لا يمرّ البطء بصمت.

لا نكتب kernels مضبوطة بـ NEON في v1؛ الجهد كله يذهب لـ Adreno.

## 5. أنواع التدريب

كل نوع = recipe مستقلة فوق النواة المشتركة.

| # | النوع | ما يُدرَّب | Adreno | Hexagon | المرحلة |
|---|---|---|---|---|---|
| 1 | Supervised من الصفر / full fine-tuning | كل الأوزان | forward + backward | معالجة بيانات (HVX) | 2 |
| 2 | Mixed precision (fp16 + loss scaling) | — | أساسي | — | 2 |
| 3 | Head-only / BitFit / sparse update | آخر طبقة أو الـ biases | تدريب الرأس | backbone مجمّد (مسار A) | 3 |
| 4 | LoRA / QLoRA / DoRA | adapters صغيرة | الأساس + adapters (الـ backward يمرّ عبر الأساس المجمّد) | — في v1؛ يحتاج المسار B | 3 |
| 5 | Knowledge distillation | الطالب | الطالب | المعلّم (مسار A) | 4 |
| 6 | QAT (fake-quant + STE) | كل الأوزان | التدريب | التحقق والنشر على HTP | 4 |
| 7 | Forward-only (zeroth-order مثل MeZO، forward-forward) | حسب الطريقة | اختياري | أساسي (مسار C) | 4 |
| 8 | Self-supervised / contrastive | encoder | أساسي | augmentation | 4 |
| 9 | Integer-only INT8 training | كل الأوزان | — | أساسي (مسار B) | 5 |
| 10 | Federated (FedAvg، DP-SGD، secure aggregation) | محلي ثم تجميع | حسب الوصفة المحلية | حسب الوصفة المحلية | 5 |
| 11 | Continual / online / test-time adaptation | جزئي | تحديثات صغيرة | forward | 5 |
| 12 | Reinforcement learning (DQN، PPO) | شبكات صغيرة | التحديث | — (البيئة على CPU) | 5 |
| 13 | Few-shot / meta-learning | prototypes أو رأس | أساسي | استخراج features | 6 |
| 14 | Generative (LoRA للـ diffusion، textual inversion) | adapters / embeddings | أساسي + gradient checkpointing | — | 6 |

مكوّنات مشتركة بين كل الوصفات:

- **Optimizers:** ‏SGD+momentum، AdamW، Lion، Adafactor (ذاكرة أقل).
- **تقنيات الذاكرة:** gradient accumulation، gradient checkpointing، تحديث جزئي للطبقات.
- **Losses:** ‏cross-entropy، MSE، contrastive، KL (للـ distillation).

ملاحظة: MAML الكامل يحتاج مشتقات من الدرجة الثانية. مؤجَّل لما بعد المرحلة 6، ونبدأ بـ ProtoNets.

## 6. قواعد الأداء

1. لا حجز ذاكرة داخل حلقة التدريب.
2. لا نسخ بين الأجهزة؛ buffers مشتركة فقط.
3. لا انتظار متزامن للـ GPU إلا عند قراءة الـ loss (كل N خطوة).
4. كل kernel له اختبار صحة مقابل الـ CPU المرجعي + benchmark مسجَّل. لا يُدمج تحسين بدون رقم قبل/بعد.
5. اختيار الـ kernel وقت الترجمة حسب الـ shape والجهاز، لا وقت التشغيل.
6. الهدف يُقاس بـ: samples/sec، ذروة الذاكرة، الطاقة لكل خطوة، والحرارة بعد 10 دقائق.

## 7. هيكل المستودع

```
core/        tensor, IR, shapes, أخطاء
compiler/    autodiff, passes, partitioner, memory planner
runtime/     scheduler, buffers, thermal, checkpoint
backends/
  cpu/       reference + NEON
  adreno/    OpenCL runtime + kernels/*.cl
  hexagon/   host (FastRPC) + dsp (skel: HVX/HMX) + qnn
train/       optimizers, losses, trainer
recipes/     وصفة لكل نوع تدريب
io/          ONNX import, safetensors, datasets (mmap)
bindings/    c/, jni/, python/
tests/       gradient-check, golden (مقابل PyTorch)
bench/       قياسات لكل kernel ولكل recipe
tools/       CLI للتدريب والقياس على الجهاز
```

## 8. خارطة الطريق

المدد تقديرية لفريق صغير (2–3 مطوّرين)، وتتغيّر حسب نتائج القسم 11.

| المرحلة | المحتوى | معيار النجاح | المدة |
|---|---|---|---|
| 0. الأساس ✅ | CMake + NDK، CI، tensor، IR، CPU مرجعي | gradient-check ينجح لكل op | 3–4 أسابيع |
| 1. المترجم ✅ | AOT autodiff، memory planner، executor، optimizers | MLP و CNN يتدرّبان على CPU؛ المطابقة مع PyTorch **لم تُنفَّذ بعد** (انظر الحالة) | 5–6 أسابيع |
| 2. Adreno (قيد التنفيذ) | OpenCL runtime، kernels fp16/fp32، scheduler | CNN أسرع من CPU بوضوح على هاتف حقيقي، بنفس الدقة | 8–10 أسابيع |
| 3. Transformers + PEFT (3أ منجز) | attention، layernorm، LoRA/QLoRA، checkpoint، حاكم حراري | LoRA لنموذج لغة صغير على الهاتف دون قتل العملية | 6–8 أسابيع |
| 4أ. Hexagon (A) | QNN للـ backbone المجمّد + وصفة head-only فوقه | backbone على HTP + رأس على Adreno في حلقة واحدة | 4–5 أسابيع |
| **— نهاية v1 —** | | | **26–33 أسبوعاً (6–8 أشهر)** |
| 4ب. أنماط إضافية | forward-only (المسار C)، QAT، distillation، self-supervised | تدريب بلا backward يعمل على HTP | 5–6 أسابيع |
| 5. Hexagon (B) + أنماط متقدمة | skel HVX/HMX، INT8 training، federated، continual، RL | تدريب INT8 كامل على الـ DSP | 10–12 أسبوعاً |
| 6. المنتج | Kotlin SDK، Python، توثيق، generative، few-shot | تطبيق Android تجريبي يدرّب من الواجهة | 6–8 أسابيع |

**قبل المرحلة 2:** أسبوع واحد لتجارب القسم 11 على جهاز حقيقي (النقاط 1 و 3 أولاً). نتائجها قد تغيّر ترتيب مراحل v2، لا v1.

## 9. الاختبار والقياس

- **الصحة:** gradient check عددي لكل op، واختبارات golden مقابل PyTorch لكل recipe.
- **بدون جهاز (CI):** ‏CPU مرجعي دائماً؛ OpenCL عبر PoCL؛ Hexagon عبر محاكي الـ SDK ⚠️.
- **على الجهاز:** تشغيل ليلي للـ benchmarks على هاتف واحد على الأقل، مع تسجيل النتائج لكشف أي تراجع.
- **الأدوات:** ‏Perfetto و simpleperf و Snapdragon Profiler، و HWASan لأخطاء الذاكرة.

## 10. المخاطر

| الخطر | الأثر | المعالجة |
|---|---|---|
| الوصول للـ DSP مقيّد على الهواتف التجارية (unsigned PD) ⚠️ | المسار B قد لا يعمل خارج لوحات التطوير | المسارات A و C لا تحتاجه؛ B يُختبر مبكراً |
| دقة fp16 لا تكفي للـ gradients | تدريب غير مستقر | loss scaling + أوزان رئيسية fp32 |
| اختلاف drivers بين الشركات المصنّعة | kernels تفشل على أجهزة معيّنة | فحص القدرات عند البدء + fallback للـ CPU |
| الحرارة وقتل النظام للعملية | تدريب ينقطع | حاكم حراري + checkpoint متكرر + التدريب أثناء الشحن |
| حدود الذاكرة | النماذج الكبيرة لا تدخل | PEFT و gradient checkpointing كخيار افتراضي |
| شروط ترخيص SDKs كوالكوم ⚠️ | قيود على التوزيع | مراجعة قانونية قبل أي إصدار |
| حجم المشروع | سنة أو أكثر | كل مرحلة تنتج شيئاً يعمل وحده |

## 11. ما يجب تأكيده على جهاز حقيقي ⚠️

1. نسخة OpenCL والـ extensions المتاحة على الهاتف المستهدف (`cl_khr_fp16`، امتدادات zero-copy من كوالكوم وأسماؤها الدقيقة).
2. حالة OpenCL ML SDK اليوم: هل عمليات التدريب ما زالت مدعومة، وهل قيد batch = 1 باقٍ.
3. هل يسمح الهاتف التجاري المستهدف بتحميل مكتبة skel غير موقّعة على الـ cDSP.
4. الوصول لـ HMX خارج QNN على كل نسخة Hexagon مستهدفة، وحد الذاكرة الفعلي للجلسة.
5. هل يقبل QNN/HTP أوزاناً متغيّرة كمدخلات (ضروري لـ QLoRA و MeZO على الـ NPU).
6. توفر SVE2/SME2 على أنوية الـ CPU المستهدفة.
7. دعم Rust لهدف Hexagon (فقط إن أردنا إعادة النظر في اللغة لاحقاً).
8. شروط ترخيص وإعادة توزيع Hexagon SDK و QAIRT.

### نتائج القياس الفعلي على Galaxy S25 Ultra (Termux، `scripts/probe.sh`)

مقاسة من مخرجات الأداة على الجهاز، وليست من الذاكرة:

- **Adreno 830:** ‏OpenCL 3.0 (driver build 0800.64.8)، و OpenCL C 3.0، و12 compute unit، وأكبر work-group = 1024، والذاكرة المحلية 32KiB.
- **الذاكرة:** ‏5.43GiB تظهر للـ GPU، وأكبر حجز واحد 1GiB. الامتداد `cl_qcom_large_buffer` موجود وقد يرفع هذا الحد ⚠️ لم يُجرَّب.
- **امتدادات متوفرة:** ‏`cl_khr_fp16`، `cl_khr_subgroups`، `cl_khr_integer_dot_product`، `cl_qcom_ml_ops`، `cl_qcom_recordable_queues`، `cl_qcom_dmabuf_host_ptr`، `cl_qcom_android_ahardwarebuffer_host_ptr`، `cl_qcom_perf_hint`، `cl_qcom_priority_hint`، `cl_qcom_bfloat16_product`، `cl_qcom_dot_product8`، `cl_qcom_subgroup_shuffle`، `cl_qcom_onchip_global_memory`، `cl_qcom_local_memory_control`.
- **غير متوفر:** ‏`cl_khr_int64_base_atomics`.
- **الوصول من Termux:** يعمل بعد ضبط `LD_LIBRARY_PATH` بترتيب `/system/lib64` أولاً ثم `/vendor/lib64`. بدون هذا الترتيب تفشل مكتبة النظام بسبب `libc++` القديمة في مجلد vendor.
- **الأداء الأولي (GEMM بدقة 1024×1024):** نواة بسيطة بـ tiles في الذاكرة المحلية: 120 GFLOP/s بـ fp32 و 97 بـ fp16. هذا رقم بداية بعيد عن قدرة العتاد، وسنحسّنه بنوى register-blocked (قياساتها في المرحلة 2).
- **تنبيه:** حقل التردد يظهر 1MHz، وهو غير صحيح ويُتجاهل. لم تُجرَّب أي نتيجة على S21 بعد.

### حالة المرحلة 2 (Adreno)

- **مُنجز ومُختبر على محاكي OpenCL (PoCL على CPU):** طبقة OpenCL تُحمَّل بـ dlopen، ومنفّذ GPU يشغّل نفس الـ graph وخطة الذاكرة، وكل عمليات المرحلة 1 كـ kernels، ومحسّنات SGD و AdamW على الـ GPU. التطابق مع منفّذ الـ CPU: خطأ نسبي أقل من 2e-7 في الخسارة وكل التدرّجات (MLP و CNN وكل تباديل matmul، على أشكال محاذاة وغير محاذاة)، والتدريب يتقارب.
- **مُتحقَّق منه على Galaxy S25 Ultra (Adreno 830):** كل اختبارات `scripts/run_gpu_tests.sh` نجحت على الجهاز نفسه: تطابق مع الـ CPU بخطأ نسبي أقل من 3e-7، وتدريب MLP يتقارب بـ SGD و AdamW. خطوة تدريب MLP (batch 256، 512→512→512→16) استغرقت 1.98 ms على الـ GPU (نحو 200 GFLOP/s فعلية). لم يُجرَّب على S21 بعد.
- **مقاييس مقابل الـ CPU:** أرقام الـ CPU الحالية لخيط واحد وبنواة بسيطة، فهي ليست مقارنة عادلة؛ تُستبدل بمقارنة مع CPU متعدد الخيوط لاحقاً.
- **المتبقي في المرحلة 2:** نواة conv سريعة (im2col + GEMM)، ودقة fp16 للتخزين، وتخزين binary للـ kernels، و batching أذكى للأوامر.

### حالة المرحلة 3 (Transformers وLoRA)

- **3أ — منجز ومُختبر على CPU ومحاكي OpenCL:** عمليات RMSNorm وRoPE وانتباه سببي مع GQA وSiLU وMul وScale وEmbedding، لكل منها forward وbackward على CPU وOpenCL، وغلاف نموذج بنمط Llama (`nn/llama.h`) بأسماء أوزان Hugging Face، مع LoRA على كل الطبقات الخطية. فحص التدرّجات العددي ينجح، والتطابق بين CPU وGPU على النموذج كاملاً أقل من 1e-5، وتدريب LoRA يخفّض الخسارة من 3.77 إلى 0.42 بنتيجة مطابقة على الاثنين، والأوزان الأساسية لا تتغير بتاتاً.
- **3ب — مكتوب ومُختبر على CPU ومحاكي OpenCL (لم يُجرَّب على الهاتف بعد):** قارئ JSON وsafetensors (F32/BF16/F16)، وtokenizer من نوع byte-level BPE بتقسيم الأرقام رقماً رقماً (`io/`)، وحفظ/تحميل LoRA بصيغة PEFT (`nn/lora_io.h`)، وأداة `tools/aic_lora.cpp` بأوضاع `train` و`eval` و`generate` و`make-tiny`، مع `scripts/get_model.sh` و`scripts/aic.sh`. اختبار طرفي لطرفي على نموذج صغير عشوائي: خسارة التقييم 5.63 → 3.46 بعد التدريب، وإعادة تحميل المحوّل تعطي الخسارة نفسها. يوجد فحص صريح لحجم الـ arena مقابل أقصى حجز مفرد في الجهاز (1 GiB على S25U).
- **غير مُنجز بعد:** مطابقة tokenizer مع Hugging Face على نصوص حقيقية (يقارب تصنيف المحارف غير ASCII)، ونواة attention أسرع (الحالية بسيطة، تناسب تسلسلات قصيرة)، وgradient checkpointing للتسلسلات الأطول، وgradient clipping، وحاكم حراري، وتوليد بـ KV-cache (الحالي يعيد الـ forward كاملاً لكل رمز).
- **قيد معروف:** تدريب جدول الـ embedding غير مدعوم (يرفض المترجم ذلك صراحة)؛ هو مجمَّد دائماً.
- **مُتحقَّق منه على S25 Ultra (Adreno 830) بأوزان SmolLM2-135M الحقيقية:** التوليد من النموذج الأساسي سليم (جمل إنجليزية مترابطة)، وتدريب LoRA (r=8، batch 2×seq 128) يخفّض خسارة held-out من 3.04 إلى 2.78 في 60 خطوة، والمحوّل المحفوظ يُحمَّل ويعمل.
- **تحسين السرعة (خطوة تدريب batch 2×seq 128، مقاسة على الجهاز):** 1802 ms في أول قياس ← 843 ms بعد إعادة كتابة kernels الانتباه (مجموعة 64 مساراً لكل صف/رأس بدل ثريد واحد) ← 717 ms بعد نسخ الأوزان المجمَّدة منقولةً عند الرفع (لتعمل `x·Wᵀ` على نواة 8×4) وتوزيع softmax-CE على 256 مساراً لكل صف؛ أي نحو 357 رمز/ثانية. الباقي في الخطوة: ضرب المصفوفات نحو 575 ms (منها نحو 1000 ضرب صغير لـ LoRA بـ N=8 محدودة بالتأخير)، ثم الانتباه نحو 200 ms. وضع `aic_lora profile` يقيس ذلك لكل عملية ولكل شكل ضرب.
- **تخزين fp16 للأوزان المجمَّدة (مكتوب، مُختبر على المحاكي):** الأوزان التي تُستخدم فقط كمعامل أيمن لضرب سريع تُخزَّن fp16 (بترتيبها الأصلي ومنقولةً عند الحاجة) وتُحسب بتراكم fp32؛ يقلّل الذاكرة للنصف تقريباً (شرط لـ SmolLM2-360M). التطابق مع الـ CPU يُقاس بأوزان مقرّبة إلى fp16 في الجهتين.
- **حاكم حراري (`runtime/thermal.h`):** يتحكم بنسبة التشغيل بعد كل خطوة (نوم قصير) بحيث ينخفض الأداء تدريجياً قبل أن يخنقه العتاد فجأة، بمعدل تغيير محدود (سريع في التخفيف، بطيء في العودة). الإشارات: حساسات الحرارة المقروءة (GPU/CPU والبطارية/الجلد) واتجاهها، وتباطؤ زمن حساب الخطوة نفسها (يعمل بلا حساسات). في محاكاة لهاتف يخنق بحدّ مفاجئ: بلا حاكم 87°م و87% من الخطوات مخنوقة (0.76 خطوة/ث)، ومع الحاكم 76°م وصفر خنق (1.19 خطوة/ث). الأعلام: `--thermal auto|off`، `--temp-soft`، `--temp-hard`، `--min-duty`؛ والأمر `aic_lora thermal` يعرض الحساسات المقروءة.
- **تقليل العمل الفارغ على الـ Adreno (مكتوب، مُختبر على المحاكي؛ القياس على الجهاز مطلوب):** (1) ذاكرة مؤقتة للمصفوفات المنقولة داخل الخطوة (نفس التنشيط يغذي q/k/v وgate/up وفروع LoRA، فلا يُنقل أكثر من مرة): نحو 10 إطلاقات أقل لكل طبقة؛ (2) نواة ضرب «نحيفة» لـ N=4/8/16 وK≥128 (مجموعة 64 مساراً لكل صف بدل 64 ثريداً للمصفوفة كلها) لضربات LoRA التي كانت تترك الـ GPU شبه خالٍ؛ (3) التوليد: طول التسلسل يُحدَّد من الحاجة (prompt + tokens) بدل 128 ثابتة، واللوغيتس لموضع واحد بدل كل المواضع (عملية Embedding كـ gather). مفتاح `AIC_NO_OPT=1` يعطّل (1) و(2) للمقارنة على الجهاز، و`aic_lora profile` يطبع عدد الإطلاقات.
- **أول قياس للحاكم الحراري على الجهاز (360M، 300 خطوة):** 36 حساساً مقروءاً من Termux. الحاكم الأول خفّض نسبة التشغيل إلى 72% بسبب حرارة CPU (74 إلى 78°م) بينما زمن الحساب ثابت 1335 ms (لا خنق)؛ أي كلّف إنتاجية بلا فائدة. بعد الخطوة 135 ارتفع زمن الحساب 19% (خنق فعلي) رغم أن أسخن حساس كان 66°م، أي أن المحفّز حساس آخر. التعديل: تصنيف الحساسات إلى GPU/CPU/جلد بعتبات مستقلة (GPU ‏70..90، CPU ‏80..95، جلد ‏39..43)، وإهمال NPU/DSP، وطباعة حرارة كل صنف في سطر السجل لمعرفة أيها يرتبط بالخنق. ارتفاع حرارة الـ CPU أثناء عمل GPU فقط يوحي بانتظار مشغول (spin) داخل مكتبة OpenCL؛ الانتظار صار بالنوم بين استطلاعات حالة الحدث (`AIC_SPIN_WAIT=1` يعيد القديم)، وسطر السجل يعرض `host cpu %` لقياس الفرق.
- **أفكار السرعة التالية:** دمج عمليات LoRA الصغيرة (نحو 2500 إطلاق من 3500)، ونواة ضرب نحيفة لـ N ≤ 16، وتخزين الأوزان بـ fp16 (يقلل الذاكرة ويضاعف عرض النطاق)، ودفعة أكبر لرفع الإشغال.

### حالة Hexagon (فحص على S25 Ultra، SM8750 / HTP v79)

- **مقاس على الجهاز:** مكتبات `libcdsprpc.so` و`libadsprpc.so` تُحمَّل من Termux، لكن `open("/dev/fastrpc-cdsp")` و`/dev/fastrpc-cdsp-secure` يعطيان Permission denied (SELinux)، فلا جلسة FastRPC مع الـ cDSP من Termux. `rpcmem_alloc` ينجح لكنه لا يعني وصولاً إلى الـ DSP.
- **على الهاتف أيضاً:** مكتبات SNPE (`libSNPE.so`، `libSnpeHtpV79Stub.so`)، ولا توجد مكتبات QNN ولا DSP-skel لـ HTP (الموجود skels لـ JPEG وتحسين الصورة فقط).
- **ما يلزم لتشغيل أي شيء على Hexagon:** (1) عملية بنطاق SELinux مسموح له: `adb shell` عبر Wireless debugging على الهاتف نفسه (هكذا يعمل backend Hexagon في llama.cpp) أو تطبيق APK؛ (2) كود يعمل على الـ DSP: مكتبات QNN HTP (stub وskel) مع أدوات التحويل (تعمل على حاسوب، تحميلها من Qualcomm بعد تسجيل) للاستدلال، أو Hexagon SDK لنواة مخصصة. لا توجد طريقة لتدريب عبر QNN/SNPE (استدلال فقط).
- **القرار:** تأجيل Hexagon. الخيار الواقعي لاحقاً هو الاستدلال على الـ NPU لجسم MobileNet المجمَّد مع تدريب الرأس على الـ Adreno، ويحتاج حاسوباً لتحضير النموذج.

## 12. الخطوة التالية

1. بدء المرحلة 0 الآن: لا تحتاج جهازاً، كلها على الحاسوب.
2. تجهيز هاتف Snapdragon 8 Elite قبل المرحلة 2.
3. تنفيذ تجارب القسم 11 عليه قبل كتابة أول kernel.

## المصادر المستخدمة في هذه المسودة

- [Qualcomm: ML training at the edge (2021)](https://www.qualcomm.com/news/onq/2021/12/ml-training-edge-training-mobile-devices)
- [Qualcomm: OpenCL ML SDK](https://www.qualcomm.com/developer/blog/2021/05/accelerate-your-models-our-opencl-ml-sdk)
- [Qualcomm: OpenCL backend for llama.cpp on Adreno (2024)](https://www.qualcomm.com/developer/blog/2024/11/introducing-new-opn-cl-gpu-backend-llama-cpp-for-qualcomm-adreno-gpu)
- [llama.cpp: Hexagon backend PR #16547](https://app.semanticdiff.com/gh/ggml-org/llama.cpp/pull/16547/overview)
- [llama.cpp: Snapdragon backend docs](https://raw.githubusercontent.com/ggml-org/llama.cpp/HEAD/docs/backend/snapdragon/README.md)
