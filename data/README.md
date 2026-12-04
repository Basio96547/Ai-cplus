# بيانات اختبار جاهزة للتصنيف

ملفات `label<TAB>text` (UTF-8) لتجربة `train --data` و`scripts/eval_cls.sh` على الجوال. ولّدها وكلاء مساعدون صغار ثم فُحصت
آلياً (حذف المكرر والخارج عن الفئة)، وهي **بيانات اصطناعية** لاختبار المحرك وليست مقياساً لجودة عالمية.

| الملف | الفئات | الأسطر |
|---|---|---|
| `ar_topic.tsv` | sports / economy / tech / health (عربي، فصحى ولهجة) | ~299 |
| `ar_sentiment.tsv` | pos / neg / neutral (عربي) | ~271 |
| `en_topic.tsv` | sports / economy / tech / health (إنجليزي، للمقارنة مع SmolLM2) | ~299 |

```
sh scripts/eval_cls.sh models/SmolLM2-135M data/en_topic.tsv 3 --steps 200
sh scripts/eval_cls.sh models/SmolLM2-135M data/ar_topic.tsv 3 --steps 200 --freeze-base
```
10% من 300 سطر = ~30 مثالاً للتحقق، فالدقة تتذبذب؛ احكم بمتوسط عدة بذور.
