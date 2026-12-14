# T3 Final Visual Validation and Quality Audit

## النتائج البصرية والـRegression

راجعت الحروف المطبوعة ومسارات الكلمات على الصور الثماني. حُسم اتجاه الـwarp في **8/8** حالات، ومرّت المسارات الـ64 عبر خلايا الحروف المطلوبة. كانت **62/64 Exact** و**2/64 Tolerant**. ظهر `ROBOT` بحالة `NOT FOUND` في **8/8** بلا مسار مرسوم. نجحت الاختبارات الأصلية **86/86** واختبار الـrenderer الجديد، ليصبح الإجمالي **87/87**.

| المثال | دوران الإدخال CW | تصحيح الـwarp CW | Exact | Tolerant | الصورة |
|---|---:|---:|---:|---:|---|
| Example 1 | 0° | 0° | 8 | 0 | [Overlay](../experiments/t3/visual_validation/example_1/rot_0/overlay.png) |
| Example 1 | 90° | 270° | 8 | 0 | [Overlay](../experiments/t3/visual_validation/example_1/rot_90/overlay.png) |
| Example 1 | 180° | 180° | 8 | 0 | [Overlay](../experiments/t3/visual_validation/example_1/rot_180/overlay.png) |
| Example 1 | 270° | 90° | 8 | 0 | [Overlay](../experiments/t3/visual_validation/example_1/rot_270/overlay.png) |
| Example 2 | 0° | 0° | 8 | 0 | [Overlay](../experiments/t3/visual_validation/example_2/rot_0/overlay.png) |
| Example 2 | 90° | 270° | 7 | 1 | [Overlay](../experiments/t3/visual_validation/example_2/rot_90/overlay.png) |
| Example 2 | 180° | 180° | 8 | 0 | [Overlay](../experiments/t3/visual_validation/example_2/rot_180/overlay.png) |
| Example 2 | 270° | 90° | 7 | 1 | [Overlay](../experiments/t3/visual_validation/example_2/rot_270/overlay.png) |

ظهر `EDGE` في Example 2 عند 90° و270° بحالة `FOUND WITH UNCERTAINTY`، بمسار برتقالي وماسة أرجوانية حول خلية `D` المطبوعة عند `[7, 7]` بفهرسة تبدأ من الصفر. سجّل Top-1 حرف `O` في هذه الخلية في الحالتين. استخدم المسار البديل `D` من الرتبة الثانية بفجوتي score تقاربان 0.0188 و0.0180 على التوالي. تطابقت مصفوفات `recognized_matrix` الثماني مع مخرجات Orientation المحفوظة قبل Tolerant Search.

تعامل `solver_visual_debug.py` مع الـraster الذي تلقّاه `solve_image` باعتباره صورة الإحداثيات، بما في ذلك دوران الإدخال الاصطناعي. رسم الحدود من `refined_corners_image_xy` والمسارات وعلامات الاستبدال من `image_points`. استخدم `perspective.transform_points` مع `warped_to_original` المعادة من الـSolver لإظهار مراكز الخلايا التي لا تظهر في أي مسار. بقي أصل الـraster عند `(0, 0)`، وأضيف الـlegend تحته. يحتوي كل مجلد على `overlay.png` و`solver_result.json`.

قارن اختبار الـregression مسارات الكلمات بالـGround Truth المستقل. شغّل التدقيق الـSolver مرة أخرى في الحالات الثماني مع حجب فتح ملفات Ground Truth وصور الحل. تطابقت المخرجات مع الـJSON المحفوظ باستثناء أزمنة التنفيذ، وتطابقت صور PNG مع الـrenderer بكسل ببكسل. يستخدم الـSolver قائمة الكلمات التي يمرّرها المستدعي، وتُقرأ Ground Truth في الاختبارات وأداة التقييم.

## تحليل Coordinate Mapping

شمل تدقيق الحدود **360 نقطة مسار** و**976 مركز خلية** وزوايا الشبكات الثماني. تحققت أيضاً حدود الـwarp لنقاط المسارات، وكان أكبر خطأ عند الإسقاط بين `image_points` و`warped_points` نحو `6.52e-13 px` عبر الاتجاهين. تقيس تجربة الدوران التالية اتساق الهندسة بين صور مستقلة.

| الحالة | أقصى فرق للزوايا الأولية | أقصى فرق للزوايا بعد Refinement | أقصى فرق لمراكز المسار بعد إعادة الكشف | فرق المراكز بعد تثبيت الزوايا وحجم الخلية |
|---|---:|---:|---:|---:|
| Example 1، 270° | 8.39588 px | 5.61590 px | 5.23861 px | < 0.00004 px |
| Example 2، 90° | 12.31020 px | 12.05513 px | 11.03054 px | < 0.00004 px |
| Example 2، 270° | 12.26293 px | 12.05481 px | 11.03094 px | < 0.00004 px |

دُوّرت إحداثيات حالة 0° باستخدام `orientation.rotation_matrix` للمقارنة، ثم قورنت بزوايا الكشف والمراكز الفعلية لكل إدخال. في التجربة المضبوطة مُررت زوايا 0° بعد تدويرها إلى `rectify_square_cells`، مع تثبيت `cell_size_px` من حالة 0°، ثم طُبّق `rotate_cell_map` واتُّبعت الخلايا نفسها. عبر الحالات الثماني بقي الفرق أقل من `0.00004 px`. عند إبقاء الزوايا ثابتة وتغيير حجم الخلية إلى الحجم المستنتج لكل صورة، كان أقصى أثر `0.01659 px`، عند تبدل الحجم من 40 إلى 41 في Example 2. تفسر فروق زوايا الكشف وتقدير الـPerspective الفروق السابقة البالغة **5.24 px** و**11.03 px**. لم تُظهر التجربة خللاً قابلاً لإعادة الإنتاج في تطبيق التحويل.

يحتوي [Coordinate Audit JSON](../experiments/t3/visual_validation/coordinate_audit.json) على النتائج لكل دوران، بما فيها فروق المراكز لجميع الخلايا ومراكز المسارات وحدها، والأثر عند استخدام الزوايا الأولية، وأخطاء الإسقاط.

## Performance

الأزمنة التالية مأخوذة من نتائج CLI الموجودة لصورتَي الإدخال عند 0°، على Python 3.13.7 وOpenCV 4.14.0 وNumPy 2.5.5. يشمل `total` تحميل الصورة والكلمات والمراحل اللازمة لتكوين النتيجة في الذاكرة. يقع حفظ JSON خارج القياس.

| المقياس | Example 1 | Example 2 |
|---|---:|---:|
| Full Solver latency | 466.69 ms | 504.85 ms |
| Letter Recognition لأربع جولات | 251.15 ms (53.8%) | 340.68 ms (67.5%) |
| Exact Search لأربع جولات | 2.14 ms | 3.35 ms |
| Tolerant Search | 1.39 ms | 2.53 ms |

كانت Letter Recognition أكبر مرحلة زمنياً في المثالين. تقيس Full Detection Latency زمن حل صورة واحدة من البداية. يقيس Tracking FPS عدد إطارات الفيديو التي يمكن تحديث مواقع الشبكة والمسارات عليها في الثانية بعد تثبيت حالة اللغز. يتطلب 15 FPS ميزانية تقارب **66.7 ms/frame** وقياساً على بث حي مع حالات فقد التتبع وإعادة الكشف. لا يوجد قياس يثبت تحقيق هذا الهدف في T3.

في T4 يمكن الاحتفاظ بالاتجاه ومصفوفة Top-1 ومرشحي الحروف ونتائج Exact/Tolerant في إحداثيات الخلايا ما دامت هوية الشبكة وحالة القراءة مستقرتين. يمكن تحديث هندسة العرض من الـtracker وإعادة الحساب عند تغير الشبكة أو فقدان التتبع، وإعادة البحث عند تغير قائمة الكلمات أو قراءات الخلايا. الأولوية الزمنية لتجنب إعادة Recognition لأن زمن Search أصغر بكثير في القياسات الحالية. [Example 1 timing](../experiments/t3/integration/example_1/solver_result.json) · [Example 2 timing](../experiments/t3/integration/example_2/solver_result.json)

تراوحت أزمنة `total` المسجلة أثناء توليد صور التدقيق بين 697.59 و807.18 ms. بدأ التوليد بالتوازي مع الاختبارات، لذلك تسجّل ملفات JSON أزمنة ذلك التشغيل فقط وتبقى المقارنة الزمنية مبنية على قياسي CLI المحفوظين أعلاه.

## الحدود المعروفة

- نطاق التدقيق صورتان ثابتتان مع أربع دورانات لكل صورة. ما زالت نتائج الإضاءة والحركة والانسداد على الكاميرا الحية خارج نطاق هذه القياسات.
- تنقل الـHomography اختلاف زوايا الكشف إلى مراكز الخلايا. تصل الفروق إلى 11.03 px هنا مع بقاء المسارات ضمن خلاياها الصحيحة.
- يعتمد حسم الاتجاه على دليل Exact. عند اتجاه غير محسوم لا يوفّر عقد الـSolver هندسة المسارات أو `transforms`.
- تستهدف قوالب الحروف الإنجليزية الكبيرة على خلفية فاتحة. حالتا `EDGE` تبرزان أن موضع الخلية الصحيح قد يرافقه خطأ Top-1.

## Git audit والملفات المقترحة

كانت ملفات T3 الجديدة `untracked` على `feature/t3-letter-recognition` ولم تكن هناك تغييرات `staged`. شمل التدقيق أسماء ملفات النسخ الاحتياطية وبصمات Python. لم تظهر أسماء نسخ احتياطية أو وحدات Python متطابقة بالبصمة. مجلدا `__pycache__` في `ar_wordsearch/` و`tests/` والبيئة `.venv_cv/` ضمن قواعد التجاهل بلا ملفات متتبعة. ظهر ملف تقرير قديم متتبع باسم `tatus git status`، إضافةً إلى مجلد `snapshots/` المتتبع من مراحل سابقة. حُدّث README ليتوافق مع حالة T1–T3. لا تتطلب اختبارات T3 أي fixture إضافي بعد إدراج مصفوفتَي Ground Truth.

### قائمة الإدراج المقترحة من جذر المستودع

```text
ar_wordsearch/letter_debug.py
ar_wordsearch/letter_evaluation.py
ar_wordsearch/letter_features.py
ar_wordsearch/letter_reader.py
ar_wordsearch/orientation.py
ar_wordsearch/solver.py
ar_wordsearch/solver_visual_debug.py
ar_wordsearch/templates.py
ar_wordsearch/tolerant_search.py
ar_wordsearch/word_search.py
tests/test_letter_features.py
tests/test_letter_reader.py
tests/test_orientation.py
tests/test_solver.py
tests/test_solver_visual_debug.py
tests/test_tolerant_search.py
tests/test_word_search.py
experiments/t3_ground_truth/example_1.txt
experiments/t3_ground_truth/example_2.txt
README.md
AI_LOG.md
docs/T3_1_NOTES.md
docs/T3_2_NOTES.md
docs/T3_EXACT_SEARCH_NOTES.md
docs/T3_FINAL_VISUAL_AUDIT.md
docs/T3_INTEGRATION_NOTES.md
docs/T3_ORIENTATION_NOTES.md
docs/T3_TOLERANT_SEARCH_NOTES.md
experiments/t3/integration/example_1/solver_result.json
experiments/t3/integration/example_2/solver_result.json
experiments/t3/visual_validation/coordinate_audit.json
experiments/t3/visual_validation/example_{1,2}/rot_{0,90,180,270}/{overlay.png,solver_result.json}
```

السطر الأخير يصف 16 ملفاً عبر ثمانية مجلدات. تبقى مخرجات التجارب الوسيطة القابلة لإعادة التوليد خارج القائمة، ومنها `experiments/t3_letter_reader/` ونسخ `evaluation*` و`final/` وملفات `warp_*.png` في `orientation/`. لم تُنفّذ عمليات `stage` أو `commit` أو `push` أو `reset` أو `clean` أو حذف.

## إعادة التشغيل

```powershell
python -B -m unittest discover -s tests -v
foreach ($source in @('example_1.png', 'example_2.jpg')) {
    $name = [IO.Path]::GetFileNameWithoutExtension($source)
    foreach ($angle in @(0, 90, 180, 270)) {
        python -B -m ar_wordsearch.solver_visual_debug --source "examples/$source" --words words.txt --rotate-input $angle --out "experiments/t3/visual_validation/$name/rot_$angle"
    }
}
```
