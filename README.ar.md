# التنبؤ بتسريب عملاء شركة اتصالات (Customer Churn Prediction)

شركة اتصالات بتخسر عملاء كل شهر وبتعرف بعد ما يمشوا. المشروع ده بيتوقع العميل اللي احتمال يسيب الخدمة قبل ما يسيبها، عشان فريق الـ retention يتحرك بدري.

المشروع مبني كجزء من portfolio: تنظيف بيانات، EDA، preprocessing بـ Scikit-learn Pipelines، مقارنة 5 موديلات Classification بـ cross-validation، اختيار الموديل، تقييم، وواجهة Streamlit بسيطة.

## المشكلة

مشكلة Classification ثنائية: من بيانات العقد والخدمات ومدة الاشتراك والفواتير، نتوقع `Churn` (نعم / لا).

البيانات غير متوازنة (26.5% فقط من العملاء مشيوا)، فـ accuracy لوحدها مضللة. عشان كده المقارنة بتعتمد على ROC-AUC للترتيب، وعلى precision و recall و F1 عشان نوضح المقايضة اللي تهم البيزنس.

## البيانات (Dataset)

- **IBM Telco Customer Churn** (العينة العامة على Kaggle / IBM)، موجودة في `data/telco_churn.csv`.
- 7043 عميل، 21 عمود، و19 feature بعد حذف `customerID` والـ target.
- الـ target: `Churn` - 5174 فضلوا (73.5%)، و1869 مشيوا (26.5%).
- التنظيف: عمود `TotalCharges` بييجي نص فيه قيم فاضية للعملاء الجدد، فاتحول لـ numeric واتحذف 11 صف من غير قيمة، فبقي 7032 صف. عمود `SeniorCitizen` متخزن 0/1 واتساب numeric.

## النتائج

5-fold stratified cross-validation على جزء التدريب (80%)، والتقييم على 20% محجوزة (1407 عميل). الجدول الكامل في `reports/model_comparison.csv`.

| الموديل | CV ROC-AUC | CV F1 | Test accuracy | Test precision | Test recall | Test F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Gradient Boosting** | **0.847** | 0.578 | 0.796 | 0.641 | 0.529 | 0.580 | **0.839** |
| Logistic Regression | 0.846 | 0.595 | 0.804 | 0.648 | 0.572 | 0.608 | 0.836 |
| Random Forest | 0.827 | 0.559 | 0.790 | 0.636 | 0.495 | 0.556 | 0.813 |
| Decision Tree | 0.825 | 0.563 | 0.790 | 0.617 | 0.559 | 0.586 | 0.823 |
| KNN (k=15) | 0.822 | 0.584 | 0.773 | 0.574 | 0.570 | 0.572 | 0.816 |

الـ hyperparameter tuning بـ `GridSearchCV` (مقياس ROC-AUC، 5 folds) رفع الـ Random Forest من 0.827 لـ 0.849 في الـ CV ROC-AUC. أفضل parameters محفوظة في `reports/metrics.json`.

### ليه Gradient Boosting

قاعدة الاختيار كانت أعلى متوسط CV ROC-AUC، و Gradient Boosting كسب بفارق ضيق جدًا (0.8472 مقابل 0.8461 للـ Logistic Regression). الفارق ده جوه حدود الضوضاء، والـ Logistic Regression أفضل فعليًا في الـ recall (0.572 مقابل 0.529) وفي الـ F1 (0.608 مقابل 0.580).

والفارق ده مش نظري: في الـ churn، العميل اللي بيفوتنا بيكلفنا عميل، بينما الإنذار الكاذب بيكلفنا عرض retention واحد. لو البيزنس حاطط target للـ recall، فالـ Logistic Regression هو الاختيار الأفضل، وكمان أسهل بكتير في الشرح لفريق الـ retention. الـ pipeline بيخلي التبديل ده سطر واحد، والـ app بيحمّل أي موديل محفوظ في `models/best_model.joblib`.

## إيه اللي بيحرّك الـ churn

Permutation importance على الـ test set (مقدار هبوط ROC-AUC لما الـ feature تتلخبط)، أهم خمسة:

| الـ Feature | متوسط هبوط ROC-AUC |
|---|---:|
| Contract | 0.083 |
| tenure | 0.045 |
| InternetService | 0.015 |
| MonthlyCharges | 0.012 |
| TotalCharges | 0.010 |

ومع الرسوم: عقود الـ month-to-month بتسيب الخدمة أكتر بكتير من عقود السنة والسنتين، والتسريب بيتركز في أول شهور الاشتراك. الرسوم موجودة في `reports/figures/churn_by_contract.png` و `reports/figures/tenure_by_churn.png`.

## الرسوم

| الملف | المحتوى |
|---|---|
| `reports/figures/churn_balance.png` | توزيع الفئات |
| `reports/figures/churn_by_contract.png` | نسبة التسريب حسب نوع العقد |
| `reports/figures/tenure_by_churn.png` | توزيع مدة الاشتراك حسب الحالة |
| `reports/figures/charges_by_churn.png` | الفاتورة الشهرية حسب الحالة |
| `reports/figures/roc_curve.png` | ROC curve على الـ test |
| `reports/figures/pr_curve.png` | Precision-Recall curve على الـ test |
| `reports/figures/confusion_matrix.png` | Confusion matrix على الـ test |
| `reports/figures/feature_importance.png` | أهم 12 feature بالـ permutation importance |

## هيكل المشروع

```
customer-churn-prediction/
├── data/            # البيانات الخام
├── notebooks/       # 01_eda.ipynb مشغّل بالنتايج
├── src/             # data.py, features.py, eda.py, train.py, evaluate.py
├── models/          # best_model.joblib (pipeline كامل: preprocessing + classifier)
├── app/             # streamlit_app.py
├── reports/         # figures/, metrics.json, model_comparison.csv, feature_importance.csv
├── requirements.txt
└── README.md
```

## طريقة التشغيل

```bash
python -m venv .venv
source .venv/bin/activate          # على Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.eda                  # رسوم الـ EDA
python -m src.train                # تدريب ومقارنة وحفظ أفضل موديل
python -m src.evaluate             # رسوم و تقرير التقييم
streamlit run app/streamlit_app.py # الواجهة
```

كل الأوامر بتتشغل من جذر المشروع. `train.py` بيكتب `models/best_model.joblib` و `reports/metrics.json`، والـ `evaluate.py` والـ app بيقروا الملف ده، فلازم تشغل التدريب الأول.

## الحدود (Limitations)

- البيانات snapshot ثابت من فترة 2019، وعوامل التسريب بتتغير مع الوقت، فأي استخدام حقيقي محتاج retraining دوري.
- مفيش cost matrix متاح، فقرار التصنيف عند threshold 0.5 الافتراضي. لو فيه ميزانية retention واضحة، الـ threshold يتحسب على أساسها.
- الموديل مش calibrated لقرارات فردية، هو مناسب للترتيب (ranking) أكتر.
- الواجهة demo مش service إنتاجي.

## الخطوات الجاية

- ضبط الـ threshold على ميزانية retention محددة.
- SHAP values لشرح قرار كل عميل لوحده.
- Calibration للاحتمالات (isotonic أو Platt) قبل استخدام الأرقام كدرجات خطر.

---

English version: [README.md](README.md)
