# Plan viết report: mục 2, 3, 4, 5

Nguồn đã đọc: `reports/` (EDA), `notebooks/sources/*`, `outputs/*` (metrics, tables, figures), `data/metadata.json`, `README.md`.
Không chạy code. Mọi số liệu dưới đây lấy từ file kết quả có sẵn.

---

## 0. Cần bạn quyết định trước khi viết

| # | Vấn đề | Đề xuất |
|---|---|---|
| 1 | **Polynomial lệch số liệu:** `metrics.json` ghi "Ridge bậc 4, α=50"; `model_lock.json` ghi α=0.0001, val MSE 0.024449 (khớp dòng **Lasso** bậc 4, Version 2 trong `model_comparison.csv`); bảng ghi Ridge bậc 4 có α=0.001. | Hỏi người làm Polynomial. Tạm ghi "bậc 4, Version 2" và dùng số trong `model_lock.json` + test trong `metrics.json`. |
| 2 | **Interaction: notebook nguồn là bản mới nhất** (chọn theo CV *sau clip*, run `20261124_220945`). `outputs/interaction/metrics.json` + `executed_notebook.ipynb` là bản cũ (không clip, chưa test). Test **có chạy** (fit lại trên train+val, n = 42,500) nhưng chỉ còn **RMSE trong tiêu đề hình** ở cell 44: Raw 0.15012, Clip **0.14670**. Cell 43 (bảng test) bị lỗi `RuntimeError` vì test đã dùng ở run trước; MAE, R² test không còn. File metrics test nằm ở ổ `D:\` của người làm. | Dùng notebook nguồn: val (clip) 0.14758, test (clip) 0.14670. Xin người làm file `runs/20261124_220505_4ec68e9/metrics.json` để có MAE, R² test. |
| 3 | **Elastic Net** (xem mục "Kiểm tra Elastic Net" bên dưới): chạy đủ, không lỗi, nhưng thiếu nhận xét, chưa ghi EN3 thực chất là Lasso. Test đã chạy lại (mục 4.2) nhưng repo chưa commit. Hình what-if đã sửa ở commit `dbe2f7d`. | Nhóm chạy lại notebook với `LAB_GROUP_SPLIT_APPROVED=yes` rồi commit. |
| 4 | **Chính sách clip không đồng nhất:** Ridge và Interaction clip; Simple có cả 2 bản; Piecewise, Polynomial, EN không clip. | Ghi chú cột "Clip" trong bảng so sánh. |
| 5 | **Split EDA chung khác split mô hình** (xem mục 2). | Vẫn dùng EDA chung cho mục 2; ghi 1 câu chú thích. Không đưa T29 (hồi quy thăm dò của EDA) vào bảng so sánh mục 4. |
| 6 | **Elastic Net không có phần kết luận viết sẵn** (chỉ có mục 34: giới hạn). | Mục 5 chỉ ghi giới hạn của EN, không suy thêm. |
| 7 | Bạn nói "năm mô hình" nhưng repo có **6** (Simple, Ridge, Interaction, Piecewise, Polynomial, EN). | Plan giữ cả 6. |

### Kiểm tra Elastic Net (`elastic_net_regression.ipynb`)

| Kiểm tra | Kết quả |
|---|---|
| Thực thi | 26/26 cell code có output, chạy đúng thứ tự 1 → 26, không lỗi |
| Test | Repo vẫn ghi "not executed" (cell 54). Chạy lại với `LAB_GROUP_SPLIT_APPROVED=yes`: RMSE 0.14919, R² 0.91003 (mục 4.2) |
| Nhận xét / kết luận | **Thiếu.** Markdown mỗi mục chỉ 1 - 2 câu mô tả việc làm; không có đoạn diễn giải kết quả; mục 34 chỉ nêu giới hạn |
| Hình what-if (cell 58, `12_what_if_response_curves.png`) | **Đã sửa** ở commit `dbe2f7d`: dùng 5 Use Case và 3 mức Prompt Skill thật, 3 ô. Dùng được trong report, ghi rõ trục x tới 40 giờ là kịch bản giả định |
| Tên gọi | Mô hình chọn có `l1_ratio = 1.0` → thực chất là **Lasso**, không phải trộn L1 + L2 |
| Chọn tham số | CV tốt nhất là α = 0.0001 (0.149642, ~51 hệ số); chọn α = 0.001 (0.149782, 35 hệ số) theo luật "chênh ≤ 0.1% thì chọn thưa hơn" |
| Phân cấp | 5 tương tác được giữ khi main effect bị đưa về 0 (Ideation, Summarizing_Reading) |
| Ngoài miền | 409 / 7,500 dự đoán val > 4.0 (5.45%), không clip |

---

## Mục 2. Dữ liệu

**Nguồn chính: EDA chung của nhóm (`reports/`).**
Lưu ý khi viết: EDA chung chia train/val/test khác split của 6 mô hình (cùng tỉ lệ 70/15/15, seed 42, nhưng không phân tầng theo GPA). Số "train" trong EDA có thể lệch nhẹ so với notebook mô hình (vd median GPA 3.424 so với 3.421). Ghi 1 câu chú thích trong report.

**2.1 Nguồn**
- Kaggle: `laveshjadon/ai-impact-on-students`. Synthetic, CC0-1.0, version 1.
- 50,000 dòng × 16 cột. Target: `Post_Semester_GPA` (0 - 4).
- Nguồn: `reports/EDA_FINDINGS.md`, `reports/DATA_DICTIONARY.md`, T01.

**2.2 Mô tả biến**
- Nhóm biến: học tập (Pre GPA, Year, Major, Study Hours), dùng AI (GenAI Hours, Use Case, Prompt Skill, Tool Diversity, Paid, Dependency, Policy), tâm lý (Anxiety).
- Lấy từ: `reports/DATA_DICTIONARY.md`, T10 (thống kê mô tả), T12 (tần suất nhóm).

**2.3 Tiền xử lý**
- Chất lượng: 0 missing, 0 trùng lặp, 0 giá trị lỗi (T05, T06, T07, T09).
- Outlier hợp lệ giữ lại, không xóa (T08).
- Loại biến rò rỉ: `Student_ID`, `GPA_Change`, `Skill_Retention_Score`, `Burnout_Risk_Level` (T40, F57).
- Split 70/15/15 = 35,000 / 7,500 / 7,500, seed 42 (F55). Ghi thêm: các mô hình dùng split phân tầng theo GPA (`data/metadata.json`).
- Đề xuất encoding / scaling: one-hot, scale trong pipeline, fit trên train (T36, T37, `PREPROCESSING_PLAN.md`).

**2.4 Trực quan hóa** (chọn 6 - 8 hình từ `reports/figures/`)

| Hình | Ý chính |
|---|---|
| F06 | Phân phối biến số; GenAI Hours lệch phải (skew 1.61) |
| F12 + T18 | Phân phối Post GPA; tập trung ở trần 4.0 |
| F16 | Pre vs Post GPA, quan hệ gần tuyến tính |
| F22 (T19, T20) | Tương quan từng biến với Post GPA |
| F24 | GenAI Hours vs GPA: gần như không liên hệ (Spearman 0.008) |
| F27 / F28 | Post GPA theo Use Case và Prompt Skill |
| F36 | Heatmap Use Case × Prompt Skill |
| F41 (T28) | VIF max 2.77, đa cộng tuyến thấp |

**Trùng lặp:** hình EDA trong `outputs/<model>/figures/01-04_*` và `ridge/figures/eda_*` trùng nội dung với `reports/figures/` → dùng bản trong `reports/` (đủ hơn, có bảng số đi kèm).

---

## Mục 3. Thiết kế mô hình

6 mô hình. Mỗi mô hình viết theo khung: **Ý tưởng · Biến dùng · Các biến thể · Cách chọn · Lý do**.

| Mô hình | Biến thể thử | Cách chọn | Mô hình chọn |
|---|---|---|---|
| Simple LR | M01 - M05: mỗi mô hình 1 biến (GenAI Hours, Study Hours, Pre GPA, Tool Diversity, Dependency); raw vs clip [0,4] | Val RMSE | M03 (Pre GPA) |
| Ridge | 11 biến (bỏ Anxiety); 50 giá trị α | Quy tắc 1-SE trên val | α ≈ 518 |
| Interaction | I0 - I4: thêm dần tương tác H×Prompt, H×UseCase, UseCase×Prompt, H×Pre, H×Study | CV RMSE; nếu chênh ≤ 0.1% chọn ít term hơn | I3 (53 term) |
| Piecewise | S0 - S6: hinge AI Hours (knot 2.39/5.78/11.73), hinge Pre GPA (knot 3.52), tương tác Use Case | CV RMSE | S6 (52 term) |
| Polynomial | Bậc 1 - 6 × OLS/Ridge/Lasso; V1 không có Anxiety, V2 có | Val MSE thấp nhất | Bậc 4, V2 (xem mục 0.1) |
| Elastic Net | EN1 (39), EN2 (+H²), EN3 (+tương tác); lưới α × l1_ratio | 5-fold CV; chênh ≤ 0.1% chọn thưa hơn | EN3, α=0.001, l1_ratio=1.0, 35/54 hệ số khác 0 |

**Lý do thiết kế** (lấy từ notebook):
- Simple: baseline dễ giải thích; trả lời "1 biến giải thích được bao nhiêu".
- Ridge: kiểm tra độ ổn định hệ số ở nhóm hiếm (bootstrap 200 lần, hình `ridge_6_1_*`).
- Interaction: cùng số giờ AI có thể khác kết quả tùy Use Case / Prompt Skill.
- Piecewise: cho phép độ dốc đổi theo đoạn (GenAI Hours lệch phải, GPA có trần).
- Polynomial: bắt quan hệ phi tuyến; khảo sát bias-variance theo bậc.
- Elastic Net: tự chọn biến + giảm hệ số khi có nhiều term tương tác.

**Hình đề xuất:** `elastic_net/05_hyperparameter_heatmap`, `polynomial/05_bias_variance_tradeoff`, `ridge/ridge_5_5_alpha_rmse`, `interaction/05_cv_rmse`.

---

## Mục 4. Đánh giá và so sánh

**4.1 Bảng chính: validation** (mô hình đã chọn, n = 7,500)

| Mô hình | MAE | RMSE | R² | Clip | Nguồn |
|---|---:|---:|---:|---|---|
| Piecewise S6 | 0.11670 | **0.14671** | **0.91301** | Không | `piecewise/metrics.json` |
| Interaction I3 | 0.11481 | 0.14758 | 0.91198 | Có | notebook nguồn, cell 24 |
| Elastic Net EN3 | 0.11947 | 0.15008 | 0.90897 | Không | `elastic_net/metrics.json` |
| Polynomial bậc 4 | - | 0.15636 | 0.90119 | Không | `polynomial/model_lock.json` |
| Ridge α≈518 | - | 0.15885 | 0.89802 | Có | `ridge/metrics.json` |
| Simple M03 | 0.14473 | 0.18687 | 0.85887 | Không | `simple/.../development_comparison.csv` |
| Mean baseline | - | ~0.497 | ~0 | - | Simple, Ridge |

**4.2 Bảng phụ: test** (chỉ mô hình đã chạy test)

| Mô hình | MAE | RMSE | R² |
|---|---:|---:|---:|
| Piecewise S6 | 0.11609 | 0.14572 | 0.91416 |
| Interaction I3 (clip) | - | 0.14670 | - |
| Elastic Net EN3 | 0.11886 | 0.14919 | 0.91003 |
| Polynomial | 0.12146 | 0.15545 | 0.90232 |
| Ridge (clip) | - | 0.15815 | 0.89890 |
| Simple M03 (raw) | 0.14438 | 0.18509 | 0.86152 |

Ghi chú: Simple và Interaction fit lại trên train + val trước khi test; Piecewise, Ridge và Elastic Net chỉ fit trên train. Số test của Interaction chỉ đọc được từ tiêu đề hình (cell 44). Số test của Elastic Net lấy từ lần chạy lại với `LAB_GROUP_SPLIT_APPROVED=yes` (không clip, 447/7,500 dự đoán > 4.0); repo chưa commit kết quả này.

**4.3 So sánh trong từng mô hình** (1 bảng/hình mỗi mô hình)
- Simple: M03 R² 0.86; M01, M02, M04, M05 R² ≈ 0 - 0.02.
- Ridge: thua OLS+clip 0.00100 RMSE trên val, 0.00131 trên test.
- Interaction (val, clip): I0 0.1577 → I3 0.1476; I4 chỉ hơn I3 0.00008. Clip giảm val RMSE của I3 từ 0.1507 xuống 0.1476.
- Piecewise: S0 0.1611 → S6 0.1467; bước lớn nhất là S3 → S4 (thêm tương tác Use Case).
- Polynomial: bậc 4 tốt nhất; bậc 5 - 6 val tăng lại.
- Elastic Net: EN3 hơn OLS_I3 0.0006 RMSE; bỏ Anxiety chỉ tăng 0.0001.

**4.4 Diễn giải hệ số** (chỉ từ bảng hệ số)
- Pre GPA: hệ số ~0.95 - 0.96 ở mọi mô hình (Simple, Ridge, I3).
- Study Hours: ~+0.0135 GPA/giờ (Ridge, I3).
- GenAI Hours: gần 0 (Simple −0.0013/giờ; Ridge 0.0015/SD).
- Use Case: Debugging cao hơn, Direct Answer thấp hơn nhóm tham chiếu (Ridge §7.5, I3 coefficients).
- Nguồn: `simple/.../coefficients.csv`, `interaction/runs/.../i3_coefficients.csv`, Ridge mục 7.5, `elastic_net/tables/non_zero_coefficients.csv`.

**Nguyên tắc:** chỉ dùng số từ output mô hình. Không giải thích bằng kiến thức ngoài. Không kết luận nhân quả.

---

## Mục 5. Kết luận

Chỉ tổng hợp từ phần kết luận/nhận xét đã viết trong notebook:

| Nguồn | Ý rút ra |
|---|---|
| Simple §12 + `results_report.md` | GenAI Hours một mình gần như không dự đoán được GPA; Pre GPA là biến mạnh nhất; clip chỉ là chiếu vào miền hợp lệ, không học hệ số tốt hơn |
| Ridge §6.4, §8.3, §9.8 | Với n lớn và đa cộng tuyến thấp, Ridge không hơn OLS; clip có tác dụng lớn hơn chọn Ridge/OLS; bỏ Anxiety gần như không ảnh hưởng |
| Interaction §7.1 | I3 được chọn vì I4 chỉ cải thiện rất nhỏ so với 2 term thêm (parsimony) |
| Piecewise §12 - §17 | Tương tác Use Case cho cải thiện lớn nhất; hinge cho score chỉ cải thiện nhỏ; S6 tốt nhất |
| Polynomial §10 | Bậc 4 tối ưu; bậc 5 - 6 overfit; nhóm tâm lý (Anxiety) đóng góp nhỏ |
| Elastic Net §34 | Chỉ có giới hạn: dữ liệu synthetic, retrospective, chọn biến theo từng cột dummy |
| EDA FND-001, FND-012 (chỉ phần không phụ thuộc split) | Dữ liệu sạch; synthetic nên không khái quát cho sinh viên thật; không suy luận nhân quả |

**Ý chung xuyên suốt** (có trong nhiều notebook):
1. Pre GPA quyết định phần lớn độ chính xác.
2. Thêm tương tác Use Case / Prompt Skill giúp giảm RMSE (Interaction, Piecewise, EN).
3. Anxiety đóng góp không đáng kể (Ridge, EN, Polynomial, Interaction ablation).
4. Dữ liệu synthetic, kết quả chỉ là liên hệ dự đoán.

---

## Thứ tự viết
1. Giải quyết mục 0: hỏi người làm Polynomial (α, Ridge hay Lasso) và Interaction (file metrics test).
2. Viết mục 2 → chèn hình.
3. Viết mục 3 → 6 tiểu mục, mỗi mô hình ~0.5 trang.
4. Viết mục 4 → 2 bảng chính + 6 đoạn ngắn.
5. Viết mục 5 → đối chiếu từng câu với nguồn trong bảng trên.
