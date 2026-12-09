# Tóm tắt các cập nhật phản hồi nhận xét của TA (Lab 01 — ML-24KHMT2)

Tài liệu này giải thích toàn bộ các bổ sung/chỉnh sửa đã thực hiện trong notebook và script nhằm phản hồi đầy đủ 3 góp ý của TA, đồng thời hướng dẫn các thành viên cách đọc 3 file CSV mới trong `outputs/report_tables/` để cập nhật trực tiếp vào báo cáo LaTeX.

---

## 1. Tổng quan lý do cập nhật (3 góp ý của TA)

1. **Thống nhất mục tiêu & điều kiện so sánh giữa 6 mô hình chốt:**
   - Trước đây, một số mô hình được fit trên `train` ($n=35{,}000$) trong khi một số khác (`Simple M03`, `Interaction I3`) được fit trên `train+val` ($n=42{,}500$), đồng thời một vài ô metric bị thiếu (`MAE` của Polynomial trên validation; `MAE` và `R2` của Interaction trên test) hoặc trộn lẫn giữa dự đoán gốc (`Raw`) và dự đoán cắt ngưỡng (`Clipped [0.0, 4.0]`).
   - **Khắc phục:** Đánh giá lại toàn bộ 6 mô hình chốt trong **cùng một điều kiện** (fit trên đúng tập `train` $n=35{,}000$, `seed=42`), tính đủ 4 metric (`MAE`, `MSE`, `RMSE`, `R2`) trên cả `validation` ($n=7{,}500$) và `test` ($n=7{,}500$) ở cả 2 chế độ tách biệt (`Raw` và `Clipped`).

2. **Chứng minh định lượng lý do chọn các cặp biến tương tác trong EDA:**
   - Trước đây, việc chọn các cặp tương tác bậc 2 chủ yếu dựa trên trực quan/biểu đồ.
   - **Khắc phục:** Bổ sung quy trình sàng lọc tương tác bậc 2 định lượng (*Systematic Interaction Screening*) chỉ trên tập `train` bằng mô hình OLS cơ sở (`M_base`) gồm main effects của 12 biến gốc, đánh giá từng cặp tương tác bằng **5-fold CV $\Delta\text{RMSE}$**, **$\Delta R^2$**, và **Partial F-test (ANOVA $p$-value)**.

3. **Thay thế ngưỡng tự đặt `0.1%` bằng tiêu chuẩn chọn mô hình chuẩn mực trong giáo trình thống kê (ISLR/ESL):**
   - Trước đây, `Interaction` và `Elastic Net` dùng ngưỡng thực nghiệm "chênh lệch CV RMSE $\le 0.1\%$ thì chọn mô hình đơn giản/thưa hơn".
   - **Khắc phục:** Lưu vector 5 giá trị RMSE từng fold, áp dụng **quy tắc 1-SE** ($\text{RMSE}_{\min} + \text{SD}_{\text{CV}}/\sqrt{5}$), **kiểm định Paired t-test** ($p$-value so với cấu hình có CV RMSE thấp nhất), và **chỉ số BIC trên tập train** để chứng minh lựa chọn `I3` và `EN3 (alpha=0.001)` có căn cứ thống kê chặt chẽ ($p > 0.05$ khi thêm term phức tạp hơn, đồng thời thỏa 1-SE và cải thiện BIC).

---

## 2. Danh sách các phần đã bổ sung / chỉnh sửa

> **Cam kết bảo toàn hệ thống:**
> - **KHÔNG** thay đổi kiến trúc của 6 mô hình chốt.
> - **KHÔNG** thay đổi dữ liệu hay bộ chia tập (`train` 35,000 / `validation` 7,500 / `test` 7,500, `seed=42`).
> - **KHÔNG** ghi đè hay làm thay đổi bất kỳ file `.joblib` nào mà ứng dụng Streamlit (`app/`) đang sử dụng.

| File | Vị trí cập nhật | Nội dung & chỉ số tính toán |
|---|---|---|
| `notebooks/sources/eda/01_EDA.ipynb` | Thêm **Section 13** (2 cell cuối: Markdown + Code) | Xây dựng `M_base` (OLS, 12 biến gốc) trên `train`, sàng lọc 25 cặp tương tác bậc 2 (`3 biến cốt lõi × 8 biến còn lại` + `Primary_Use_Case × Prompt_Engineering_Skill`). Tính 5-fold CV $\Delta\text{RMSE}$, $\Delta R^2$, Partial F-test (`anova_lm`), xuất CSV `reports/tables/systematic_interaction_screening.csv` và biểu đồ ngang Top 10 `reports/figures/systematic_interaction_screening_top10.png`. |
| `notebooks/sources/interaction_linear_regression/interaction_linear_regression.ipynb` | Cập nhật **Cell 20** (chọn mô hình), **Cell 42** (`model_lock` metadata) & thêm **2 cell cuối** (đánh giá thống nhất) | Lưu vector 5-fold RMSE cho `I0–I4`; tính `cv_rmse_se`, ngưỡng `1-SE`, `Paired t-test p-value` (so với `I4`), `BIC` trên `train`, và `n_nonzero_params`. Thay quy tắc `0.1%` bằng **quy tắc 1-SE**. Giữ nguyên tên artifact `selected_train_plus_validation.joblib`. |
| `notebooks/sources/elastic_net_regression/elastic_net_regression.ipynb` | Cập nhật **Cell 30** (grid search & chọn mô hình) & thêm **2 cell cuối** (đánh giá thống nhất) | Trích xuất vector 5-fold RMSE từ `fold_details_en3`; tính `cv_rmse_se`, ngưỡng `1-SE`, `Paired t-test p-value` (so với cấu hình CV RMSE thấp nhất), `BIC` trên `train`, và `n_nonzero_params`. Thay `tie_threshold=0.001` bằng **quy tắc 1-SE**. Giữ nguyên tên artifact `selected_elastic_net_pipeline.joblib`. |
| `notebooks/sources/{simple,rigde,piecewise,polynomial}_*/*.ipynb` | Thêm **2 cell cuối** (đánh giá thống nhất) | Gọi script đánh giá thống nhất trên tập `train` ($n=35{,}000$) để hiển thị đầy đủ `MAE`, `MSE`, `RMSE`, `R2` ở 2 chế độ `Raw` và `Clipped` trên cả `validation` và `test`, không ghi đè `.joblib`. |
| `scripts/evaluate_all_models_unified.py` | Script mới | Đánh giá thống nhất 6 mô hình fit trên `train` ($n=35{,}000$), xuất `outputs/unified_validation_metrics.csv` và `outputs/unified_test_metrics.csv`. |
| `generate_report_metrics.py` (thư mục gốc) | Script độc lập mới | Load trực tiếp 6 `.joblib` đã lưu (dùng `sklearn.base.clone()` để refit `Simple M03` và `Interaction I3` trên đúng `train` $n=35{,}000$), xuất toàn bộ 3 bảng báo cáo vào `outputs/report_tables/` và in bảng Markdown sẵn sàng chép vào LaTeX. |

---

## 3. Hướng dẫn đọc 3 file CSV trong `outputs/report_tables/` để cập nhật LaTeX

### (1) `outputs/report_tables/unified_benchmark_val_test.csv`
- **Dùng để điền vào:** **Bảng 8 & Bảng 9 ở Mục 4** (So sánh tổng hợp 6 mô hình trên Validation và Test).
- **Ý nghĩa các cột:**
  - `Model`: Tên 6 mô hình chốt (`Simple M03`, `Ridge (alpha=517.9)`, `Interaction I3`, `Piecewise S6`, `Polynomial (deg=4, V2)`, `Elastic Net EN3`) — **tất cả đều được fit trên đúng tập `train` ($n=35{,}000$, `seed=42`)** để đảm bảo so sánh công bằng tuyệt đối.
  - `Split`: Tập đánh giá (`Validation` $n=7{,}500$ hoặc `Test` $n=7{,}500$).
  - `Mode`:
    - `Raw`: Dự đoán gốc trực tiếp từ mô hình, chưa cắt ngưỡng.
    - `Clipped`: Dự đoán được cắt về miền hợp lệ của GPA bằng `np.clip(y_pred, 0.0, 4.0)`.
  - `MAE`, `MSE`, `RMSE`, `R2`: Đầy đủ cả 4 chỉ số đánh giá, không có giá trị `NaN` hay ô trống (đã bổ sung `MAE` cho Polynomial trên Validation và `MAE`, `R2` cho Interaction trên Test).

### (2) `outputs/report_tables/eda_interaction_screening.csv`
- **Dùng để điền vào:** **Mục 2.4** (Phân tích tương tác & căn cứ chọn feature engineering trong EDA).
- **Ý nghĩa các cột:**
  - `Interaction_Pair`: Cặp biến tương tác bậc 2 được thêm riêng lẻ vào mô hình cơ sở `M_base`.
  - `CV_RMSE_5fold`: 5-fold CV RMSE trên tập `train` khi thêm cặp tương tác đó.
  - `Delta_RMSE`: Mức giảm CV RMSE so với `M_base` ($\text{RMSE}_{\text{base}} - \text{RMSE}_{\text{pair}}$), sắp xếp giảm dần. Hai cặp đứng đầu vượt trội là `Weekly_GenAI_Hours × Primary_Use_Case` ($+0.00630$) và `Primary_Use_Case × Prompt_Engineering_Skill` ($+0.00320$).
  - `Delta_R2`: Mức tăng 5-fold CV $R^2$ so với `M_base`.
  - `ANOVA_p_value`: Giá trị $p$-value từ kiểm định Partial F-test (`anova_lm(M_base, M_pair)`).

### (3) `outputs/report_tables/model_selection_stats.csv`
- **Dùng để điền vào:** **Mục 3.3** (Chọn mô hình Interaction `I0–I4`) và **Mục 3.6** (Chọn siêu tham số Elastic Net `EN3`).
- **Ý nghĩa các cột:**
  - `Family`: Nhóm mô hình (`Interaction` hoặc `Elastic Net EN3`).
  - `Config`: Cấu hình (`I0`–`I4`, hoặc cặp `alpha`, `l1_ratio`).
  - `CV_RMSE_mean`, `CV_RMSE_std`: Trung bình và độ lệch chuẩn của 5-fold CV RMSE trên `train`.
  - `1SE_threshold`: Ngưỡng 1-SE ($\text{RMSE}_{\min} + \text{SD}_{\text{CV}}/\sqrt{5}$). Mọi cấu hình có `CV_RMSE_mean <= 1SE_threshold` đều tương đương về mặt thống kê với cấu hình thấp nhất.
  - `Paired_ttest_pvalue`: Giá trị $p$-value của kiểm định Paired t-test (5 fold) so sánh từng cấu hình với cấu hình có CV RMSE thấp nhất (`I4` với Interaction; `alpha=0.0001, l1=1.0` với Elastic Net).
    - Với **Interaction**: `I3` vs `I4` có $p = 0.1758 > 0.05$, thỏa ngưỡng 1-SE (`0.14749 <= 0.14838`) và có **BIC thấp hơn** (`-133536` vs `-133533`) với ít tham số hơn (54 vs 56).
    - Với **Elastic Net EN3**: các cấu hình `alpha=0.001` thỏa ngưỡng 1-SE (`<= 0.15052`), có $p > 0.05$ và **BIC thấp hơn** rõ rệt cùng độ thưa cao hơn (`37–40` tham số khác 0 so với `50`).
  - `BIC`: Bayesian Information Criterion trên tập `train` ($n\ln(\text{RSS}/n) + k\ln n$, càng nhỏ càng tốt).
  - `NonZero_Params`: Tổng số tham số khác 0 của mô hình (tính cả hệ số chặn intercept).
