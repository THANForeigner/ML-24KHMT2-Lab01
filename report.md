# Báo cáo Lab 01 - Linear Regression: Dự đoán GPA sau học kỳ từ thói quen học tập và sử dụng GenAI

**Môn học:** CSC14005 - Nhập môn học máy
**Lớp:** Nhập môn học máy - 24KHMT2
**Năm học:** 2026 - 2027
**Giảng viên:** Thầy Bùi Tiến Lên, Thầy Võ Nhật Tân

| MSSV | Họ và tên |
|---|---|
| 24127120 | Nguyễn Diệp Thân |
| 24127105 | Huỳnh Thanh Phúc |
| 24127090 | Lê Trần Nguyên Ngọc |
| 24127257 | Nguyễn Thành Trung |
| 24127171 | Huỳnh Thái Hoàng |

## Mục lục

1. Bài toán và động lực
2. Dữ liệu
   - 2.1 Nguồn dữ liệu
   - 2.2 Mô tả biến
   - 2.3 Tiền xử lý
   - 2.4 Trực quan hóa
   - 2.5 Các bước tiền xử lý và tạo đặc trưng
3. Thiết kế mô hình
   - 3.1 Simple Linear Regression
   - 3.2 Ridge Regression
   - 3.3 Interaction Linear Regression
   - 3.4 Piecewise Linear Regression
   - 3.5 Polynomial Regression
   - 3.6 Elastic Net
4. Đánh giá và so sánh
   - 4.1 So sánh trên validation (n = 7,500)
   - 4.2 Kết quả trên test (n = 7,500)
   - 4.3 So sánh trong từng mô hình
   - 4.4 Diễn giải hệ số
   - 4.5 Kiểm tra phần dư của mô hình Ridge
5. Kết luận
6. Ứng dụng
   - 6.1 Tính năng chính
   - 6.2 Giao diện
   - 6.3 Đầu vào và đầu ra
   - 6.4 Cách app dùng mô hình đã train
   - 6.5 Video demo
7. Tài liệu tham khảo
8. Thuật ngữ dùng trong báo cáo

---

## 1. Bài toán và động lực

**Bài toán:** Dự đoán `Post_Semester_GPA` (GPA cuối học kỳ, thang 0 - 4) của sinh viên từ 12 biến gốc về học tập, cách sử dụng Generative AI, bối cảnh chính sách và tâm lý người học. Target là số liên tục, nên đây là bài toán hồi quy có giám sát.

**Động lực:** Sinh viên dùng GenAI ngày càng nhiều.
Nhóm muốn biết thói quen dùng AI có liên quan thế nào đến GPA cuối kỳ, khi đã biết các yếu tố học tập quen thuộc.
Kết quả dùng để dự đoán GPA cuối kỳ của một sinh viên từ hồ sơ học tập và thói quen dùng AI, và để so sánh GPA dự đoán giữa các nhóm sử dụng AI.
Người dùng là sinh viên và những người quan tâm đến việc học có dùng AI; app ở mục 6 cho nhập hồ sơ và xem dự đoán.
Kết quả chỉ mô tả liên hệ trong dữ liệu, không diễn giải nhân quả.

**Mục tiêu dự đoán chung:** dự đoán `Post_Semester_GPA` trên thang [0, 4] càng chính xác càng tốt.
Cả 6 mô hình giải cùng bài toán này và được đánh giá bằng bốn chỉ số MAE, MSE, RMSE và R² (mục 4), trên cùng tập kiểm thử.

**Câu hỏi nghiên cứu:**

- **RQ1:** các đặc trưng dùng GenAI đóng góp thêm bao nhiêu năng lực dự đoán so với nền tảng học tập truyền thống (`Pre_Semester_GPA`, `Traditional_Study_Hours`)?
- **RQ2:** quan hệ giữa `Weekly_GenAI_Hours` và GPA là tuyến tính đồng nhất, phi tuyến, hay phụ thuộc vào mục đích sử dụng (`Primary_Use_Case`) và kỹ năng viết prompt (`Prompt_Engineering_Skill`)?

**Đầu vào:** 12 biến, chia 4 nhóm. Người dùng chỉ nhập 12 biến này; các đặc trưng thêm (bình phương, tương tác, ...) do mô hình tự tạo.

**Nhóm A: Academic Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Pre_Semester_GPA` | Numeric | GPA đầu kỳ, cùng thang đo với target |
| `Traditional_Study_Hours` | Numeric | Giờ tự học không dùng AI, làm nền để đo đóng góp của nhóm AI |
| `Year_of_Study` | One-hot | Có thứ tự, nhưng không giả định khoảng cách giữa các năm bằng nhau |
| `Major_Category` | One-hot | Kiểm soát khác biệt giữa các ngành học |

Nhóm này làm nền: phải có nó thì mới tách được phần đóng góp riêng của nhóm AI.

**Nhóm B: AI Usage Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Weekly_GenAI_Hours` | Numeric | Biến trọng tâm của RQ1 và RQ2 |
| `Primary_Use_Case` | One-hot | Biến của RQ2: mục đích dùng AI |
| `Prompt_Engineering_Skill` | One-hot | Biến của RQ2: kỹ năng viết prompt |
| `Tool_Diversity` | Numeric | Xem số công cụ AI có đóng góp thêm không |
| `Paid_Subscription` | 0/1 | Xem việc dùng bản AI trả phí có giúp dự đoán không |

Trong nhóm này, `Weekly_GenAI_Hours`, mục đích dùng và kỹ năng prompt là ba biến được quan tâm nhiều nhất.

**Nhóm C: Contextual Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Institutional_Policy` | One-hot | Xem chính sách AI của trường có liên quan đến GPA không |

**Nhóm D: Psychological Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Perceived_AI_Dependency` | One-hot | Xem mức phụ thuộc AI có đóng góp khi kết hợp với các biến khác không |
| `Anxiety_Level_During_Exams` | One-hot | Xem mức lo âu có đóng góp không; thời điểm đo có rủi ro (mục 2.3) |

Mức lo âu khi thi chỉ có được vào kỳ thi, nên nếu dự đoán sớm hơn thì không dùng được biến này.
Vì vậy một số mô hình được huấn luyện thêm một bản không có `Anxiety_Level_During_Exams` để so sánh.

**Đầu ra:** một giá trị GPA dự đoán.

---

## 2. Dữ liệu

### 2.1 Nguồn dữ liệu

- Bộ dữ liệu Kaggle *AI Impact on Students*, mã `laveshjadon/ai-impact-on-students` [1].
- **Tính chất:** dữ liệu synthetic (nhân tạo), giấy phép CC0-1.0, phiên bản 1.
- **Kích thước:** 50,000 dòng × 16 cột.
- **Target:** `Post_Semester_GPA`.
- Amanda và Hendrastuty cũng loại `Skill_Retention_Score` và `Burnout_Risk_Level` khi dự đoán GPA vì hai biến này được đo sau học kỳ [4].
- Amponsah và cộng sự dùng `Skill_Retention_Score` làm biến đích cho một bài toán khác trên cùng bộ dữ liệu.
  Họ xem dữ liệu là synthetic và giới hạn kết luận ở các liên hệ trong bộ dữ liệu [5].

### 2.2 Mô tả biến

| Biến | Kiểu | Mô tả | Miền giá trị (train) |
|---|---|---|---|
| `Pre_Semester_GPA` | Continuous | GPA đầu học kỳ | 1.18 - 4.00 |
| `Traditional_Study_Hours` | Continuous | Giờ tự học không dùng AI mỗi tuần | 1 - 35.86 |
| `Year_of_Study` | Ordinal | Năm học | Freshman, Sophomore, Junior, Senior, Graduate |
| `Major_Category` | Nominal | Nhóm ngành | STEM, Business, Humanities, Medical, Arts |
| `Weekly_GenAI_Hours` | Continuous | Giờ dùng GenAI mỗi tuần | 0 - 40 |
| `Primary_Use_Case` | Nominal | Mục đích dùng AI chính | 5 nhóm (`Debugging/Troubleshooting`, `Copywriting/Drafting`, Ideation, `Summarizing_Reading`, `Direct_Answer_Generation`) |
| `Prompt_Engineering_Skill` | Ordinal | Tự đánh giá kỹ năng prompt | Beginner, Intermediate, Advanced |
| `Tool_Diversity` | Discrete | Số công cụ AI dùng | 1 - 5 |
| `Paid_Subscription` | Binary | Có trả phí AI | True / False |
| `Institutional_Policy` | Nominal | Chính sách AI của trường | Strict_Ban, Allowed_With_Citation, Actively_Encouraged |
| `Perceived_AI_Dependency` | Ordinal | Tự đánh giá mức phụ thuộc AI | 1 - 10 |
| `Anxiety_Level_During_Exams` | Ordinal | Mức lo âu khi thi | 1 - 10 |
| `Post_Semester_GPA` | Continuous | Target: GPA cuối kỳ | 1.00 - 4.00 |

Ba cột còn lại là `Student_ID` (định danh), `Skill_Retention_Score` và `Burnout_Risk_Level` (kết quả đo sau học kỳ). Ba cột này không dùng làm đầu vào (xem 2.3).

**Thống kê mô tả các biến số (train, n = 35,000):**

| Biến | Mean | Median | Std | Skewness |
|---|---:|---:|---:|---:|
| `Pre_Semester_GPA` | 3.147 | 3.211 | 0.479 | -0.61 |
| `Post_Semester_GPA` | 3.350 | 3.424 | 0.496 | -0.69 |
| `Weekly_GenAI_Hours` | 8.437 | 5.800 | 8.283 | **1.61** |
| `Traditional_Study_Hours` | 11.196 | 11.180 | 5.153 | 0.12 |
| `Tool_Diversity` | 2.803 | 3 | 1.191 | 0.17 |
| `Perceived_AI_Dependency` | 3.502 | 3 | 1.821 | 0.66 |
| `Anxiety_Level_During_Exams` | 4.277 | 4 | 2.149 | 0.36 |

**Tần suất các nhóm (train):**

- **`Primary_Use_Case`:** `Debugging/Troubleshooting` 24.5%, `Copywriting/Drafting` 24.1%, Ideation 21.4%, `Summarizing_Reading` 17.3%, `Direct_Answer_Generation` 12.6%.
- **`Prompt_Engineering_Skill`:** Beginner 36.9%, Intermediate 35.5%, Advanced 27.6%.
- **`Major_Category`:** STEM 30.0%, Business 25.0%, Humanities 20.1%, Medical 12.9%, Arts 12.0%.
- **`Institutional_Policy`:** `Allowed_With_Citation` 50.5%, `Actively_Encouraged` 29.9%, `Strict_Ban` 19.6%.
- **`Paid_Subscription`:** `True` 42.4%.

### 2.3 Tiền xử lý

**Chất lượng dữ liệu:** kiểm tra toàn bộ 50,000 dòng cho kết quả:

- 0 ô thiếu.
- 0 dòng trùng lặp.
- 0 giá trị không hợp lệ.
- Các bước chuẩn hóa khoảng trắng và chữ hoa/thường không làm thay đổi dòng nào.

Vì vậy dữ liệu không cần làm sạch thêm.

**Outlier:** theo quy tắc IQR, `Weekly_GenAI_Hours` có 5.23% giá trị vượt ngưỡng trên, `Pre_Semester_GPA` có 0.67% và `Post_Semester_GPA` có 0.68%. Đây là các giá trị hợp lệ trong miền của biến, nên nhóm giữ lại và không xóa tự động.

**Loại cột đầu vào:** Nhóm không dùng bốn cột sau làm dữ liệu đầu vào của mô hình.

| Cột | Lý do |
|---|---|
| `Student_ID` | Chỉ là định danh |
| `GPA_Change` | Bằng `Post_Semester_GPA` trừ `Pre_Semester_GPA`, tức suy ra trực tiếp từ target |
| `Skill_Retention_Score` | Đo sau học kỳ, không có sẵn lúc dự đoán |
| `Burnout_Risk_Level` | Đo sau học kỳ, không có sẵn lúc dự đoán |

EDA còn ghi nhận rằng thời điểm đo của nhóm D chưa được xác minh.
Riêng `Anxiety_Level_During_Exams` có rủi ro rò rỉ cao, vì mức lo âu khi thi chưa tồn tại nếu dự đoán trước kỳ thi.
Vì lý do này, một số mô hình làm thêm bản bỏ biến `Anxiety_Level_During_Exams` hoặc bỏ cả nhóm D (ablation) để so sánh.

**Chia tập:** dữ liệu chia 70/15/15 thành 35,000 train / 7,500 validation / 7,500 test, seed 42.
Cả 6 mô hình dùng chung một split, phân tầng theo 10 khoảng phân vị của `Post_Semester_GPA` để phân phối GPA giữa ba tập tương đương nhau.
Test chỉ dùng một lần sau khi đã chốt mô hình.
EDA mô tả ban đầu dùng bản chia ngẫu nhiên theo dòng ([metadata EDA](reports/run_metadata.json)).
Nhóm dùng cùng cách chia dữ liệu theo khoảng GPA để huấn luyện sáu mô hình và thử xem việc kết hợp từng cặp biến có giúp dự đoán GPA tốt hơn ([metadata bản chia chuẩn](data/metadata.json)).

![Số mẫu mỗi tập](reports/figures/F55_sample_counts_across_splits.png)

*Hình 2.1. Số hồ sơ theo tập dữ liệu.
Trong 50,000 hồ sơ, 35,000 thuộc tập train để huấn luyện, 7,500 thuộc validation để đối chiếu cấu hình và 7,500 thuộc test để đánh giá cuối cùng.
Cột excluded cho biết không có hồ sơ nào bị loại khi chia tập.*

**Mã hóa và chuẩn hóa:** mọi bước học tham số đều fit trên train, bên trong `Pipeline`, để không rò rỉ sang validation và test:

- **Biến định danh:** One-Hot Encoding, dùng mức đầu tiên làm mốc so sánh (reference category).
- **Biến số:** chuẩn hóa `StandardScaler` với các mô hình có phạt hệ số (Ridge, Polynomial, Elastic Net); chỉ centering hoặc giữ đơn vị gốc với các mô hình OLS để dễ đọc hệ số.
- **Biến thứ bậc** (`Year_of_Study`, `Perceived_AI_Dependency`, `Anxiety_Level_During_Exams`): mã hóa one-hot, trừ Simple M05 (giữ như số) và `Perceived_AI_Dependency`, `Anxiety_Level_During_Exams` của Piecewise (dùng như điểm số, mục 3.4).

### 2.4 Trực quan hóa

**Phân phối các biến số:** `Weekly_GenAI_Hours` lệch phải rõ (skewness 1.61): đa số sinh viên dùng dưới 12 giờ/tuần (Q3 = 11.73), nhưng có đuôi dài tới 40 giờ. Các biến còn lại gần đối xứng.

![Phân phối biến số](reports/figures/F06_numerical_histograms.png)

*Hình 2.2. Phân phối năm biến số trên 35,000 dòng train của EDA.
Mỗi cột đếm số hồ sơ trong một khoảng giá trị.
`Weekly_GenAI_Hours` tập trung ở mức thấp và có đuôi phải dài, còn `Skill_Retention_Score` xuất hiện để mô tả dữ liệu và được loại khỏi đầu vào dự đoán GPA.*

**Phân phối target:** `Post_Semester_GPA` lệch trái (skewness -0.69), với nhiều mẫu đạt điểm tối đa 4.0.
Trên train của bản chia chuẩn, 3,369 dòng (9.63%) có GPA đúng bằng 4.0.
Mô hình hồi quy tuyến tính có thể dự đoán vượt 4.0, nên nhóm đánh giá thêm cách cắt (clip) dự đoán về miền [0, 4].

![Phân phối `Post_Semester_GPA`](reports/figures/F12_post_gpa_distribution.png)

*Hình 2.3. Phân phối `Post_Semester_GPA` trên tập train của EDA.
Trục ngang là các khoảng GPA cuối kỳ và trục dọc là số hồ sơ trong mỗi khoảng.
Cột sát 4.0 cao rõ rệt, cho thấy nhiều quan sát tập trung gần mức GPA tối đa.*

`Pre_Semester_GPA` và `Post_Semester_GPA`: hai biến có quan hệ gần tuyến tính, các điểm bám sát đường chéo.

![Pre vs `Post_Semester_GPA`](reports/figures/F16_pre_vs_post_gpa_with_identity_line.png)

*Hình 2.4. GPA đầu kỳ và cuối kỳ trên tập train của EDA.
Màu sáng hơn tương ứng với nhiều hồ sơ hơn trong mỗi ô lục giác, còn đường đứt nét đánh dấu hai GPA bằng nhau.
Dải điểm đi lên cho thấy sinh viên có GPA đầu kỳ cao thường có GPA cuối kỳ cao.*

**Tương quan với target:** `Pre_Semester_GPA` có tương quan cao nhất (Pearson 0.926, Spearman 0.916). Biến thứ hai là `Traditional_Study_Hours` (Pearson 0.134). Các biến về AI có tương quan rất nhỏ: `Weekly_GenAI_Hours` -0.019, `Tool_Diversity` 0.026, `Perceived_AI_Dependency` -0.009 (Spearman).

![Tương quan với `Post_Semester_GPA`](reports/figures/F22_feature_correlation_with_post_gpa.png)

*Hình 2.5. Tương quan Pearson của bốn biến số với `Post_Semester_GPA` trên tập train của EDA.
Thanh kéo sang phải hoặc trái lần lượt biểu thị tương quan dương hoặc âm.
`Pre_Semester_GPA` có tương quan mạnh nhất (0.926), còn tương quan của `Weekly_GenAI_Hours` gần 0 (-0.019).*

**`Weekly_GenAI_Hours` và GPA:** gần như không có liên hệ tuyến tính đơn lẻ (Spearman 0.008).

![`Weekly_GenAI_Hours` vs GPA](reports/figures/F24_ai_hours_vs_gpa_linear_and_binned_trend.png)

*Hình 2.6. Số giờ GenAI mỗi tuần và GPA cuối kỳ trên tập train của EDA.
Các chấm xanh là 5,000 hồ sơ mẫu, đường đen là đường hồi quy tuyến tính trên toàn bộ train và các chấm cam là trung bình theo nhóm phân vị giờ.
Đường đen gần như nằm ngang khi gộp tất cả hồ sơ.*

**GPA theo `Primary_Use_Case` và `Prompt_Engineering_Skill`:**

- **Theo `Primary_Use_Case`:** nhóm `Debugging/Troubleshooting` có GPA trung bình cao nhất (3.397), nhóm `Direct_Answer_Generation` thấp nhất (3.294).
- **Theo `Prompt_Engineering_Skill`:** nhóm Advanced cao hơn (3.388) so với Beginner (3.337) và Intermediate (3.333).

![GPA theo `Primary_Use_Case`](reports/figures/F27_post_gpa_by_primary_use_case.png)

*Hình 2.7. Phân phối GPA cuối kỳ theo `Primary_Use_Case` trên tập train của EDA.
Đường giữa mỗi hộp là trung vị và phần hộp chứa 50% quan sát ở giữa.
Nhóm `Debugging/Troubleshooting` có trung vị cao hơn nhóm `Direct_Answer_Generation`, nhưng các khoảng giữa của hai nhóm chồng lấn đáng kể.*

![GPA theo `Prompt_Engineering_Skill`](reports/figures/F28_post_gpa_by_prompt_skill.png)

*Hình 2.8. Phân phối GPA cuối kỳ theo `Prompt_Engineering_Skill` trên tập train của EDA.
Mỗi hộp cho thấy trung vị và khoảng chứa 50% quan sát ở giữa.
Trung vị của nhóm Advanced cao hơn nhẹ, còn phân phối của ba nhóm chồng lấn nhiều.*

**Tổ hợp `Primary_Use_Case` × `Prompt_Engineering_Skill`:** Heatmap cho thấy chênh lệch GPA giữa các mức `Prompt_Engineering_Skill` không giống nhau ở mọi `Primary_Use_Case`. Đây là gợi ý để thử các thành phần tương tác ở mục 3.

![Heatmap `Primary_Use_Case` x `Prompt_Engineering_Skill`](reports/figures/F36_use_case_and_prompt_skill_heatmap.png)

*Hình 2.9. GPA cuối kỳ trung bình theo tổ hợp `Primary_Use_Case` và `Prompt_Engineering_Skill` trên tập train của EDA.
Mỗi ô ghi GPA trung bình và số hồ sơ, màu sáng biểu thị GPA cao hơn.
Ô `Debugging/Troubleshooting` kết hợp Advanced có trung bình cao nhất (3.517, với 2,619 hồ sơ).*

**Đa cộng tuyến:** VIF lớn nhất chỉ 2.77 (`Major_Category_STEM`), condition number sau chuẩn hóa là 4.32, tức đa cộng tuyến giữa các biến gốc thấp.

![VIF](reports/figures/F41_vif_comparison.png)

*Hình 2.10. VIF của các cột đầu vào sau mã hóa trên tập train của EDA.
Hai đường đứt nét ở 5 và 10 là các ngưỡng tham khảo để xem xét đa cộng tuyến.
VIF cao nhất là 2.77 ở cột biểu diễn nhóm ngành STEM, thấp hơn cả hai ngưỡng.*

Nhóm ưu tiên thử các cặp tương tác với `Weekly_GenAI_Hours`, `Traditional_Study_Hours` và `Pre_Semester_GPA` vì đây là ba biến chính của hai câu hỏi nghiên cứu.
Mỗi biến trong ba biến này được ghép lần lượt với `Primary_Use_Case`, `Prompt_Engineering_Skill`, `Major_Category`, `Year_of_Study`, `Paid_Subscription`, `Tool_Diversity`, `Perceived_AI_Dependency` và `Anxiety_Level_During_Exams`.
Cặp `Primary_Use_Case` × `Prompt_Engineering_Skill` được thêm để khảo sát chênh lệch GPA giữa các tổ hợp nhóm, đưa tổng số lên 25 cặp.
Nhóm thử thêm lần lượt từng cặp vào mô hình hồi quy có 12 biến gốc để xem sai số dự đoán giảm bao nhiêu.
Nhóm gọi bước thử từng cặp rồi xếp hạng theo mức giảm CV RMSE (ΔRMSE) là sàng lọc tương tác.
Trước khi thêm cặp nào, CV RMSE trên train khoảng 0.1601.
Bảng dưới trình bày năm cặp đứng đầu.
[Danh sách và kết quả của cả 25 cặp](reports/tables/systematic_interaction_screening.csv).

| Cặp tương tác | CV RMSE | ΔRMSE | p-value |
|---|---:|---:|---:|
| `Weekly_GenAI_Hours` × `Primary_Use_Case` | 0.15379 | 0.00630 | < 0.001 |
| `Primary_Use_Case` × `Prompt_Engineering_Skill` | 0.15690 | 0.00320 | < 0.001 |
| `Weekly_GenAI_Hours` × `Perceived_AI_Dependency` | 0.15957 | 0.00053 | < 0.001 |
| `Traditional_Study_Hours` × `Primary_Use_Case` | 0.15985 | 0.00025 | < 0.001 |
| `Pre_Semester_GPA` × `Prompt_Engineering_Skill` | 0.16001 | 0.00008 | < 0.001 |

Chỉ hai cặp giảm RMSE rõ: `Weekly_GenAI_Hours` × `Primary_Use_Case` (0.0063) và `Primary_Use_Case` × `Prompt_Engineering_Skill` (0.0032).
Cặp thứ ba giảm khoảng 0.00053.
Các cặp từ hạng tư trở xuống giảm dưới 0.00025 hoặc làm tăng sai số.
Có 9/25 cặp đạt p < 0.001 theo kiểm định F lồng nhau trên train.
Nhóm dùng ΔRMSE để đánh giá mức cải thiện dự đoán và xét từng cặp theo giả thuyết nghiên cứu ở mục 3.


### 2.5 Các bước tiền xử lý và tạo đặc trưng

Các mô hình dùng chung 12 biến gốc.
Tùy mô hình, quy trình xử lý áp dụng các bước trong bốn nhóm E0 - E3.
E0 chuẩn bị các biến sẵn có cho mô hình, còn E1 - E3 tạo thêm cột, chẳng hạn bình phương của `Weekly_GenAI_Hours` sau centering.
Quy trình học các tham số xử lý trên tập train hoặc trên phần huấn luyện của từng fold.
Người dùng app chỉ cần nhập 12 biến gốc.

**Đầu vào thô dùng chung:** 12 biến thuộc nhóm A + B + C + D (mục 1).
Nhóm D là nhóm ablation: `Anxiety_Level_During_Exams` có rủi ro rò rỉ cao về thời điểm đo, nên các mô hình làm thêm bản bỏ `Anxiety_Level_During_Exams` (hoặc bỏ cả nhóm D) cho trường hợp biến này chưa có lúc dự đoán.

**Ký hiệu:**

- H = `Weekly_GenAI_Hours`, P = `Pre_Semester_GPA`, S = `Traditional_Study_Hours`.
- Hc = H - mean_train(H); Pc, Sc định nghĩa tương tự (centering bằng mean của train).
- U gồm 4 cột 0/1 của `Primary_Use_Case`, với `Copywriting/Drafting` là nhóm làm mốc so sánh.
  K gồm 2 cột 0/1 của `Prompt_Engineering_Skill`, với `Advanced` là nhóm làm mốc so sánh.

| Nhóm | Đặc trưng | Số term thêm | Cơ sở từ EDA |
|---|---|---:|---|
| **E0 - Tiền xử lý chung** | Chọn cột; One-Hot Encoding bỏ cột của nhóm làm mốc so sánh; centering biến liên tục; `StandardScaler` với mô hình có phạt hệ số. Fit trên train/CV. | 0 (12 biến gốc thành 39 term) | Ma trận thiết kế full rank 40/40, VIF lớn nhất 2.77 |
| **E1 - Polynomial** | Hc², Pc², Hc³ | 1 - 3 | Mean GPA Change theo 4 nhóm `Weekly_GenAI_Hours` tăng rồi giảm. Thêm riêng Hc² vào OLS 12 biến gốc giảm RMSE validation Raw từ 0.16021 xuống 0.15955. |
| **E2 - Interaction** | Hc × K (2), Hc × U (4), U × K (8), tổng 14 term; thêm Hc × Pc, Hc × Sc (2 term) | 14 - 16 | GPA trung bình khác nhau theo `Primary_Use_Case`, `Prompt_Engineering_Skill` và theo tổ hợp của hai biến; xu hướng theo `Weekly_GenAI_Hours` khác nhau giữa các nhóm; bảng sàng lọc ở mục 2.4 |
| **E3 - Piecewise / Spline** | Hinge max(0, H - k) với knot k = 2.39, 5.78, 11.73 giờ (phân vị 25/50/75% của train); hinge max(0, P - kP) với kP chọn bằng CV | 3 (+1) | 4 nhóm `Weekly_GenAI_Hours` cân bằng số mẫu, mean GPA Change khác nhau giữa các nhóm; H lệch phải, skewness 1.61 |

**Quy ước tạo đặc trưng:**

| Quy ước | Căn cứ |
|---|---|
| Không đưa H thô cùng Hc vào mô hình có intercept | Hc = H - hằng số, nên cột Hc là tổ hợp tuyến tính của cột H và cột 1; ma trận thiết kế mất full rank. |
| Không tạo lũy thừa trên cột dummy | Với d ∈ {0, 1} thì d² = d, cột mới trùng cột cũ. |
| Không dùng Total_Study_Hours = H + S cùng H và S; không tạo AI_Study_Ratio | Total là tổ hợp tuyến tính chính xác của H và S. Thay H, S bằng Total thì ép hai biến cùng hệ số, trái với dữ liệu: S là +0.0137 GPA/giờ, còn độ dốc của H đổi dấu theo `Primary_Use_Case` (mục 4.4). AI_Study_Ratio không được thử vì EDA không gợi ý giả thuyết cho nó. |
| Giữ cột riêng của từng biến khi thêm tương tác hoặc bậc cao | Tính phân cấp [3, §3.3.2]: thiếu cột riêng của từng biến thì hệ số tương tác phụ thuộc nhóm được chọn làm mốc so sánh. Elastic Net giữ 5 term tương tác mà bỏ cột riêng tương ứng, nên hệ số EN3 cần đọc thận trọng ở các term này. |
| Biến thứ bậc (`Year_of_Study`, `Perceived_AI_Dependency`, `Anxiety_Level_During_Exams`) mã hóa one-hot, không nhân như số | F-test (mô hình điểm số lồng trong one-hot) bác bỏ giả định các mức cách đều: `Year_of_Study` F = 81.7 (p = 1.2e-52), `Perceived_AI_Dependency` F = 4.30 (p = 3.5e-5), `Anxiety_Level_During_Exams` F = 3.43 (p = 6.0e-4). |
| Không loại biến chỉ vì tương quan biên thấp | `Weekly_GenAI_Hours` có Pearson -0.019 với target, nhưng nhóm term H × U có partial R² 0.078, lớn nhất trong các nhóm term ở bảng F-test (mục 4.3). |
| Centering biến liên tục | Centering không đổi dự đoán hay độ khớp. Nó giảm tương quan giữa Hc và Hc² (VIF cặp 7.83 → 2.33) nhưng không đổi đa cộng tuyến của cả mô hình. Lý do dùng: hệ số của cột riêng đọc được là độ dốc tại `Weekly_GenAI_Hours` trung bình của train. |
| Chọn mô hình ít term hơn khi sai số tương đương | Quy tắc 1-SE (mục 8). |

**Nhóm đặc trưng từng mô hình dùng:**

| Mô hình | E0 | E1 | E2 | E3 |
|---|---|---|---|---|
| Simple LR | Không (dùng trực tiếp một cột dữ liệu) | Không | Không | Không |
| Ridge | Có | Hc² | 14 term | Không |
| Interaction | Có (chỉ centering, không scale) | Không | 14 term (I1 - I3), 2 term (I4) | Không |
| Piecewise | Có | Không | H và các hinge × U (S4), U × K (S6) | 3 hinge `Weekly_GenAI_Hours` (S2), hinge `Pre_Semester_GPA` (S3), hinge `Tool_Diversity`, `Perceived_AI_Dependency`, `Anxiety_Level_During_Exams` (S5) |
| Polynomial | Có | Đa thức bậc 1 - 6 trên 4 biến liên tục (mục 3.5) | Không | Không |
| Elastic Net | Có | Hc² (EN2) | 14 term (EN3) | Không |

---

## 3. Thiết kế mô hình

Sáu mô hình cùng giải một bài toán (mục 1) và dùng chung split ở mục 2.3.
Chúng khác nhau ở giả thuyết về dạng hàm số: đơn biến (Simple), có phạt L2 (Ridge), có tương tác (Interaction), từng đoạn (Piecewise), đa thức (Polynomial) và chọn biến thưa (Elastic Net).
Cả sáu đều tuyến tính theo hệ số hồi quy.
Interaction và Elastic Net chọn cấu hình bằng 5-fold CV trên train và quy tắc 1-SE (mục 8).
Ridge dùng quy tắc 1-SE trên validation để chọn α và ưu tiên hệ số ổn định.
Piecewise và Polynomial ưu tiên sai số nhỏ nhất trong dãy cấu hình khảo sát.
Piecewise chọn S6 theo CV RMSE thấp nhất và đối chiếu thứ hạng trên validation.
Polynomial chọn theo MSE validation thấp nhất khi so sánh các bậc và các cách phạt.
Với Simple, Ridge, Piecewise và Polynomial, kết quả validation tham gia chọn hoặc đối chiếu cấu hình, nên test cung cấp ước lượng hiệu năng độc lập sau khi cấu hình đã chốt.
**Đánh giá trên test:** Nhóm chốt cấu hình trước, rồi mới dùng tập test để đo sai số.

**Đọc kết quả so sánh:** Kiểm định F lồng nhau dùng tập train, theo James và cộng sự [3, §3.2.2].
Xem kết quả ở mục 4.3 và định nghĩa trong bảng thuật ngữ (mục 8).
Với 35,000 mẫu, giá trị p có thể nhỏ ngay cả khi mức cải thiện rất nhỏ.
Partial R² cho biết tỉ lệ sai số bình phương còn lại trên train mà nhóm đặc trưng mới giải thích được.
ΔCV RMSE cho biết sai số dự đoán giảm bao nhiêu qua kiểm tra chéo.
Ví dụ, chênh lệch 0.0001 điểm GPA chỉ bằng 0.0025% thang [0, 4] và nhỏ hơn nhiều so với sai số chuẩn của RMSE qua 5 fold (khoảng 0.0009).
Nhóm xem hai mô hình có mức sai số gần nhau khi chênh lệch nhỏ như vậy.

Với $n$ mẫu huấn luyện, mỗi mô hình dự đoán $\hat y_i=\beta_0+x_i^\top\beta$, trong đó $x_i$ chứa các đặc trưng sau tiền xử lý.
Gọi $\mathrm{RSS}=\sum_{i=1}^{n}(y_i-\hat y_i)^2$.
Các estimator của scikit-learn [2] tối thiểu hóa các hàm mục tiêu sau và để hệ số chặn $\beta_0$ ngoài phần phạt.

$$
\begin{aligned}
\mathrm{OLS}:\quad & \mathrm{RSS},\\
\mathrm{Ridge}:\quad & \mathrm{RSS}+\alpha\lVert\beta\rVert_2^2,\\
\mathrm{Elastic\ Net}:\quad & \frac{\mathrm{RSS}}{2n}
  +\alpha\rho\lVert\beta\rVert_1
  +\frac{\alpha(1-\rho)}{2}\lVert\beta\rVert_2^2.
\end{aligned}
$$

$\alpha$ điều chỉnh cường độ phạt, còn $\rho$ là `l1_ratio` của Elastic Net.
Khi $\rho=1$, Elastic Net trở thành Lasso.
Các thư viện hỗ trợ phân tích, trực quan hóa và lưu pipeline được liệt kê ở [7].

| Mô hình | Vai trò trong đánh giá | Biến thể đã thử | Cách chọn | Mô hình chọn |
|---|---|---|---|---|
| Simple LR | RQ1: riêng `Weekly_GenAI_Hours` giải thích được bao nhiêu | M01 - M05, mỗi mô hình 1 biến; không clip và có clip [0, 4] | Validation RMSE | M03 (`Pre_Semester_GPA`) |
| Ridge | So sánh sai số với OLS trên cùng 54 term và đánh giá độ ổn định của hệ số | E0 + E1 + E2 (54 term, có `Anxiety_Level_During_Exams`), 50 giá trị α | Quy tắc 1-SE trên validation | α = 268.3 |
| Interaction | RQ2: phụ thuộc `Primary_Use_Case`, `Prompt_Engineering_Skill` | I0 - I4: thêm dần các tương tác | CV RMSE (sau clip); quy tắc 1-SE | I3 (53 term) |
| Piecewise | Phi tuyến theo `Weekly_GenAI_Hours` (RQ2) | S0 - S6 thêm dần hinge và tương tác, gồm hai cách dự đoán của S6 (Raw và Clipped) | CV RMSE thấp nhất, đối chiếu trên validation | S6 (56 term) |
| Polynomial | RQ2: phi tuyến | Bậc 1 - 6 × OLS / Ridge / Lasso; không có nhóm D và có nhóm D | Validation MSE thấp nhất | Lasso α = 0.0001, bậc 4, có nhóm D |
| Elastic Net | RQ1, RQ2: term nào có đóng góp có điều kiện | EN1 - EN3; lưới α × l1_ratio | 5-fold CV; quy tắc 1-SE | EN3, α = 0.001, l1_ratio = 1.0 (Lasso) |

### 3.1 Simple Linear Regression

**Ý tưởng:** mỗi mô hình chỉ dùng một biến gốc, làm baseline dễ giải thích cho câu hỏi "một biến riêng lẻ giải thích được bao nhiêu biến thiên của GPA".

**Cơ sở từ EDA:**

- **Quan sát:** `Pre_Semester_GPA` tương quan rất mạnh với target (Pearson 0.926, Spearman 0.916) và là biến duy nhất chắc chắn có trước học kỳ.
  Các biến về AI có tương quan biên gần 0: `Weekly_GenAI_Hours` (Pearson -0.019), `Tool_Diversity` (0.026), `Perceived_AI_Dependency` (Spearman -0.009).
- **Kết quả:** Trên validation của bản chia chuẩn, Simple M03 đạt RMSE Raw 0.18687, so với 0.49743 khi luôn đoán bằng mean train và 0.27717 khi dùng `Pre_Semester_GPA` làm dự đoán.
  Vì vậy mô hình một biến là baseline hợp lý.

**Đặc trưng:** Mỗi biến thể đọc đúng một cột trong bộ dữ liệu và dùng trực tiếp giá trị đó.
Ví dụ, M01 nhận số giờ mỗi tuần và M03 nhận điểm GPA đầu kỳ trên thang 0 - 4.
Năm biến thể lần lượt dùng `Weekly_GenAI_Hours` (M01), `Traditional_Study_Hours` (M02), `Pre_Semester_GPA` (M03), `Tool_Diversity` (M04) và `Perceived_AI_Dependency` (M05).

**Biến thể và cách chọn:** mỗi mô hình có bản không clip và bản cắt dự đoán về [0, 4]; clip chỉ áp dụng sau khi dự đoán nên hai bản cùng hệ số.
Fit OLS trên train, đánh giá bằng 5-fold CV và validation, chọn RMSE validation thấp nhất.

**Mô hình chọn:** M03 (`Pre_Semester_GPA`) ở cả hai bản.

### 3.2 Ridge Regression

**Ý tưởng:** thêm phạt L2 vào OLS đa biến để co hệ số, kiểm tra xem hệ số của các term tương quan và các mức hiếm có ổn định hơn mà RMSE không kém OLS quá 1 SE hay không.
Có 5 mức có dưới 1,000 mẫu, ít nhất là `Perceived_AI_Dependency` = 10 với 138 mẫu.

**Cơ sở từ EDA:**

- **Quan sát:** 12 biến gốc có VIF lớn nhất 2.77.
  Ma trận 54 term (thêm Hc² và 14 tương tác) có VIF lớn nhất 9.57 và 7 term có VIF trên 5.
- **Giả thuyết và phép thử:** phạt L2 giảm độ dao động của hệ số.
  So sánh Ridge với OLS trên cùng 54 term; bootstrap 200 lần trên train để đo SD của hệ số.
- **Kết quả:** giả thuyết đúng một nửa.
  SD giảm ở 53/54 hệ số (8 term U × K giảm 42 - 48%, `Perceived_AI_Dependency` = 10 giảm 71%), nhưng RMSE validation kém OLS 0.00101 (SE ghép cặp 0.00015).
  Nhóm dùng Ridge để diễn giải hệ số (mục 4.4) và trong app vì hệ số ổn định hơn.

**Đặc trưng:** Từ 12 biến gốc, gồm cả `Anxiety_Level_During_Exams`, Ridge có 39 cột của từng biến sau mã hóa và tiền xử lý.
Nhóm thêm Hc² và 14 cột tương tác (Hc × U, Hc × K, U × K), nâng tổng số lên 54.
Ridge dùng `StandardScaler` cho các cột có giá trị ngoài 0 và 1.
Các cột 0/1 giữ nguyên.
Elastic Net chuẩn hóa cả 54 cột (mục 3.6).
Mức 10 của `Perceived_AI_Dependency` chỉ xuất hiện ở 138 trong 35,000 mẫu, nên cột 0/1 này ít thay đổi và có độ lệch chuẩn khoảng 0.063.
Ở cùng α, Ridge kéo hệ số của cột hiếm về gần 0 mạnh hơn so với khi chuẩn hóa cùng cột.
Cụ thể, với cùng mức thay đổi GPA dự đoán trên một độ lệch chuẩn của cột, phần phạt L2 lớn hơn $1/\sigma^2$ lần, với $\sigma$ là độ lệch chuẩn của cột.
Điều này góp phần giải thích vì sao độ lệch chuẩn của hệ số qua 200 lần bootstrap giảm 71% ở mức 10.
Cả Ridge và EN3 dùng cùng 54 cột, không thêm Pc².

**Biến thể và cách chọn:** quét 50 giá trị α theo thang log từ 0.01 đến 100,000, ước lượng SE của RMSE bằng 500 lần bootstrap trên validation.
Chọn α lớn nhất có RMSE không vượt RMSE nhỏ nhất cộng 1 SE.

**Mô hình chọn:** α = 268.3, fit trên train, có clip 4.0; đây cũng là mô hình dùng trong app.

### 3.3 Interaction Linear Regression

**Ý tưởng:** cùng `Weekly_GenAI_Hours` nhưng GPA dự đoán có thể khác nhau tùy mục đích sử dụng và kỹ năng prompt.
Thành phần tương tác cho phép độ dốc theo `Weekly_GenAI_Hours` thay đổi giữa các nhóm.

**Cơ sở từ EDA:**

- **Quan sát:** GPA trung bình chênh tới 0.103 giữa các `Primary_Use_Case` và 0.055 giữa các mức `Prompt_Engineering_Skill`.
  Ở hình dưới, độ dốc theo `Weekly_GenAI_Hours` của nhóm Advanced dương, nhóm Beginner gần phẳng (trung bình chưa điều chỉnh theo biến khác).
  Bảng sàng lọc ở mục 2.4 cho thấy H × U và U × K giảm CV RMSE rõ nhất.
- **Giả thuyết:** độ dốc `Weekly_GenAI_Hours` khác nhau theo `Prompt_Engineering_Skill` (H × K); khác nhau theo `Primary_Use_Case` (H × U); chênh lệch giữa các `Primary_Use_Case` phụ thuộc `Prompt_Engineering_Skill` (U × K).
- **Phép thử:** thêm lần lượt I0 → I4, so sánh CV ghép cặp trên cùng fold, chọn theo 1-SE; F-test lồng nhau cho từng bước.
- **Kết quả:** H × K giảm CV RMSE khoảng 0.00001 và có partial R² 0.0005, cho thấy mức cải thiện dự đoán rất nhỏ.
  Nhóm giữ hai term H × K trong bộ đặc trưng ứng viên chung để trả lời trực tiếp RQ2 và ước lượng độ dốc theo `Weekly_GenAI_Hours` cho từng ô trong bảng 5 × 3 ở mục 4.4.
  H × `Perceived_AI_Dependency` thêm chín term, giảm CV RMSE 0.00053 khi xét riêng và nằm ngoài giả thuyết về độ dốc theo `Primary_Use_Case` và `Prompt_Engineering_Skill`, nên nhóm dừng ở bước sàng lọc.
  Chuỗi I0 - I4 đánh giá việc thêm H × K vào I0.
  Đóng góp của H × K khi đã có các tương tác còn lại chưa được kiểm tra bằng một cấu hình I3 bỏ riêng cặp này.
  H × U và U × K được giữ: CV giảm 0.0064 và 0.0032, cải thiện ở 5/5 fold, partial R² 0.078 và 0.042 (chi tiết ở mục 4.3).
  Khi đã có H × U, độ dốc giữa các mức `Prompt_Engineering_Skill` trong cùng `Primary_Use_Case` chỉ chênh tối đa 0.0008 GPA/giờ (mục 4.4).

**Đặc trưng:** đủ 12 biến, one-hot, chỉ centering biến liên tục (không chia độ lệch chuẩn) để hệ số đọc theo GPA mỗi giờ.
I1 - I3 thêm dần 14 term (Hc × K, Hc × U, U × K), I4 thêm Hc × Pc và Hc × Sc.
Không dùng Hc² hay hinge, để tách riêng đóng góp của tương tác.

![GPA theo `Weekly_GenAI_Hours` ở từng mức `Prompt_Engineering_Skill`](reports/figures/F33_ai_hours_vs_gpa_by_prompt_skill.png)

*Hình 3.1. GPA cuối kỳ theo số giờ GenAI trong từng mức `Prompt_Engineering_Skill` trên tập train của EDA.
Trong mỗi mức kỹ năng, các điểm biểu thị số giờ và GPA trung bình của từng nhóm phân vị riêng.
Ba đường mô tả xu hướng quan sát được trước khi kiểm soát các biến khác.*

**Biến thể và cách chọn:**

| Cấu hình | Thêm | Số term |
|---|---|---:|
| I0 | Các cột riêng của từng biến | 39 |
| I1 | H × K | 41 |
| I2 | + H × U | 45 |
| **I3** | + U × K | **53** |
| I4 | + H × P, H × S | 55 |

Dùng 5-fold CV trên train với dự đoán clip về [0, 4], chọn theo quy tắc 1-SE (SE ≈ 0.0009).
I4 có CV RMSE thấp nhất (0.147461); I3 (0.147486) nằm trong ngưỡng 1-SE và ít hơn 2 term.
I3 so với I4 có paired t-test p = 0.18 và BIC thấp hơn (-133536 so với -133533).
Hai bản ablation: I3 bỏ `Anxiety_Level_During_Exams`, I3 bỏ cả nhóm D.

**Mô hình chọn:** I3 (53 term).

![CV RMSE I0 - I4](outputs/interaction/runs/20261124_220945_a68cb6d/figures/05_cv_rmse.png)

*Hình 3.2. RMSE của I0 đến I4 qua 5 fold trên tập train, với dự đoán được cắt về [0, 4].
Chiều cao cột là RMSE trung bình, còn vạch đen biểu thị một độ lệch chuẩn mỗi phía.
Sai số giảm rõ từ I1 đến I3, sau đó gần như giữ nguyên ở I4.*

### 3.4 Piecewise Linear Regression

**Ý tưởng:** `Weekly_GenAI_Hours` lệch phải và điểm GPA tập trung nhiều ở mức tối đa 4.0, nên một đường thẳng duy nhất có thể không đủ.
Mô hình dùng hinge max(0, x - k) để độ dốc đổi sau mỗi knot k, trong khi đường vẫn liên tục và mô hình vẫn tuyến tính theo hệ số.

**Cơ sở từ EDA:**

- **Quan sát:** mean GPA Change theo 4 nhóm `Weekly_GenAI_Hours` là 0.187, 0.205, 0.229, 0.189.
  `Weekly_GenAI_Hours` lệch phải (skewness 1.61); 9.63% train có `Post_Semester_GPA` = 4.0.
- **Giả thuyết:** độ dốc theo `Weekly_GenAI_Hours` đổi tại một số ngưỡng; độ dốc theo `Pre_Semester_GPA` đổi ở vùng GPA cao.
- **Phép thử:** S0 → S6 trên cùng 5 fold, so sánh ghép cặp.
  Knot `Weekly_GenAI_Hours` đặt ở phân vị 25/50/75% của train (2.39, 5.78, 11.73 giờ) để mỗi đoạn có khoảng 8,750 mẫu; mô hình không ước lượng vị trí knot.
  Knot `Pre_Semester_GPA` chọn bằng CV trong phân vị 50/75/90%.
- **Kết quả:** phần cải thiện lớn nhất đến từ tương tác (`Weekly_GenAI_Hours` × `Primary_Use_Case` giảm CV RMSE 0.0075, U × K giảm 0.0034).
  Hinge `Weekly_GenAI_Hours` chỉ giảm 0.0012 và 0.0002, nhưng ổn định ở 5/5 fold (chi tiết ở mục 4.3).

**Đặc trưng:** đủ 12 biến, giữ đơn vị gốc, không scale.
Ngành, `Primary_Use_Case`, `Prompt_Engineering_Skill`, `Year_of_Study` và `Institutional_Policy` mã hóa one-hot.
`Perceived_AI_Dependency` và `Anxiety_Level_During_Exams` dùng như điểm số (một hệ số mỗi biến, S5 thêm hinge cho hai biến này); đây là ngoại lệ so với quy ước one-hot ở mục 1 và 2.5.

![Mean GPA Change theo 4 nhóm `Weekly_GenAI_Hours`](reports/figures/F32_gpa_change_by_ai_usage_hours.png)

*Hình 3.3. Mức thay đổi GPA từ đầu đến cuối kỳ theo bốn nhóm giờ GenAI trên tập train của EDA.
Mỗi điểm là mức thay đổi trung bình và vạch đứng là khoảng tin cậy 95%.
Nhóm thứ ba, dùng khoảng 5.8 đến 11.7 giờ mỗi tuần, tăng trung bình nhiều nhất (0.229 điểm GPA).*

**Biến thể và cách chọn:** mỗi bước xây trên bước trước.

| Cấu hình | Thêm | Số term |
|---|---|---:|
| S0 | OLS baseline | 23 |
| S1 | 1 hinge `Weekly_GenAI_Hours` tại median | 24 |
| S2 | 3 hinge `Weekly_GenAI_Hours` tại phân vị 25/50/75% (2.39 / 5.78 / 11.73 giờ) | 26 |
| S3 | + 1 hinge `Pre_Semester_GPA`, knot chọn bằng CV (phân vị 75% = 3.52) | 27 |
| S4 | + `Weekly_GenAI_Hours` và các hinge × `Primary_Use_Case` | 43 |
| S5 | + hinge cho `Tool_Diversity`, `Perceived_AI_Dependency`, `Anxiety_Level_During_Exams` | 48 |
| **S6** | + `Primary_Use_Case` × `Prompt_Engineering_Skill` | **56** |
| S6 có clip | S6, clip dự đoán về [0, 4] (không fit lại) | 56 |

Dùng 5-fold CV trên train, cùng fold cho mọi cấu hình, rồi đối chiếu với validation.
S6 có CV và validation RMSE thấp nhất trong S0 - S6.
S6 có clip dùng đúng mô hình S6, chỉ clip sau khi dự đoán, để tách tác động của clip khỏi tác động của đặc trưng.

**Mô hình chọn:** S6 (56 term), fit trên train, không clip; đây cũng là mô hình dùng trong app.

### 3.5 Polynomial Regression

**Ý tưởng:** bắt quan hệ phi tuyến bằng mở rộng đa thức, đồng thời khảo sát đánh đổi bias - variance khi tăng bậc.

**Cơ sở từ EDA:**

- **Quan sát:** Pearson giữa `Weekly_GenAI_Hours` và `Post_Semester_GPA` là -0.019, nhưng mean GPA Change theo nhóm giờ tăng rồi giảm.
  Thêm riêng Hc² vào OLS 12 biến gốc giảm RMSE validation Raw từ 0.16021 xuống 0.15955 trên bản chia ở mục 2.3.
  Có 9.63% train đạt `Post_Semester_GPA` = 4.0.
- **Giả thuyết:** quan hệ với các biến liên tục có độ cong; tăng bậc giảm sai số đến khi phương sai lấn át.
- **Phép thử:** bậc 1 - 6 × OLS/Ridge/Lasso, chọn theo validation; F-test bỏ Hc² khỏi mô hình 54 term.
- **Kết quả:** giả thuyết đúng.
  Hc² có đóng góp có điều kiện nhỏ nhưng có thật (partial R² 0.011, mục 4.3).
  Validation RMSE giảm đến bậc 4 (0.15636) rồi tăng ở bậc 5 - 6.
  Bậc 4 vẫn kém I3 (RMSE validation Raw 0.15069), có thể do mô hình đa thức không có tương tác với biến phân loại.

**Đặc trưng:** `PolynomialFeatures` bậc 1 - 6 trên 4 biến liên tục (`Pre_Semester_GPA`, `Traditional_Study_Hours`, `Weekly_GenAI_Hours`, `Tool_Diversity`), gồm cả lũy thừa và tích chéo giữa chúng (ví dụ Pc × Hc, Hc² × Sc).
Quy trình là chuẩn hóa, sinh đa thức, rồi chuẩn hóa lại; không áp dụng đa thức trên dummy.
Ở bậc 4 có 69 term đa thức, cộng 34 cột dummy và `Paid_Subscription` thành 104 đặc trưng.
Vì vậy mô hình chọn chứa cả tương tác giữa các biến liên tục, không chỉ Hc² và Pc².

![Quan hệ tuyến tính và bậc 2 giữa `Weekly_GenAI_Hours` và `Post_Semester_GPA`](reports/figures/F53_linear_vs_polynomial_relationship.png)

*Hình 3.4. Đường hồi quy bậc 1 (xanh) và bậc 2 (cam) giữa số giờ GenAI và GPA cuối kỳ trên tập train của EDA.
Các chấm đen là GPA trung bình theo nhóm phân vị giờ.
Đường bậc 2 cong nhẹ và đi xuống ở mức giờ cao khi chỉ xét riêng biến số giờ GenAI.*

**Biến thể và cách chọn:** bậc 1 - 6, mỗi bậc thử OLS, Ridge và Lasso, trên hai tập biến: không có nhóm D (nhóm A + B + C, 10 biến) và có nhóm D (12 biến).
5-fold CV trên train đo RMSE trung bình; mô hình chọn là mô hình có validation MSE thấp nhất.

**Mô hình chọn:** Lasso α = 0.0001, bậc 4, có nhóm D (104 đặc trưng sau mở rộng).

![Bias-variance theo bậc](outputs/polynomial/figures/05_bias_variance_tradeoff.png)

*Hình 3.5. MSE của hồi quy đa thức theo bậc từ 1 đến 6.
Hai ô lần lượt vẽ đường train và validation của Ridge đa thức khi bỏ và khi giữ nhóm biến tâm lý.
MSE train giảm khi tăng bậc, còn MSE validation thấp nhất ở bậc 4 trong cả hai ô.*

### 3.6 Elastic Net

Mô hình chọn có l1_ratio = 1.0, nên thực chất là Lasso thuần (chỉ phạt L1), không trộn L1 và L2.

**Ý tưởng:** kết hợp phạt L1 (đưa hệ số về 0, tức tự chọn biến) và L2 (co hệ số) để kiểm tra có giảm được số term mà vẫn giữ RMSE không.
Khi thêm Hc² và các term tương tác, số cột tăng và các cột tương quan với nhau.

**Cơ sở từ EDA:**

- **Quan sát:** One-hot tạo 39 term, riêng `Perceived_AI_Dependency` và `Anxiety_Level_During_Exams` chiếm 18 (46.2%).
  `Pre_Semester_GPA` có Pearson 0.926, các biến AI có tương quan biên gần 0.
- **Giả thuyết:** một phần trong 54 term không có đóng góp có điều kiện; phạt L1 loại được chúng mà CV RMSE không tăng quá 1 SE.
- **Phép thử:** lưới α × l1_ratio, chọn cấu hình thưa nhất trong 1 SE; đếm số fold chọn mỗi term.
- **Kết quả:** giả thuyết đúng.
  Mô hình chọn giữ 35/54 hệ số và nằm trong ngưỡng 1-SE; 26 term được chọn ở cả 5 fold, 11 term không fold nào chọn (ví dụ Hc × Beginner và các mức `Anxiety_Level_During_Exams` 4, 5).
  F-test độc lập cho cùng kết luận với Tool_Diversity (p = 0.90) và `Major_Category` (p = 0.11).

**Đặc trưng:** tập ứng viên EN3 gồm E0, Hc² (EN2) và 14 term Hc × U, Hc × K, U × K, tổng 54 term.
Đủ 12 biến, centering biến liên tục, rồi chuẩn hóa toàn bộ ma trận bằng `StandardScaler` fit trong từng fold.
Các cột riêng của từng biến luôn nằm trong tập ứng viên; phạt L1 + L2 chọn từng cột đã mã hóa, không tự động loại cả nhóm biến.
Tính phân cấp được kiểm tra sau khi chọn (mục 4.3).

**Biến thể và cách chọn:**

| Cấu hình | Thêm | Số term |
|---|---|---:|
| EN1 | Các cột riêng của từng biến | 39 |
| EN2 | EN1 + Hc² | 40 |
| **EN3** | EN2 + H × U, H × K, U × K | **54** |
| EN3 bỏ `Anxiety_Level_During_Exams` | Ablation | 45 |

Lưới α ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10} × l1_ratio ∈ {0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0}, 5-fold CV trên train, chọn cấu hình thưa nhất có CV RMSE trong 1 SE của mức tốt nhất.
CV tốt nhất là α = 0.0001, l1_ratio = 1.0 (CV RMSE 0.149642, 49/54 hệ số khác 0 khi fit trên toàn bộ train).
Mô hình chọn là α = 0.001 (CV RMSE 0.149782, 35/54 hệ số khác 0), nằm trong ngưỡng 1-SE (0.15052; SE 0.00088) và thưa hơn.
Trong ngưỡng 1-SE, cấu hình có l1_ratio = 1.0 giữ 35/54 hệ số, ít hơn cấu hình có l1_ratio = 0.5 (39/54 hệ số ở cùng α = 0.001).
Cấu hình l1_ratio = 0.5 có BIC thấp nhất trong ngưỡng (-132624 so với -132588), còn kiểm định t ghép cặp cho cấu hình được chọn có p = 0.039 so với cấu hình có CV RMSE thấp nhất.
Nhóm báo cáo BIC và p để mô tả sự đánh đổi giữa độ khớp, sai số và độ thưa.
Quyết định dựa trên số hệ số khác 0 nhỏ nhất trong ngưỡng 1-SE.

**Mô hình chọn:** EN3, α = 0.001, l1_ratio = 1.0 (Lasso), 35/54 hệ số khác 0.

![Heatmap CV RMSE theo alpha và l1_ratio](outputs/elastic_net/figures/05_hyperparameter_heatmap.png)

*Hình 3.6. RMSE trung bình qua 5 fold của Elastic Net EN3 trên tập train.
Mỗi hàng là một mức phạt α, mỗi cột là một tỷ trọng phạt L1 (`l1_ratio`), và ô vàng biểu thị sai số thấp hơn ô tím.
Mức phạt nhỏ cho sai số thấp nhất trong lưới khảo sát.*

---

## 4. Đánh giá và so sánh

Với $n$ mẫu trong tập đánh giá, $y_i$ là GPA thực tế, $\hat y_i$ là GPA dự đoán và $\bar y$ là GPA trung bình của tập đang xét.

$$
\begin{aligned}
\mathrm{MAE} &= \frac{1}{n}\sum_{i=1}^{n}\lvert y_i-\hat y_i\rvert, &
\mathrm{MSE} &= \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2,\\
\mathrm{RMSE} &= \sqrt{\mathrm{MSE}}, &
R^2 &= 1-\frac{\sum_{i=1}^{n}(y_i-\hat y_i)^2}{\sum_{i=1}^{n}(y_i-\bar y)^2}.
\end{aligned}
$$

MAE và RMSE cùng đơn vị với GPA, còn MSE tính theo bình phương điểm GPA.
RMSE nhạy với sai số lớn hơn MAE.
$R^2=1$ ứng với dự đoán hoàn hảo và $R^2=0$ ứng với sai số bình phương bằng dự đoán hằng $\bar y$.

Cả sáu mô hình trong phần đánh giá này được fit riêng trên train (n = 35,000) và dùng chung validation và test.
Script đánh giá fit lại Simple M03, Interaction I3, Polynomial và Elastic Net, đồng thời nạp hai pipeline Ridge và Piecewise đã fit trên train.
Các bảng dùng dự đoán Raw (chưa cắt) để cùng điều kiện cho sáu mô hình.
Cột cuối là RMSE sau khi cắt dự đoán về [0, 4] (Clipped).
Các chỉ số được làm tròn đến năm chữ số thập phân từ kết quả đầy đủ trước khi xuất CSV.

### 4.1 So sánh trên validation (n = 7,500)

| Mô hình | MAE | MSE | RMSE | R² | RMSE Clipped |
|---|---:|---:|---:|---:|---:|
| **Piecewise S6** | **0.11629** | **0.02134** | **0.14607** | **0.91378** | **0.14487** |
| Elastic Net EN3 | 0.11947 | 0.02252 | 0.15008 | 0.90897 | 0.14725 |
| Ridge, α = 268.3 | 0.11979 | 0.02263 | 0.15043 | 0.90855 | 0.14788 |
| Interaction I3 | 0.11992 | 0.02271 | 0.15069 | 0.90823 | 0.14758 |
| Polynomial (Lasso α = 0.0001, bậc 4) | 0.12206 | 0.02445 | 0.15636 | 0.90119 | 0.15603 |
| Simple M03 | 0.14473 | 0.03492 | 0.18687 | 0.85887 | 0.18576 |

### 4.2 Kết quả trên test (n = 7,500)

| Mô hình | MAE | MSE | RMSE | R² | RMSE Clipped |
|---|---:|---:|---:|---:|---:|
| **Piecewise S6** | **0.11548** | **0.02102** | **0.14497** | **0.91505** | **0.14362** |
| Elastic Net EN3 | 0.11886 | 0.02226 | 0.14919 | 0.91003 | 0.14602 |
| Ridge, α = 268.3 | 0.11915 | 0.02234 | 0.14946 | 0.90970 | 0.14659 |
| Interaction I3 | 0.11954 | 0.02253 | 0.15011 | 0.90892 | 0.14669 |
| Polynomial (Lasso α = 0.0001, bậc 4) | 0.12146 | 0.02416 | 0.15545 | 0.90232 | 0.15508 |
| Simple M03 | 0.14438 | 0.03426 | 0.18509 | 0.86152 | 0.18393 |

Trên test, số dự đoán Raw vượt 4.0 là 302 (4.03%) với Piecewise S6, 447 (5.96%) với Elastic Net EN3, 429 (5.72%) với Ridge, 457 (6.09%) với Interaction I3, 240 (3.20%) với Polynomial và 357 (4.76%) với Simple M03.

**Nhận xét chung:**

- Cả 6 mô hình đều vượt xa mean baseline: RMSE Raw trên test giảm từ 0.49737 xuống còn 0.145 - 0.185.
- Thứ hạng Raw giống nhau trên validation và test: Piecewise S6, Elastic Net EN3, Ridge, Interaction I3, Polynomial, Simple M03.
- Piecewise S6 tốt nhất, hơn mô hình thứ hai khoảng 0.004 RMSE ở cả hai tập.
  Elastic Net, Ridge và Interaction I3 chênh nhau dưới 0.001 RMSE (validation 0.15008, 0.15043, 0.15069; test 0.14919, 0.14946, 0.15011), cùng cỡ SE của CV, nên coi là gần ngang nhau.
- Clip giảm RMSE validation từ 0.0003 (Polynomial) đến 0.0031 (Interaction I3).
  Sau clip, thứ tự giữa Elastic Net, Interaction I3 và Ridge đổi chỗ nhưng chênh lệch vẫn dưới 0.001, và Piecewise vẫn đứng đầu.
- RMSE test của mọi cấu hình đã chốt thấp hơn RMSE validation một chút trên bản chia này.
- Bốn mô hình đứng đầu đều có tương tác giữa `Primary_Use_Case` và `Prompt_Engineering_Skill`.

### 4.3 So sánh trong từng mô hình

**Simple LR (validation, không clip):**

| Mô hình | Biến | RMSE | R² |
|---|---|---:|---:|
| M01 | `Weekly_GenAI_Hours` | 0.49724 | 0.0008 |
| M02 | `Traditional_Study_Hours` | 0.49224 | 0.0208 |
| **M03** | **`Pre_Semester_GPA`** | **0.18687** | **0.8589** |
| M04 | `Tool_Diversity` | 0.49722 | 0.0009 |
| M05 | `Perceived_AI_Dependency` | 0.49740 | 0.0001 |

Chỉ M03 giải thích được phần lớn biến thiên.
Bốn mô hình còn lại gần như ngang mean baseline.
Clip chỉ thay đổi M03, vì đây là mô hình duy nhất có dự đoán vượt 4.0 (364 dòng validation, 4.85%).
Clip giảm RMSE validation của M03 từ 0.18687 xuống 0.18576, và RMSE test giảm khoảng 0.62%.

**Ridge (54 term, có clip 4.0):**

| Mô hình | α | Val RMSE | Val R² | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| OLS trên cùng 54 term | - | **0.14687** | **0.91283** | **0.14553** | **0.91439** |
| **Ridge** | 268.3 | 0.14788 | 0.91162 | 0.14659 | 0.91314 |

- **Chọn α:** khi α đi từ 0.01 đến 10, RMSE validation gần như không đổi (0.14687 - 0.14690) và bằng OLS; từ α = 1000 RMSE tăng rõ (0.15089).
  Quy tắc 1-SE (SE = 0.00119, ngưỡng 0.14805) chọn α = 268.3.
- Ridge không thắng OLS trên cùng tập đặc trưng: kém OLS 0.00101 trên validation (SE ghép cặp 0.00015) và 0.00106 trên test.
  Cải thiện đến từ đặc trưng chứ không phải từ phạt L2: OLS với 39 cột của từng biến sau mã hóa có RMSE validation 0.15773, thêm Hc² và 14 term tương tác giảm xuống 0.14687.
  Clip ở 4.0 có tác dụng lớn hơn việc chọn Ridge hay OLS: giảm RMSE validation của Ridge từ 0.15043 xuống 0.14788.
- **Hệ số ổn định hơn:** qua 200 lần bootstrap train, Ridge giảm SD ở 53/54 hệ số; 8 term U × K giảm 42 - 48%, `Perceived_AI_Dependency` = 10 giảm 71%.
  Ma trận 54 term vẫn full rank, VIF lớn nhất 9.57.

![Ridge: dự đoán vs thực tế trên test](outputs/ridge/figures/ridge_9_5_pred_vs_actual.png)

*Hình 4.1. GPA thực tế và GPA dự đoán của Ridge (α = 268.3) trên tập test.
Đường đỏ biểu thị dự đoán đúng, điểm nằm trên đường là trường hợp mô hình dự đoán thấp hơn thực tế.
Đường xám đánh dấu mức 4.0, cũng là giới hạn trên của dự đoán sau khi cắt.*

**Interaction (có clip):**

| Cấu hình | CV RMSE | Val RMSE | Val R² |
|---|---:|---:|---:|
| I0 | 0.15768 | 0.15773 | 0.89945 |
| I1 | 0.15767 | 0.15777 | 0.89941 |
| I2 | 0.15115 | 0.15091 | 0.90796 |
| **I3** | **0.14749** | **0.14758** | **0.91198** |
| I4 | 0.14746 | 0.14750 | 0.91208 |
| I3 bỏ `Anxiety_Level_During_Exams` | 0.14756 | 0.14773 | 0.91180 |
| I3 bỏ nhóm D | 0.14783 | 0.14802 | 0.91145 |

- Bước H × K (I1) gần như không thay đổi kết quả.
- Bước H × U (I2) và U × K (I3) giảm rõ RMSE.
- I4 chỉ tốt hơn I3 0.00008 RMSE trên validation.
- Bỏ `Anxiety_Level_During_Exams` làm RMSE validation tăng 0.00015; bỏ cả nhóm D làm tăng 0.00044.

**Piecewise:**

| Cấu hình | CV RMSE | Val RMSE |
|---|---:|---:|
| S0 | 0.16032 | 0.16058 |
| S1 | 0.15910 | 0.15922 |
| S2 | 0.15891 | 0.15908 |
| S3 | 0.15681 | 0.15681 |
| S4 | 0.14934 | 0.14911 |
| S5 | 0.14928 | 0.14894 |
| **S6** | **0.14589** | **0.14607** |
| S6 có clip | 0.14474 | 0.14487 |

- Hai bước giảm RMSE nhiều nhất là S3 → S4 (thêm tương tác `Weekly_GenAI_Hours` × `Primary_Use_Case`, giảm 0.0075 CV RMSE) và S5 → S6 (thêm `Primary_Use_Case` × `Prompt_Engineering_Skill`, giảm 0.0034). S6 tốt hơn S5 ở cả 5 fold.
- Các hinge của `Weekly_GenAI_Hours` (S1, S2) và của các điểm số (S5) chỉ cải thiện rất nhỏ.
- **Knot `Pre_Semester_GPA`:** phân vị 75% (3.52) có CV RMSE 0.15681, tốt hơn phân vị 50% (0.15765) và 90% (0.15689) nhưng chênh với 90% rất nhỏ.
- **Clip:** clip về [0, 4] giảm thêm khoảng 0.0012 RMSE trên cả CV và validation, không đổi hệ số.

**Polynomial (có nhóm D, validation RMSE):**

| Bậc | OLS | Ridge | Lasso |
|---:|---:|---:|---:|
| 1 | 0.16021 | 0.16020 | 0.16027 |
| 2 | 0.15826 | 0.15823 | 0.15823 |
| 3 | 0.15696 | 0.15695 | 0.15690 |
| **4** | 0.15643 | 0.15643 | **0.15636** |
| 5 | 0.15663 | 0.15663 | 0.15651 |
| 6 | 0.15705 | 0.15705 | 0.15671 |

- Validation RMSE giảm đến bậc 4 rồi tăng lại ở bậc 5 - 6, trong khi train MSE vẫn tiếp tục giảm.
- Ba cách fit (OLS, Ridge, Lasso) chênh nhau rất ít ở mọi bậc.
- Có nhóm D chỉ tốt hơn không có nhóm D rất ít: MSE 0.02445 so với 0.02446 ở bậc 4.

**Elastic Net (validation):**

| Mô hình | Số term | Hệ số khác 0 | Val RMSE | Val R² |
|---|---:|---:|---:|---:|
| OLS I0 (không clip) | 39 | 39 | 0.16021 | 0.89627 |
| OLS I3 (không clip) | 53 | 53 | 0.15069 | 0.90823 |
| EN1 | 39 | 26 | 0.16037 | 0.89607 |
| EN2 | 40 | 23 | 0.15959 | 0.89707 |
| **EN3** | 54 | 35 | **0.15008** | **0.90897** |
| EN3 bỏ `Anxiety_Level_During_Exams` | 45 | 31 | 0.15019 | 0.90884 |

- EN3 tốt hơn OLS I3 không clip 0.0006 RMSE, trong khi chỉ giữ 35 hệ số khác 0.
- Thêm Hc² (EN2) cải thiện ít; thêm các tương tác (EN3) cải thiện rõ.
- Bỏ `Anxiety_Level_During_Exams` chỉ làm RMSE tăng 0.0001.
- Có 5 term tương tác được giữ trong khi cột riêng tương ứng (Ideation, Summarizing_Reading) bị đưa về 0. Mô hình vì thế không giữ đúng tính phân cấp (hierarchy).

**Kiểm định F lồng nhau (train, n = 35,000):**

Trên tập train, nhóm dùng kiểm định F để so sánh độ khớp của hai mô hình OLS khi thêm hoặc bỏ một nhóm cột và giữ nguyên phần còn lại.
Ở các dòng “Bỏ”, mô hình OLS đầy đủ dùng cùng 54 cột đầu vào như Ridge và EN3.
Partial R² cho biết nhóm cột đó giải thích thêm bao nhiêu phần sai số bình phương còn lại của mô hình rút gọn.

| Nhóm term | df | F | p | Partial R² |
|---|---:|---:|---:|---:|
| Thêm H × K (I0 → I1) | 2 | 8.88 | 1.4e-4 | 0.0005 |
| Thêm H × U (I1 → I2) | 4 | 734.4 | < 1e-300 | 0.0775 |
| Thêm U × K (I2 → I3) | 8 | 192.8 | < 1e-300 | 0.0423 |
| Thêm H × P, H × S (I3 → I4) | 2 | 7.19 | 7.5e-4 | 0.0004 |
| Bỏ Hc² khỏi 54 term | 1 | 392.1 | 8.7e-87 | 0.0111 |
| Bỏ `Institutional_Policy` | 2 | 50.0 | 2.0e-22 | 0.0029 |
| Bỏ nhóm D (18 dummy) | 18 | 4.90 | 3.1e-11 | 0.0025 |
| Bỏ `Anxiety_Level_During_Exams` (9 dummy) | 9 | 5.52 | 1.2e-7 | 0.0014 |
| Bỏ `Paid_Subscription` | 1 | 39.3 | 3.7e-10 | 0.0011 |
| Bỏ `Perceived_AI_Dependency` (9 dummy) | 9 | 3.94 | 5.0e-5 | 0.0010 |
| Bỏ `Major_Category` | 4 | 1.89 | 0.11 | 0.0002 |
| Bỏ `Tool_Diversity` | 1 | 0.01 | 0.90 | 0.0000 |

| Biến (điểm số so với one-hot) | df | F | p |
|---|---:|---:|---:|
| Year_of_Study | 3 | 81.7 | 1.2e-52 |
| Perceived_AI_Dependency | 8 | 4.30 | 3.5e-5 |
| Anxiety_Level_During_Exams | 8 | 3.43 | 6.0e-4 |

### 4.4 Diễn giải hệ số

Bảng dưới minh họa GPA dự đoán chênh bao nhiêu khi thay đổi từng biến trong các điều kiện ghi ở mỗi dòng.
Hệ số là chênh lệch GPA dự đoán khi giữ các biến khác cố định.
Với biến one-hot, hệ số so với nhóm làm mốc so sánh.
Hệ số ghi "Ridge" là của mô hình Ridge ở mục 3.2 (α = 268.3); biến liên tục được đổi về đơn vị gốc bằng SD mà pipeline dùng để chuẩn hóa.
Vì Ridge có term tương tác, hệ số của `Primary_Use_Case` và `Prompt_Engineering_Skill` là chênh lệch tại `Weekly_GenAI_Hours` trung bình của train, ở nhóm làm mốc so sánh của biến còn lại (`Advanced` với `Prompt_Engineering_Skill` hoặc `Copywriting/Drafting` với `Primary_Use_Case`).

| Biến | Hệ số và cách đọc | Mô hình |
|---|---|---|
| `Pre_Semester_GPA` | +0.960 (Simple M03), +0.955 (Ridge), +0.962 (I3) GPA mỗi 1 điểm `Pre_Semester_GPA` | Simple, Ridge, I3 |
| `Traditional_Study_Hours` | +0.0134 (Simple M02), +0.0136 (Ridge), +0.0137 (I3) GPA mỗi giờ | Simple, Ridge, I3 |
| `Weekly_GenAI_Hours` | -0.0013 GPA mỗi giờ (Simple M01). Ở Ridge và I3, độ dốc phụ thuộc `Primary_Use_Case` (bảng dưới); Ridge có thêm Hc² = -0.00018 GPA/giờ², nên đường dự đoán cong xuống ở mức giờ cao | Simple, Ridge, I3 |
| `Primary_Use_Case`: `Debugging/Troubleshooting` | +0.112 so với `Copywriting/Drafting` ở Prompt Advanced, nhưng chỉ +0.009 (Beginner) và +0.011 (Intermediate), vì term `Debugging/Troubleshooting` × Beginner = -0.103 và `Debugging/Troubleshooting` × Intermediate = -0.101 (Ridge) | Ridge |

Hệ số dương của `Perceived_AI_Dependency` = 10 là chênh lệch có điều kiện so với mức 1 khi đã kiểm soát `Weekly_GenAI_Hours`, `Primary_Use_Case` (gồm `Direct_Answer_Generation`) và các tương tác trong mô hình.
Với 138 mẫu ở mức 10, hệ số nhạy với mẫu huấn luyện và mức phạt.
Hệ số giảm từ +0.037 khi α = 0.01 (gần OLS) xuống +0.010 ở Ridge được chọn.

Với từng tổ hợp `Primary_Use_Case` × `Prompt_Engineering_Skill`, bảng dưới cho biết GPA mà I3 dự đoán thay đổi bao nhiêu khi tăng số giờ GenAI thêm một giờ mỗi tuần.

| `Primary_Use_Case` | Advanced | Intermediate | Beginner |
|---|---:|---:|---:|
| `Copywriting/Drafting` | +0.0031 | +0.0023 | +0.0028 |
| `Debugging/Troubleshooting` | +0.0029 | +0.0021 | +0.0026 |
| **`Direct_Answer_Generation`** | **-0.0128** | **-0.0136** | **-0.0131** |
| Ideation | +0.0037 | +0.0029 | +0.0033 |
| `Summarizing_Reading` | +0.0034 | +0.0026 | +0.0031 |

Ở nhóm `Direct_Answer_Generation`, mỗi `Weekly_GenAI_Hours` thêm đi kèm GPA dự đoán giảm khoảng 0.013.
Các nhóm còn lại có độ dốc dương nhưng rất nhỏ.
Ridge cho cùng hình mẫu: tại `Weekly_GenAI_Hours` trung bình, ở Prompt Advanced, độ dốc là +0.0045 (`Copywriting/Drafting`), +0.0052 (`Debugging/Troubleshooting`), -0.0107 (`Direct_Answer_Generation`), +0.0056 (Ideation) và +0.0053 (`Summarizing_Reading`) GPA mỗi giờ.
Điều này giải thích vì sao tương quan đơn của `Weekly_GenAI_Hours` với GPA gần 0: hai chiều ngược nhau triệt tiêu khi gộp chung.

![Độ dốc theo `Weekly_GenAI_Hours` (I3)](outputs/interaction/runs/20261124_220945_a68cb6d/figures/09_conditional_slopes.png)

*Hình 4.2. Thay đổi GPA dự đoán của I3 khi tăng một giờ GenAI mỗi tuần và giữ các đầu vào khác cố định.
Mỗi ô ứng với một tổ hợp `Primary_Use_Case` và `Prompt_Engineering_Skill`, tính bằng điểm GPA trên mỗi giờ.
Hàng `Direct_Answer_Generation` có độ dốc âm khoảng -0.013 ở cả ba mức kỹ năng.*

### 4.5 Kiểm tra phần dư của mô hình Ridge

Phần dư được tính bằng GPA thực tế trừ GPA dự đoán ($e_i=y_i-\hat y_i$).
Phần dư dương cho biết mô hình dự đoán thấp hơn thực tế.
Nhóm kiểm tra phần dư của Ridge (mô hình dùng để diễn giải ở mục 4.4, có clip) trên validation, không dùng test.
RMSE tính lại đúng 0.14788.

![Phần dư của Ridge trên validation](reports/figures/F60_ridge_residual_diagnostics.png)

*Hình 4.3. Hai biểu đồ phần dư của Ridge trên validation sau khi cắt dự đoán về [0, 4].
Hình trái vẽ GPA thực tế trừ GPA dự đoán, với đường ngang đánh dấu phần dư bằng 0.
Hình phải so sánh các phân vị phần dư với phân vị chuẩn, cho thấy các điểm phần lớn bám sát đường tham chiếu.*

- **Phân phối phần dư:** trung bình +0.005, SD 0.148, skewness -0.06, excess kurtosis 0.14.
  Q-Q plot bám sát đường chuẩn; 95.5% phần dư nằm trong ±0.3 điểm GPA.
- **Không lệch có hệ thống theo nhóm:** độ lệch trung bình theo `Primary_Use_Case` nằm trong ±0.014, theo `Prompt_Engineering_Skill` trong ±0.010, theo phần tư `Weekly_GenAI_Hours` trong ±0.020.
- **Phương sai gần không đổi:** ở vùng dự đoán dưới 3.8 (chưa chạm trần), RMSE từng khoảng chỉ dao động từ 0.155 đến 0.162.
  Hồi quy bình phương phần dư theo giá trị dự đoán có R² = 0.005.
- **Sai số ở nhóm đạt GPA tối đa:** 713 sinh viên validation (9.5%) có GPA đúng bằng 4.0 và bị dự đoán thấp hơn trung bình 0.068.
  Phần dư dương bị chặn bởi đường "4 - dự đoán" (đường chéo ở góc phải hình trái), nên ở vùng dự đoán 3.5 - 3.8 phần dư lệch dương (+0.027).
  Dự đoán tuyến tính có thể vượt mức tối đa 4.0.
  Clip đưa các giá trị đó về 4.0.

| Nhóm | n | Phần dư trung bình | RMSE |
|---|---:|---:|---:|
| `Copywriting/Drafting` | 1,761 | +0.0045 | 0.1411 |
| `Debugging/Troubleshooting` | 1,869 | +0.0142 | 0.1484 |
| **`Direct_Answer_Generation`** | 942 | +0.0058 | **0.1651** |
| Ideation | 1,640 | +0.0013 | 0.1488 |
| `Summarizing_Reading` | 1,288 | -0.0035 | 0.1416 |
| GPA thực tế < 4.0 | 6,787 | -0.0016 | 0.1510 |
| GPA thực tế = 4.0 | 713 | +0.0682 | 0.1140 |

`Direct_Answer_Generation` là nhóm có sai số lớn nhất (0.165 so với 0.141 - 0.149 ở bốn nhóm còn lại), và cũng là nhóm có độ dốc `Weekly_GenAI_Hours` âm ở mục 4.4.
Báo cáo chưa tìm nguyên nhân, nên hệ số của nhóm này đáng tin kém hơn các nhóm còn lại.
Phần dư chỉ kiểm tra giả định tuyến tính và phương sai của mô hình.
Nó không chứng minh hiệu ứng có thật ngoài bộ dữ liệu synthetic này.

---

## 5. Kết luận

**RQ1: các đặc trưng GenAI chỉ đóng góp thêm một phần nhỏ so với nền học tập.**
Các cấu hình dưới đây dùng dự đoán Raw trên cùng validation, với các tham số fit trên train của bản chia chuẩn.
Hai mốc OLS nhóm A và A + B giữ biến số ở đơn vị gốc và dùng one-hot bỏ cột của nhóm làm mốc so sánh cho biến phân loại.

| Cấu hình | RMSE | R² |
|---|---:|---:|
| Simple M03, chỉ `Pre_Semester_GPA` | 0.18687 | 0.85887 |
| OLS nhóm A, gồm `Pre_Semester_GPA`, `Traditional_Study_Hours`, `Year_of_Study` và `Major_Category` | 0.16623 | 0.88833 |
| OLS nhóm A + B, thêm năm biến sử dụng GenAI | 0.16087 | 0.89541 |
| OLS I0, thêm nhóm C và D để đủ 12 biến gốc | 0.16021 | 0.89627 |
| Interaction I3, thêm 14 term tương tác vào I0 | 0.15069 | 0.90823 |
| Piecewise S6, dùng hinge và tương tác | 0.14607 | 0.91378 |

So với OLS chỉ có biến học tập, thêm năm biến GenAI dưới dạng các cột riêng sau mã hóa giảm RMSE 0.00536 và tăng R² 0.00709, tính trước khi làm tròn.
Thêm `Institutional_Policy` và hai biến tâm lý giảm thêm 0.00066 RMSE.
Các tương tác trong I3 giảm thêm 0.00952 RMSE so với I0, cho thấy mô hình dự đoán tốt hơn khi cho phép mối liên hệ giữa `Weekly_GenAI_Hours` và GPA thay đổi theo nhóm.

**RQ2: quan hệ giữa `Weekly_GenAI_Hours` và GPA không tuyến tính đồng nhất; nó phụ thuộc chủ yếu vào `Primary_Use_Case` và gần như không phụ thuộc `Prompt_Engineering_Skill`.**
Phi tuyến có nhưng nhỏ: Hc² có partial R² 0.011 (mục 4.3), và hinge `Weekly_GenAI_Hours` chỉ giảm CV RMSE 0.0012 và 0.0002 (Piecewise).
Phụ thuộc `Primary_Use_Case`: `Weekly_GenAI_Hours` × `Primary_Use_Case` giảm CV RMSE 0.0063, lớn nhất trong 25 cặp ở bảng sàng lọc (mục 2.4).
Độ dốc theo `Weekly_GenAI_Hours` ở `Direct_Answer_Generation` khoảng -0.013 GPA/giờ, còn các `Primary_Use_Case` khác dương rất nhỏ (+0.002 đến +0.004 GPA/giờ; mục 4.4).
Gần như không phụ thuộc `Prompt_Engineering_Skill`: `Weekly_GenAI_Hours` × `Prompt_Engineering_Skill` chỉ giảm CV RMSE 0.000013.
`Direct_Answer_Generation` cũng là nhóm có sai số lớn nhất (RMSE 0.165, mục 4.5), nên kết luận cho nhóm này kém chắc chắn hơn.

**Theo từng mô hình:**

| Mô hình | Kết luận rút ra |
|---|---|
| Simple LR | `Weekly_GenAI_Hours` riêng lẻ có khả năng giải thích tuyến tính rất hạn chế (R² gần 0); `Pre_Semester_GPA` là biến dự đoán mạnh nhất. Clip chỉ đưa dự đoán về miền hợp lệ, hệ số không đổi, nên metric tốt hơn là nhờ phép chiếu. |
| Ridge | Với n = 35,000 và đa cộng tuyến thấp đến vừa phải (54 term, VIF lớn nhất 9.57), Ridge không cải thiện RMSE so với OLS trên cùng tập đặc trưng (kém khoảng 0.001). Clip ở 4.0 có tác dụng lớn hơn việc chọn Ridge hay OLS. Phần cải thiện lớn so với OLS chỉ có các cột riêng sau mã hóa đến từ Hc² và các term tương tác. Lợi ích của L2 là hệ số ít dao động hơn, rõ nhất ở các term `Primary_Use_Case` × `Prompt_Engineering_Skill` (SD giảm 42 - 48%) và các mức hiếm. Ridge hợp lý khi cần hệ số nhóm hiếm và hệ số tương tác ít dao động, chấp nhận chúng bị kéo về 0. |
| Interaction | I3 được chọn vì I4 chỉ cải thiện rất nhỏ so với việc thêm 2 term (parsimony). I3 cũng dễ trình bày độ dốc theo `Primary_Use_Case` và `Prompt_Engineering_Skill` hơn. |
| Piecewise | Tương tác với `Primary_Use_Case` (S4) và `Primary_Use_Case` × `Prompt_Engineering_Skill` (S6) cho cải thiện lớn nhất. Hinge cho các điểm số chỉ cải thiện nhỏ. S6 tốt nhất. Clip (S6 có clip) giảm thêm sai số mà không đổi hệ số. |
| Polynomial | Mô hình chọn là Lasso α = 0.0001, bậc 4, có nhóm D. Bậc 4 là tối ưu ở cả hai tập biến (không có và có nhóm D); bậc 5 - 6 quá khớp và tăng sai số validation. Nhóm D (tâm lý) chỉ đóng góp điều chỉnh biên; `Pre_Semester_GPA` và thói quen học tập là các biến dự đoán chính. |
| Elastic Net | Mô hình chọn giữ 35/54 hệ số mà RMSE vẫn trong 1 SE của mô hình tốt nhất, nên nhiều term không có đóng góp có điều kiện. l1_ratio = 1.0 nên thực chất là Lasso. Phạt theo từng cột dummy làm 5 term tương tác được giữ trong khi cột riêng tương ứng bị đưa về 0, vi phạm tính phân cấp. |

**Ý chung xuyên suốt các mô hình:**

- **Biến tâm lý đóng góp không đáng kể:** bỏ `Anxiety_Level_During_Exams` hoặc cả nhóm D chỉ làm RMSE thay đổi ở mức 0.0001 - 0.0004 (Interaction, Polynomial, Elastic Net).
- **Dự đoán vượt GPA tối đa:** Các mô hình dự đoán GPA trên 4.0 ở khoảng 3 - 6% số mẫu test.
  Đưa dự đoán về thang [0, 4] giúp giảm sai số và giữ nguyên hệ số của mô hình.
- **Giới hạn:** dữ liệu synthetic và thời điểm đo các biến hành vi, tâm lý chưa được xác minh.
  Vì vậy các kết quả chỉ là liên hệ dự đoán trong mô hình, không khái quát cho sinh viên thật và không suy ra quan hệ nhân quả.

---

## 6. Ứng dụng

Ứng dụng giúp sinh viên ước lượng GPA cuối học kỳ từ hồ sơ học tập và thói quen sử dụng GenAI.
Với biểu đồ what-if, sinh viên có thể thử thay đổi một đầu vào, chẳng hạn số giờ tự học mỗi tuần, để xem GPA dự đoán thay đổi thế nào khi giữ nguyên các thông tin khác.
Vì mô hình được huấn luyện trên dữ liệu nhân tạo, các dự đoán chỉ có giá trị tham khảo khi xem xét các kịch bản.

Ứng dụng hiện tại dùng React 19 và TypeScript ở frontend, Vite để chạy phát triển và build giao diện, cùng FastAPI và Uvicorn ở backend Python.
Giao diện gọi API để nạp hồ sơ mẫu, dự đoán GPA, vẽ đường what-if và lấy các chỉ số validation.
Khi chạy bằng Docker, frontend được build thành tệp tĩnh và FastAPI phục vụ cả giao diện lẫn API trên cùng cổng.
Bản Streamlit trước đây vẫn được lưu trong thư mục app/.
App dùng lại 6 mô hình đã train và lưu sẵn, không train lại.
App có ba trang, chọn ở thanh bên trái: Tổng quan, Thử dự đoán và So sánh.

### 6.1 Tính năng chính

| Yêu cầu của đề | Cách app đáp ứng |
|---|---|
| Nhập dữ liệu hoặc chỉnh feature để dự đoán | Trang Thử dự đoán: chọn 1 trong 6 mô hình, nhập hồ sơ sinh viên qua form 12 biến. Nút “Dữ liệu mẫu” nạp hồ sơ từ train. Với Simple, người dùng chọn biến thể M01 - M05; form đánh dấu các trường mà biến thể đang chọn không dùng. |
| Hiển thị kết quả rõ ràng | Ô "GPA dự đoán" hiện giá trị với 3 chữ số thập phân, cập nhật khi bấm nút dự đoán. Nếu dự đoán nằm ngoài [0, 4], app hiện cảnh báo và giữ nguyên giá trị (không clip). |
| Trực quan hóa ảnh hưởng của biến đầu vào | Đường what-if: chọn một biến (GPA trước kỳ, giờ tự học, `Weekly_GenAI_Hours`, số công cụ, mức phụ thuộc AI), cho biến đó chạy hết miền giá trị của train trong khi các biến khác giữ nguyên, rồi vẽ GPA dự đoán; chấm cam là hồ sơ hiện tại. Trang **So sánh** có thêm biểu đồ cột dự đoán của 6 mô hình cho cùng một hồ sơ và biểu đồ thực tế so với dự đoán trên validation. |
| Thống kê hiệu năng (tùy chọn) | Trang So sánh: bảng MAE, RMSE và R² của sáu mô hình trên 7,500 dòng validation (mục 6.4). |

### 6.2 Giao diện

Các ảnh dưới đây được chụp từ bản React hiện tại, kết nối backend FastAPI.
Bản React hiện tại giữ ba trang Tổng quan, Thử dự đoán và So sánh, với thao tác bấm nút để chạy dự đoán và so sánh.

![Trang Tổng quan](docs/images/app/app_01_tong_quan.png)

*Hình 6.1. Trang Tổng quan hiển thị số mô hình, biến đầu vào và mẫu validation.*

![Form nhập hồ sơ](docs/images/app/app_02_nhap_lieu.png)

*Hình 6.2. Trang Thử dự đoán với biểu mẫu nhập hồ sơ và mô hình Piecewise S6.*

![Kết quả và đường what-if](docs/images/app/app_03_du_doan_what_if.png)

*Hình 6.3. GPA dự đoán và đường what-if theo giờ GenAI của mô hình Piecewise S6.*

![So sánh cùng hồ sơ](docs/images/app/app_04_so_sanh_ho_so.png)

*Hình 6.4. GPA dự đoán của sáu mô hình trên cùng một hồ sơ.*

![Bảng hiệu năng](docs/images/app/app_05_hieu_nang.png)

*Hình 6.5. MAE, RMSE và R² của sáu mô hình trên 7,500 hồ sơ validation.*

### 6.3 Đầu vào và đầu ra

**Đầu vào:** 12 biến, giống tập biến của mô hình. Miền giá trị lấy từ tập train.

| Biến | Tên trên app | Kiểu nhập | Miền giá trị |
|---|---|---|---|
| `Pre_Semester_GPA` | GPA trước học kỳ | Ô số | 1.183 - 3.998 |
| `Traditional_Study_Hours` | Giờ tự học truyền thống | Ô số | 1.0 - 35.86 |
| `Weekly_GenAI_Hours` | Giờ dùng AI mỗi tuần | Ô số | 0 - 40 |
| `Tool_Diversity` | Số công cụ | Danh sách | 1 - 5 |
| `Perceived_AI_Dependency` | Mức phụ thuộc AI | Danh sách | 1 - 10 |
| `Anxiety_Level_During_Exams` | Mức lo âu khi thi | Danh sách | 1 - 10 |
| `Year_of_Study` | Năm học | Danh sách | 5 mức (`Freshman` đến `Graduate`) |
| `Major_Category` | Nhóm ngành | Danh sách | 5 mức |
| `Primary_Use_Case` | Mục đích dùng AI | Danh sách | 5 mức |
| `Prompt_Engineering_Skill` | Kỹ năng viết prompt | Danh sách | 3 mức |
| `Institutional_Policy` | Quy định của trường | Danh sách | 3 mức |
| `Paid_Subscription` | Có thuê bao trả phí | Danh sách | `True` / `False` |

Cột “Tên trên app” ghi nhãn tiếng Việt đang hiển thị trong ứng dụng.
Cột “Miền giá trị” dùng giá trị gốc khi nêu tên từng mức.

**Đầu ra:**

- GPA dự đoán của mô hình đang chọn (một số thực, không clip).
- Đường what-if của biến đang khảo sát.
- **Trang So sánh:** dự đoán của cả 6 mô hình cho cùng hồ sơ, và bảng metric trên validation.

### 6.4 Cách app dùng mô hình đã train

1. **Nạp mô hình:** Backend nạp các mô hình lưu trong outputs/ và cache trong tiến trình Python.
   Mỗi mô hình gồm bước tiền xử lý và estimator, riêng Simple lưu estimator cùng thông tin về biến và tập huấn luyện.
2. **Dự đoán:** React gửi hồ sơ qua POST /api/predict khi người dùng bấm nút dự đoán.
   FastAPI kiểm tra đầu vào, tạo DataFrame một dòng và gọi predict của mô hình, rồi trả GPA và các điểm của đường what-if về giao diện.
3. **Xử lý riêng:**
   - **Simple:** React dùng các bản M01 - M05 chỉ fit trên 35,000 dòng train trong outputs/simple/models/.
     Vì vậy Simple được đánh giá trên validation, với chỉ số và biểu đồ tương ứng biến thể đang chọn.
   - **Piecewise:** app nạp bản S6 one-hot ở mục 3.4. `Year_of_Study` và `Institutional_Policy` được truyền nguyên giá trị gốc, pipeline tự one-hot.
   - **Ridge:** app nạp mô hình ở mục 3.2 (α = 268.3); Hc² và 14 term tương tác do pipeline tự tạo.
     App tắt bước clip trong bộ nhớ để dự đoán thô, file `.joblib` không bị sửa.
4. **Dữ liệu:** app chỉ đọc train (miền giá trị của form, dữ liệu mẫu) và validation (bảng metric).
   App kiểm tra SHA-256 của hai file trước khi dùng.
   App không đọc tập test.
5. **Khớp với mục 4:** app tính metric trên validation không clip, nên số của app khớp cột RMSE (Raw) ở bảng 4.1: Piecewise 0.14607, Elastic Net 0.15008, Ridge 0.15043, Interaction 0.15069, Polynomial 0.15636 và Simple M03 0.18687.
   Trên validation, Ridge không clip dự đoán vượt 4.0 ở 393 dòng (5.24%).

### 6.5 Video demo

[Xem video demo ứng dụng trên YouTube](https://youtu.be/qY2pguWzPUg?si=Rtt6bbNDGXIkRQEM).

---

## 7. Tài liệu tham khảo

1. L. Jadon, *AI Impact on Students*, Kaggle Datasets, phiên bản 1, giấy phép CC0-1.0. https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *Journal of Machine Learning Research*, 12, 2825-2830, 2011. https://jmlr.org/papers/v12/pedregosa11a.html
3. G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*, 2nd ed., Springer, 2021. https://www.statlearning.com/
4. E. K. Amanda và N. Hendrastuty, "Prediksi IPK berdasarkan pola Generative AI, prompt engineering, dan jam belajar menggunakan machine learning", *Manufaktur*, 4(3), 125-139, 2026. https://doi.org/10.61132/manufaktur.v4i3.1794
5. C. Amponsah, B. Kyiewu và L. Bessa-Simons, "Modelling a dataset-defined skill-retention outcome in generative AI-assisted learning: An exploratory machine-learning and explainability study", *Journal of Educational Technology and Online Learning*, 9(3), 568-581, 2026. https://doi.org/10.31681/jetol.1991829
6. T. Hastie, R. Tibshirani và J. Friedman, *The Elements of Statistical Learning*, 2nd ed., Springer, 2009.
7. Thư viện dùng trong code: NumPy, pandas, Matplotlib, seaborn, SciPy, statsmodels, joblib.

---

## 8. Thuật ngữ dùng trong báo cáo

| Thuật ngữ | Ý nghĩa |
|---|---|
| Nhóm làm mốc so sánh (reference category) | Biến có k mức được mã hóa thành k - 1 cột 0/1. Mức đứng đầu theo thứ tự (bảng chữ cái với chuỗi, giá trị nhỏ nhất với số) không có cột riêng; hệ số của các mức khác là chênh lệch so với mức này. Bỏ một mức để tổng các cột không trùng với cột hệ số chặn. Các nhóm làm mốc trong báo cáo gồm Freshman (`Year_of_Study`), Arts (`Major_Category`), `Copywriting/Drafting` (`Primary_Use_Case`), Advanced (`Prompt_Engineering_Skill`), Actively_Encouraged (`Institutional_Policy`), mức 1 (`Perceived_AI_Dependency`, `Anxiety_Level_During_Exams`). |
| Centering | Trừ đi trung bình của train, để giá trị 0 nghĩa là "bằng mức trung bình". |
| Main effect | Cột biểu diễn riêng một biến sau tiền xử lý, chẳng hạn điểm GPA đầu kỳ hoặc một cột 0/1 của biến phân loại. |
| Term | Một cột đặc trưng trong mô hình, ứng với một hệ số. |
| Hinge, knot | max(0, x - k) bằng 0 khi x ≤ k và tăng theo x khi x > k, nên độ dốc được đổi tại điểm gãy k (knot). |
| VIF | Đo mức một cột bị các cột khác giải thích. Ngưỡng 5 hoặc 10 là quy tắc kinh nghiệm để nhận diện đa cộng tuyến đáng chú ý [3, §3.3.3]. |
| Condition number, full rank | Full rank nghĩa là không cột nào là tổ hợp tuyến tính của các cột khác. Condition number càng lớn thì hệ số càng nhạy với thay đổi nhỏ của dữ liệu. |
| Rò rỉ thông tin (leakage) | Mô hình dùng thông tin mà lúc dự đoán thật chưa có. |
| Ablation | Thí nghiệm bỏ bớt một biến hoặc một nhóm biến để xem kết quả thay đổi bao nhiêu. |
| 5-fold CV | Chia train thành 5 phần, lần lượt giữ 1 phần để đánh giá và fit trên 4 phần còn lại. |
| Bootstrap, SE ghép cặp | Lấy mẫu lại có hoàn lại nhiều lần. SE là độ lệch chuẩn của kết quả qua các lần lấy mẫu. SE ghép cặp là SE của chênh lệch giữa hai mô hình, tính trên cùng các lần lấy mẫu. |
| Phạt L1/L2 | Số hạng phạt nằm trong hàm mục tiêu của estimator (Ridge, Lasso, Elastic Net), không tạo cột đặc trưng mới. |
| Quy tắc 1-SE | SE của RMSE qua 5 fold là độ lệch chuẩn chia căn 5. Trong các cấu hình có RMSE không vượt mức tốt nhất cộng 1 SE, chọn cấu hình đơn giản nhất (ít term nhất hoặc phạt mạnh nhất). Tham khảo [6, §7.10] và [3, §6.1.3]. |
| Kiểm định F lồng nhau | So sánh hai mô hình, trong đó mô hình lớn có thêm một nhóm term. Giá trị p đánh giá bằng chứng chống lại giả thuyết rằng mọi hệ số của nhóm term thêm vào đều bằng 0 [3, §3.2.2]. |
| Partial R², đóng góp có điều kiện | Tỉ lệ sai số bình phương còn lại mà một nhóm term giải thích thêm khi các term khác đã có trong mô hình. Partial R² đo mức cải thiện độ khớp. Giá trị p phản ánh bằng chứng chống lại giả thuyết rằng nhóm cột thêm vào có mọi hệ số bằng 0. |
| CV ghép cặp | So sánh hai mô hình trên cùng 5 fold, tính chênh lệch RMSE theo từng fold. |
| Tính phân cấp (hierarchy) | Khi có term tương tác, ví dụ H × U, thì vẫn giữ các cột riêng của H và U trong mô hình. |
| Mean baseline | Mô hình luôn đoán bằng GPA trung bình của train. |
