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

- 1. Bài toán và động lực
- 2. Dữ liệu
  - 2.1 Nguồn dữ liệu
  - 2.2 Mô tả biến
  - 2.3 Tiền xử lý
  - 2.4 Trực quan hóa
  - 2.5 Nhóm Feature Engineering dùng chung
- 3. Thiết kế mô hình
  - 3.1 Simple Linear Regression
  - 3.2 Ridge Regression
  - 3.3 Interaction Linear Regression
  - 3.4 Piecewise Linear Regression
  - 3.5 Polynomial Regression
  - 3.6 Elastic Net
- 4. Đánh giá và so sánh
  - 4.1 So sánh trên validation (n = 7,500)
  - 4.2 Kết quả trên test (n = 7,500)
  - 4.3 So sánh trong từng mô hình
  - 4.4 Diễn giải hệ số
  - 4.5 Chẩn đoán phần dư
- 5. Kết luận
- 6. Ứng dụng
  - 6.1 Tính năng chính
  - 6.2 Giao diện
  - 6.3 Đầu vào và đầu ra
  - 6.4 Cách app dùng mô hình đã train
  - 6.5 Video demo
- 7. Tài liệu tham khảo

---

## 1. Bài toán và động lực

**Bài toán:** Dự đoán `Post_Semester_GPA` (GPA cuối học kỳ, thang 0 - 4) của sinh viên từ 12 biến gốc về học tập, cách sử dụng Generative AI, bối cảnh chính sách và tâm lý người học. Target là số liên tục, nên đây là bài toán hồi quy có giám sát.

**Động lực:** Sinh viên dùng GenAI ngày càng nhiều.
Nhóm muốn biết thói quen dùng AI có liên quan thế nào đến GPA cuối kỳ, khi đã biết các yếu tố học tập quen thuộc.

**Mục tiêu dự đoán chung:** dự đoán `Post_Semester_GPA` trên thang [0, 4] càng chính xác càng tốt.
Cả 6 mô hình giải cùng bài toán này và được đánh giá bằng cùng hai chỉ số, RMSE và R², trên cùng tập kiểm thử.

**Câu hỏi nghiên cứu:**

- RQ1: các đặc trưng dùng GenAI đóng góp thêm bao nhiêu năng lực dự đoán so với nền tảng học tập truyền thống (`Pre_Semester_GPA`, `Traditional_Study_Hours`)?
- RQ2: quan hệ giữa `Weekly_GenAI_Hours` và GPA là tuyến tính đồng nhất, phi tuyến, hay phụ thuộc vào mục đích sử dụng (`Primary_Use_Case`) và kỹ năng viết prompt (`Prompt_Engineering_Skill`)?

**Đầu vào:** 12 biến, chia 4 nhóm. Người dùng chỉ nhập 12 biến này; các đặc trưng thêm (bình phương, tương tác, ...) do mô hình tự tạo.

**Nhóm A: Academic Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Pre_Semester_GPA` | Linear | Biến dự đoán mạnh nhất: GPA đầu kỳ cao thì GPA cuối kỳ thường cũng cao |
| `Traditional_Study_Hours` | Linear | Sinh viên tự học nhiều thường tăng GPA nhiều hơn trong kỳ |
| `Year_of_Study` | One-hot | Có thứ tự, nhưng khoảng cách giữa các năm chưa chắc bằng nhau |
| `Major_Category` | One-hot | Kiểm soát khác biệt giữa các ngành học |

Nhóm này làm nền: phải có nó thì mới tách được phần đóng góp riêng của nhóm AI.

**Nhóm B: AI Usage Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Weekly_GenAI_Hours` | Numeric (raw input) | Biến trọng tâm; quan hệ với GPA không theo đường thẳng |
| `Primary_Use_Case` | One-hot | GPA khác nhau rõ giữa các mục đích dùng AI |
| `Prompt_Engineering_Skill` | One-hot | Nhóm Advanced có GPA cao hơn hai nhóm còn lại |
| `Tool_Diversity` | Linear | Liên hệ yếu với GPA, giữ lại để xem có đóng góp thêm không |
| `Paid_Subscription` | Binary | Xem việc dùng bản AI trả phí có giúp dự đoán không |

Trong nhóm này, số giờ dùng AI, mục đích dùng và kỹ năng prompt là ba biến được quan tâm nhiều nhất.

**Nhóm C: Contextual Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Institutional_Policy` | One-hot | Xem chính sách AI của trường có liên quan đến GPA không |

EDA chưa thấy biến này ảnh hưởng rõ đến GPA, nên nó chỉ là biến phụ.

**Nhóm D: Psychological Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Perceived_AI_Dependency` | One-hot | Xét riêng thì gần như không liên hệ với GPA; cần xem khi kết hợp với các biến khác |
| `Anxiety_Level_During_Exams` | One-hot | Xét riêng thì gần như không liên hệ với GPA |

Mức lo âu khi thi chỉ có được vào kỳ thi, nên nếu dự đoán sớm hơn thì không dùng được biến này. Vì vậy một số mô hình được huấn luyện thêm một bản không có Anxiety để so sánh.

**Đầu ra:** một giá trị GPA dự đoán.

---

## 2. Dữ liệu

### 2.1 Nguồn dữ liệu

- **Bộ dữ liệu:** *AI Impact on Students*, Kaggle, `laveshjadon/ai-impact-on-students` (https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students).
- **Tính chất:** dữ liệu synthetic (nhân tạo), giấy phép CC0-1.0, phiên bản 1.
- **Kích thước:** 50,000 dòng × 16 cột.
- **Target:** `Post_Semester_GPA`.
- **Nghiên cứu khác trên cùng dataset:** Amanda & Hendrastuty (2026) và Amponsah et al. (2026) cũng loại `Skill_Retention_Score` và `Burnout_Risk_Level` vì hai biến này đo sau học kỳ. Amponsah et al. (2026) coi dữ liệu là synthetic và không diễn giải nhân quả.

### 2.2 Mô tả biến

| Biến | Kiểu | Mô tả | Miền giá trị (train) |
|---|---|---|---|
| `Pre_Semester_GPA` | Continuous | GPA đầu học kỳ | 1.18 - 4.00 |
| `Traditional_Study_Hours` | Continuous | Giờ tự học không dùng AI mỗi tuần | 1 - 35.86 |
| `Year_of_Study` | Ordinal | Năm học | Freshman, Sophomore, Junior, Senior, Graduate |
| `Major_Category` | Nominal | Nhóm ngành | STEM, Business, Humanities, Medical, Arts |
| `Weekly_GenAI_Hours` | Continuous | Giờ dùng GenAI mỗi tuần | 0 - 40 |
| `Primary_Use_Case` | Nominal | Mục đích dùng AI chính | 5 nhóm (Debugging, Copywriting, Ideation, Summarizing, Direct Answer) |
| `Prompt_Engineering_Skill` | Ordinal | Tự đánh giá kỹ năng prompt | Beginner, Intermediate, Advanced |
| `Tool_Diversity` | Discrete | Số công cụ AI dùng | 1 - 5 |
| `Paid_Subscription` | Binary | Có trả phí AI | True / False |
| `Institutional_Policy` | Nominal | Chính sách AI của trường | Strict_Ban, Allowed_With_Citation, Actively_Encouraged |
| `Perceived_AI_Dependency` | Ordinal | Tự đánh giá mức phụ thuộc AI | 1 - 10 |
| `Anxiety_Level_During_Exams` | Ordinal | Mức lo âu khi thi | 1 - 10 |
| `Post_Semester_GPA` | Continuous | **Target**: GPA cuối kỳ | 1.00 - 4.00 |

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

- **Use Case:** Debugging 24.5%, Copywriting 24.1%, Ideation 21.4%, Summarizing 17.3%, Direct Answer 12.6%.
- **Prompt Skill:** Beginner 36.9%, Intermediate 35.5%, Advanced 27.6%.
- **Ngành:** STEM 30.0%, Business 25.0%, Humanities 20.1%, Medical 12.9%, Arts 12.0%.
- **Chính sách:** Allowed_With_Citation 50.5%, Actively_Encouraged 29.9%, Strict_Ban 19.6%.
- **Trả phí:** 42.4%.

### 2.3 Tiền xử lý

**Chất lượng dữ liệu:** kiểm tra toàn bộ 50,000 dòng cho kết quả:

- 0 ô thiếu.
- 0 dòng trùng lặp.
- 0 giá trị không hợp lệ.
- Các bước chuẩn hóa khoảng trắng và chữ hoa/thường không làm thay đổi dòng nào.

Vì vậy dữ liệu không cần làm sạch thêm.

**Outlier:** theo quy tắc IQR, `Weekly_GenAI_Hours` có 5.23% giá trị vượt ngưỡng trên, `Pre_Semester_GPA` có 0.67% và `Post_Semester_GPA` có 0.68%. Đây là các giá trị hợp lệ trong miền của biến, nên nhóm **giữ lại** và không xóa tự động.

**Loại biến rò rỉ thông tin:** bốn cột sau không đưa vào ma trận X:

| Cột | Lý do |
|---|---|
| `Student_ID` | Chỉ là định danh |
| `GPA_Change` | Bằng Post GPA trừ Pre GPA, tức suy ra trực tiếp từ target |
| `Skill_Retention_Score` | Đo sau học kỳ, không có sẵn lúc dự đoán |
| `Burnout_Risk_Level` | Đo sau học kỳ, không có sẵn lúc dự đoán |

Ma trận đánh giá thời điểm có sẵn của biến (T40) còn ghi nhận rằng thời điểm đo của nhóm D chưa được xác minh. Riêng `Anxiety_Level_During_Exams` có rủi ro rò rỉ cao, vì mức lo âu khi thi chưa tồn tại nếu dự đoán trước kỳ thi. Vì lý do này, một số mô hình làm thêm bản bỏ biến Anxiety hoặc bỏ cả nhóm D (ablation) để so sánh.

**Chia tập:** dữ liệu chia 70/15/15 thành **35,000 train / 7,500 validation / 7,500 test**, seed 42. Cả 6 mô hình dùng chung một split, phân tầng theo 10 khoảng phân vị của `Post_Semester_GPA` để phân phối GPA giữa ba tập tương đương nhau (`data/metadata.json`). Test chỉ dùng một lần sau khi đã chốt mô hình.

![Số mẫu mỗi tập](reports/figures/F55_sample_counts_across_splits.png)

**Mã hóa và chuẩn hóa:** mọi bước học tham số đều fit trên train, bên trong `Pipeline`, để không rò rỉ sang validation và test:

- **Biến định danh:** One-Hot Encoding, bỏ mức đầu làm mức tham chiếu.
- **Biến số:** chuẩn hóa `StandardScaler` với các mô hình có phạt hệ số (Ridge, Polynomial, Elastic Net); chỉ trừ tâm hoặc giữ đơn vị gốc với các mô hình OLS để dễ đọc hệ số.
- **Biến thứ bậc:** tùy mô hình, mã hóa one-hot hoặc dùng như điểm số. Mỗi mô hình ghi rõ cách làm ở mục 3.

**Thuật ngữ dùng trong báo cáo:**

| Thuật ngữ | Ý nghĩa |
|---|---|
| Mức tham chiếu (one-hot bỏ mức đầu) | Biến có k mức được mã hóa thành k - 1 cột 0/1. Mức đứng đầu theo thứ tự (bảng chữ cái với chuỗi, giá trị nhỏ nhất với số) không có cột riêng; hệ số của các mức khác là chênh lệch so với mức này. Bỏ một mức để tổng các cột không trùng với cột hệ số chặn. Mức tham chiếu: Freshman (`Year_of_Study`), Arts (`Major_Category`), Copywriting (`Primary_Use_Case`), Advanced (`Prompt_Engineering_Skill`), Actively_Encouraged (`Institutional_Policy`), mức 1 (`Perceived_AI_Dependency`, `Anxiety_Level_During_Exams`). |
| Trừ tâm (centering) | Trừ đi trung bình của train, để giá trị 0 nghĩa là "bằng mức trung bình". |
| Main effect | Term của từng biến gốc đứng riêng, không nhân với biến khác. |
| Term | Một cột đặc trưng trong mô hình, ứng với một hệ số. |
| Hinge, knot | max(0, x - k) bằng 0 khi x ≤ k và tăng theo x khi x > k, nên độ dốc được đổi tại điểm gãy k (knot). |
| VIF | Đo mức một cột bị các cột khác giải thích. Trên 5 hoặc 10 thường được coi là đáng chú ý. |
| Condition number, full rank | Full rank nghĩa là không cột nào là tổ hợp tuyến tính của các cột khác. Condition number càng lớn thì hệ số càng nhạy với thay đổi nhỏ của dữ liệu. |
| Rò rỉ thông tin (leakage) | Mô hình dùng thông tin mà lúc dự đoán thật chưa có. |
| Ablation | Thí nghiệm bỏ bớt một biến hoặc một nhóm biến để xem kết quả thay đổi bao nhiêu. |
| 5-fold CV | Chia train thành 5 phần, lần lượt giữ 1 phần để đánh giá và fit trên 4 phần còn lại. |
| Bootstrap, SE ghép cặp | Lấy mẫu lại có hoàn lại nhiều lần. SE là độ lệch chuẩn của kết quả qua các lần lấy mẫu. SE ghép cặp là SE của chênh lệch giữa hai mô hình, tính trên cùng các lần lấy mẫu. |
| Phạt L1/L2 | Số hạng phạt nằm trong hàm mục tiêu của estimator (Ridge, Lasso, Elastic Net), không tạo cột đặc trưng mới. |
| Quy tắc 1-SE | Chọn α lớn nhất (co hệ số mạnh nhất) mà RMSE không tệ hơn mức tốt nhất quá 1 SE. |
| Tính phân cấp (hierarchy) | Khi có term tương tác, ví dụ H × U, thì vẫn giữ các main effect H và U trong mô hình. |
| Mean baseline | Mô hình luôn đoán bằng GPA trung bình của train. |
| OLS thăm dò | Các mô hình OLS chạy thử trong EDA (T29, T35), không phải mô hình cuối. |

### 2.4 Trực quan hóa

**Phân phối các biến số:** `Weekly_GenAI_Hours` lệch phải rõ (skewness 1.61): đa số sinh viên dùng dưới 12 giờ/tuần (Q3 = 11.69), nhưng có đuôi dài tới 40 giờ. Các biến còn lại gần đối xứng.

![Phân phối biến số](reports/figures/F06_numerical_histograms.png)

**Phân phối target:** Post GPA lệch trái (skewness -0.69) và **dồn ở trần 4.0**: 3,371 dòng train (9.63%) có GPA đúng bằng 4.0. Đường hồi quy tuyến tính vì thế có thể dự đoán vượt 4.0, nên nhiều mô hình phải cân nhắc việc cắt (clip) dự đoán về miền [0, 4].

![Phân phối Post GPA](reports/figures/F12_post_gpa_distribution.png)

**Pre GPA và Post GPA:** hai biến có quan hệ gần tuyến tính, các điểm bám sát đường chéo.

![Pre vs Post GPA](reports/figures/F16_pre_vs_post_gpa_with_identity_line.png)

**Tương quan với target:** `Pre_Semester_GPA` vượt trội (Pearson 0.926, Spearman 0.916). Biến thứ hai là `Traditional_Study_Hours` (Pearson 0.134). Các biến về AI có tương quan rất nhỏ: GenAI Hours -0.019, Tool Diversity 0.026, Dependency -0.009 (Spearman).

![Tương quan với Post GPA](reports/figures/F22_feature_correlation_with_post_gpa.png)

**Giờ dùng AI và GPA:** gần như không có liên hệ tuyến tính đơn lẻ (Spearman 0.008).

![GenAI Hours vs GPA](reports/figures/F24_ai_hours_vs_gpa_linear_and_binned_trend.png)

**GPA theo Use Case và Prompt Skill:**

- **Theo Use Case:** nhóm Debugging có GPA trung bình cao nhất (3.397), nhóm Direct Answer thấp nhất (3.294).
- **Theo Prompt Skill:** nhóm Advanced cao hơn (3.388) so với Beginner (3.337) và Intermediate (3.333).

![GPA theo Use Case](reports/figures/F27_post_gpa_by_primary_use_case.png)
![GPA theo Prompt Skill](reports/figures/F28_post_gpa_by_prompt_skill.png)

**Tổ hợp Use Case × Prompt Skill:** Heatmap cho thấy chênh lệch GPA giữa các mức Prompt Skill không giống nhau ở mọi Use Case. Đây là gợi ý để thử các thành phần tương tác ở mục 3.

![Heatmap Use Case x Prompt Skill](reports/figures/F36_use_case_and_prompt_skill_heatmap.png)

**Đa cộng tuyến:** VIF lớn nhất chỉ 2.77 (`Major_Category_STEM`), condition number sau chuẩn hóa là 4.32, tức đa cộng tuyến giữa các biến gốc thấp.

![VIF](reports/figures/F41_vif_comparison.png)

### 2.5 Nhóm Feature Engineering dùng chung

Cả nhóm dùng chung một bộ đầu vào thô và bốn nhóm đặc trưng dẫn xuất E0 - E3. Mỗi mô hình chọn tổ hợp nhóm phù hợp với giả thuyết của mình (mục 3). Các đặc trưng E0 - E3 do pipeline tự tạo và fit trên train (hoặc trong từng fold CV); người dùng app chỉ nhập 12 biến gốc.

**Đầu vào thô dùng chung:** 12 biến thuộc nhóm A + B + C + D (mục 1). Nhóm D là nhóm ablation: `Anxiety_Level_During_Exams` có rủi ro rò rỉ cao về thời điểm đo (T40), nên các mô hình làm thêm bản bỏ Anxiety (hoặc bỏ cả nhóm D) cho trường hợp biến này chưa có lúc dự đoán.

**Ký hiệu:**

- H = `Weekly_GenAI_Hours`, P = `Pre_Semester_GPA`, S = `Traditional_Study_Hours`.
- Hc = H - mean_train(H); Pc, Sc định nghĩa tương tự (trừ tâm bằng mean của train).
- U = 4 cột dummy của `Primary_Use_Case`; K = 2 cột dummy của `Prompt_Engineering_Skill` (mã hóa theo mức tham chiếu).

| Nhóm | Đặc trưng | Số term thêm | Cơ sở từ EDA |
|---|---|---:|---|
| **E0 - Tiền xử lý chung** | Chọn cột; One-Hot Encoding bỏ mức tham chiếu; trừ tâm biến liên tục; `StandardScaler` với mô hình có phạt hệ số; điền thiếu nếu cần. Fit trên train/CV. | 0 (12 biến gốc thành 39 term) | Ma trận thiết kế full rank 40/40, VIF lớn nhất 2.77 (T28); khuyến nghị mã hóa, chuẩn hóa (T36, T37, T45) |
| **E1 - Polynomial** | Hc² (ưu tiên); Pc² (tùy chọn, cho hiệu ứng trần); Hc³ (mở rộng nếu bậc 2 chưa đủ) | 1 - 3 | Mean GPA Change theo 4 nhóm giờ AI tăng rồi giảm (T23, F32); thêm Hc² giảm RMSE validation của OLS thăm dò từ 0.15711 xuống 0.15632 (T35); 9.63% train có Post GPA = 4.0 (T18) |
| **E2 - Interaction** | Ưu tiên: Hc × K (2), Hc × U (4), U × K (8), tổng 14 term. Mở rộng: Hc × Pc, Hc × Sc (2 term) | 14 - 16 | GPA trung bình khác nhau theo Use Case, Prompt Skill (T21, T22) và theo tổ hợp của hai biến (F36); xu hướng theo giờ AI khác nhau giữa các nhóm (F33 - F38, T25, T26); EDA đề xuất Hc × K (T33) |
| **E3 - Piecewise / Spline** | Hinge max(0, H - k) với knot ứng viên k = 2.39, 5.8, 11.692 giờ (phân vị 25/50/75% của train); mở rộng max(0, P - kP) với kP chọn bằng CV | 3 (+1) | 4 nhóm giờ AI cân bằng số mẫu, mean GPA Change khác nhau giữa các nhóm (T23); H lệch phải, skewness 1.61 (T35) |

**Quy ước tạo đặc trưng và căn cứ:**

| Quy ước | Loại căn cứ | Căn cứ |
|---|---|---|
| Không đưa H thô cùng Hc vào mô hình có intercept | Toán học | Hc = H - hằng số, nên cột Hc là tổ hợp tuyến tính của cột H và cột 1. Ma trận thiết kế mất full rank. |
| Không tạo lũy thừa trên cột dummy | Toán học | Với d ∈ {0, 1} thì d² = d. Cột mới trùng cột cũ. |
| Không dùng Total_Study_Hours = H + S cùng H và S; không tạo AI_Study_Ratio | Toán học + dữ liệu | Total là tổ hợp tuyến tính chính xác của H và S. Thay H, S bằng Total thì ép hai biến cùng hệ số, trái với dữ liệu: S là +0.0137 GPA/giờ, còn độ dốc của H đổi dấu theo Use Case (mục 4.4). AI_Study_Ratio không được thử vì EDA không gợi ý giả thuyết cho nó. |
| Giữ main effect khi thêm tương tác hoặc bậc cao | Khuyến nghị phương pháp | Hierarchical principle (James et al., 2021, §3.3.2); nguyên tắc marginality (Nelder, 1977). Thiếu main effect thì hệ số tương tác phụ thuộc mức tham chiếu được chọn. Elastic Net giữ 5 term tương tác mà bỏ main effect tương ứng (`outputs/elastic_net/tables/hierarchy_check.csv`), nên hệ số EN3 cần đọc thận trọng ở các term này. |
| Biến thứ bậc (Year, Dependency, Anxiety) mã hóa one-hot, không nhân như số | Kết luận từ dữ liệu | F-test (mô hình điểm số lồng trong one-hot) bác bỏ giả định các mức cách đều: Year F = 81.7 (p = 1.2e-52), Dependency F = 4.30 (p = 3.5e-5), Anxiety F = 3.43 (p = 6.0e-4). Nền lý thuyết: thang đo của Stevens (1946). |
| Không loại biến chỉ vì tương quan biên thấp | Khuyến nghị phương pháp + dữ liệu | Guyon & Elisseeff (2003): biến vô dụng khi đứng riêng có thể hữu ích khi kết hợp. Trong dữ liệu: Weekly_GenAI_Hours có Pearson -0.019 (T19), nhưng nhóm H × U có partial R² 0.078, lớn nhất trong các nhóm term ở bảng F-test (mục 4.3). |
| Trừ tâm biến liên tục | Mục đích diễn giải | Trừ tâm không đổi dự đoán hay độ khớp. Nó giảm tương quan giữa H và H² (VIF cặp 7.83 → 2.33, T35) nhưng không đổi đa cộng tuyến của cả mô hình (Iacobucci et al., 2016; Echambadi & Hess, 2007). Lý do dùng: hệ số main effect đọc được là độ dốc tại giờ AI trung bình của train. |
| Chọn mô hình ít term hơn khi sai số tương đương | Khuyến nghị phương pháp | Quy tắc 1-SE (Hastie et al., 2009, §7.10; James et al., 2021, §6.1.3). |

Phạt L1/L2 nằm trong estimator nên không thuộc các nhóm E0 - E3 (xem bảng thuật ngữ ở mục 2.3).

**Nhóm đặc trưng từng mô hình dùng** (kế hoạch trong `docs/requirements/` so với bản cài đặt cuối):

| Mô hình | E0 | E1 | E2 | E3 |
|---|---|---|---|---|
| Simple LR | Không (1 biến gốc, đơn vị gốc) | Không | Không | Không |
| Ridge | Có | Hc² (Pc² không dùng) | 14 term ưu tiên | Tùy chọn, không dùng |
| Interaction | Có (chỉ trừ tâm, không scale) | Không (cố ý, để tách đóng góp của tương tác) | **Trọng tâm:** 14 term ưu tiên (I1 - I3) + 2 term mở rộng (I4) | Không (cố ý) |
| Piecewise | Có (knot xác định trên train) | Không (cố ý, để so với Polynomial) | Tùy chọn: H và các hinge × U (S4); thêm U × K (S6, ngoài kế hoạch) | **Trọng tâm:** 3 hinge giờ AI (S2), hinge Pre GPA (S3); thêm hinge cho Tool Diversity, Dependency, Anxiety (S5, ngoài kế hoạch) |
| Polynomial | Có | **Trọng tâm**, nhưng cài đặt rộng hơn kế hoạch (mục 3.5) | Không (cố ý) | Không (cố ý) |
| Elastic Net | Có | Hc² (EN2); Pc² không dùng | 14 term ưu tiên (EN3) | Tùy chọn, không thử |

---

## 3. Thiết kế mô hình

Sáu mô hình cùng giải một bài toán: giảm sai số dự đoán `Post_Semester_GPA` (mục 1).
Chúng khác nhau ở giả thuyết về dạng hàm số: đơn biến (Simple), có phạt L2 (Ridge), có tương tác (Interaction), từng đoạn (Piecewise), đa thức (Polynomial) và chọn biến thưa (Elastic Net).
Cả sáu đều tuyến tính theo hệ số hồi quy.
Mỗi mục dưới đây mở đầu bằng cơ sở lựa chọn rút từ EDA chung (mã T-NN, F-NN) và nhóm đặc trưng E0 - E3 mà mô hình dùng (mục 2.5). Tất cả dùng chung split ở mục 2.3. Mô hình được chọn bằng train CV hoặc validation; test chỉ dùng một lần ở cuối.

Mỗi mục "Cơ sở lựa chọn" gồm 4 phần: quan sát, giả thuyết, phép thử và kết quả. Mọi lựa chọn số term dùng 5-fold CV trên train và quy tắc 1-SE (Hastie et al., 2009, §7.10; James et al., 2021, §6.1.3): chọn mô hình ít term nhất có CV RMSE không vượt mức thấp nhất cộng 1 SE. Kiểm định F lồng nhau (James et al., 2021, §3.2.2) trên train báo cáo đóng góp có điều kiện của từng nhóm term (script `scripts/nested_ftests.py`, kết quả ở mục 4.3). Với n = 35,000, hiệu ứng rất nhỏ vẫn cho p nhỏ, nên p luôn đọc kèm partial R² và ΔCV RMSE.
Chênh lệch RMSE 0.0001 điểm GPA chỉ bằng 0.0025% thang [0, 4] và nhỏ hơn nhiều so với SE qua 5 fold (khoảng 0.0009), nên không đủ để xếp hạng hai mô hình.

| Mô hình | Biến thể đã thử | Cách chọn | Mô hình chọn |
|---|---|---|---|
| Simple LR | M01 - M05, mỗi mô hình 1 biến; bản không clip và có clip [0, 4] | Validation RMSE | M03 (Pre GPA) |
| Ridge | E0 + E1 + E2 (54 term, có Anxiety), 50 giá trị α | Quy tắc 1-SE trên validation | α ≈ 268.3 |
| Interaction | I0 - I4: thêm dần các tương tác | CV RMSE (sau clip); quy tắc 1-SE | I3 (53 term) |
| Piecewise | S0 - S6: thêm dần hinge và tương tác; S6+ = S6 có clip [0, 4] | CV và validation RMSE | S6 (56 term) |
| Polynomial | Bậc 1 - 6 × OLS / Ridge / Lasso; Version 1 (không nhóm D) và Version 2 (có nhóm D) | Validation MSE thấp nhất | Bậc 4, Version 2 |
| Elastic Net | EN1 - EN3; lưới α × l1_ratio | 5-fold CV; quy tắc 1-SE | EN3, α = 0.001, l1_ratio = 1.0 |

### 3.1 Simple Linear Regression

- **Cơ sở lựa chọn (từ EDA):**
  - `Pre_Semester_GPA` tương quan rất mạnh với target (Pearson 0.926, Spearman 0.916; T19, T20) và là biến duy nhất chắc chắn có trước học kỳ (T40). OLS thăm dò chỉ dùng Pre GPA đã đạt RMSE validation 0.18234, so với 0.49518 khi luôn đoán bằng mean train và 0.27569 khi đoán Post GPA = Pre GPA (T29). Vì vậy mô hình một biến là baseline hợp lý.
  - Các biến về AI có tương quan biên gần 0: GenAI Hours (Pearson -0.019), Tool Diversity (0.026), AI Dependency (Spearman -0.009) (T19, T20). Mô hình một biến đo trực tiếp "riêng biến này giải thích được bao nhiêu", làm mốc để đánh giá phần cải thiện của các mô hình đa biến.
- **Feature Engineering:** không dùng E0 - E3. Mỗi mô hình dùng đúng một biến gốc, giữ đơn vị gốc.

- **Ý tưởng:** mỗi mô hình chỉ dùng một biến. Đây là baseline dễ giải thích, trả lời câu hỏi "một biến riêng lẻ giải thích được bao nhiêu biến thiên của GPA".
- **Biến:**
  - M01: `Weekly_GenAI_Hours`. Đây là câu hỏi nghiên cứu chính.
  - M02: `Traditional_Study_Hours`.
  - M03: `Pre_Semester_GPA`.
  - M04: `Tool_Diversity`.
  - M05: `Perceived_AI_Dependency`.
- **Biến thể:** mỗi mô hình có hai bản.
  - Bản A giữ nguyên dự đoán tuyến tính.
  - Bản B cắt dự đoán về [0, 4].

  Clip chỉ áp dụng sau khi dự đoán, không nằm trong hàm mất mát. Vì vậy hai bản có cùng hệ số.
- **Cách chọn:** fit OLS trên train, đánh giá bằng 5-fold CV và validation, chọn RMSE validation thấp nhất. Sau đó fit lại trên train + validation (42,500 dòng) rồi mới đánh giá trên test.
- **Kết quả chọn:** M03 ở cả hai bản.

### 3.2 Ridge Regression

- **Cơ sở lựa chọn (từ EDA):**
  - Quan sát: 12 biến gốc có VIF lớn nhất 2.77 (T28). Ma trận 54 term (thêm Hc² và 14 tương tác) có VIF lớn nhất 9.57 và 7 term có VIF trên 5. Có 5 mức dưới 1,000 mẫu, ít nhất là Dependency = 10 với 138 mẫu.
  - Giả thuyết: phạt L2 giảm độ dao động hệ số ở các term tương quan và mức hiếm, mà RMSE không kém OLS quá 1 SE.
  - Phép thử: Ridge và OLS trên cùng 54 term; α chọn theo 1-SE; bootstrap 200 lần trên train để đo SD hệ số.
  - Kết quả: đúng về ổn định, không đúng về sai số. SD giảm ở 53/54 hệ số: 8 term U × K giảm 42 - 48%, Dependency = 10 giảm 71%. RMSE validation kém OLS 0.00101 (SE ghép cặp 0.00015). Nhóm dùng Ridge để diễn giải hệ số (mục 4.4) và trong app vì hệ số ổn định hơn; về sai số dự đoán, Ridge không tốt hơn OLS.
- **Mục tiêu:** giữ thông tin của mọi biến có ý nghĩa, kiểm tra xem phạt L2 có làm hệ số ổn định hơn và giữ hoặc cải thiện khả năng tổng quát hóa so với OLS không.
- **Feature Engineering:** E0 + E1 + E2 theo kế hoạch: thêm Hc² (E1) và 14 term tương tác Hc × U, Hc × K, U × K (E2) vào 39 term main effect, tổng 54 term. Đây đúng là tập ứng viên EN3 của Elastic Net (dùng lại `ElasticNetFeatures("EN3")`). Pc² (tùy chọn trong E1) không dùng, để cùng tập với Elastic Net; E3 tùy chọn, không thử. Tập đặc trưng này kiểm tra trực tiếp luận điểm "L2 có ích khi có nhiều term tương quan"; kết quả ở mục 4.3.

- **Ý tưởng:** thêm phạt L2 vào OLS đa biến để co hệ số. Mục tiêu là kiểm tra xem Ridge có làm hệ số của các nhóm hiếm ổn định hơn không. Có 5 mức có dưới 1,000 mẫu, ít nhất là `Perceived_AI_Dependency` = 10 với 138 mẫu.
- **Biến:** đủ 12 biến, **có `Anxiety_Level_During_Exams`** (mã hóa one-hot như các biến định danh khác): 39 cột main effect sau mã hóa, cộng Hc² và 14 term tương tác thành 54 cột.
- **Tiền xử lý:**
  - Cột liên tục (kể cả Hc² và Hc × dummy) được chuẩn hóa `StandardScaler`, để mức phạt L2 không phụ thuộc đơn vị đo. Độ lệch chuẩn giữa các biến gốc chênh nhau từ 0.48 đến 8.3.
  - Biến định danh mã hóa one-hot, bỏ mức đầu. Cột 0/1 (dummy, `Paid_Subscription`, tích dummy U × K) giữ nguyên.
  - Dự đoán được clip ở 4.0.
- **Cách chọn α:**
  - Quét 50 giá trị α theo thang log, từ 0.01 đến 100,000.
  - Ước lượng SE của RMSE bằng 500 lần bootstrap trên validation.
  - Chọn α lớn nhất có RMSE không vượt quá RMSE nhỏ nhất cộng 1 SE (quy tắc 1-SE).

  Kết quả là **α = 268.3**.
- **Kiểm tra thêm:**
  - So sánh với OLS trên cùng 54 term.
  - VIF và condition number của ma trận 54 term.
  - Bootstrap 200 lần trên train để đo độ dao động của hệ số.
- **Mô hình chọn:** α = 268.3, fit trên train, có clip 4.0. Đây cũng là mô hình dùng trong app (app tắt clip khi dự đoán, xem mục 6.4).

### 3.3 Interaction Linear Regression

- **Cơ sở lựa chọn (từ EDA):**
  - Quan sát: GPA trung bình chênh tới 0.103 giữa các Use Case và 0.055 giữa các mức Prompt Skill (T21, T22). Ở F33, độ dốc theo giờ AI của nhóm Advanced dương, nhóm Beginner gần phẳng. Đây là trung bình chưa điều chỉnh theo biến khác.
  - Giả thuyết: G1, độ dốc giờ AI khác nhau theo Prompt Skill (H × K). G2, khác nhau theo Use Case (H × U). G3, chênh lệch giữa các Use Case phụ thuộc Prompt Skill (U × K).
  - Phép thử: thêm lần lượt I0 → I4, so sánh CV ghép cặp trên cùng fold, chọn theo 1-SE; F-test lồng nhau cho từng bước.
  - Kết quả: G1 bị bác bỏ về mặt thực tiễn: CV giảm 0.00001, partial R² 0.0005; p = 1.4e-4 chỉ do n = 35,000. G2 và G3 được giữ: CV giảm 0.0064 và 0.0032, cải thiện ở 5/5 fold, partial R² 0.078 và 0.042. I3 và I4 nằm trong 1 SE của nhau, chọn I3 vì ít term hơn. Khi đã có H × U, độ dốc giữa các mức Prompt Skill trong cùng Use Case chỉ chênh tối đa 0.0008 GPA/giờ (bảng độ dốc ở mục 4.4).
- **Mục tiêu:** kiểm tra liên hệ giữa giờ AI, mục đích sử dụng và kỹ năng prompt với Post GPA có thay đổi theo nhóm sinh viên không. Không diễn giải thành tác động nhân quả.
- **Feature Engineering:** E0 (one-hot theo mức tham chiếu, chỉ trừ tâm) + E2 làm trọng tâm. I1 - I3 thêm dần 14 term ưu tiên (Hc × K, Hc × U, U × K); I4 thêm 2 term mở rộng Hc × Pc và Hc × Sc. Không dùng E1, E3 để tách riêng đóng góp của tương tác. Ưu tiên tương tác hai chiều; không nhân các mức ordinal dạng số.

![GPA theo giờ AI ở từng mức Prompt Skill (F33)](reports/figures/F33_ai_hours_vs_gpa_by_prompt_skill.png)

- **Ý tưởng:** cùng số giờ dùng AI nhưng GPA dự đoán có thể khác nhau tùy mục đích sử dụng và kỹ năng prompt. Thành phần tương tác cho phép độ dốc theo giờ AI thay đổi giữa các nhóm.
- **Biến:**
  - Đủ 12 biến.
  - Biến liên tục chỉ trừ tâm, không chia độ lệch chuẩn, để hệ số đọc theo đơn vị gốc (GPA mỗi giờ).
  - Biến định danh và thứ bậc mã hóa one-hot.
- **Biến thể** (H = giờ AI, U = Use Case, K = Prompt Skill, P = Pre GPA, S = Study Hours):

| Cấu hình | Thêm | Số term |
|---|---|---:|
| I0 | Main effects | 39 |
| I1 | H × K | 41 |
| I2 | + H × U | 45 |
| **I3** | + U × K | **53** |
| I4 | + H × P, H × S | 55 |

- **Cách chọn:**
  - Dùng 5-fold CV trên train.
  - Dự đoán clip về [0, 4].
  - Chọn theo quy tắc 1-SE: mô hình ít term nhất có CV RMSE không vượt mức thấp nhất cộng 1 SE (SE ≈ 0.0009 qua 5 fold).

  I4 có CV RMSE thấp nhất (0.147461). I3 (0.147486) nằm trong ngưỡng 1-SE và có ít hơn 2 term, nên **I3 được chọn**.
- **Ablation:** I3 bỏ Anxiety; I3 bỏ cả nhóm D.

![CV RMSE I0 - I4](outputs/interaction/runs/20261124_220945_a68cb6d/figures/05_cv_rmse.png)

### 3.4 Piecewise Linear Regression

- **Cơ sở lựa chọn (từ EDA):**
  - Quan sát: mean GPA Change theo 4 nhóm giờ AI là 0.187, 0.205, 0.229, 0.189 (T23, F32). Giờ AI lệch phải, skewness 1.61 (T35). 9.63% train có Post GPA = 4.0 (T18).
  - Giả thuyết: độ dốc theo giờ AI đổi tại một số ngưỡng; độ dốc theo Pre GPA đổi ở vùng GPA cao.
  - Phép thử: S0 → S6 trên cùng 5 fold, so sánh ghép cặp. Knot giờ AI đặt ở phân vị 25/50/75% để mỗi đoạn có khoảng 8,750 mẫu (đây là lựa chọn thiết kế; mô hình không ước lượng vị trí điểm gãy). Knot Pre GPA chọn bằng CV trong phân vị 50/75/90%.
  - Kết quả: hinge giờ AI có đóng góp nhỏ nhưng ổn định: S0 → S1 giảm 0.0012, S1 → S2 giảm 0.0002, cả hai cải thiện ở 5/5 fold. Hinge Pre GPA (knot 3.52) giảm 0.0021. Phần cải thiện lớn nhất đến từ tương tác: S3 → S4 (giờ AI × Use Case) giảm 0.0074, S5 → S6 (U × K) giảm 0.0034. Hinge cho Tool, Dependency, Anxiety (S5) chỉ giảm 0.0001 (`outputs/piecewise/tables/paired_cv_rmse.csv`).
- **Mục tiêu:** kiểm tra linear spline có biểu diễn quan hệ linh hoạt hơn đa thức bậc 2 toàn cục, trong khi vẫn tuyến tính theo hệ số hồi quy, hay không.
- **Feature Engineering:** E0 (one-hot, điền thiếu, knot xác định trên train) + E3 làm trọng tâm: 3 hinge giờ AI tại các phân vị ở T23 (S2), giữ H để học độ dốc đoạn đầu; hinge Pre GPA với knot chọn bằng CV (S3). E2 tùy chọn: H và các hinge × U, giữ main effects (S4). Không dùng E1, để so sánh với Polynomial trên cùng main effects. Hai bước S5 (hinge cho Tool Diversity, Dependency, Anxiety) và S6 (U × K, lấy từ nhóm E2 chung) nằm ngoài kế hoạch ban đầu.

![Mean GPA Change theo 4 nhóm giờ AI (F32)](reports/figures/F32_gpa_change_by_ai_usage_hours.png)

- **Ý tưởng:** `Weekly_GenAI_Hours` lệch phải và GPA có trần, nên một đường thẳng duy nhất có thể không đủ. Mô hình dùng **hinge** max(0, x - k) để độ dốc được đổi sau mỗi knot k, trong khi đường vẫn liên tục.
- **Biến:**
  - Đủ 12 biến, giữ đơn vị gốc, không scale.
  - Ngành, Use Case, Prompt Skill, **`Year_of_Study` và `Institutional_Policy`** mã hóa one-hot, bỏ một mức làm tham chiếu. Biến thiếu được điền mức phổ biến nhất trước khi mã hóa.
  - `Perceived_AI_Dependency` và `Anxiety_Level_During_Exams` vẫn dùng như điểm số (một hệ số mỗi biến ở S0; S5 thêm hinge cho hai biến này).
  - Biến số thiếu được điền median.
- **Biến thể:** mỗi bước xây trên bước trước.

| Cấu hình | Thêm | Số term |
|---|---|---:|
| S0 | OLS baseline | 23 |
| S1 | 1 hinge giờ AI tại median | 24 |
| S2 | 3 hinge giờ AI tại phân vị 25/50/75% (2.39 / 5.78 / 11.73 giờ) | 26 |
| S3 | + 1 hinge Pre GPA, knot chọn bằng CV (phân vị 75% = 3.52) | 27 |
| S4 | + giờ AI và các hinge × Use Case | 43 |
| S5 | + hinge cho Tool Diversity, Dependency, Anxiety | 48 |
| **S6** | + Use Case × Prompt Skill | **56** |
| S6+ | S6, clip dự đoán về [0, 4] (không fit lại) | 56 |

- **Cách chọn:**
  - Dùng 5-fold CV trên train, cùng fold cho mọi cấu hình, rồi đối chiếu với validation.
  - S6 có CV và validation RMSE thấp nhất trong S0 - S6. Mô hình fit trên train.
  - S6+ dùng đúng mô hình S6, chỉ clip sau khi dự đoán, để tách tác động của clip khỏi tác động của đặc trưng. Mô hình lưu (`final_model_onehot.json`) là S6 không clip.

### 3.5 Polynomial Regression

- **Cơ sở lựa chọn (từ EDA):**
  - Quan sát: Pearson giữa giờ AI và Post GPA là -0.019 (T19), nhưng mean GPA Change theo nhóm giờ tăng rồi giảm (T23, F32). Thêm Hc² vào OLS thăm dò giảm RMSE validation từ 0.15711 xuống 0.15632 (T35, F53). 9.63% train có Post GPA = 4.0 (T18).
  - Giả thuyết: quan hệ với các biến liên tục có độ cong; tăng bậc giảm sai số đến khi phương sai lấn át.
  - Phép thử: bậc 1 - 6 × OLS/Ridge/Lasso, chọn theo validation; F-test bỏ Hc² khỏi mô hình 54 term.
  - Kết quả: đúng. Hc² có đóng góp có điều kiện: F = 392, partial R² 0.011. Validation RMSE giảm đến bậc 4 (0.15636) rồi tăng ở bậc 5 - 6. Bậc 4 vẫn kém I3 (0.14758), vì mô hình đa thức không có tương tác với biến phân loại.
- **Mục tiêu:** kiểm tra cơ sở đa thức có cải thiện khả năng biểu diễn quan hệ phi tuyến và giảm sai số so với OLS main effects không.
- **Feature Engineering:** kế hoạch là E0 + E1 làm trọng tâm: Hc² (ưu tiên vì T35 đã có kết quả validation), Pc² (tùy chọn), Hc³ (mở rộng nếu bậc 2 chưa đủ); giữ Hc, Pc làm main effects; không tạo đa thức trên dummy; không dùng E2, E3 để tách riêng ảnh hưởng của đa thức. **Bản cài đặt rộng hơn kế hoạch:** `PolynomialFeatures` bậc 1 - 6 trên cả 4 biến liên tục (P, S, H, Tool Diversity), gồm cả lũy thừa và tích chéo giữa chúng (ví dụ P × H, H² × S). Ở bậc 4 có 69 term đa thức, cộng 34 cột dummy và `Paid_Subscription` thành 104 đặc trưng. Như vậy mô hình chọn chứa cả tương tác giữa các biến liên tục, không chỉ Hc² và Pc². Đa thức vẫn chỉ áp dụng trên biến liên tục, không trên dummy.

![Quan hệ tuyến tính và bậc 2 giữa giờ AI và Post GPA (F53)](reports/figures/F53_linear_vs_polynomial_relationship.png)

- **Ý tưởng:** bắt quan hệ phi tuyến bằng cách mở rộng đa thức, đồng thời khảo sát đánh đổi bias - variance khi tăng bậc.
- **Biến:**
  - Mở rộng đa thức chỉ áp dụng trên 4 biến liên tục: Pre GPA, Study Hours, GenAI Hours, Tool Diversity. Quy trình là chuẩn hóa, sinh đa thức, rồi chuẩn hóa lại.
  - Biến định danh mã hóa one-hot (bỏ mức đầu); `Paid_Subscription` giữ dạng 0/1.
- **Biến thể:**
  - Bậc 1 - 6, mỗi bậc thử OLS, Ridge và Lasso.
  - Version 1 dùng nhóm A + B + C (10 biến, không có biến tâm lý).
  - Version 2 dùng đủ A + B + C + D (12 biến).
- **Cách chọn:** 5-fold CV trên train, chọn mô hình có validation MSE thấp nhất. Kết quả là **bậc 4, Version 2** (104 đặc trưng sau mở rộng).

![Bias-variance theo bậc](outputs/polynomial/figures/05_bias_variance_tradeoff.png)

### 3.6 Elastic Net

- **Cơ sở lựa chọn (từ EDA):**
  - Quan sát: Pre GPA có Pearson 0.926, các biến AI có tương quan biên gần 0 (T19, T20). One-hot tạo 39 term, riêng Dependency và Anxiety chiếm 18 (46.2%).
  - Giả thuyết: một phần đáng kể trong 54 term không có đóng góp có điều kiện; phạt L1 loại được chúng mà CV RMSE không tăng quá 1 SE.
  - Phép thử: lưới α × l1_ratio, chọn cấu hình thưa nhất trong 1 SE; đếm số fold chọn mỗi term.
  - Kết quả: đúng. Mô hình chọn (α = 0.001) giữ 35/54 hệ số và nằm trong ngưỡng 1-SE (số liệu ở phần Cách chọn). 26 term được chọn ở cả 5 fold; 11 term không fold nào chọn, ví dụ Hc × Beginner và các mức Anxiety 4, 5 (`outputs/elastic_net/tables/selection_frequency.csv`). F-test độc lập cho cùng kết luận với Tool_Diversity (p = 0.90) và Major (p = 0.11).
- **Mục tiêu:** kết hợp L1 (đưa hệ số về 0) và L2 (co hệ số, ổn định khi các term tương quan) để kiểm tra có giảm được số term mà vẫn giữ hiệu năng không.
- **Feature Engineering:** cùng tập ứng viên theo kế hoạch với Ridge: E0 + E1 (EN2 thêm Hc²; Pc² không dùng) + E2 (EN3 thêm đủ 14 term ưu tiên Hc × U, Hc × K, U × K). Main effects luôn nằm trong tập ứng viên; tính phân cấp được kiểm tra sau khi chọn (mục 4.3). E3 tùy chọn, không thử. Việc chọn term do phạt L1 + L2 trong estimator đảm nhận, xét từng cột đã mã hóa, không tự động loại cả nhóm biến.

- **Ý tưởng:** khi thêm nhiều term tương tác và đa thức, số cột tăng và các cột tương quan với nhau. Elastic Net kết hợp phạt L1 (đưa hệ số về đúng 0, tức tự chọn biến) và L2 (co hệ số).
- **Biến:**
  - Đủ 12 biến, trừ tâm các biến liên tục.
  - Biến định danh mã hóa one-hot, bỏ mức đầu.
  - Toàn bộ ma trận được chuẩn hóa `StandardScaler`, fit trong từng fold.
- **Biến thể:**
  - EN1: main effects, 39 term.
  - EN2: EN1 + H², 40 term.
  - **EN3:** EN2 + H × U, H × K, U × K, tổng 54 term.
  - EN3 bỏ Anxiety (45 term), làm ablation.
- **Cách chọn:**
  - Lưới α ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10} × l1_ratio ∈ {0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0}.
  - 5-fold CV trên train; chọn cấu hình thưa nhất có CV RMSE trong 1 SE của mức tốt nhất (quy tắc 1-SE).
  - CV tốt nhất là α = 0.0001 (CV RMSE 0.149642, khoảng 51 hệ số khác 0). Mô hình chọn là **α = 0.001** (CV RMSE 0.149782, **35/54 hệ số khác 0**), nằm trong ngưỡng 1-SE (0.15052; SE 0.00088) và thưa hơn.
- **Lưu ý:** mô hình chọn có **l1_ratio = 1.0**, tức thực chất là **Lasso thuần (chỉ phạt L1)**, không phải trộn L1 + L2.

![Heatmap CV RMSE theo alpha và l1_ratio](outputs/elastic_net/figures/05_hyperparameter_heatmap.png)

---

## 4. Đánh giá và so sánh

**Metric:**

- **MAE:** trung bình trị tuyệt đối sai số, tính theo điểm GPA.
- **MSE:** trung bình bình phương sai số.
- **RMSE:** căn bậc hai của MSE, cùng đơn vị với GPA, phạt sai số lớn mạnh hơn MAE.
- **R²:** tỉ lệ biến thiên của GPA mà mô hình giải thích được. R² = 1 là hoàn hảo; R² = 0 là ngang với việc luôn đoán bằng giá trị trung bình.

### 4.1 So sánh trên validation (n = 7,500)

| Mô hình | MAE | MSE | RMSE | R² | Clip |
|---|---:|---:|---:|---:|---|
| **Piecewise S6** | 0.11629 | **0.02134** | **0.14607** | **0.91378** | Không |
| Interaction I3 | **0.11481** | 0.02178 | 0.14758 | 0.91198 | Có |
| Ridge, α = 268.3 | 0.11525 | 0.02187 | 0.14788 | 0.91162 | Có |
| Elastic Net EN3 | 0.11947 | 0.02252 | 0.15008 | 0.90897 | Không |
| Polynomial bậc 4 (V2) | - | 0.02445 | 0.15636 | 0.90119 | Không |
| Simple M03 | 0.14473 | 0.03492 | 0.18687 | 0.85887 | Không |
| Mean baseline | 0.40675 | 0.24744 | 0.49743 | 0.00000 | - |

Dấu "-": notebook Polynomial không xuất MAE.

### 4.2 Kết quả trên test (n = 7,500)

| Mô hình | MAE | MSE | RMSE | R² | Fit trên |
|---|---:|---:|---:|---:|---|
| **Piecewise S6** | **0.11548** | **0.02102** | **0.14497** | **0.91505** | Train |
| Ridge (clip) | 0.11401 | 0.02149 | 0.14659 | 0.91314 | Train |
| Interaction I3 (clip) | - | 0.02152* | 0.14670 | - | Train + val |
| Elastic Net EN3 | 0.11886 | 0.02226 | 0.14919 | 0.91003 | Train |
| Polynomial bậc 4 | 0.12146 | 0.02416 | 0.15545 | 0.90232 | Train |
| Simple M03 (không clip) | 0.14438 | 0.03426 | 0.18509 | 0.86152 | Train + val |
| Mean baseline | 0.40628 | 0.24738 | 0.49737 | 0.00000 | Train + val |

**Ghi chú:**

- Interaction chỉ còn RMSE test, đọc từ tiêu đề hình trong notebook. Dấu (*) là MSE tính lại bằng RMSE².
- Piecewise, Elastic Net và Polynomial không clip. Số dự đoán > 4.0 trên test: Piecewise 302 (4.03%), Elastic Net 447 (5.96%).

**Nhận xét chung:**

- Cả 6 mô hình đều vượt xa mean baseline. RMSE giảm từ 0.497 xuống còn 0.146 - 0.185.
- Piecewise S6 tốt nhất trên cả validation và test. Ba vị trí kế tiếp đều là Interaction I3, Ridge và Elastic Net EN3. I3 và Ridge đổi chỗ giữa hai tập, nhưng chênh lệch chỉ khoảng 0.0001 RMSE (validation 0.14758 so với 0.14788, test 0.14670 so với 0.14659), và hai mô hình fit trên dữ liệu khác nhau (train + val so với train).
- RMSE test của mọi mô hình bằng hoặc thấp hơn validation một chút, nên không thấy dấu hiệu overfit.
- Bốn mô hình đứng đầu đều có **tương tác giữa Use Case và Prompt Skill**.
- Tham khảo ngoài: Amanda & Hendrastuty (2026) dùng LightGBM trên cùng dataset, đạt RMSE test 0.1422 và R² 0.9162 với split 80:20 khác của nhóm. Piecewise S6 (tuyến tính) đạt 0.14497, nên chỉ so sánh để tham khảo.

### 4.3 So sánh trong từng mô hình

**Simple LR (validation, không clip):**

| Mô hình | Biến | RMSE | R² |
|---|---|---:|---:|
| M01 | GenAI Hours | 0.49724 | 0.0008 |
| M02 | Study Hours | 0.49224 | 0.0208 |
| **M03** | **Pre GPA** | **0.18687** | **0.8589** |
| M04 | Tool Diversity | 0.49722 | 0.0009 |
| M05 | AI Dependency | 0.49740 | 0.0001 |

Chỉ M03 giải thích được phần lớn biến thiên. Bốn mô hình còn lại gần như ngang mean baseline. Clip chỉ thay đổi M03, vì đây là mô hình duy nhất có dự đoán vượt 4.0 (364 dòng validation, 4.85%). Clip giảm RMSE validation của M03 từ 0.18687 xuống 0.18576, và RMSE test giảm khoảng 0.62%.

**Ridge (54 term, mọi dự đoán clip 4.0):**

| Mô hình | α | Val RMSE | Val R² | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| OLS trên cùng 54 term | - | **0.14687** | **0.91283** | **0.14553** | **0.91439** |
| **Ridge** | 268.3 | 0.14788 | 0.91162 | 0.14659 | 0.91314 |

- **Chọn α:** khi α đi từ 0.01 đến 10, RMSE validation gần như không đổi (0.14687 - 0.14690) và bằng OLS. Từ α = 1000 RMSE tăng rõ (0.15089), và đạt 0.384 ở α = 100,000 (underfitting). α cho RMSE thấp nhất (0.01) nằm ở biên dưới của lưới, nên quy tắc 1-SE (SE = 0.00119, ngưỡng 0.14805) chọn α = 268.3.
- **Ridge không thắng OLS trên cùng tập đặc trưng:** α = 268.3 kém OLS 0.00101 trên validation (SE ghép cặp 0.00015) và 0.00106 trên test.
- **Clip có tác dụng lớn hơn việc chọn Ridge hay OLS:** clip ở 4.0 giảm RMSE của Ridge từ 0.15043 xuống 0.14788 trên validation, và từ 0.14946 xuống 0.14659 trên test.
- **Cải thiện đến từ đặc trưng, không phải từ phạt L2:** OLS chỉ với 39 main effect có RMSE validation 0.15773 (bằng I0 ở mục Interaction); thêm Hc² và 14 term tương tác giảm xuống 0.14687.
- **Đa cộng tuyến tăng nhưng vẫn vừa phải:** ma trận 54 term vẫn full rank. VIF lớn nhất là 9.57 (Hc, vì tương quan với các term Hc × dummy); 7 term có VIF > 5 (Hc, 2 dummy Prompt Skill, 4 dummy Use Case), không term nào vượt 10. Condition number (scale mọi cột) là 11.80, so với 4.32 của 12 biến gốc (T28).
- **Hệ số ổn định hơn, rõ nhất ở các term tương tác U × K và các mức hiếm:** qua 200 lần bootstrap train, Ridge giảm SD ở 53/54 hệ số. Mức giảm trung vị là 22.7% ở 39 term main effect và 42.1% ở 15 term E1 + E2. 8 term U × K giảm 42 - 48%; Dependency giảm 71% ở mức 10 và 59% ở mức 9; Hc² giảm 15%, còn 6 term Hc × dummy chỉ giảm 2 - 4%.

![Ridge: dự đoán vs thực tế trên test](outputs/ridge/figures/ridge_9_5_pred_vs_actual.png)

**Interaction (có clip):**

| Cấu hình | CV RMSE | Val RMSE | Val R² |
|---|---:|---:|---:|
| I0 | 0.15768 | 0.15773 | 0.89945 |
| I1 | 0.15767 | 0.15777 | 0.89941 |
| I2 | 0.15115 | 0.15091 | 0.90796 |
| **I3** | **0.14749** | **0.14758** | **0.91198** |
| I4 | 0.14746 | 0.14750 | 0.91208 |
| I3 bỏ Anxiety | 0.14756 | 0.14773 | 0.91180 |
| I3 bỏ nhóm D | 0.14783 | 0.14802 | 0.91145 |

- Bước H × K (I1) gần như không thay đổi kết quả.
- Bước H × U (I2) và U × K (I3) giảm rõ RMSE.
- I4 chỉ tốt hơn I3 0.00008 RMSE trên validation.
- Bỏ Anxiety làm RMSE validation tăng 0.00015; bỏ cả nhóm D làm tăng 0.00044.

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
| S6+ (clip) | 0.14474 | 0.14487 |

- Hai bước giảm RMSE nhiều nhất là S3 → S4 (thêm tương tác giờ AI × Use Case, giảm 0.0075 CV RMSE) và S5 → S6 (thêm Use Case × Prompt Skill, giảm 0.0034). S6 tốt hơn S5 ở cả 5 fold.
- Các hinge của giờ AI (S1, S2) và của các điểm số (S5) chỉ cải thiện rất nhỏ.
- Knot Pre GPA: phân vị 75% (3.52) có CV RMSE 0.15681, tốt hơn phân vị 50% (0.15765) và 90% (0.15689) nhưng chênh với 90% rất nhỏ.
- **Clip (S6+):** clip về [0, 4] giảm thêm khoảng 0.0012 RMSE trên cả CV và validation, không đổi hệ số.

**Polynomial (Version 2, validation RMSE):**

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
- Version 2 (có nhóm D) chỉ tốt hơn Version 1 rất ít: MSE 0.02445 so với 0.02446 ở bậc 4.

**Elastic Net (validation):**

| Mô hình | Số term | Hệ số khác 0 | Val RMSE | Val R² |
|---|---:|---:|---:|---:|
| OLS I0 (không clip) | 39 | 39 | 0.16021 | 0.89627 |
| OLS I3 (không clip) | 53 | 53 | 0.15069 | 0.90823 |
| EN1 | 39 | 26 | 0.16037 | 0.89607 |
| EN2 | 40 | 23 | 0.15959 | 0.89707 |
| **EN3** | 54 | 35 | **0.15008** | **0.90897** |
| EN3 bỏ Anxiety | 45 | 31 | 0.15019 | 0.90884 |

- EN3 tốt hơn OLS I3 không clip 0.0006 RMSE, trong khi chỉ giữ 35 hệ số khác 0.
- Thêm H² (EN2) cải thiện ít; thêm các tương tác (EN3) cải thiện rõ.
- Bỏ Anxiety chỉ làm RMSE tăng 0.0001.
- Có 5 term tương tác được giữ trong khi main effect tương ứng (Ideation, Summarizing_Reading) bị đưa về 0. Mô hình vì thế không giữ đúng tính phân cấp (hierarchy).

**Kiểm định F lồng nhau (train, n = 35,000):**

Mô hình đầy đủ gồm 54 term của Ridge/EN3. Với n = 35,000, hiệu ứng rất nhỏ vẫn cho p nhỏ, nên cột partial R² cho biết độ lớn thực của từng nhóm term. Số liệu tạo bằng `scripts/nested_ftests.py`.

| Nhóm term | df | F | p | Partial R² |
|---|---:|---:|---:|---:|
| Thêm H × K (I0 → I1) | 2 | 8.88 | 1.4e-4 | 0.0005 |
| Thêm H × U (I1 → I2) | 4 | 734.4 | < 1e-300 | 0.0775 |
| Thêm U × K (I2 → I3) | 8 | 192.8 | < 1e-300 | 0.0423 |
| Thêm H × P, H × S (I3 → I4) | 2 | 7.19 | 7.5e-4 | 0.0004 |
| Bỏ Hc² khỏi 54 term | 1 | 392.1 | 8.7e-87 | 0.0111 |
| Bỏ Policy | 2 | 50.0 | 2.0e-22 | 0.0029 |
| Bỏ nhóm D (18 dummy) | 18 | 4.90 | 3.1e-11 | 0.0025 |
| Bỏ Anxiety (9 dummy) | 9 | 5.52 | 1.2e-7 | 0.0014 |
| Bỏ Paid_Subscription | 1 | 39.3 | 3.7e-10 | 0.0011 |
| Bỏ Dependency (9 dummy) | 9 | 3.94 | 5.0e-5 | 0.0010 |
| Bỏ Major | 4 | 1.89 | 0.11 | 0.0002 |
| Bỏ Tool_Diversity | 1 | 0.01 | 0.90 | 0.0000 |

| Biến (điểm số so với one-hot) | df | F | p |
|---|---:|---:|---:|
| Year_of_Study | 3 | 81.7 | 1.2e-52 |
| Perceived_AI_Dependency | 8 | 4.30 | 3.5e-5 |
| Anxiety_Level_During_Exams | 8 | 3.43 | 6.0e-4 |

### 4.4 Diễn giải hệ số

Các hệ số dưới đây lấy trực tiếp từ bảng hệ số của mô hình. Hệ số là chênh lệch GPA dự đoán khi giữ các biến khác cố định. Với biến one-hot, hệ số so với nhóm tham chiếu. Hệ số ghi "Ridge" là của mô hình Ridge ở mục 3.2 (α = 268.3), lấy từ `outputs/ridge/tables/coef_path.csv`; biến liên tục được đổi về đơn vị gốc bằng SD mà pipeline dùng để chuẩn hóa. Vì Ridge có term tương tác, hệ số của Use Case và Prompt Skill là chênh lệch tại giờ AI trung bình của train, ở nhóm tham chiếu của biến còn lại (Prompt Advanced, hoặc Use Case Copywriting).

| Biến | Hệ số | Nguồn |
|---|---|---|
| `Pre_Semester_GPA` | +0.960 (Simple M03), +0.955 (Ridge), +0.962 (I3) GPA mỗi 1 điểm Pre GPA | Mọi mô hình |
| `Traditional_Study_Hours` | +0.0134 (Simple M02), +0.0136 (Ridge), +0.0137 (I3) GPA mỗi giờ | Simple, Ridge, I3 |
| `Weekly_GenAI_Hours` | -0.0013 GPA mỗi giờ (Simple M01). Ở Ridge và I3, độ dốc phụ thuộc Use Case (bảng dưới); Ridge có thêm Hc² = -0.00018 GPA/giờ², nên đường dự đoán cong xuống ở mức giờ cao | Simple, Ridge, I3 |
| Use Case: Direct Answer | -0.065 so với Copywriting (Ridge, Prompt Advanced) | Ridge |
| Use Case: Debugging | +0.112 so với Copywriting ở Prompt Advanced, nhưng chỉ +0.009 (Beginner) và +0.011 (Intermediate), vì term Debugging × Beginner = -0.103 và Debugging × Intermediate = -0.101 (Ridge) | Ridge |
| Prompt Skill: Beginner, Intermediate | -0.033 và -0.035 so với Advanced (Ridge, Use Case Copywriting) | Ridge |
| Year of Study | So với Freshman: Graduate +0.103, Senior +0.097, Junior +0.079, Sophomore +0.031 (Ridge) | Ridge |
| `Perceived_AI_Dependency` = 10 | +0.037 ở α = 0.01 (gần như OLS) bị co còn +0.010 (Ridge); mức hiếm, chỉ 138 mẫu | Ridge |
| `Anxiety_Level_During_Exams` = 10, 9 | -0.022 và -0.015 so với mức 1 (Ridge); các mức 2 - 8 có \|β\| ≤ 0.005 | Ridge |
| Major, Tool Diversity, Paid, Policy | Rất nhỏ: \|β\| ≤ 0.007 (Major), Tool +0.0008 mỗi công cụ, Paid +0.010, Strict_Ban -0.018 so với Actively_Encouraged (Ridge) | Ridge |

**Độ dốc theo giờ AI phụ thuộc Use Case (I3):** độ dốc của GPA dự đoán theo 1 giờ GenAI, ở từng tổ hợp Use Case × Prompt Skill:

| Use Case | Advanced | Intermediate | Beginner |
|---|---:|---:|---:|
| Copywriting | +0.0031 | +0.0023 | +0.0028 |
| Debugging | +0.0029 | +0.0021 | +0.0026 |
| **Direct Answer** | **-0.0128** | **-0.0136** | **-0.0131** |
| Ideation | +0.0037 | +0.0029 | +0.0033 |
| Summarizing | +0.0034 | +0.0026 | +0.0031 |

Ở nhóm Direct Answer, mỗi giờ AI thêm đi kèm GPA dự đoán giảm khoảng 0.013. Các nhóm còn lại có độ dốc dương nhưng rất nhỏ. Ridge cho cùng hình mẫu: tại giờ AI trung bình, ở Prompt Advanced, độ dốc là +0.0045 (Copywriting), +0.0052 (Debugging), -0.0107 (Direct Answer), +0.0056 (Ideation) và +0.0053 (Summarizing) GPA mỗi giờ. Điều này giải thích vì sao tương quan đơn của giờ AI với GPA gần 0: hai chiều ngược nhau triệt tiêu khi gộp chung.

![Độ dốc theo giờ AI (I3)](outputs/interaction/runs/20261124_220945_a68cb6d/figures/09_conditional_slopes.png)

**Elastic Net (hệ số chuẩn hóa), sắp theo độ lớn:**

1. `Pre_Semester_GPA` 0.458.
2. `Traditional_Study_Hours` 0.070.
3. Debugging 0.063.
4. H × Direct Answer -0.045.

H² có hệ số -0.023: đường GPA dự đoán theo giờ AI hơi cong xuống ở mức giờ cao. Hình what-if bên dưới cho thấy cùng xu hướng. Đường Direct Answer giảm mạnh khi giờ AI tăng; các Use Case khác gần phẳng. Trục x của hình kéo tới 40 giờ/tuần, nên đây là kịch bản giả định ở một hồ sơ cố định.

![What-if Elastic Net](outputs/elastic_net/figures/12_what_if_response_curves.png)

### 4.5 Chẩn đoán phần dư

RMSE thấp chưa cho biết mô hình sai ở đâu, và với đủ biến thể thì một mô hình luôn fit tốt được dữ liệu đã thấy.
Nhóm kiểm tra phần dư của Ridge (mô hình dùng để diễn giải ở mục 4.4, có clip) trên validation, không dùng test.
Số liệu và hình tạo bằng `scripts/residual_diagnostics.py`; RMSE tính lại đúng 0.14788.

![Phần dư của Ridge trên validation](reports/figures/F60_ridge_residual_diagnostics.png)

- Phân phối phần dư: trung bình +0.005, SD 0.148, skewness -0.06, excess kurtosis 0.14.
  Q-Q plot bám sát đường chuẩn; 95.5% phần dư nằm trong ±0.3 điểm GPA.
- Không lệch có hệ thống theo nhóm: độ lệch trung bình theo Use Case nằm trong ±0.014, theo Prompt Skill trong ±0.010, theo phần tư giờ AI trong ±0.020.
- Phương sai gần không đổi: ở vùng dự đoán dưới 3.8 (chưa chạm trần), RMSE từng khoảng chỉ dao động từ 0.155 đến 0.162.
  Hồi quy bình phương phần dư theo giá trị dự đoán có R² = 0.005.
- Giới hạn ở trần 4.0: 713 sinh viên validation (9.5%) có GPA đúng bằng 4.0 và bị dự đoán thấp hơn trung bình 0.068.
  Phần dư dương bị chặn bởi đường "4 - dự đoán" (đường chéo ở góc phải hình trái), nên ở vùng dự đoán 3.5 - 3.8 phần dư lệch dương (+0.027).
  Mô hình tuyến tính không biểu diễn trần, và clip chỉ đưa dự đoán về miền hợp lệ.

| Nhóm | n | Độ lệch TB | RMSE |
|---|---:|---:|---:|
| Copywriting | 1,761 | +0.0045 | 0.1411 |
| Debugging | 1,869 | +0.0142 | 0.1484 |
| **Direct Answer** | 942 | +0.0058 | **0.1651** |
| Ideation | 1,640 | +0.0013 | 0.1488 |
| Summarizing | 1,288 | -0.0035 | 0.1416 |
| GPA thực tế < 4.0 | 6,787 | -0.0016 | 0.1510 |
| GPA thực tế = 4.0 | 713 | +0.0682 | 0.1140 |

Direct Answer là nhóm có sai số lớn nhất (0.165 so với 0.141 - 0.149 ở bốn nhóm còn lại), và cũng là nhóm có độ dốc giờ AI âm ở mục 4.4.
Báo cáo chưa tìm nguyên nhân, nên hệ số của nhóm này đáng tin kém hơn các nhóm còn lại.
Phần dư chỉ kiểm tra giả định tuyến tính và phương sai của mô hình.
Nó không chứng minh hiệu ứng có thật ngoài bộ dữ liệu synthetic này.

---

## 5. Kết luận

Phần này chỉ tổng hợp từ các nhận xét và kết luận đã viết trong notebook của từng mô hình.

**Theo từng mô hình:**

| Mô hình | Kết luận rút ra |
|---|---|
| Simple LR | Giờ GenAI riêng lẻ có khả năng giải thích tuyến tính rất hạn chế (R² gần 0); Pre GPA là biến dự đoán mạnh nhất. Clip chỉ đưa dự đoán về miền hợp lệ; metric tốt hơn là do phép chiếu, không phải do học được hệ số tốt hơn. |
| Ridge | Với n = 35,000 và đa cộng tuyến thấp đến vừa phải (54 term, VIF lớn nhất 9.57), Ridge không cải thiện RMSE so với OLS trên cùng tập đặc trưng (kém khoảng 0.001). Clip ở 4.0 có tác dụng lớn hơn việc chọn Ridge hay OLS. Phần cải thiện lớn so với OLS chỉ có main effects đến từ Hc² và các term tương tác, không phải từ phạt L2. Lợi ích của L2 là hệ số ít dao động hơn, rõ nhất ở các term Use Case × Prompt Skill (SD giảm 42 - 48%) và các mức hiếm. Ridge hợp lý khi cần hệ số nhóm hiếm và hệ số tương tác ít dao động, chấp nhận chúng bị kéo về 0. |
| Interaction | I3 được chọn vì I4 chỉ cải thiện rất nhỏ so với việc thêm 2 term (parsimony). I3 cũng dễ trình bày độ dốc theo Use Case và Prompt Skill hơn. |
| Piecewise | Tương tác với Use Case (S4) và Use Case × Prompt Skill (S6) cho cải thiện lớn nhất. Hinge cho các điểm số chỉ cải thiện nhỏ. S6 tốt nhất. Clip (S6+) giảm thêm sai số mà không đổi hệ số. |
| Polynomial | Bậc 4 là tối ưu ở cả hai phiên bản; bậc 5 - 6 quá khớp và tăng sai số validation. Nhóm D (tâm lý) chỉ đóng góp điều chỉnh biên; Pre GPA và thói quen học tập đóng vai trò then chốt. |
| Elastic Net | Notebook chỉ nêu giới hạn: dữ liệu synthetic, thời điểm thu thập chưa xác thực, phạt theo từng cột dummy nên không tương đương chọn cả biến danh mục. |

**Ý chung xuyên suốt các mô hình:**

1. **Pre GPA quyết định phần lớn độ chính xác:** riêng biến này đã cho R² khoảng 0.86. Các mô hình đa biến tốt nhất chỉ nâng R² lên khoảng 0.91.
2. **Giờ AI chỉ có ích khi đi kèm mục đích sử dụng và kỹ năng prompt:** giờ AI đứng một mình gần như không dự đoán được GPA. Khi kết hợp với Use Case và Prompt Skill qua các term tương tác, RMSE giảm rõ (Interaction, Piecewise, Elastic Net, Ridge).
3. **Biến tâm lý đóng góp không đáng kể:** bỏ Anxiety hoặc cả nhóm D chỉ làm RMSE thay đổi ở mức 0.0001 - 0.0004 (Interaction, Polynomial, Elastic Net).
4. **Trần GPA 4.0 cần được xử lý:** mô hình tuyến tính dự đoán vượt 4.0 ở khoảng 4 - 6% số mẫu; clip về [0, 4] giảm sai số mà không đổi hệ số.
5. **Giới hạn:** dữ liệu synthetic và thời điểm đo các biến hành vi, tâm lý chưa được xác minh. Vì vậy các kết quả chỉ là liên hệ dự đoán trong mô hình, không khái quát cho sinh viên thật và không suy ra quan hệ nhân quả.

---

## 6. Ứng dụng

Nhóm xây dựng một web app bằng **Streamlit** (thư mục `app/`). App dùng lại 6 mô hình đã train và lưu trong `outputs/`, không train lại. App có ba trang, chọn ở thanh bên trái: **Tổng quan**, **Thử dự đoán** và **So sánh**.

### 6.1 Tính năng chính

| Yêu cầu của đề | Cách app đáp ứng |
|---|---|
| Nhập dữ liệu hoặc chỉnh feature để dự đoán | Trang **Thử dự đoán**: chọn 1 trong 6 mô hình, nhập hồ sơ sinh viên qua form 12 biến. Nút "Điền dữ liệu mẫu" lần lượt nạp một dòng của tập train. Với Simple, người dùng chọn thêm biến thể M01 - M05 và form chỉ còn đúng 1 biến. |
| Hiển thị kết quả rõ ràng | Ô "GPA dự đoán" hiện giá trị với 3 chữ số thập phân, cập nhật ngay khi đổi bất kỳ ô nào. Nếu dự đoán nằm ngoài [0, 4], app hiện cảnh báo và giữ nguyên giá trị (không clip). |
| Trực quan hóa ảnh hưởng của biến đầu vào | **Đường what-if**: chọn một biến (GPA trước kỳ, giờ tự học, giờ AI, số công cụ, mức phụ thuộc AI), cho biến đó chạy hết miền giá trị của train trong khi các biến khác giữ nguyên, rồi vẽ GPA dự đoán; chấm cam là hồ sơ hiện tại. Trang **So sánh** có thêm biểu đồ cột dự đoán của 6 mô hình cho cùng một hồ sơ và biểu đồ thực tế so với dự đoán trên validation. |
| Thống kê hiệu năng (tùy chọn) | Trang **So sánh**: bảng MAE, MSE, RMSE, R² của từng mô hình trên 7,500 dòng validation. |

### 6.2 Giao diện

![Trang Tổng quan](docs/images/app/app_01_tong_quan.png)

*Hình 6.1. Trang Tổng quan: số mô hình đã tải được (6/6), số biến đầu vào và mô tả ngắn của từng mô hình.*

![Form nhập hồ sơ](docs/images/app/app_02_nhap_lieu.png)

*Hình 6.2. Trang Thử dự đoán: chọn mô hình (ở đây là Piecewise) và nhập hồ sơ theo ba nhóm biến.*

![Kết quả và đường what-if](docs/images/app/app_03_du_doan_what_if.png)

*Hình 6.3. Kết quả dự đoán và đường what-if theo giờ dùng AI. Hồ sơ này cho GPA dự đoán 4.381 > 4 nên app hiện cảnh báo ngoài miền.*

![So sánh cùng hồ sơ](docs/images/app/app_04_so_sanh_ho_so.png)

*Hình 6.4. Trang So sánh: dự đoán của 6 mô hình cho cùng một hồ sơ, dạng biểu đồ cột và bảng. Ảnh chụp trước khi cập nhật mô hình Ridge, nên dòng Ridge là số của mô hình cũ.*

![Bảng hiệu năng](docs/images/app/app_05_hieu_nang.png)

*Hình 6.5. Bảng MAE, MSE, RMSE, R² trên validation. Simple không được chấm vì artifact của Simple đã fit trên train + validation. Ảnh chụp trước khi cập nhật mô hình Ridge: dòng Ridge (RMSE 0.1607) là số cũ; mô hình Ridge hiện tại cho RMSE 0.1504 (mục 6.4).*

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
| `Year_of_Study` | Năm học | Danh sách | 5 mức (Năm nhất ... Sau đại học) |
| `Major_Category` | Nhóm ngành | Danh sách | 5 mức |
| `Primary_Use_Case` | Mục đích dùng AI | Danh sách | 5 mức |
| `Prompt_Engineering_Skill` | Kỹ năng viết prompt | Danh sách | 3 mức |
| `Institutional_Policy` | Quy định của trường | Danh sách | 3 mức |
| `Paid_Subscription` | Có thuê bao trả phí | Danh sách | Có / Không |

Danh sách hiển thị nhãn tiếng Việt nhưng truyền giá trị gốc của dữ liệu vào mô hình.

**Đầu ra:**

- GPA dự đoán của mô hình đang chọn (một số thực, không clip).
- Đường what-if của biến đang khảo sát.
- Trang So sánh: dự đoán của cả 6 mô hình cho cùng hồ sơ, và bảng metric trên validation.

### 6.4 Cách app dùng mô hình đã train

1. **Nạp mô hình:** app giữ danh sách 6 file `.joblib` do notebook lưu. Mỗi file là cả pipeline (tiền xử lý + mô hình). App nạp mỗi file một lần (cache) và thử dự đoán một dòng ngay khi nạp; mô hình nào lỗi sẽ được báo ở thanh bên.
2. **Dự đoán:** form tạo một DataFrame 1 dòng với đúng tên cột gốc, rồi gọi `predict` của pipeline. Việc chuẩn hóa, one-hot, tạo hinge hay term tương tác đều nằm trong pipeline, nên app không lặp lại bước tiền xử lý.
3. **Xử lý riêng:**
   - Piecewise: app nạp bản S6 one-hot ở mục 3.4. Năm học và Quy định của trường được truyền nguyên nhãn gốc, pipeline tự one-hot.
   - Ridge: app nạp mô hình ở mục 3.2 (α = 268.3); Hc² và 14 term tương tác do pipeline tự tạo. App tắt bước clip trong bộ nhớ để dự đoán thô, file `.joblib` không bị sửa.
4. **Dữ liệu:** app chỉ đọc train (miền giá trị của form, dữ liệu mẫu) và validation (bảng metric). App kiểm tra SHA-256 của hai file trước khi dùng. App **không đọc tập test**.
5. **Khác biệt với mục 4:** app tính metric trên validation **không clip**. Vì vậy số của Piecewise (RMSE 0.14607), Elastic Net (0.15008) và Polynomial (0.15636) khớp bảng 4.1, còn Ridge (0.15043) và Interaction (0.15069) cao hơn bảng 4.1 (0.14788 và 0.14758), vì bảng 4.1 dùng bản có clip. Trên validation, Ridge không clip dự đoán vượt 4.0 ở 393 dòng (5.24%). App cũng cho MAE của Polynomial trên validation là 0.12206, số mà notebook Polynomial chưa xuất.

### 6.5 Video demo

Video demo: *(gắn link sau)*

---

## 7. Tài liệu tham khảo

1. L. Jadon, *AI Impact on Students*, Kaggle Datasets, phiên bản 1, giấy phép CC0-1.0. https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *Journal of Machine Learning Research*, 12, 2825-2830, 2011.
3. G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*, 2nd ed., Springer, 2021. https://www.statlearning.com/
4. E. K. Amanda và N. Hendrastuty (2026). Prediksi IPK berdasarkan pola Generative AI, prompt engineering, dan jam belajar menggunakan machine learning. *Manufaktur*, 4(3), 125-139. https://journal.aritekin.or.id/index.php/Manufaktur/article/download/1794/1845/11547
5. C. Amponsah, B. Kyiewu và L. Bessa-Simmons (2026). *Journal of Educational Technology and Online Learning*, 9(3), 568-581. doi:10.31681/jetol.1991829
6. R. Echambadi và J. D. Hess (2007). Mean-centering does not alleviate collinearity problems in moderated multiple regression models. *Marketing Science*. doi:10.1287/mksc.1060.0263
7. I. Guyon và A. Elisseeff (2003). An introduction to variable and feature selection. *Journal of Machine Learning Research*, 3, 1157-1182.
8. T. Hastie, R. Tibshirani và J. Friedman (2009). *The Elements of Statistical Learning*, 2nd ed., Springer.
9. D. Iacobucci et al. (2016). Mean centering helps alleviate "micro" but not "macro" multicollinearity. *Behavior Research Methods*, 48(4), 1308-1317.
10. J. A. Nelder (1977). A reformulation of linear models. *Journal of the Royal Statistical Society A*, 140(1), 48-77.
11. S. S. Stevens (1946). On the theory of scales of measurement. *Science*, 103(2684), 677-680.
12. Thư viện dùng trong code: NumPy, pandas, Matplotlib, seaborn, SciPy, statsmodels, joblib (phiên bản trong `requirements.txt`).

*(Nhóm bổ sung các tài liệu lý thuyết đã tham khảo khi viết notebook.)*

---

## Phụ lục: Vấn đề cần nhóm xác nhận trước khi nộp

| # | Vấn đề | Ảnh hưởng tới report |
|---|---|---|
| 1 | **Polynomial:** `metrics.json` ghi "Ridge bậc 4, α = 50"; `model_lock.json` ghi α = 0.0001, val MSE 0.024449 (khớp dòng Lasso bậc 4, Version 2); markdown notebook ghi Ridge α = 50 và "Ridge kiểm soát phương sai vượt trội", trong khi bảng cho thấy Lasso bậc 4 có val MSE thấp nhất. Notebook không có output đã chạy. | Report tạm ghi "bậc 4, Version 2", dùng số val từ `model_lock.json` và số test từ `metrics.json`. Cần người làm Polynomial xác nhận loại phạt và α. |
| 2 | **Interaction:** MAE và R² trên test không còn (cell bảng test bị lỗi; chỉ còn RMSE trong tiêu đề hình). `outputs/interaction/metrics.json` là bản cũ, không clip. | Bảng 4.2 thiếu MAE, R² của Interaction. Cần file metrics test của lần chạy `20261124_220505`. |
| 3 | **Elastic Net:** số test lấy từ lần chạy lại notebook với `LAB_GROUP_SPLIT_APPROVED=yes`; repo vẫn ghi "not executed". Notebook chưa ghi rõ mô hình chọn là Lasso (l1_ratio = 1.0). | Nhóm cần chạy lại notebook với biến này và commit, để số trong report khớp repo. |
| 4 | **Chính sách clip không đồng nhất:** Ridge và Interaction clip; Simple và Piecewise (S6 / S6+) có cả hai bản; Polynomial, Elastic Net không clip. | Đã ghi cột "Clip" trong bảng 4.1. So sánh giữa các mô hình cần đọc kèm cột này. |
| 5 | **Fit trước khi test khác nhau:** Simple và Interaction fit lại trên train + val; các mô hình khác chỉ fit trên train. | Đã ghi cột "Fit trên" trong bảng 4.2. |
| 6 | **Piecewise: file của bản ordinal vẫn nằm trong repo.** Bản one-hot đã chạy test và cả hai app đã chuyển sang bản này. Các file `outputs/piecewise/metrics.json`, `model_lock.json`, `models/s6_train_only.joblib` và `tables/` vẫn là bản ordinal 52 term, không còn được app hay report dùng. | Report chỉ dùng bản one-hot (số bản ordinal chỉ để đối chiếu ở ghi chú 4.2). Nhóm có thể giữ làm lịch sử hoặc xóa cho gọn. |
| 7 | **Kế hoạch Feature Engineering (`docs/requirements/`) khác bản cài đặt:** Polynomial kế hoạch chỉ Hc², Pc², Hc³ nhưng cài đặt dùng đa thức đầy đủ trên 4 biến liên tục; Piecewise thêm S5, S6 ngoài kế hoạch. Ridge đã chạy đúng kế hoạch E0 + E1 + E2 (mục 6.3 notebook) và app đã chuyển sang bản này. | Đã ghi rõ ở mục 2.5 và phần Feature Engineering của từng mô hình. |
| 8 | **Ảnh chụp app cũ:** Hình 6.4 và 6.5 chụp trước khi cập nhật mô hình Ridge, nên dòng Ridge trong hai ảnh là số cũ. | Chú thích hai hình đã ghi rõ. Nên chụp lại hai trang này trước khi nộp. |
