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

Bài toán: Dự đoán `Post_Semester_GPA` (GPA cuối học kỳ, thang 0 - 4) của sinh viên từ 12 biến gốc về học tập, cách sử dụng Generative AI, bối cảnh chính sách và tâm lý người học. Target là số liên tục, nên đây là bài toán hồi quy có giám sát.

Động lực: Sinh viên dùng GenAI ngày càng nhiều.
Nhóm muốn biết thói quen dùng AI có liên quan thế nào đến GPA cuối kỳ, khi đã biết các yếu tố học tập quen thuộc.
Kết quả dùng để dự đoán GPA cuối kỳ của một sinh viên từ hồ sơ học tập và thói quen dùng AI, và để so sánh GPA dự đoán giữa các nhóm sử dụng AI.
Người dùng là sinh viên và những người quan tâm đến việc học có dùng AI; app ở mục 6 cho nhập hồ sơ và xem dự đoán.
Kết quả chỉ mô tả liên hệ trong dữ liệu, không diễn giải nhân quả.

Mục tiêu dự đoán chung: dự đoán `Post_Semester_GPA` trên thang [0, 4] càng chính xác càng tốt.
Cả 6 mô hình giải cùng bài toán này và được đánh giá bằng bốn chỉ số MAE, MSE, RMSE và R² (mục 4), trên cùng tập kiểm thử.

**Câu hỏi nghiên cứu:**

- RQ1: các đặc trưng dùng GenAI đóng góp thêm bao nhiêu năng lực dự đoán so với nền tảng học tập truyền thống (`Pre_Semester_GPA`, `Traditional_Study_Hours`)?
- RQ2: quan hệ giữa `Weekly_GenAI_Hours` và GPA là tuyến tính đồng nhất, phi tuyến, hay phụ thuộc vào mục đích sử dụng (`Primary_Use_Case`) và kỹ năng viết prompt (`Prompt_Engineering_Skill`)?

Đầu vào: 12 biến, chia 4 nhóm. Người dùng chỉ nhập 12 biến này; các đặc trưng thêm (bình phương, tương tác, ...) do mô hình tự tạo.

**Nhóm A: Academic Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Pre_Semester_GPA` | Số | GPA đầu kỳ, cùng thang đo với target |
| `Traditional_Study_Hours` | Số | Giờ tự học không dùng AI, làm nền để đo đóng góp của nhóm AI |
| `Year_of_Study` | One-hot | Có thứ tự, nhưng không giả định khoảng cách giữa các năm bằng nhau |
| `Major_Category` | One-hot | Kiểm soát khác biệt giữa các ngành học |

Nhóm này làm nền: phải có nó thì mới tách được phần đóng góp riêng của nhóm AI.

**Nhóm B: AI Usage Features**

| Feature | Xử lý | Lý do lựa chọn |
|---|---|---|
| `Weekly_GenAI_Hours` | Số | Biến trọng tâm của RQ1 và RQ2 |
| `Primary_Use_Case` | One-hot | Biến của RQ2: mục đích dùng AI |
| `Prompt_Engineering_Skill` | One-hot | Biến của RQ2: kỹ năng viết prompt |
| `Tool_Diversity` | Số | Xem số công cụ AI có đóng góp thêm không |
| `Paid_Subscription` | 0/1 | Xem việc dùng bản AI trả phí có giúp dự đoán không |

Trong nhóm này, số giờ dùng AI, mục đích dùng và kỹ năng prompt là ba biến được quan tâm nhiều nhất.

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
Vì vậy một số mô hình được huấn luyện thêm một bản không có Anxiety để so sánh.

Đầu ra: một giá trị GPA dự đoán.

---

## 2. Dữ liệu

### 2.1 Nguồn dữ liệu

- Bộ dữ liệu: *AI Impact on Students*, Kaggle, `laveshjadon/ai-impact-on-students` (https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students).
- Tính chất: dữ liệu synthetic (nhân tạo), giấy phép CC0-1.0, phiên bản 1.
- Kích thước: 50,000 dòng × 16 cột.
- Target: `Post_Semester_GPA`.
- Nghiên cứu khác trên cùng dataset: Amanda & Hendrastuty (2026) và Amponsah et al. (2026) cũng loại `Skill_Retention_Score` và `Burnout_Risk_Level` vì hai biến này đo sau học kỳ. Amponsah et al. (2026) coi dữ liệu là synthetic và không diễn giải nhân quả.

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

- Use Case: Debugging 24.5%, Copywriting 24.1%, Ideation 21.4%, Summarizing 17.3%, Direct Answer 12.6%.
- Prompt Skill: Beginner 36.9%, Intermediate 35.5%, Advanced 27.6%.
- Ngành: STEM 30.0%, Business 25.0%, Humanities 20.1%, Medical 12.9%, Arts 12.0%.
- Chính sách: Allowed_With_Citation 50.5%, Actively_Encouraged 29.9%, Strict_Ban 19.6%.
- Trả phí: 42.4%.

### 2.3 Tiền xử lý

Chất lượng dữ liệu: kiểm tra toàn bộ 50,000 dòng cho kết quả:

- 0 ô thiếu.
- 0 dòng trùng lặp.
- 0 giá trị không hợp lệ.
- Các bước chuẩn hóa khoảng trắng và chữ hoa/thường không làm thay đổi dòng nào.

Vì vậy dữ liệu không cần làm sạch thêm.

Outlier: theo quy tắc IQR, `Weekly_GenAI_Hours` có 5.23% giá trị vượt ngưỡng trên, `Pre_Semester_GPA` có 0.67% và `Post_Semester_GPA` có 0.68%. Đây là các giá trị hợp lệ trong miền của biến, nên nhóm giữ lại và không xóa tự động.

Loại biến rò rỉ thông tin: bốn cột sau không đưa vào ma trận X:

| Cột | Lý do |
|---|---|
| `Student_ID` | Chỉ là định danh |
| `GPA_Change` | Bằng Post GPA trừ Pre GPA, tức suy ra trực tiếp từ target |
| `Skill_Retention_Score` | Đo sau học kỳ, không có sẵn lúc dự đoán |
| `Burnout_Risk_Level` | Đo sau học kỳ, không có sẵn lúc dự đoán |

EDA còn ghi nhận rằng thời điểm đo của nhóm D chưa được xác minh.
Riêng `Anxiety_Level_During_Exams` có rủi ro rò rỉ cao, vì mức lo âu khi thi chưa tồn tại nếu dự đoán trước kỳ thi.
Vì lý do này, một số mô hình làm thêm bản bỏ biến Anxiety hoặc bỏ cả nhóm D (ablation) để so sánh.

Chia tập: dữ liệu chia 70/15/15 thành 35,000 train / 7,500 validation / 7,500 test, seed 42.
Cả 6 mô hình dùng chung một split, phân tầng theo 10 khoảng phân vị của `Post_Semester_GPA` để phân phối GPA giữa ba tập tương đương nhau.
Test chỉ dùng một lần sau khi đã chốt mô hình.

![Số mẫu mỗi tập](reports/figures/F55_sample_counts_across_splits.png)

Mã hóa và chuẩn hóa: mọi bước học tham số đều fit trên train, bên trong `Pipeline`, để không rò rỉ sang validation và test:

- Biến định danh: One-Hot Encoding, bỏ mức đầu làm mức tham chiếu.
- Biến số: chuẩn hóa `StandardScaler` với các mô hình có phạt hệ số (Ridge, Polynomial, Elastic Net); chỉ trừ tâm hoặc giữ đơn vị gốc với các mô hình OLS để dễ đọc hệ số.
- Biến thứ bậc (Year, Dependency, Anxiety): mã hóa one-hot, trừ Simple M05 (giữ như số) và Dependency, Anxiety của Piecewise (dùng như điểm số, mục 3.4).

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
| Quy tắc 1-SE | SE của RMSE qua 5 fold là độ lệch chuẩn chia căn 5. Trong các cấu hình có RMSE không vượt mức tốt nhất cộng 1 SE, chọn cấu hình đơn giản nhất (ít term nhất hoặc phạt mạnh nhất). Nguồn: Hastie et al. (2009, §7.10), James et al. (2021, §6.1.3). |
| Kiểm định F lồng nhau | So sánh hai mô hình, trong đó mô hình lớn có thêm một nhóm term; p cho biết nhóm term có giảm sai số hay không (James et al., 2021, §3.2.2). |
| Partial R², đóng góp có điều kiện | Tỉ lệ sai số bình phương còn lại mà một nhóm term giải thích thêm khi các term khác đã có trong mô hình. Partial R² đo độ lớn của đóng góp, còn p chỉ cho biết đóng góp có khác 0 hay không. |
| CV ghép cặp | So sánh hai mô hình trên cùng 5 fold, tính chênh lệch RMSE theo từng fold. |
| Tính phân cấp (hierarchy) | Khi có term tương tác, ví dụ H × U, thì vẫn giữ các main effect H và U trong mô hình. |
| Mean baseline | Mô hình luôn đoán bằng GPA trung bình của train. |
| OLS thăm dò | Các mô hình OLS chạy thử trong EDA, không phải mô hình cuối. |

### 2.4 Trực quan hóa

Phân phối các biến số: `Weekly_GenAI_Hours` lệch phải rõ (skewness 1.61): đa số sinh viên dùng dưới 12 giờ/tuần (Q3 = 11.73), nhưng có đuôi dài tới 40 giờ. Các biến còn lại gần đối xứng.

![Phân phối biến số](reports/figures/F06_numerical_histograms.png)

Phân phối target: Post GPA lệch trái (skewness -0.69) và dồn ở trần 4.0: 3,371 dòng train (9.63%) có GPA đúng bằng 4.0. Đường hồi quy tuyến tính vì thế có thể dự đoán vượt 4.0, nên nhiều mô hình phải cân nhắc việc cắt (clip) dự đoán về miền [0, 4].

![Phân phối Post GPA](reports/figures/F12_post_gpa_distribution.png)

Pre GPA và Post GPA: hai biến có quan hệ gần tuyến tính, các điểm bám sát đường chéo.

![Pre vs Post GPA](reports/figures/F16_pre_vs_post_gpa_with_identity_line.png)

Tương quan với target: `Pre_Semester_GPA` có tương quan cao nhất (Pearson 0.926, Spearman 0.916). Biến thứ hai là `Traditional_Study_Hours` (Pearson 0.134). Các biến về AI có tương quan rất nhỏ: GenAI Hours -0.019, Tool Diversity 0.026, Dependency -0.009 (Spearman).

![Tương quan với Post GPA](reports/figures/F22_feature_correlation_with_post_gpa.png)

Giờ dùng AI và GPA: gần như không có liên hệ tuyến tính đơn lẻ (Spearman 0.008).

![Giờ AI vs GPA](reports/figures/F24_ai_hours_vs_gpa_linear_and_binned_trend.png)

**GPA theo Use Case và Prompt Skill:**

- Theo Use Case: nhóm Debugging có GPA trung bình cao nhất (3.397), nhóm Direct Answer thấp nhất (3.294).
- Theo Prompt Skill: nhóm Advanced cao hơn (3.388) so với Beginner (3.337) và Intermediate (3.333).

![GPA theo Use Case](reports/figures/F27_post_gpa_by_primary_use_case.png)
![GPA theo Prompt Skill](reports/figures/F28_post_gpa_by_prompt_skill.png)

Tổ hợp Use Case × Prompt Skill: Heatmap cho thấy chênh lệch GPA giữa các mức Prompt Skill không giống nhau ở mọi Use Case. Đây là gợi ý để thử các thành phần tương tác ở mục 3.

![Heatmap Use Case x Prompt Skill](reports/figures/F36_use_case_and_prompt_skill_heatmap.png)

Đa cộng tuyến: VIF lớn nhất chỉ 2.77 (`Major_Category_STEM`), condition number sau chuẩn hóa là 4.32, tức đa cộng tuyến giữa các biến gốc thấp.

![VIF](reports/figures/F41_vif_comparison.png)

Sàng lọc tương tác: nhóm thử 25 cặp tương tác bậc hai để có căn cứ chọn term ở mục 3.
Mỗi cặp được thêm riêng vào OLS 12 biến gốc (5-fold CV RMSE trên train khoảng 0.1601) và đo bằng mức giảm CV RMSE (ΔRMSE).

| Cặp tương tác | CV RMSE | ΔRMSE | p-value |
|---|---:|---:|---:|
| Giờ AI × Use Case | 0.15379 | 0.00630 | < 0.001 |
| Use Case × Prompt Skill | 0.15690 | 0.00320 | < 0.001 |
| Giờ AI × Dependency | 0.15957 | 0.00053 | < 0.001 |
| Giờ tự học × Use Case | 0.15985 | 0.00025 | < 0.001 |
| Pre GPA × Prompt Skill | 0.16001 | 0.00008 | < 0.001 |

Chỉ hai cặp giảm RMSE rõ: giờ AI × Use Case (0.0063) và Use Case × Prompt Skill (0.0032).
Cặp thứ ba giảm 0.0005, các cặp còn lại dưới 0.00025.
Với n = 35,000, gần như mọi p-value đều nhỏ hơn 0.001, nên căn cứ chọn tương tác là ΔRMSE.


### 2.5 Nhóm Feature Engineering dùng chung

Cả nhóm dùng chung một bộ đầu vào thô và bốn nhóm đặc trưng dẫn xuất E0 - E3.
Mỗi mô hình chọn tổ hợp nhóm phù hợp với giả thuyết của mình (mục 3).
Các đặc trưng E0 - E3 do pipeline tự tạo và fit trên train (hoặc trong từng fold CV); người dùng app chỉ nhập 12 biến gốc.

Đầu vào thô dùng chung: 12 biến thuộc nhóm A + B + C + D (mục 1).
Nhóm D là nhóm ablation: `Anxiety_Level_During_Exams` có rủi ro rò rỉ cao về thời điểm đo, nên các mô hình làm thêm bản bỏ Anxiety (hoặc bỏ cả nhóm D) cho trường hợp biến này chưa có lúc dự đoán.

**Ký hiệu:**

- H = `Weekly_GenAI_Hours`, P = `Pre_Semester_GPA`, S = `Traditional_Study_Hours`.
- Hc = H - mean_train(H); Pc, Sc định nghĩa tương tự (trừ tâm bằng mean của train).
- U = 4 cột dummy của `Primary_Use_Case`; K = 2 cột dummy của `Prompt_Engineering_Skill` (mã hóa theo mức tham chiếu).

| Nhóm | Đặc trưng | Số term thêm | Cơ sở từ EDA |
|---|---|---:|---|
| **E0 - Tiền xử lý chung** | Chọn cột; One-Hot Encoding bỏ mức tham chiếu; trừ tâm biến liên tục; `StandardScaler` với mô hình có phạt hệ số. Fit trên train/CV. | 0 (12 biến gốc thành 39 term) | Ma trận thiết kế full rank 40/40, VIF lớn nhất 2.77 |
| **E1 - Polynomial** | Hc², Pc², Hc³ | 1 - 3 | Mean GPA Change theo 4 nhóm giờ AI tăng rồi giảm; thêm Hc² giảm RMSE validation của OLS thăm dò từ 0.15711 xuống 0.15632; 9.63% train có Post GPA = 4.0 |
| **E2 - Interaction** | Hc × K (2), Hc × U (4), U × K (8), tổng 14 term; thêm Hc × Pc, Hc × Sc (2 term) | 14 - 16 | GPA trung bình khác nhau theo Use Case, Prompt Skill và theo tổ hợp của hai biến; xu hướng theo giờ AI khác nhau giữa các nhóm; bảng sàng lọc ở mục 2.4 |
| **E3 - Piecewise / Spline** | Hinge max(0, H - k) với knot k = 2.39, 5.78, 11.73 giờ (phân vị 25/50/75% của train); hinge max(0, P - kP) với kP chọn bằng CV | 3 (+1) | 4 nhóm giờ AI cân bằng số mẫu, mean GPA Change khác nhau giữa các nhóm; H lệch phải, skewness 1.61 |

**Quy ước tạo đặc trưng:**

| Quy ước | Căn cứ |
|---|---|
| Không đưa H thô cùng Hc vào mô hình có intercept | Hc = H - hằng số, nên cột Hc là tổ hợp tuyến tính của cột H và cột 1; ma trận thiết kế mất full rank. |
| Không tạo lũy thừa trên cột dummy | Với d ∈ {0, 1} thì d² = d, cột mới trùng cột cũ. |
| Không dùng Total_Study_Hours = H + S cùng H và S; không tạo AI_Study_Ratio | Total là tổ hợp tuyến tính chính xác của H và S. Thay H, S bằng Total thì ép hai biến cùng hệ số, trái với dữ liệu: S là +0.0137 GPA/giờ, còn độ dốc của H đổi dấu theo Use Case (mục 4.4). AI_Study_Ratio không được thử vì EDA không gợi ý giả thuyết cho nó. |
| Giữ main effect khi thêm tương tác hoặc bậc cao | Tính phân cấp (James et al., 2021, §3.3.2): thiếu main effect thì hệ số tương tác phụ thuộc mức tham chiếu được chọn. Elastic Net giữ 5 term tương tác mà bỏ main effect tương ứng, nên hệ số EN3 cần đọc thận trọng ở các term này. |
| Biến thứ bậc (Year, Dependency, Anxiety) mã hóa one-hot, không nhân như số | F-test (mô hình điểm số lồng trong one-hot) bác bỏ giả định các mức cách đều: Year F = 81.7 (p = 1.2e-52), Dependency F = 4.30 (p = 3.5e-5), Anxiety F = 3.43 (p = 6.0e-4). |
| Không loại biến chỉ vì tương quan biên thấp | Giờ AI có Pearson -0.019 với target, nhưng nhóm term H × U có partial R² 0.078, lớn nhất trong các nhóm term ở bảng F-test (mục 4.3). |
| Trừ tâm biến liên tục | Trừ tâm không đổi dự đoán hay độ khớp. Nó giảm tương quan giữa Hc và Hc² (VIF cặp 7.83 → 2.33) nhưng không đổi đa cộng tuyến của cả mô hình. Lý do dùng: hệ số main effect đọc được là độ dốc tại giờ AI trung bình của train. |
| Chọn mô hình ít term hơn khi sai số tương đương | Quy tắc 1-SE (mục 2.3). |

**Nhóm đặc trưng từng mô hình dùng:**

| Mô hình | E0 | E1 | E2 | E3 |
|---|---|---|---|---|
| Simple LR | Không (1 biến gốc, đơn vị gốc) | Không | Không | Không |
| Ridge | Có | Hc² | 14 term | Không |
| Interaction | Có (chỉ trừ tâm, không scale) | Không | 14 term (I1 - I3), 2 term (I4) | Không |
| Piecewise | Có | Không | H và các hinge × U (S4), U × K (S6) | 3 hinge giờ AI (S2), hinge Pre GPA (S3), hinge Tool Diversity, Dependency, Anxiety (S5) |
| Polynomial | Có | Đa thức bậc 1 - 6 trên 4 biến liên tục (mục 3.5) | Không | Không |
| Elastic Net | Có | Hc² (EN2) | 14 term (EN3) | Không |

---

## 3. Thiết kế mô hình

Sáu mô hình cùng giải một bài toán (mục 1) và dùng chung split ở mục 2.3.
Chúng khác nhau ở giả thuyết về dạng hàm số: đơn biến (Simple), có phạt L2 (Ridge), có tương tác (Interaction), từng đoạn (Piecewise), đa thức (Polynomial) và chọn biến thưa (Elastic Net).
Cả sáu đều tuyến tính theo hệ số hồi quy.
Interaction và Elastic Net chọn cấu hình bằng 5-fold CV trên train và quy tắc 1-SE (mục 2.3).
Ridge chọn α bằng quy tắc 1-SE trên validation, nên RMSE validation của Ridge không còn là ước lượng độc lập cho α.
Piecewise chọn S6 vì có CV và validation RMSE thấp nhất, Polynomial chọn theo validation MSE thấp nhất.
Test không tham gia chọn mô hình và chỉ dùng một lần ở cuối.
Kiểm định F lồng nhau (mục 2.3) trên train báo cáo đóng góp có điều kiện của từng nhóm term; kết quả ở mục 4.3.
Với n = 35,000, hiệu ứng rất nhỏ vẫn cho p nhỏ, nên p luôn đọc kèm partial R² và ΔCV RMSE.
Chênh lệch RMSE 0.0001 điểm GPA chỉ bằng 0.0025% thang [0, 4] và nhỏ hơn nhiều so với SE qua 5 fold (khoảng 0.0009), nên không đủ để xếp hạng hai mô hình.

| Mô hình | Trả lời RQ | Biến thể đã thử | Cách chọn | Mô hình chọn |
|---|---|---|---|---|
| Simple LR | RQ1: riêng giờ AI giải thích được bao nhiêu | M01 - M05, mỗi mô hình 1 biến; không clip và có clip [0, 4] | Validation RMSE | M03 (Pre GPA) |
| Ridge | RQ1: đóng góp của các term AI trên nền 54 term; độ ổn định của hệ số | E0 + E1 + E2 (54 term, có Anxiety), 50 giá trị α | Quy tắc 1-SE trên validation | α = 268.3 |
| Interaction | RQ2: phụ thuộc Use Case, Prompt Skill | I0 - I4: thêm dần các tương tác | CV RMSE (sau clip); quy tắc 1-SE | I3 (53 term) |
| Piecewise | RQ2: phi tuyến theo giờ AI | S0 - S6: thêm dần hinge và tương tác; S6 không clip và có clip | CV và validation RMSE | S6 (56 term) |
| Polynomial | RQ2: phi tuyến | Bậc 1 - 6 × OLS / Ridge / Lasso; không có nhóm D và có nhóm D | Validation MSE thấp nhất | Lasso α = 0.0001, bậc 4, có nhóm D |
| Elastic Net | RQ1, RQ2: term nào có đóng góp có điều kiện | EN1 - EN3; lưới α × l1_ratio | 5-fold CV; quy tắc 1-SE | EN3, α = 0.001, l1_ratio = 1.0 (Lasso) |

### 3.1 Simple Linear Regression

- Ý tưởng: mỗi mô hình chỉ dùng một biến gốc, làm baseline dễ giải thích cho câu hỏi "một biến riêng lẻ giải thích được bao nhiêu biến thiên của GPA".
- Cơ sở từ EDA:
  - Quan sát: `Pre_Semester_GPA` tương quan rất mạnh với target (Pearson 0.926, Spearman 0.916) và là biến duy nhất chắc chắn có trước học kỳ.
    Các biến về AI có tương quan biên gần 0: giờ AI (Pearson -0.019), Tool Diversity (0.026), Dependency (Spearman -0.009).
  - Phép thử và kết quả: OLS thăm dò chỉ dùng Pre GPA đã đạt RMSE validation 0.18234, so với 0.49518 khi luôn đoán bằng mean train và 0.27569 khi đoán Post GPA = Pre GPA.
    Vì vậy mô hình một biến là baseline hợp lý.
- Đặc trưng: một biến gốc, giữ đơn vị gốc, không dùng E0 - E3: M01 giờ AI, M02 giờ tự học, M03 Pre GPA, M04 Tool Diversity, M05 Dependency.
- Biến thể và cách chọn: mỗi mô hình có bản không clip và bản cắt dự đoán về [0, 4]; clip chỉ áp dụng sau khi dự đoán nên hai bản cùng hệ số.
  Fit OLS trên train, đánh giá bằng 5-fold CV và validation, chọn RMSE validation thấp nhất.
- Mô hình chọn: M03 (Pre GPA) ở cả hai bản.

### 3.2 Ridge Regression

- Ý tưởng: thêm phạt L2 vào OLS đa biến để co hệ số, kiểm tra xem hệ số của các term tương quan và các mức hiếm có ổn định hơn mà RMSE không kém OLS quá 1 SE hay không.
  Có 5 mức có dưới 1,000 mẫu, ít nhất là `Perceived_AI_Dependency` = 10 với 138 mẫu.
- Cơ sở từ EDA:
  - Quan sát: 12 biến gốc có VIF lớn nhất 2.77.
    Ma trận 54 term (thêm Hc² và 14 tương tác) có VIF lớn nhất 9.57 và 7 term có VIF trên 5.
  - Giả thuyết và phép thử: phạt L2 giảm độ dao động của hệ số.
    So sánh Ridge với OLS trên cùng 54 term; bootstrap 200 lần trên train để đo SD của hệ số.
  - Kết quả: giả thuyết đúng một nửa.
    SD giảm ở 53/54 hệ số (8 term U × K giảm 42 - 48%, Dependency = 10 giảm 71%), nhưng RMSE validation kém OLS 0.00101 (SE ghép cặp 0.00015).
    Nhóm dùng Ridge để diễn giải hệ số (mục 4.4) và trong app vì hệ số ổn định hơn.
- Đặc trưng: đủ 12 biến, có `Anxiety_Level_During_Exams`: 39 cột main effect, cộng Hc² và 14 term tương tác (Hc × U, Hc × K, U × K), tổng 54 term, cùng tập ứng viên EN3 của Elastic Net.
  Cột liên tục được chuẩn hóa `StandardScaler` để mức phạt L2 không phụ thuộc đơn vị đo (độ lệch chuẩn giữa các biến gốc chênh nhau từ 0.48 đến 8.3); cột 0/1 giữ nguyên.
  Không dùng Pc², để cùng tập với Elastic Net.
- Biến thể và cách chọn: quét 50 giá trị α theo thang log từ 0.01 đến 100,000, ước lượng SE của RMSE bằng 500 lần bootstrap trên validation.
  Chọn α lớn nhất có RMSE không vượt RMSE nhỏ nhất cộng 1 SE.
- Mô hình chọn: α = 268.3, fit trên train, có clip 4.0; đây cũng là mô hình dùng trong app.

### 3.3 Interaction Linear Regression

- Ý tưởng: cùng số giờ dùng AI nhưng GPA dự đoán có thể khác nhau tùy mục đích sử dụng và kỹ năng prompt.
  Thành phần tương tác cho phép độ dốc theo giờ AI thay đổi giữa các nhóm.
  Kết quả không được diễn giải thành tác động nhân quả.
- Cơ sở từ EDA:
  - Quan sát: GPA trung bình chênh tới 0.103 giữa các Use Case và 0.055 giữa các mức Prompt Skill.
    Ở hình dưới, độ dốc theo giờ AI của nhóm Advanced dương, nhóm Beginner gần phẳng (trung bình chưa điều chỉnh theo biến khác).
    Bảng sàng lọc ở mục 2.4 cho thấy H × U và U × K giảm CV RMSE rõ nhất.
  - Giả thuyết: độ dốc giờ AI khác nhau theo Prompt Skill (H × K); khác nhau theo Use Case (H × U); chênh lệch giữa các Use Case phụ thuộc Prompt Skill (U × K).
  - Phép thử: thêm lần lượt I0 → I4, so sánh CV ghép cặp trên cùng fold, chọn theo 1-SE; F-test lồng nhau cho từng bước.
  - Kết quả: H × K gần như không giảm sai số (CV giảm 0.00001, partial R² 0.0005), nên không có ý nghĩa thực tế.
    H × U và U × K được giữ: CV giảm 0.0064 và 0.0032, cải thiện ở 5/5 fold, partial R² 0.078 và 0.042 (chi tiết ở mục 4.3).
    Khi đã có H × U, độ dốc giữa các mức Prompt Skill trong cùng Use Case chỉ chênh tối đa 0.0008 GPA/giờ (mục 4.4).
- Đặc trưng: đủ 12 biến, one-hot, chỉ trừ tâm biến liên tục (không chia độ lệch chuẩn) để hệ số đọc theo GPA mỗi giờ.
  I1 - I3 thêm dần 14 term (Hc × K, Hc × U, U × K), I4 thêm Hc × Pc và Hc × Sc.
  Không dùng Hc² hay hinge, để tách riêng đóng góp của tương tác.

![GPA theo giờ AI ở từng mức Prompt Skill](reports/figures/F33_ai_hours_vs_gpa_by_prompt_skill.png)

- Biến thể và cách chọn:

| Cấu hình | Thêm | Số term |
|---|---|---:|
| I0 | Main effects | 39 |
| I1 | H × K | 41 |
| I2 | + H × U | 45 |
| **I3** | + U × K | **53** |
| I4 | + H × P, H × S | 55 |

  Dùng 5-fold CV trên train với dự đoán clip về [0, 4], chọn theo quy tắc 1-SE (SE ≈ 0.0009).
  I4 có CV RMSE thấp nhất (0.147461); I3 (0.147486) nằm trong ngưỡng 1-SE và ít hơn 2 term.
  I3 so với I4 có paired t-test p = 0.18 và BIC thấp hơn (-133536 so với -133533).
  Hai bản ablation: I3 bỏ Anxiety, I3 bỏ cả nhóm D.
- Mô hình chọn: I3 (53 term).

![CV RMSE I0 - I4](outputs/interaction/runs/20261124_220945_a68cb6d/figures/05_cv_rmse.png)

### 3.4 Piecewise Linear Regression

- Ý tưởng: giờ AI lệch phải và GPA có trần, nên một đường thẳng duy nhất có thể không đủ.
  Mô hình dùng hinge max(0, x - k) để độ dốc đổi sau mỗi knot k, trong khi đường vẫn liên tục và mô hình vẫn tuyến tính theo hệ số.
- Cơ sở từ EDA:
  - Quan sát: mean GPA Change theo 4 nhóm giờ AI là 0.187, 0.205, 0.229, 0.189.
    Giờ AI lệch phải (skewness 1.61); 9.63% train có Post GPA = 4.0.
  - Giả thuyết: độ dốc theo giờ AI đổi tại một số ngưỡng; độ dốc theo Pre GPA đổi ở vùng GPA cao.
  - Phép thử: S0 → S6 trên cùng 5 fold, so sánh ghép cặp.
    Knot giờ AI đặt ở phân vị 25/50/75% của train (2.39, 5.78, 11.73 giờ) để mỗi đoạn có khoảng 8,750 mẫu; mô hình không ước lượng vị trí knot.
    Knot Pre GPA chọn bằng CV trong phân vị 50/75/90%.
  - Kết quả: phần cải thiện lớn nhất đến từ tương tác (giờ AI × Use Case giảm CV RMSE 0.0075, U × K giảm 0.0034).
    Hinge giờ AI chỉ giảm 0.0012 và 0.0002, nhưng ổn định ở 5/5 fold (chi tiết ở mục 4.3).
- Đặc trưng: đủ 12 biến, giữ đơn vị gốc, không scale.
  Ngành, Use Case, Prompt Skill, Year và Policy mã hóa one-hot.
  Dependency và Anxiety dùng như điểm số (một hệ số mỗi biến, S5 thêm hinge cho hai biến này); đây là ngoại lệ so với quy ước one-hot ở mục 1 và 2.5.

![Mean GPA Change theo 4 nhóm giờ AI](reports/figures/F32_gpa_change_by_ai_usage_hours.png)

- Biến thể và cách chọn: mỗi bước xây trên bước trước.

| Cấu hình | Thêm | Số term |
|---|---|---:|
| S0 | OLS baseline | 23 |
| S1 | 1 hinge giờ AI tại median | 24 |
| S2 | 3 hinge giờ AI tại phân vị 25/50/75% (2.39 / 5.78 / 11.73 giờ) | 26 |
| S3 | + 1 hinge Pre GPA, knot chọn bằng CV (phân vị 75% = 3.52) | 27 |
| S4 | + giờ AI và các hinge × Use Case | 43 |
| S5 | + hinge cho Tool Diversity, Dependency, Anxiety | 48 |
| **S6** | + Use Case × Prompt Skill | **56** |
| S6 có clip | S6, clip dự đoán về [0, 4] (không fit lại) | 56 |

  Dùng 5-fold CV trên train, cùng fold cho mọi cấu hình, rồi đối chiếu với validation.
  S6 có CV và validation RMSE thấp nhất trong S0 - S6.
  S6 có clip dùng đúng mô hình S6, chỉ clip sau khi dự đoán, để tách tác động của clip khỏi tác động của đặc trưng.
- Mô hình chọn: S6 (56 term), fit trên train, không clip; đây cũng là mô hình dùng trong app.

### 3.5 Polynomial Regression

- Ý tưởng: bắt quan hệ phi tuyến bằng mở rộng đa thức, đồng thời khảo sát đánh đổi bias - variance khi tăng bậc.
- Cơ sở từ EDA:
  - Quan sát: Pearson giữa giờ AI và Post GPA là -0.019, nhưng mean GPA Change theo nhóm giờ tăng rồi giảm.
    Thêm Hc² vào OLS thăm dò giảm RMSE validation từ 0.15711 xuống 0.15632; 9.63% train có Post GPA = 4.0.
  - Giả thuyết: quan hệ với các biến liên tục có độ cong; tăng bậc giảm sai số đến khi phương sai lấn át.
  - Phép thử: bậc 1 - 6 × OLS/Ridge/Lasso, chọn theo validation; F-test bỏ Hc² khỏi mô hình 54 term.
  - Kết quả: giả thuyết đúng.
    Hc² có đóng góp có điều kiện nhỏ nhưng có thật (partial R² 0.011, mục 4.3).
    Validation RMSE giảm đến bậc 4 (0.15636) rồi tăng ở bậc 5 - 6.
    Bậc 4 vẫn kém I3 (RMSE validation Raw 0.15069), có thể do mô hình đa thức không có tương tác với biến phân loại.
- Đặc trưng: `PolynomialFeatures` bậc 1 - 6 trên 4 biến liên tục (Pre GPA, Study Hours, giờ AI, Tool Diversity), gồm cả lũy thừa và tích chéo giữa chúng (ví dụ Pc × Hc, Hc² × Sc).
  Quy trình là chuẩn hóa, sinh đa thức, rồi chuẩn hóa lại; không áp dụng đa thức trên dummy.
  Ở bậc 4 có 69 term đa thức, cộng 34 cột dummy và `Paid_Subscription` thành 104 đặc trưng.
  Vì vậy mô hình chọn chứa cả tương tác giữa các biến liên tục, không chỉ Hc² và Pc².

![Quan hệ tuyến tính và bậc 2 giữa giờ AI và Post GPA](reports/figures/F53_linear_vs_polynomial_relationship.png)

- Biến thể và cách chọn: bậc 1 - 6, mỗi bậc thử OLS, Ridge và Lasso, trên hai tập biến: không có nhóm D (nhóm A + B + C, 10 biến) và có nhóm D (12 biến).
  5-fold CV trên train đo RMSE trung bình; mô hình chọn là mô hình có validation MSE thấp nhất.
- Mô hình chọn: Lasso α = 0.0001, bậc 4, có nhóm D (104 đặc trưng sau mở rộng).

![Bias-variance theo bậc](outputs/polynomial/figures/05_bias_variance_tradeoff.png)

### 3.6 Elastic Net

Mô hình chọn có l1_ratio = 1.0, nên thực chất là Lasso thuần (chỉ phạt L1), không trộn L1 và L2.

- Ý tưởng: kết hợp phạt L1 (đưa hệ số về 0, tức tự chọn biến) và L2 (co hệ số) để kiểm tra có giảm được số term mà vẫn giữ RMSE không.
  Khi thêm Hc² và các term tương tác, số cột tăng và các cột tương quan với nhau.
- Cơ sở từ EDA:
  - Quan sát: One-hot tạo 39 term, riêng Dependency và Anxiety chiếm 18 (46.2%).
    Pre GPA có Pearson 0.926, các biến AI có tương quan biên gần 0.
  - Giả thuyết: một phần trong 54 term không có đóng góp có điều kiện; phạt L1 loại được chúng mà CV RMSE không tăng quá 1 SE.
  - Phép thử: lưới α × l1_ratio, chọn cấu hình thưa nhất trong 1 SE; đếm số fold chọn mỗi term.
  - Kết quả: giả thuyết đúng.
    Mô hình chọn giữ 35/54 hệ số và nằm trong ngưỡng 1-SE; 26 term được chọn ở cả 5 fold, 11 term không fold nào chọn (ví dụ Hc × Beginner và các mức Anxiety 4, 5).
    F-test độc lập cho cùng kết luận với Tool_Diversity (p = 0.90) và Major (p = 0.11).
- Đặc trưng: tập ứng viên EN3 gồm E0, Hc² (EN2) và 14 term Hc × U, Hc × K, U × K, tổng 54 term.
  Đủ 12 biến, trừ tâm biến liên tục, rồi chuẩn hóa toàn bộ ma trận bằng `StandardScaler` fit trong từng fold.
  Main effects luôn nằm trong tập ứng viên; phạt L1 + L2 chọn từng cột đã mã hóa, không tự động loại cả nhóm biến.
  Tính phân cấp được kiểm tra sau khi chọn (mục 4.3).
- Biến thể và cách chọn:

| Cấu hình | Thêm | Số term |
|---|---|---:|
| EN1 | Main effects | 39 |
| EN2 | EN1 + Hc² | 40 |
| **EN3** | EN2 + H × U, H × K, U × K | **54** |
| EN3 bỏ Anxiety | Ablation | 45 |

  Lưới α ∈ {0.0001, 0.001, 0.01, 0.1, 1, 10} × l1_ratio ∈ {0.1, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0}, 5-fold CV trên train, chọn cấu hình thưa nhất có CV RMSE trong 1 SE của mức tốt nhất.
  CV tốt nhất là α = 0.0001 (CV RMSE 0.149642, khoảng 51 hệ số khác 0).
  Mô hình chọn là α = 0.001 (CV RMSE 0.149782, 35/54 hệ số khác 0), nằm trong ngưỡng 1-SE (0.15052; SE 0.00088) và thưa hơn.
  Quy tắc 1-SE là tiêu chí duy nhất.
  Cấu hình chọn có paired t-test p = 0.039 so với cấu hình CV tốt nhất, và trong các cấu hình thỏa 1-SE, BIC thấp nhất là α = 0.001, l1_ratio = 0.5 (-132624, so với -132588 của cấu hình chọn).
- Mô hình chọn: EN3, α = 0.001, l1_ratio = 1.0 (Lasso), 35/54 hệ số khác 0.

![Heatmap CV RMSE theo alpha và l1_ratio](outputs/elastic_net/figures/05_hyperparameter_heatmap.png)

---

## 4. Đánh giá và so sánh

**Metric:**

- MAE: trung bình trị tuyệt đối sai số, tính theo điểm GPA.
- MSE: trung bình bình phương sai số.
- RMSE: căn bậc hai của MSE, cùng đơn vị với GPA, phạt sai số lớn mạnh hơn MAE.
- R²: tỉ lệ biến thiên của GPA mà mô hình giải thích được. R² = 1 là hoàn hảo; R² = 0 là ngang với việc luôn đoán bằng giá trị trung bình.

Cả 6 mô hình được fit lại trên train (n = 35,000) và đánh giá trên cùng validation và test.
Các bảng dùng dự đoán Raw (chưa cắt) để cùng điều kiện cho 6 mô hình; cột cuối là RMSE sau khi cắt dự đoán về [0, 4] (Clipped).

### 4.1 So sánh trên validation (n = 7,500)

| Mô hình | MAE | MSE | RMSE | R² | RMSE Clipped |
|---|---:|---:|---:|---:|---:|
| **Piecewise S6** | **0.11629** | **0.02133** | **0.14607** | **0.91378** | **0.14486** |
| Elastic Net EN3 | 0.11947 | 0.02252 | 0.15008 | 0.90897 | 0.14725 |
| Ridge, α = 268.3 | 0.11979 | 0.02263 | 0.15043 | 0.90855 | 0.14788 |
| Interaction I3 | 0.11991 | 0.02271 | 0.15069 | 0.90823 | 0.14758 |
| Polynomial (Lasso α = 0.0001, bậc 4) | 0.12206 | 0.02445 | 0.15636 | 0.90119 | 0.15603 |
| Simple M03 | 0.14473 | 0.03492 | 0.18687 | 0.85887 | 0.18577 |

### 4.2 Kết quả trên test (n = 7,500)

| Mô hình | MAE | MSE | RMSE | R² | RMSE Clipped |
|---|---:|---:|---:|---:|---:|
| **Piecewise S6** | **0.11548** | **0.02102** | **0.14497** | **0.91504** | **0.14362** |
| Elastic Net EN3 | 0.11886 | 0.02226 | 0.14919 | 0.91003 | 0.14602 |
| Ridge, α = 268.3 | 0.11915 | 0.02234 | 0.14946 | 0.90970 | 0.14659 |
| Interaction I3 | 0.11954 | 0.02253 | 0.15011 | 0.90892 | 0.14669 |
| Polynomial (Lasso α = 0.0001, bậc 4) | 0.12146 | 0.02416 | 0.15545 | 0.90232 | 0.15508 |
| Simple M03 | 0.14438 | 0.03426 | 0.18509 | 0.86152 | 0.18393 |

Số dự đoán vượt 4.0 trên test (Raw): Piecewise 302 (4.03%), Elastic Net 447 (5.96%), Ridge 429 (5.72%), Polynomial 240 (3.20%).

**Nhận xét chung:**

- Cả 6 mô hình đều vượt xa mean baseline: RMSE giảm từ 0.497 xuống còn 0.145 - 0.185.
- Thứ hạng Raw giống nhau trên validation và test: Piecewise S6, Elastic Net EN3, Ridge, Interaction I3, Polynomial, Simple M03.
- Piecewise S6 tốt nhất, hơn mô hình thứ hai khoảng 0.004 RMSE ở cả hai tập.
  Elastic Net, Ridge và Interaction I3 chênh nhau dưới 0.001 RMSE (validation 0.15008, 0.15043, 0.15069; test 0.14919, 0.14946, 0.15011), cùng cỡ SE của CV, nên coi là gần ngang nhau.
- Clip giảm RMSE validation từ 0.0003 (Polynomial) đến 0.0031 (Interaction I3).
  Sau clip, thứ tự giữa Elastic Net, Interaction I3 và Ridge đổi chỗ nhưng chênh lệch vẫn dưới 0.001, và Piecewise vẫn đứng đầu.
- RMSE test của mọi mô hình thấp hơn validation một chút, nên không thấy dấu hiệu overfit.
- Bốn mô hình đứng đầu đều có tương tác giữa Use Case và Prompt Skill.

### 4.3 So sánh trong từng mô hình

**Simple LR (validation, không clip):**

| Mô hình | Biến | RMSE | R² |
|---|---|---:|---:|
| M01 | Giờ AI | 0.49724 | 0.0008 |
| M02 | Study Hours | 0.49224 | 0.0208 |
| **M03** | **Pre GPA** | **0.18687** | **0.8589** |
| M04 | Tool Diversity | 0.49722 | 0.0009 |
| M05 | AI Dependency | 0.49740 | 0.0001 |

Chỉ M03 giải thích được phần lớn biến thiên. Bốn mô hình còn lại gần như ngang mean baseline. Clip chỉ thay đổi M03, vì đây là mô hình duy nhất có dự đoán vượt 4.0 (364 dòng validation, 4.85%). Clip giảm RMSE validation của M03 từ 0.18687 xuống 0.18576, và RMSE test giảm khoảng 0.62%.

**Ridge (54 term, có clip 4.0):**

| Mô hình | α | Val RMSE | Val R² | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| OLS trên cùng 54 term | - | **0.14687** | **0.91283** | **0.14553** | **0.91439** |
| **Ridge** | 268.3 | 0.14788 | 0.91162 | 0.14659 | 0.91314 |

- Chọn α: khi α đi từ 0.01 đến 10, RMSE validation gần như không đổi (0.14687 - 0.14690) và bằng OLS; từ α = 1000 RMSE tăng rõ (0.15089).
  Quy tắc 1-SE (SE = 0.00119, ngưỡng 0.14805) chọn α = 268.3.
- Ridge không thắng OLS trên cùng tập đặc trưng: kém OLS 0.00101 trên validation (SE ghép cặp 0.00015) và 0.00106 trên test.
  Cải thiện đến từ đặc trưng chứ không phải từ phạt L2: OLS với 39 main effect có RMSE validation 0.15773, thêm Hc² và 14 term tương tác giảm xuống 0.14687.
  Clip ở 4.0 có tác dụng lớn hơn việc chọn Ridge hay OLS: giảm RMSE validation của Ridge từ 0.15043 xuống 0.14788.
- Hệ số ổn định hơn: qua 200 lần bootstrap train, Ridge giảm SD ở 53/54 hệ số; 8 term U × K giảm 42 - 48%, Dependency = 10 giảm 71%.
  Ma trận 54 term vẫn full rank, VIF lớn nhất 9.57.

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
| S6 có clip | 0.14474 | 0.14487 |

- Hai bước giảm RMSE nhiều nhất là S3 → S4 (thêm tương tác giờ AI × Use Case, giảm 0.0075 CV RMSE) và S5 → S6 (thêm Use Case × Prompt Skill, giảm 0.0034). S6 tốt hơn S5 ở cả 5 fold.
- Các hinge của giờ AI (S1, S2) và của các điểm số (S5) chỉ cải thiện rất nhỏ.
- Knot Pre GPA: phân vị 75% (3.52) có CV RMSE 0.15681, tốt hơn phân vị 50% (0.15765) và 90% (0.15689) nhưng chênh với 90% rất nhỏ.
- Clip: clip về [0, 4] giảm thêm khoảng 0.0012 RMSE trên cả CV và validation, không đổi hệ số.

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
| EN3 bỏ Anxiety | 45 | 31 | 0.15019 | 0.90884 |

- EN3 tốt hơn OLS I3 không clip 0.0006 RMSE, trong khi chỉ giữ 35 hệ số khác 0.
- Thêm Hc² (EN2) cải thiện ít; thêm các tương tác (EN3) cải thiện rõ.
- Bỏ Anxiety chỉ làm RMSE tăng 0.0001.
- Có 5 term tương tác được giữ trong khi main effect tương ứng (Ideation, Summarizing_Reading) bị đưa về 0. Mô hình vì thế không giữ đúng tính phân cấp (hierarchy).

**Kiểm định F lồng nhau (train, n = 35,000):**

Mô hình đầy đủ gồm 54 term của Ridge/EN3.
Cột partial R² cho biết độ lớn thực của từng nhóm term.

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

Các hệ số dưới đây lấy trực tiếp từ bảng hệ số của mô hình.
Hệ số là chênh lệch GPA dự đoán khi giữ các biến khác cố định.
Với biến one-hot, hệ số so với nhóm tham chiếu.
Hệ số ghi "Ridge" là của mô hình Ridge ở mục 3.2 (α = 268.3); biến liên tục được đổi về đơn vị gốc bằng SD mà pipeline dùng để chuẩn hóa.
Vì Ridge có term tương tác, hệ số của Use Case và Prompt Skill là chênh lệch tại giờ AI trung bình của train, ở nhóm tham chiếu của biến còn lại (Prompt Advanced, hoặc Use Case Copywriting).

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

Độ dốc theo giờ AI phụ thuộc Use Case (I3): độ dốc của GPA dự đoán theo 1 giờ GenAI, ở từng tổ hợp Use Case × Prompt Skill:

| Use Case | Advanced | Intermediate | Beginner |
|---|---:|---:|---:|
| Copywriting | +0.0031 | +0.0023 | +0.0028 |
| Debugging | +0.0029 | +0.0021 | +0.0026 |
| **Direct Answer** | **-0.0128** | **-0.0136** | **-0.0131** |
| Ideation | +0.0037 | +0.0029 | +0.0033 |
| Summarizing | +0.0034 | +0.0026 | +0.0031 |

Ở nhóm Direct Answer, mỗi giờ AI thêm đi kèm GPA dự đoán giảm khoảng 0.013.
Các nhóm còn lại có độ dốc dương nhưng rất nhỏ.
Ridge cho cùng hình mẫu: tại giờ AI trung bình, ở Prompt Advanced, độ dốc là +0.0045 (Copywriting), +0.0052 (Debugging), -0.0107 (Direct Answer), +0.0056 (Ideation) và +0.0053 (Summarizing) GPA mỗi giờ.
Điều này giải thích vì sao tương quan đơn của giờ AI với GPA gần 0: hai chiều ngược nhau triệt tiêu khi gộp chung.

![Độ dốc theo giờ AI (I3)](outputs/interaction/runs/20261124_220945_a68cb6d/figures/09_conditional_slopes.png)

### 4.5 Chẩn đoán phần dư

RMSE chưa cho biết mô hình sai ở đâu.
Nhóm kiểm tra phần dư của Ridge (mô hình dùng để diễn giải ở mục 4.4, có clip) trên validation, không dùng test.
RMSE tính lại đúng 0.14788.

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

**RQ1: các đặc trưng GenAI chỉ đóng góp thêm một phần nhỏ so với nền học tập.**
Chỉ với `Pre_Semester_GPA`, OLS đạt RMSE validation 0.18234 và R² 0.864.
Thêm các biến học tập còn lại (Study Hours, Year, Major) giảm RMSE xuống 0.16256 và R² lên 0.892.
Thêm nhóm AI cùng các biến còn lại giảm RMSE xuống 0.15711 và R² lên 0.899, tức RMSE giảm 0.0054 và R² tăng 0.007; bước này thêm cả nhóm B, C và D.
Khi giờ AI đi cùng Use Case và Prompt Skill qua các term tương tác, R² lên khoảng 0.91: Interaction I3 đạt 0.908 (RMSE 0.15069) và Piecewise S6 đạt 0.914 (RMSE 0.14607), cùng ở dự đoán Raw trên validation.
Phần lớn năng lực dự đoán đến từ Pre GPA và nền học tập; nhóm AI đóng góp nhiều hơn khi được dùng qua tương tác (RQ2) so với khi chỉ đưa vào dạng main effect.

**RQ2: quan hệ giữa giờ AI và GPA không tuyến tính đồng nhất; nó phụ thuộc chủ yếu vào Use Case và gần như không phụ thuộc Prompt Skill.**
Phi tuyến có nhưng nhỏ: Hc² có partial R² 0.011 (mục 4.3), và hinge giờ AI chỉ giảm CV RMSE 0.0012 và 0.0002 (Piecewise).
Phụ thuộc Use Case: giờ AI × Use Case giảm CV RMSE 0.0063, lớn nhất trong 25 cặp ở bảng sàng lọc (mục 2.4).
Độ dốc theo giờ AI ở Direct Answer khoảng -0.013 GPA/giờ, còn các Use Case khác dương rất nhỏ (+0.002 đến +0.004 GPA/giờ; mục 4.4).
Gần như không phụ thuộc Prompt Skill: giờ AI × Prompt Skill chỉ giảm CV RMSE 0.000013.
Direct Answer cũng là nhóm có sai số lớn nhất (RMSE 0.165, mục 4.5), nên kết luận cho nhóm này kém chắc chắn hơn.

**Theo từng mô hình:**

| Mô hình | Kết luận rút ra |
|---|---|
| Simple LR | Giờ GenAI riêng lẻ có khả năng giải thích tuyến tính rất hạn chế (R² gần 0); Pre GPA là biến dự đoán mạnh nhất. Clip chỉ đưa dự đoán về miền hợp lệ, hệ số không đổi, nên metric tốt hơn là nhờ phép chiếu. |
| Ridge | Với n = 35,000 và đa cộng tuyến thấp đến vừa phải (54 term, VIF lớn nhất 9.57), Ridge không cải thiện RMSE so với OLS trên cùng tập đặc trưng (kém khoảng 0.001). Clip ở 4.0 có tác dụng lớn hơn việc chọn Ridge hay OLS. Phần cải thiện lớn so với OLS chỉ có main effects đến từ Hc² và các term tương tác. Lợi ích của L2 là hệ số ít dao động hơn, rõ nhất ở các term Use Case × Prompt Skill (SD giảm 42 - 48%) và các mức hiếm. Ridge hợp lý khi cần hệ số nhóm hiếm và hệ số tương tác ít dao động, chấp nhận chúng bị kéo về 0. |
| Interaction | I3 được chọn vì I4 chỉ cải thiện rất nhỏ so với việc thêm 2 term (parsimony). I3 cũng dễ trình bày độ dốc theo Use Case và Prompt Skill hơn. |
| Piecewise | Tương tác với Use Case (S4) và Use Case × Prompt Skill (S6) cho cải thiện lớn nhất. Hinge cho các điểm số chỉ cải thiện nhỏ. S6 tốt nhất. Clip (S6 có clip) giảm thêm sai số mà không đổi hệ số. |
| Polynomial | Mô hình chọn là Lasso α = 0.0001, bậc 4, có nhóm D. Bậc 4 là tối ưu ở cả hai tập biến (không có và có nhóm D); bậc 5 - 6 quá khớp và tăng sai số validation. Nhóm D (tâm lý) chỉ đóng góp điều chỉnh biên; Pre GPA và thói quen học tập là các biến dự đoán chính. |
| Elastic Net | Mô hình chọn giữ 35/54 hệ số mà RMSE vẫn trong 1 SE của mô hình tốt nhất, nên nhiều term không có đóng góp có điều kiện. l1_ratio = 1.0 nên thực chất là Lasso. Phạt theo từng cột dummy làm 5 term tương tác được giữ trong khi main effect tương ứng bị đưa về 0, vi phạm tính phân cấp. |

**Ý chung xuyên suốt các mô hình:**

1. Biến tâm lý đóng góp không đáng kể: bỏ Anxiety hoặc cả nhóm D chỉ làm RMSE thay đổi ở mức 0.0001 - 0.0004 (Interaction, Polynomial, Elastic Net).
2. Trần GPA 4.0 cần được xử lý: mô hình tuyến tính dự đoán vượt 4.0 ở khoảng 3 - 6% số mẫu; clip về [0, 4] giảm sai số mà không đổi hệ số.
3. Giới hạn: dữ liệu synthetic và thời điểm đo các biến hành vi, tâm lý chưa được xác minh.
   Vì vậy các kết quả chỉ là liên hệ dự đoán trong mô hình, không khái quát cho sinh viên thật và không suy ra quan hệ nhân quả.

---

## 6. Ứng dụng

Nhóm xây dựng một web app bằng Streamlit. App dùng lại 6 mô hình đã train và lưu sẵn, không train lại.
App có ba trang, chọn ở thanh bên trái: Tổng quan, Thử dự đoán và So sánh.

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

*Hình 6.4. Trang So sánh: dự đoán của 6 mô hình cho cùng một hồ sơ, dạng biểu đồ cột và bảng.*

![Bảng hiệu năng](docs/images/app/app_05_hieu_nang.png)

*Hình 6.5. Bảng MAE, MSE, RMSE, R² trên validation. Simple không được chấm vì artifact của Simple đã fit trên train + validation.*

### 6.3 Đầu vào và đầu ra

Đầu vào: 12 biến, giống tập biến của mô hình. Miền giá trị lấy từ tập train.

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

1. Nạp mô hình: app giữ danh sách 6 file `.joblib` do notebook lưu. Mỗi file là cả pipeline (tiền xử lý + mô hình). App nạp mỗi file một lần (cache) và thử dự đoán một dòng ngay khi nạp; mô hình nào lỗi sẽ được báo ở thanh bên.
2. Dự đoán: form tạo một DataFrame 1 dòng với đúng tên cột gốc, rồi gọi `predict` của pipeline. Việc chuẩn hóa, one-hot, tạo hinge hay term tương tác đều nằm trong pipeline, nên app không lặp lại bước tiền xử lý.
3. Xử lý riêng:
   - Piecewise: app nạp bản S6 one-hot ở mục 3.4. Năm học và Quy định của trường được truyền nguyên nhãn gốc, pipeline tự one-hot.
   - Ridge: app nạp mô hình ở mục 3.2 (α = 268.3); Hc² và 14 term tương tác do pipeline tự tạo. App tắt bước clip trong bộ nhớ để dự đoán thô, file `.joblib` không bị sửa.
4. Dữ liệu: app chỉ đọc train (miền giá trị của form, dữ liệu mẫu) và validation (bảng metric). App kiểm tra SHA-256 của hai file trước khi dùng. App không đọc tập test.
5. Khớp với mục 4: app tính metric trên validation không clip, nên số của app khớp cột RMSE (Raw) ở bảng 4.1: Piecewise 0.14607, Elastic Net 0.15008, Ridge 0.15043, Interaction 0.15069 và Polynomial 0.15636.
   Trên validation, Ridge không clip dự đoán vượt 4.0 ở 393 dòng (5.24%).

### 6.5 Video demo

Video demo: *(gắn link sau)*

---

## 7. Tài liệu tham khảo

1. L. Jadon, *AI Impact on Students*, Kaggle Datasets, phiên bản 1, giấy phép CC0-1.0. https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students
2. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *Journal of Machine Learning Research*, 12, 2825-2830, 2011.
3. G. James, D. Witten, T. Hastie, R. Tibshirani, *An Introduction to Statistical Learning*, 2nd ed., Springer, 2021. https://www.statlearning.com/
4. E. K. Amanda và N. Hendrastuty (2026). Prediksi IPK berdasarkan pola Generative AI, prompt engineering, dan jam belajar menggunakan machine learning. *Manufaktur*, 4(3), 125-139. https://journal.aritekin.or.id/index.php/Manufaktur/article/download/1794/1845/11547
5. C. Amponsah, B. Kyiewu và L. Bessa-Simmons (2026). *Journal of Educational Technology and Online Learning*, 9(3), 568-581. doi:10.31681/jetol.1991829
6. T. Hastie, R. Tibshirani và J. Friedman (2009). *The Elements of Statistical Learning*, 2nd ed., Springer.
7. Thư viện dùng trong code: NumPy, pandas, Matplotlib, seaborn, SciPy, statsmodels, joblib.
