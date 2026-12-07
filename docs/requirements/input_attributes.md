Shared Raw Input Features (Application)
12 feature gốc thuộc nhóm A–D là input schema chung cho mọi model. Group D chỉ hợp lệ trong kịch bản thông tin tâm lý đã có tại thời điểm dự đoán; các phiên bản không dùng D/Anxiety cần được huấn luyện riêng. Không yêu cầu nhập các derived features.
2.1. Nhóm A – Academic Features
Feature
Xử lý
Lý do lựa chọn
Pre_Semester_GPA
Linear
Pearson = 0,92641, là feature dự đoán mạnh nhất
Traditional_Study_Hours
Linear
Pearson = 0,13379; tương quan với GPA Change đạt 0,3775
Year_of_Study
One-Hot
Có thứ bậc nhưng chưa xác minh khoảng cách giữa các mức bằng nhau
Major_Category
One-Hot
Kiểm soát sự khác biệt giữa các ngành học

Đây nên là nhóm feature nền tảng của phần lớn mô hình. Nếu không kiểm soát các yếu tố học tập ban đầu, mô hình khó phân biệt giá trị dự đoán bổ sung của nhóm feature AI.
2.2. Nhóm B – AI Usage Features
Feature
Xử lý
Lý do lựa chọn
Weekly_GenAI_Hours
Numeric (raw input)
Feature trọng tâm, có dấu hiệu phi tuyến
Primary_Use_Case
One-Hot
Chênh lệch GPA trung bình giữa các nhóm đạt 0,10255
Prompt_Engineering_Skill
One-Hot
Advanced có GPA trung bình cao hơn hai nhóm còn lại
Tool_Diversity
Linear
Tương quan dương yếu, có thể kiểm tra đóng góp bổ sung
Paid_Subscription
Binary
Kiểm tra giá trị dự đoán của việc tiếp cận công cụ trả phí

Trong nhóm này, ba feature tôi ưu tiên nghiên cứu nhất là Weekly_GenAI_Hours, Primary_Use_Case và Prompt_Engineering_Skill.
2.3. Nhóm C – Contextual Features
Feature
Xử lý
Lý do lựa chọn
Institutional_Policy
One-Hot
Kiểm tra mối liên hệ giữa chính sách AI và kết quả dự đoán

Feature này phù hợp với mô hình đầy đủ hoặc mô hình regularization, nhưng chưa có đủ bằng chứng trong EDA để coi nó là feature quan trọng hàng đầu.
2.4. Nhóm D – Psychological Features
Feature
Xử lý
Lý do lựa chọn
Perceived_AI_Dependency
One-Hot
Spearman = -0,0094; cần đánh giá giá trị khi kết hợp các biến khác
Anxiety_Level_During_Exams
One-Hot
Spearman = -0,0135; có nguy cơ rò rỉ thông tin theo thời gian

Perceived_AI_Dependency là ứng viên cần đánh giá bằng ablation. Feature này có ý nghĩa về chủ đề nghiên cứu nhưng bằng chứng thống kê về khả năng dự đoán GPA khi xét riêng còn yếu.
Đối với Anxiety_Level_During_Exams, nên tạo hai phiên bản mô hình có và không có biến này để đánh giá đóng góp của nó. Không dùng cho dự đoán trước kỳ thi nếu thông tin chưa tồn tại tại thời điểm dự đoán.
