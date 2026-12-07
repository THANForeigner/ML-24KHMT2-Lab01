Interaction Linear Regression
1. Cơ sở lựa chọn (Data-driven)
• EDA (T25, T26, F36) khảo sát Use Case × Prompt Skill và cho thấy cần xem xét sự khác biệt giữa các subgroup. Trung bình nhóm chưa điều chỉnh cho Pre GPA và các biến khác, nên chưa chứng minh interaction có ý nghĩa thống kê.
• EDA (F33–F38) khảo sát AI Hours theo Prompt Skill, Major, Study Hours và Pre GPA. Main-effects OLS giả định độ dốc AI Hours giống nhau giữa các nhóm; interaction cho phép kiểm tra giả định này.
• EDA (T33–T35) đề xuất AI_Prompt_Interaction bằng Hc nhân reference-coded prompt dummy, giữ main effects. Đây là cơ sở trực tiếp để triển khai interaction; EDA chưa báo cáo validation RMSE của mô hình interaction hoàn chỉnh.
Mục tiêu: kiểm tra liệu mối liên hệ giữa AI Hours, mục đích sử dụng và kỹ năng prompt với Post GPA có thay đổi theo nhóm sinh viên hay không; không diễn giải thành tác động nhân quả.
2. Feature Engineering Groups
Shared raw input: A + B + C + D theo tab Attribute chọn (12 feature gốc). D là nhóm ablation; loại Exam Anxiety nếu chưa có tại thời điểm dự đoán.
E0 – Shared preprocessing: reference-coded One-Hot Encoding và centering continuous variables fit trong train/CV. Đặt Hc = centered AI Hours, Pc = centered Pre GPA, Sc = centered Traditional Study Hours, Ui = Use Case dummy, Kj = Prompt Skill dummy.
E2 – Interaction Features (trọng tâm): Hc × Kj (2 terms, kiểm tra AI Hours theo prompt); Hc × Ui (4 terms, kiểm tra độ dốc theo mục đích); Ui × Kj (8 terms, kiểm tra tổ hợp mục đích và kỹ năng). Tổng 14 terms ưu tiên.
E2 mở rộng: Hc × Pc (1 term, năng lực ban đầu); Hc × Sc (1 term, hành vi học tập). Tổng tối đa 16 terms trong danh sách này.
Giữ main effects và ưu tiên tương tác hai chiều. Không tự nhân các mức ordinal dạng số vì chưa có interval-scale evidence.
E1 – Polynomial và E3 – Piecewise: không dùng trong benchmark Interaction riêng để cô lập đóng góp của tương tác; có thể kết hợp trong Ridge/Elastic Net. Không yêu cầu nhập interaction terms vào UI.

