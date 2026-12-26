# DebateLens

Mở `index.html` bằng trình duyệt. Chatbot chạy offline và trả lời trực tiếp hai dạng câu hỏi.

- **Giảm giá** — Áo giá 250.000đ, giảm 20% thì còn bao nhiêu?
- **Chia đều** — Chia 29 quyển vở cho 4 bạn. Mỗi bạn được mấy quyển và còn dư bao nhiêu?

Đổi số liệu để thử câu hỏi của bạn. Bấm **Giải bằng cách khác** nếu muốn xem cách kiểm tra kết quả.

Mục **Replay tranh luận** có ba phiên lấy từ dữ liệu thực nghiệm trong repo.

## Trình chiếu

1. Chọn **Khi cả nhóm cùng chọn sai** rồi bấm **Phát lại**, hoặc bấm mũi tên để chuyển từng vòng.
2. Bấm một ô đáp án để xem lời giải gốc của tác tử. Dấu ↺ đánh dấu đáp án đã thay đổi so với vòng trước.
3. Ở vòng cuối, đối chiếu kết quả đa số, cách chọn theo lịch sử và đáp án chuẩn.

## Dữ liệu và cách tính

Phần **Nguồn phiên tranh luận** trên mỗi phiên hiển thị đường dẫn transcript và mã câu hỏi. `cases.js` chứa câu hỏi dịch sang tiếng Việt, phiếu chuẩn hóa thủ công và phản hồi gốc. Ví dụ, các cách ghi “B” và “B) Countryside” cùng được tính cho B.

Điểm minh họa cộng giá trị chuẩn hóa của số phiếu vòng 0, số vòng có hỗ trợ và tổng số phiếu, rồi trừ giá trị chuẩn hóa của vòng xuất hiện đầu tiên. Điểm được tính trên các đáp án trong phiên, độc lập với đáp án chuẩn. Khi bằng điểm, ưu tiên ứng viên có nhiều phiếu hơn rồi đến ứng viên xuất hiện trước trong transcript. Đây là bộ chọn minh họa cho bản trình chiếu. Các phiên được phát từ dữ liệu lưu sẵn.
