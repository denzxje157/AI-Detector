# PRIVACY POLICY (CHÍNH SÁCH BẢO MẬT) - AI IMAGE DETECTOR

*Last updated: June 24, 2026*

Tiện ích mở rộng **AI Image Detector** cam kết bảo vệ quyền riêng tư của người dùng. Chính sách bảo mật này giải thích cách chúng tôi xử lý dữ liệu và thông tin khi bạn sử dụng tiện ích của chúng tôi.

---

## 1. Thu thập dữ liệu (Data Collection)
*   **Không thu thập thông tin cá nhân**: Tiện ích **AI Image Detector** không thu thập, ghi lại hoặc lưu trữ bất kỳ thông tin cá nhân nào của người dùng (như tên, địa chỉ email, địa chỉ IP, thông tin tài khoản hoặc lịch sử duyệt web).
*   **Không thu thập dữ liệu hình ảnh**: Khi bạn thực hiện phân tích một hình ảnh, hình ảnh đó được tải về và xử lý hoàn toàn cục bộ trong bộ nhớ tạm thời của trình duyệt. Chúng tôi không bao giờ tải lên hình ảnh của bạn lên bất kỳ máy chủ nào hoặc chia sẻ với bất kỳ bên thứ ba nào.

## 2. Cơ chế xử lý dữ liệu (Data Processing Mechanism - 100% Local Inference)
Toàn bộ quá trình tiền xử lý hình ảnh và chạy mô hình học sâu CvT-13 được thực thi **100% trên thiết bị của bạn** (On-device Edge AI) bằng cách sử dụng thư viện **ONNX Runtime Web** và **WebAssembly (WASM)**. Không có dữ liệu nào rời khỏi thiết bị của bạn.

## 3. Quyền hạn của tiện ích (Permissions Justification)
Để hoạt động chính xác, tiện ích yêu cầu một số quyền hạn trên trình duyệt. Chúng tôi chỉ sử dụng các quyền này cho mục đích kỹ thuật:
*   `contextMenus`: Để thêm tùy chọn *"Phân tích ảnh AI"* vào menu khi bạn nhấp chuột phải vào một hình ảnh.
*   `activeTab`: Để hiển thị hộp thoại kết quả phân tích trực tiếp trên trang web hiện tại bạn đang xem.
*   `scripting`: Để chèn giao diện hiển thị kết quả (dialog dạng kính mờ) vào tab hiện tại.
*   `host_permissions` (`<all_urls>`): Cho phép tiện ích tải dữ liệu nhị phân (Blob) của hình ảnh bạn chọn để đưa vào mô hình học sâu, bất kể hình ảnh đó được lưu trữ trên trang web nào.

## 4. Liên hệ (Contact Us)
Nếu bạn có bất kỳ câu hỏi nào về Chính sách bảo mật này hoặc cách hoạt động của tiện ích, vui lòng liên hệ với chúng tôi qua email tác giả hoặc gửi yêu cầu trên trang GitHub dự án.
