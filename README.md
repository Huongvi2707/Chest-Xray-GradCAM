# Phân loại X-quang phổi với ResNet18 và Grad-CAM

Chỉ phục vụ nghiên cứu và học tập. Không dùng để chẩn đoán y tế.

## Chạy bằng F5 trong VS Code

1. Mở thư mục gốc trong VS Code với extension Python và Python Debugger. Dùng môi trường Conda `chest_xray_ai` có PyTorch CPU, torchvision và Pillow. Nếu thiếu thư viện web, chạy `conda run -n chest_xray_ai python -m pip install -r requirements-web.txt` một lần.
2. Giữ checkpoint đã huấn luyện tại `ml/checkpoints/best.pt` và hai manifest Train/Validation tương ứng trong `data/processed/`. FastAPI nạp mô hình một lần khi khởi động và xác minh metadata, thứ tự nhãn, preprocessing và hash manifest. Nếu checkpoint thiếu hoặc không hợp lệ, trang vẫn mở và báo mô hình chưa khả dụng.
3. Chọn **Chest X-ray: FastAPI** trong **Run and Debug**, nhấn **F5** và mở `http://127.0.0.1:8000` nếu trình duyệt chưa tự mở. Nếu Anaconda ở vị trí khác, cập nhật trường `python` trong `.vscode/launch.json`.
4. Chọn ảnh JPEG/PNG rồi bấm **Phân tích ảnh**. Website hiển thị ảnh gốc, overlay Grad-CAM và xác suất hai lớp. Nhấn **Shift+F5** để dừng. Uvicorn chạy một tiến trình và không bật reload.

## API

| Endpoint | Hành vi |
| --- | --- |
| `GET /` | Trang upload và hiển thị kết quả |
| `GET /api/status` | `model_ready` và `model_version` |
| `POST /api/predict` | Nhận byte ảnh với Content-Type `image/jpeg` hoặc `image/png`, tối đa 10 MiB và 16 triệu pixel |
| `GET /docs` | Tài liệu API tự động |

API trả `label`, `probability` của lớp dự đoán, `probabilities` cho NORMAL và PNEUMONIA, `model_version`, `gradcam_class` và `gradcam_data_url` dạng JPEG cùng kích thước ảnh gốc. Mô hình sử dụng ngưỡng PNEUMONIA 0,5, tiền xử lý RGB giữ tỷ lệ với đệm đen 224×224 và chuẩn hóa ImageNet. Grad-CAM giải thích logit lớp được dự đoán và ánh xạ lớp phủ về kích thước gốc sau khi bỏ đệm.

API trả 415 cho MIME không hỗ trợ, 413 khi vượt giới hạn, 422 với nội dung hỏng hoặc sai MIME, 503 với `model_unavailable` khi ảnh hợp lệ nhưng mô hình chưa khả dụng và 500 với `gradcam_failed` nếu tạo giải thích thất bại. Máy chủ xử lý ảnh trong bộ nhớ và không ghi ảnh vào tệp hoặc log. Backend tuần tự hóa suy luận và Grad-CAM trên mô hình dùng chung. Grad-CAM minh họa ảnh hưởng lên dự đoán, không xác nhận tổn thương.

## Kiểm thử Bước 38

Đã chạy Uvicorn tại `127.0.0.1:8000` bằng Python của `chest_xray_ai` với tham số trong cấu hình F5. Hai yêu cầu đồng thời trên ảnh NORMAL và PNEUMONIA cho xác suất PNEUMONIA khớp CSV đánh giá. Overlay JPEG mở được, đúng kích thước và khớp đối chiếu với ảnh tham chiếu từ Bước 37 sau khi mã hóa JPEG. Đã kiểm tra sai MIME, ảnh rỗng hoặc hỏng/cắt cụt, hai giới hạn kích thước, thiếu checkpoint và lỗi Grad-CAM mô phỏng. Thao tác F5 và giao diện trên trình duyệt chưa được thử trực tiếp.
