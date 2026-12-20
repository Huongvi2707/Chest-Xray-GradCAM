# Machine Learning

- Tiền xử lý và kiểm tra dữ liệu nằm trong `src/`. Manifest hiện tại là `data/processed/train_unique.csv`.
- Khi triển khai huấn luyện, đặt định nghĩa CNN trong `ml/model.py`, phép biến đổi ảnh dùng chung trong `ml/preprocessing.py`, vòng lặp huấn luyện trong `ml/train.py` và đánh giá trong `ml/evaluate.py`. Đây là các điểm tổ chức dự kiến.
- Chia tập huấn luyện và validation theo `group_id` để tránh đặt ảnh cùng nhóm vào hai tập. Chỉ dùng tập Test cho đánh giá cuối.
- Lưu thứ tự nhãn, cấu hình biến đổi ảnh và thông tin kiến trúc cùng checkpoint trước khi tích hợp suy luận.

## Dataset và tiền xử lý

Từ thư mục gốc, chạy `conda run -n chest_xray_ai python -B -m ml.check_dataloader` để quét hết Train và Validation. Loader mặc định dùng batch 8, `num_workers=0`, giữ batch cuối và chỉ xáo trộn Train với seed 42. Ảnh được đọc theo yêu cầu từ hai manifest `train.csv` và `val.csv`.

Dùng `ml.preprocessing.preprocess_image(PIL_image)` cho suy luận sau này. Hàm chung chuyển sang RGB, resize song tuyến tính giữ tỷ lệ rồi đệm đen tới 224×224 để giữ vùng ảnh, và trả tensor float32 [3, 224, 224]. Tạm dùng mean/std ImageNet vì chưa chốt backbone. Resize và padding là lựa chọn riêng của dự án, cần đối chiếu với yêu cầu của checkpoint khi chọn backbone. Chưa bật augmentation cho Train. Validation và suy luận dùng cùng phép biến đổi xác định.

## ResNet18

Chạy `conda run -n chest_xray_ai python -B -m ml.check_model` từ thư mục gốc. Kiểm thử dùng tensor tổng hợp và weights khởi tạo ngẫu nhiên.

`build_resnet18()` trả hai logits theo thứ tự NORMAL, PNEUMONIA. Mặc định chỉ mở gradient cho `fc`. Dùng `configure_trainable_layers(model, trainable_stages=1)` để mở thêm `layer4`; các giá trị 2–4 mở thêm các khối cuối tương ứng. Vòng lặp huấn luyện sau này gọi `set_training_mode(model)` khi chuyển từ evaluation sang training để giữ nguyên thống kê BatchNorm của các lớp đóng băng. Lớp Grad-CAM dự kiến là `layer4.1.conv2`.

Có thể truyền `ResNet18_Weights.IMAGENET1K_V1` vào builder để dùng weights trong cache Torch Hub. Nếu thiếu tệp, builder báo đường dẫn cần có và không tải tự động.

Tiền xử lý hiện tại khớp preset ImageNet về RGB, kích thước đầu vào 224×224, nội suy song tuyến tính, đổi thang [0, 1] và mean/std. Hình học khác preset: dự án resize giữ tỷ lệ để toàn ảnh vừa trong 224×224 rồi đệm đen. Preset resize cạnh ngắn thành 256 rồi crop giữa 224×224. Khi dùng transfer learning, giữ cùng lựa chọn hình học giữa Train, Validation và suy luận, rồi đánh giá ảnh hưởng trên Validation.

## Pipeline huấn luyện ResNet18

Từ thư mục gốc, chạy smoke test CPU với `python -B -m ml.check_training`. Smoke test chỉ dùng tensor tổng hợp và không tạo checkpoint.

Khi bắt đầu huấn luyện thật, đặt weights chính thức ImageNet ResNet18 (tên tệp `resnet18-f37072fd.pth`) trong thư mục `checkpoints` bên dưới đường dẫn từ `torch.hub.get_dir()`. Dùng nguồn chính thức của torchvision. Pipeline báo lỗi nếu thiếu cache và không tải tự động.

```powershell
conda run -n chest_xray_ai python -B -m ml.train --output runs/resnet18 --head-epochs 5 --fine-tune-epochs 5
```

Mặc định batch 8, workers 0, seed 42, AdamW với weight decay 0.0001 và LR 0.001 cho `fc`, 0.0001 cho `layer4+fc`. Fine-tune là tùy chọn và bắt đầu từ epoch cuối của giai đoạn `fc`. Patience mặc định là 3 epoch mỗi giai đoạn. Mô hình tốt nhất toàn bộ quá trình được chọn bằng Validation Loss. Thêm `--no-class-weights` và dùng thư mục output khác cho thí nghiệm đối chứng. Khi bật, CrossEntropy dùng trọng số N/(2 × số ảnh lớp), tính từ Train và áp dụng cùng tiêu chí cho Validation Loss. Sensitivity dùng PNEUMONIA làm lớp dương, Specificity dùng NORMAL làm lớp âm. Chỉ số thiếu mẫu số được ghi là `null`.

Thư mục output có `best.pt`, `last.pt` và `history.json`. Để tiếp tục từ cuối epoch đã lưu, chạy lại cùng tham số và thêm `--resume`. Có thể đổi `--device`; thiết bị mặc định là CUDA nếu khả dụng. Resume dùng weights và optimizer từ `last.pt` nên không cần lại cache ImageNet. Giữ `best.pt` cùng thư mục. Chỉ dùng checkpoint do bạn tạo và giữ nguyên manifest giữa các lần chạy.

Trên Google Colab, bật GPU trong cấu hình runtime rồi đặt mã nguồn, hai CSV và cây `data/chest_xray/train` vào cùng cấu trúc dự án. Dùng PyTorch/torchvision tương thích của runtime, đặt tệp weights vào cache của runtime, rồi chạy `!python -B -m ml.train --output "/content/drive/MyDrive/chest-xray-runs/resnet18" --head-epochs 5 --fine-tune-epochs 5 --device cuda` từ thư mục gốc. Ví dụ này giả định Google Drive đã được mount để lưu checkpoint qua các phiên. Manifest dùng dấu phân cách của Windows vẫn được đọc trên Linux. Cấu hình preprocessing của Bước 31 giữ nguyên. Tập Test dành cho đánh giá cuối ở bước riêng.
