# Phân tích sai số ResNet18

Phân tích dùng score đã lưu từ best.pt, ngưỡng 0,5 và lớp dương PNEUMONIA.
Validation lấy từ epoch 10 của checkpoint (Validation Loss thấp nhất).

| Chỉ số | Validation | Test | Chênh lệch Test − Validation |
|---|---:|---:|---:|
| accuracy | 98.65% | 82.05% | -16.60 điểm % |
| sensitivity | 98.70% | 99.74% | +1.04 điểm % |
| specificity | 98.51% | 52.56% | -45.94 điểm % |

FP chiếm 111/112 lỗi Test. Phần lớn mức giảm nằm ở Specificity.
Cả hai tập dùng pipeline tiền xử lý đã ghi trong checkpoint. Các thống kê ảnh dưới đây mang tính mô tả.

## Xác suất PNEUMONIA

| Nhóm | n | Min | P25 | Median | P75 | Max |
|---|---:|---:|---:|---:|---:|---:|
| NORMAL | 234 | 0.00000 | 0.01363 | 0.41231 | 0.99271 | 1.00000 |
| PNEUMONIA | 390 | 0.09635 | 0.99999 | 1.00000 | 1.00000 | 1.00000 |
| TP | 389 | 0.81275 | 1.00000 | 1.00000 | 1.00000 | 1.00000 |
| TN | 123 | 0.00000 | 0.00131 | 0.01714 | 0.10107 | 0.49431 |
| FP | 111 | 0.51934 | 0.93536 | 0.99475 | 0.99994 | 1.00000 |
| FN | 1 | 0.09635 | 0.09635 | 0.09635 | 0.09635 | 0.09635 |

FP có 88 ảnh với p ≥ 0,9. Mốc 0,9 chỉ mô tả FP có score cao.
FN duy nhất là `data/chest_xray/test/PNEUMONIA/person154_bacteria_728.jpeg`, p=0.096348. width=1558.000, height=1218.000, aspect_ratio=1.279, padding_fraction=0.219, brightness=118.717, contrast=58.916.

## Đặc trưng ảnh

Bảng ghi median [P25, P75]. Độ sáng là trung bình grayscale 0–255 trên ảnh gốc, độ tương phản là độ lệch chuẩn grayscale. Padding là tỷ phần ô 224×224 do phép đệm tạo ra.

| Nhóm | n | width | height | aspect_ratio | padding_fraction | brightness | contrast |
|---|---:|---:|---:|---:|---:|---:|---:|
| TP | 389 | 1110.000 [992.000, 1256.000] | 736.000 [632.000, 871.000] | 1.506 [1.384, 1.658] | 0.335 [0.277, 0.397] | 119.609 [108.911, 131.316] | 55.112 [49.743, 61.683] |
| TN | 123 | 1856.000 [1646.000, 2146.000] | 1440.000 [1191.000, 1827.500] | 1.267 [1.154, 1.398] | 0.210 [0.134, 0.286] | 123.975 [111.561, 133.206] | 60.082 [54.926, 64.405] |
| FP | 111 | 1674.000 [1449.000, 1903.500] | 1122.000 [921.000, 1445.000] | 1.444 [1.274, 1.600] | 0.308 [0.214, 0.375] | 124.599 [113.551, 137.058] | 61.505 [56.862, 64.633] |
| FN | 1 | 1558.000 [1558.000, 1558.000] | 1218.000 [1218.000, 1218.000] | 1.279 [1.279, 1.279] | 0.219 [0.219, 0.219] | 118.717 [118.717, 118.717] | 58.916 [58.916, 58.916] |
| Validation NORMAL | 268 | 1645.000 [1502.000, 1824.000] | 1345.000 [1166.250, 1558.000] | 1.220 [1.127, 1.312] | 0.179 [0.112, 0.237] | 121.561 [113.531, 130.539] | 60.930 [57.343, 64.799] |
| Test NORMAL | 234 | 1762.000 [1533.000, 2030.250] | 1317.500 [1040.000, 1638.750] | 1.353 [1.213, 1.518] | 0.259 [0.175, 0.343] | 124.070 [112.240, 134.894] | 60.795 [55.882, 64.523] |
| Validation PNEUMONIA | 770 | 1192.000 [1021.750, 1416.000] | 808.000 [656.000, 1024.000] | 1.479 [1.336, 1.631] | 0.324 [0.250, 0.388] | 122.819 [111.108, 136.837] | 54.297 [48.537, 61.141] |
| Test PNEUMONIA | 390 | 1111.000 [992.000, 1256.000] | 736.000 [632.000, 871.750] | 1.506 [1.382, 1.657] | 0.335 [0.277, 0.397] | 119.597 [108.933, 131.302] | 55.112 [49.754, 61.674] |

So sánh FP với TN trong lớp NORMAL và FN với TP trong lớp PNEUMONIA. Chỉ có một FN nên không thể suy rộng đặc trưng nhóm FN. Các phân bố mô tả có thể gợi ý khác biệt giữa tập hoặc liên hệ với sai số. Chưa có kiểm soát yếu tố nhiễu để quy kết lỗi cho padding, độ sáng, độ tương phản hoặc dataset shift.

## Kiểm tra nhóm tên tệp

416 ảnh Test khớp khóa tên tệp, thuộc 264 nhóm. 0 ảnh trong số đó có ít nhất một basename giống hệt (không phân biệt hoa thường). SHA-256 khớp Train/Validation: 0.

| Lớp | Ảnh Test khớp nhóm | Nhóm phân biệt | Cùng basename |
|---|---:|---:|---:|
| NORMAL | 96 | 94 | 0 |
| PNEUMONIA | 320 | 170 | 0 |

NORMAL giữ phần `IM-<số>` và bỏ hậu tố. PNEUMONIA giữ `person<số>` và bỏ phần sau dấu gạch dưới (ví dụ loại virus/bacteria và chỉ số ảnh). Các phần bị bỏ khiến những tên tệp khác nhau có thể cùng khóa. Khóa có thể được tái sử dụng theo quy ước của bộ dữ liệu. Không có ánh xạ bệnh nhân để phân biệt tái sử dụng mã với cùng bệnh nhân.
SHA-256 chỉ đối chiếu byte, nên ảnh mã hóa lại vẫn có thể khác hash. Tính độc lập theo bệnh nhân chưa được xác lập.

Ảnh đại diện được chọn theo score thấp nhất, giữa và cao nhất trong mỗi nhóm. Đây là minh họa định tính, không xác nhận nguyên nhân lâm sàng.

Môi trường đánh giá gốc: Python 3.11.16, PyTorch 2.15.0+cpu, cpu.
