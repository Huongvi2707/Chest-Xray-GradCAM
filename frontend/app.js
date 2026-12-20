const form = document.querySelector("#upload");
const input = document.querySelector("#image");
const submit = document.querySelector("#submit");
const choose = document.querySelector("#choose");
const filename = document.querySelector("#filename");
const modelStatus = document.querySelector("#model-status");
const feedback = document.querySelector("#feedback");
const empty = document.querySelector("#empty");
const original = document.querySelector("#original");
const preview = document.querySelector("#preview");
const result = document.querySelector("#result");
const explanation = document.querySelector("#explanation");
const overlay = document.querySelector("#gradcam");
const legend = document.querySelector("#legend");
const formats = ["image/jpeg", "image/png"];
const percent = new Intl.NumberFormat("vi", {
  style: "percent", maximumFractionDigits: 2,
});
const MAX_BYTES = 10 * 1024 * 1024;
const MAX_PIXELS = 16_000_000;
const errors = {
  format: "Định dạng tệp không hợp lệ. Vui lòng chọn ảnh JPEG hoặc PNG.",
  size: "Ảnh vượt quá dung lượng cho phép (10 MiB). Vui lòng chọn ảnh nhỏ hơn.",
  pixels: "Kích thước ảnh vượt quá giới hạn 16 triệu pixel.",
  read: "Không thể đọc ảnh. Vui lòng chọn một ảnh JPEG hoặc PNG hợp lệ.",
  required: "Vui lòng chọn ảnh X-quang trước khi phân tích.",
};
let previewUrl;
let selectionRevision = 0;

function setFeedback(message, state = "") {
  feedback.textContent = message;
  feedback.dataset.state = state;
}

function setModelStatus(ready) {
  modelStatus.textContent = ready ? "" : "Mô hình chưa sẵn sàng";
  modelStatus.hidden = ready;
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const status = await response.json();
    setModelStatus(status.model_ready);
  } catch {
    setModelStatus(false);
  }
}

function clearResult() {
  result.hidden = explanation.hidden = legend.hidden = true;
  overlay.removeAttribute("src");
}

function imageDimensions(bytes, mime) {
  const view = new DataView(bytes.buffer);
  if (mime === "image/png") {
    if (view.byteLength < 24 || view.getUint32(12) !== 0x49484452) return null;
    return [view.getUint32(16), view.getUint32(20)];
  }

  // JPEG dimensions are in a Start Of Frame segment before the scan data.
  const frameMarkers = [0xc0, 0xc1, 0xc2, 0xc3, 0xc5, 0xc6, 0xc7, 0xc9, 0xca, 0xcb, 0xcd, 0xce, 0xcf];
  let offset = 2;
  while (offset < bytes.length && bytes[offset] === 0xff) {
    while (bytes[offset] === 0xff) offset++;
    const marker = bytes[offset++];
    if (marker === 0xda || marker === 0xd9 || offset + 2 > bytes.length) break;
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) continue;
    const length = view.getUint16(offset);
    if (length < 2 || offset + length > bytes.length) break;
    if (frameMarkers.includes(marker) && length >= 8) {
      return [view.getUint16(offset + 5), view.getUint16(offset + 3)];
    }
    offset += length;
  }
  return null;
}

async function validate(file) {
  if (!formats.includes(file.type)) return errors.format;
  if (file.size > MAX_BYTES) return errors.size;
  if (file.size === 0) return errors.read;

  // Check bounded file bytes and dimensions before asking the browser to decode.
  const bytes = new Uint8Array(await file.arrayBuffer());
  const prefix = file.type === "image/jpeg"
    ? [0xff, 0xd8]
    : [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
  if (!prefix.every((byte, index) => bytes[index] === byte)) {
    return bytes.length < prefix.length ? errors.read : errors.format;
  }
  const dimensions = imageDimensions(bytes, file.type);
  if (!dimensions || dimensions.includes(0)) return errors.read;
  if (dimensions[0] * dimensions[1] > MAX_PIXELS) return errors.pixels;
  return "";
}

function formatProbability(value) {
  if (value > 0 && value < 0.0001) return "<0,01%";
  if (value > 0.9999 && value < 1) return ">99,99%";
  return percent.format(value);
}

function showProbability(id, value) {
  document.querySelector("#" + id + "-probability").textContent = formatProbability(value);
  document.querySelector("#" + id + "-meter").value = value;
}

input.addEventListener("change", async () => {
  const revision = ++selectionRevision;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
  preview.removeAttribute("src");
  clearResult();
  original.hidden = true;
  empty.hidden = false;

  const file = input.files[0];
  choose.textContent = file ? "Chọn ảnh khác" : "Chọn ảnh X-quang";
  filename.textContent = file ? file.name : "Chưa chọn ảnh";
  filename.title = file ? file.name : "";
  submit.disabled = Boolean(file);
  setFeedback("");
  if (!file) return;

  let url;
  let error;
  try {
    error = await validate(file);
    if (!error && revision === selectionRevision) {
      url = URL.createObjectURL(file);
      const image = new Image();
      image.src = url;
      await image.decode();
    }
  } catch {
    error = errors.read;
  }

  if (revision !== selectionRevision || error) {
    if (url) URL.revokeObjectURL(url);
    if (revision === selectionRevision) setFeedback(error, "error");
    return;
  }
  previewUrl = url;
  preview.src = url;
  original.hidden = false;
  empty.hidden = true;
  submit.disabled = false;
});

choose.addEventListener("click", () => input.click());

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = input.files[0];
  if (!file) {
    setFeedback(errors.required, "error");
    return;
  }
  if (!previewUrl || submit.disabled) return;
  clearResult();

  let rejectedFile = false;

  input.disabled = submit.disabled = choose.disabled = true;
  submit.textContent = "Đang xử lý…";
  form.setAttribute("aria-busy", "true");
  setFeedback("Đang phân tích ảnh và tạo Grad-CAM…");
  try {
    const response = await fetch("/api/predict", {
      method: "POST", headers: { "Content-Type": file.type }, body: file, cache: "no-store",
    });
    const data = await response.json().catch(() => ({}));
    if (response.status === 503 && data.code === "model_unavailable") {
      setModelStatus(false);
      setFeedback("Ảnh hợp lệ. Hiện chưa thể phân loại.", "error");
      return;
    }
    if (!response.ok) {
      const validationErrors = {
        413: String(data.detail).includes("pixel") ? errors.pixels : errors.size,
        415: errors.format,
        422: errors.read,
      };
      const validationError = validationErrors[response.status];
      rejectedFile = Boolean(validationError);
      setFeedback(validationError || data.detail || "Máy chủ không xử lý được ảnh.", "error");
      return;
    }
    document.querySelector("#prediction").textContent = data.label;
    showProbability("normal", data.probabilities.NORMAL);
    showProbability("pneumonia", data.probabilities.PNEUMONIA);
    document.querySelector("#gradcam-class").textContent = "Grad-CAM · " + data.gradcam_class;
    overlay.src = data.gradcam_data_url;
    result.hidden = explanation.hidden = legend.hidden = false;
    empty.hidden = true;
    setFeedback("Đã phân tích ảnh.");
  } catch {
    setFeedback("Không nhận được kết quả từ máy chủ.", "error");
  } finally {
    input.disabled = choose.disabled = false;
    submit.disabled = rejectedFile;
    submit.textContent = "Phân tích ảnh";
    form.removeAttribute("aria-busy");
  }
});

void refreshStatus();
