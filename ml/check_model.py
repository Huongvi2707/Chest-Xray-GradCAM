"""Run an offline ResNet18 smoke check with a synthetic input."""

import torch

from ml.model import build_resnet18, configure_trainable_layers, gradcam_target_layer


def main() -> None:
    torch.set_num_threads(1)
    model = build_resnet18(weights=None)
    trainable_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if trainable_names != {"fc.weight", "fc.bias"} or model.bn1.training:
        raise RuntimeError("Expected only the classifier head to be trainable")

    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    model.eval()
    with torch.inference_mode():
        logits = model(torch.zeros(2, 3, 224, 224))
    if logits.shape != (2, 2) or not torch.isfinite(logits).all():
        raise RuntimeError("Expected finite logits with shape [2, 2]")

    layer_name = next(name for name, layer in model.named_modules() if layer is gradcam_target_layer(model))
    configure_trainable_layers(model, trainable_stages=1)
    fine_tune_names = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    expected_names = {
        name for name, _ in model.named_parameters() if name.startswith(("layer4.", "fc."))
    }
    if fine_tune_names != expected_names:
        raise RuntimeError("Expected only layer4 and the classifier head to be trainable")

    print(f"Input: [2, 3, 224, 224]; logits: {list(logits.shape)}; all finite")
    print(f"Parameters: total={total:,}; trainable with frozen backbone={trainable:,}")
    print("Fine-tuning check: layer4 and fc trainable")
    print(f"Grad-CAM convolution: {layer_name}")


if __name__ == "__main__":
    main()
