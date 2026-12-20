"""Exercise an offline training and validation batch with synthetic data only."""

import torch
from torch.utils.data import DataLoader, TensorDataset

from ml.model import build_resnet18
from ml.train import make_criterion, run_epoch


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device("cpu")
    labels = torch.tensor([0, 1, 1])
    loader = DataLoader(TensorDataset(torch.randn(3, 3, 224, 224), labels), batch_size=3)

    for stage in (0, 1):
        model = build_resnet18(trainable_stages=stage)
        before_head = model.fc.weight.detach().clone()
        before_last = model.layer4[-1].conv2.weight.detach().clone()
        before_stem = model.conv1.weight.detach().clone()
        before_bn = model.bn1.running_mean.clone()
        before_bn_count = model.bn1.num_batches_tracked.clone()
        optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        criterion = make_criterion(list(enumerate(labels.tolist())), stage == 0, device)
        if stage == 0:
            torch.testing.assert_close(criterion.weight, torch.tensor([1.5, 0.75]))

        run_epoch(model, loader, criterion, device, optimizer)
        run_epoch(model, loader, criterion, device)
        assert not torch.equal(model.fc.weight, before_head), "Classifier must update"
        assert torch.equal(model.layer4[-1].conv2.weight, before_last) == (stage == 0)
        assert torch.equal(model.conv1.weight, before_stem), "Frozen stem must not update"
        assert torch.equal(model.bn1.running_mean, before_bn), "Frozen BatchNorm must not update"
        assert torch.equal(model.bn1.num_batches_tracked, before_bn_count)
        assert model.layer4[-1].bn2.num_batches_tracked.item() == stage

    print("PASS: synthetic forward/backward, AdamW updates, validation, class weights and frozen BatchNorm.")


if __name__ == "__main__":
    main()
