"""Fine-tune a five-point pose estimator using a local CSV manifest."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from dataset import augment, read_data
from model import build_model, inputs, load_model, save_model


def epoch(net, samples, args, optimizer=None):
    training = optimizer is not None
    net.train(training)
    order = np.arange(len(samples))
    if training:
        np.random.shuffle(order)
    total = 0.
    errors = []
    with torch.set_grad_enabled(training):
        for start in range(0, len(order), args.batch_size):
            images, points, scales = [], [], []
            for index in order[start:start+args.batch_size]:
                image, xy, scale = samples[index]
                if training:
                    image, xy = augment(image, xy)
                images.append(image)
                points.append(xy)
                scales.append(scale)
            if training:
                optimizer.zero_grad(set_to_none=True)
            out = net(inputs(images, args.device))
            labels = np.stack([np.c_[p, np.ones(5)] for p in points])
            target = net.get_target(out, {'keypoints': torch.tensor(labels, dtype=torch.float32)})
            loss = net.get_loss(out, target)['total_loss']
            if not torch.isfinite(loss).item():
                raise FloatingPointError('Non-finite loss')
            total += loss.item() * len(images)
            if training:
                loss.backward()
                optimizer.step()
            else:
                pred = net.get_predictions(out)['bodypart']['poses'][:, 0, :, :2].cpu().numpy()
                errors.extend(np.linalg.norm((pred - points) * np.array(scales)[:, None], axis=2))
    result = {'loss': total / len(samples)}
    if errors:
        result.update(mean_px=float(np.mean(errors)), pck10=float((np.array(errors) <= 10).mean()))
    return result


def main(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = read_data(args.manifest)
    if args.evaluate:
        if not data['test'] or not args.weights:
            raise ValueError('Evaluation requires test data and --weights')
        net = load_model(args.device, args.weights)
        metrics = epoch(net, data['test'], args)
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / 'test.json').write_text(json.dumps(metrics, indent=2))
        print(metrics)
        return
    if args.imagenet and args.weights:
        raise ValueError('Choose either --imagenet or --weights')
    net = build_model(True).to(args.device) if args.imagenet else load_model(args.device, args.weights)
    net.backbone.requires_grad_(False)
    layer = net.backbone.model.layer4
    layer.requires_grad_(True)
    optimizer = torch.optim.AdamW([{'params': layer.parameters(), 'lr': .00015},
                                   {'params': net.heads.parameters(), 'lr': .001}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=1e-5)
    args.out.mkdir(parents=True, exist_ok=False)
    config = dict(seed=args.seed, batch_size=args.batch_size, epochs=args.epochs,
                  initialization='imagenet' if args.imagenet else 'custom' if args.weights else 'bundled')
    (args.out / 'run.json').write_text(json.dumps(config, indent=2))
    best = float('inf')
    with (args.out / 'history.csv').open('w', newline='') as log:
        for i in range(1, args.epochs+1):
            train = epoch(net, data['train'], args, optimizer)
            val = epoch(net, data['validation'], args)
            scheduler.step()
            row = dict(epoch=i, train_loss=train['loss'], validation_loss=val['loss'],
                       validation_mean_px=val['mean_px'], validation_pck10=val['pck10'])
            if i == 1:
                writer = csv.DictWriter(log, fieldnames=row)
                writer.writeheader()
            writer.writerow(row)
            log.flush()
            print(row, flush=True)
            if val['loss'] < best:
                save_model(net, args.out / 'weights')
                (args.out / 'best.json').write_text(json.dumps(row, indent=2))
                best = val['loss']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--seed', type=int, default=741)
    parser.add_argument('--weights', type=Path, help='Starting or evaluation weights directory')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--imagenet', action='store_true', help='Start with an ImageNet backbone and new heads')
    mode.add_argument('--evaluate', action='store_true', help='Evaluate the selected detector on test only')
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error('Epochs and batch size must be positive')
    main(args)
