"""Offline lower-limb marker tracking."""
import argparse
import csv
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import torch
from model import load_model, inputs, SIZE
from tracking import Tracker, WINDOW, PARTS, JOINTS, accepted, initialize, angles

@torch.inference_mode()
def predict(net, images, device):
    height, width = images[0].shape[:2]
    a = inputs([cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA) for im in images], device)
    z = net.get_predictions(net(a))['bodypart']['poses'][:,0].cpu().numpy()
    z[:,:,:2] = (z[:,:,:2]+.5)*(np.array([width,height])/SIZE)-.5
    return z.astype(float)


def batches(cap, count):
    while True:
        batch = []
        for _ in range(count):
            ok, frame = cap.read()
            if not ok:
                break
            batch.append(frame)
        if not batch:
            break
        yield batch
        if len(batch) < count:
            break


def run(net, video, folder, device, overlay):
    cap = cv2.VideoCapture(str(video))
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        first = next(batches(cap, WINDOW), [])
        if len(first) != WINDOW or not np.isfinite(fps) or fps <= 0:
            raise ValueError('Expected at least nine readable frames and valid FPS')
        h, w = first[0].shape[:2]
        folder.mkdir(parents=True, exist_ok=False)
        if overlay:
            writer = cv2.VideoWriter(str(folder/'overlay.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), fps, (w,h))
            if not writer.isOpened():
                raise RuntimeError('MP4 encoder unavailable')
        tracker = Tracker()
        index = 0
        series = []
        with (folder/'frames.csv').open('w', newline='') as stream:
            table = csv.writer(stream)
            table.writerow(['frame','time_s']+[f'{p}_{k}' for p in PARTS for k in ('x','y','state','dlc_score','ncc')]+[j+'_deg' for j in JOINTS])
            for images in chain([first], batches(cap, 8)):
                gray = [cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for im in images]
                z = predict(net, images, device)
                valid = accepted(z,w,h)
                if index == 0:
                    starts = [initialize(images,gray,z,valid,j) for j in range(5)]
                for im, g, pred, ok in zip(images, gray, z, valid):
                    xy, states, scores = tracker.step(im,g,pred,ok,starts if index == 0 else None)
                    values = angles(xy)
                    series.append(values)
                    row = [index,index/fps]
                    for j, point in enumerate(xy):
                        row.extend([*point,states[j],pred[j,2],scores[j]])
                        if writer and np.isfinite(point).all():
                            pt = tuple(point.round().astype(int))
                            cv2.circle(im,pt,5,(50,255,60),-1)
                            if j and np.isfinite(xy[j-1]).all():
                                cv2.line(im,tuple(xy[j-1].round().astype(int)),pt,(50,255,60),2)
                    table.writerow(row+list(values))
                    if writer:
                        writer.write(im)
                    index += 1
        with (folder/'rom.csv').open('w', newline='') as stream:
            table = csv.writer(stream)
            table.writerow(['joint','frames','valid_frames','coverage','rom_deg'])
            for name, col in zip(JOINTS,np.array(series).T):
                good = col[np.isfinite(col)]
                table.writerow([name,index,len(good),len(good)/index,np.ptp(good) if len(good)>1 else np.nan])
                print(f'{name}: {len(good)}/{index} valid frames')
    finally:
        cap.release()
        if writer:
            writer.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--out', required=True, type=Path, help='New output directory')
    parser.add_argument('--device', choices=['cpu','cuda','mps'], default='cpu')
    parser.add_argument('--overlay', action='store_true')
    parser.add_argument('--weights', type=Path, help='Directory with model.safetensors and SHA256SUMS')
    args = parser.parse_args()
    run(load_model(args.device, args.weights),args.video,args.out,args.device,args.overlay)
