"""Physical marker segmentation and normalized cross-correlation."""
import cv2
import numpy as np

H = 20
SEARCH = 32

def accepted(z, w, h):
    return (z[..., 2] >= 0.5) & ((z[..., :2] >= 0) & (z[..., :2] < [w, h])).all(-1)

def patch(g, p):
    x, y = np.rint(p).astype(int)
    if x < H or y < H:
        return None
    a = g[y - H:y + H + 1, x - H:x + H + 1].copy()
    if a.shape != (2 * H + 1, 2 * H + 1) or a.std() < 2:
        return None
    return (a, p - [x, y])

def track(g, key, prev):
    if key is None:
        return (None, np.nan)
    a, off = key
    x, y = np.rint(prev - off).astype(int)
    r = H + SEARCH
    if min(x, y, g.shape[1] - 1 - x, g.shape[0] - 1 - y) < r:
        return (None, np.nan)
    response = cv2.matchTemplate(g[y - r:y + r + 1, x - r:x + r + 1], a, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(response)
    if min(u, v, 2 * SEARCH - u, 2 * SEARCH - v) < 1 or score < 0.6:
        return (None, score)

    def delta(left, right):
        return 0.5 * (right - left) / max(1e-08, 2 * score - left - right)
    dx = delta(float(response[v, u - 1]), float(response[v, u + 1]))
    dy = delta(float(response[v - 1, u]), float(response[v + 1, u]))
    return (np.array([x + u - SEARCH + dx, y + v - SEARCH + dy]) + off, score)

def detect(im, point):
    origin = np.rint(point).astype(int) - 62
    x, y = origin
    if min(x, y) < 0:
        return None
    block = im[y:y + 125, x:x + 125]
    if block.shape[:2] != (125, 125):
        return None
    gray = cv2.cvtColor(block, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(block.astype(float))
    yellow = (np.minimum(r, g) - b > 35) & (g > 145) & (r > 145)
    cans = []
    for t in [45, 65, 90, 115, 140, 'light']:
        light = t == 'light'
        mask = yellow if light else gray < t
        count, lab, stat, cent = cv2.connectedComponentsWithStats(mask.astype('uint8'))
        for idx in range(1, count):
            l, u, w, h, area = stat[idx]
            if not (9 <= area <= 680 and 2 <= min(w, h) and (max(w, h) <= 36) and (min(w, h) / max(w, h) > 0.22) and (area / (w * h) > 0.32)):
                continue
            pt = cent[idx] + origin
            dist = np.linalg.norm(pt - point)
            if dist > 39 or (light and area < 40):
                continue
            piece = lab == idx
            ring = (cv2.dilate(piece.astype('uint8'), np.ones((7, 7), np.uint8)) > 0) & ~piece
            contrast = gray[ring].mean() - gray[piece].mean()
            bright = yellow[ring].mean()
            if light:
                if contrast > -50 or (gray[ring] < 90).mean() < 0.3:
                    continue
                score = abs(contrast) + 65
            else:
                if contrast < 37 or (area < 36 and bright < 0.12):
                    continue
                score = contrast + 55 * bright
            score += 18 * area / (w * h) - 1.65 * dist
            cans.append((score, pt, 'light' if light else 'dark'))
    if not cans:
        return None
    score, p, style = max(cans, key=lambda a: a[0])
    if score < 37:
        return None
    return (p, style)

WINDOW = 9
PARTS = ('trunk_ref', 'hip', 'knee', 'ankle', 'forefoot')
JOINTS = ('hip', 'knee', 'ankle')


def angles(points):
    """Unsigned 2D internal angles in degrees, NaN for missing or zero-length limbs."""
    u = points[:-2] - points[1:-1]
    v = points[2:] - points[1:-1]
    cross = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
    valid = np.linalg.norm(u, axis=1)*np.linalg.norm(v, axis=1) > 0
    return np.where(valid, np.degrees(np.arctan2(abs(cross), (u*v).sum(1))), np.nan)


def initialize(frames, gray, z, valid, j):
    """Bring votes back to frame zero before taking a robust median."""
    if not valid[0, j]:
        return None
    start = z[0, j, :2]
    key = patch(gray[0], start)
    shifts = [(0, np.zeros(2))]
    for i in range(1, WINDOW):
        q, score = track(gray[i], key, start)
        if valid[i, j] and q is not None and score >= .8:
            shifts.append((i, q-start))
    prior = np.median([z[i,j,:2]-shift for i, shift in shifts], axis=0)
    votes = []
    for i, shift in shifts:
        found = detect(frames[i], prior+shift)
        if found is not None:
            votes.append(found[0]-shift)
    if len(votes) < 6:
        return None
    votes = np.array(votes)
    good = np.linalg.norm(votes-np.median(votes, axis=0), axis=1) <= 2.5
    return np.median(votes[good], axis=0) if good.sum() >= 6 else None


class Tracker:
    def __init__(self):
        self.keys = [None]*5
        self.xy = np.full((5, 2), np.nan)

    def step(self, image, gray, pred, valid, initial=None):
        xy = np.full((5, 2), np.nan)
        scores = np.full(5, np.nan)
        states = ['missing']*5
        for j, key in enumerate(self.keys):
            if initial is not None:
                q = initial[j]
                state = 'center'
            else:
                q, score = track(gray, key, self.xy[j])
                scores[j] = score
                if q is not None and valid[j] and np.linalg.norm(q-pred[j,:2]) > 40:
                    q = None
                if q is None:
                    found = detect(image, pred[j,:2]) if valid[j] else None
                    q = found[0] if found is not None else None
                    state = 'reacquired'
                else:
                    state = 'refresh' if score < .80 else 'track'
            if q is not None:
                xy[j], states[j] = q, state
        # Resolve duplicate candidates by proximity to the network proposal.
        for i in range(5):
            for j in range(i+1, 5):
                if np.linalg.norm(xy[i]-xy[j]) < 14:
                    loser = max((i,j), key=lambda k: np.linalg.norm(xy[k]-pred[k,:2]) if valid[k] else np.inf)
                    xy[loser], states[loser] = np.nan, 'collision'
        for j, state in enumerate(states):
            if state != 'track':
                self.keys[j] = patch(gray, xy[j]) if np.isfinite(xy[j]).all() else None
        self.xy = xy
        return xy, states, scores
