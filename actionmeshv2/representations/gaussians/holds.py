"""Two hands that hold each other for long, as one thing.

Two people who dance keep the same hold: the palm of one against that of the other, the
fingers closed around it. One hand hides the other, so nothing tells in a single picture how
they lie on each other, and a model of the body, that sees one person at a time, does not
know that they do. But all the pictures of a hold show the same one. So one hold is looked
for, with the fingers free to open and to close: palm to palm, not in each other, which is,
as it goes with the hand that shows, where the pictures have skin, at the end of both arms.
"""

import logging
from dataclasses import dataclass

import numpy as np
import torch
from actionmeshv2.representations.gaussians.cameras import Cameras
from actionmeshv2.representations.gaussians.hands import Fingers, bone_turns
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

logger: logging.Logger = logging.getLogger("actionmeshv2")

LOOKED, PIXELS, FRAMES = (
    900,
    80,
    40,
)  # points of a hand, pixels, frames that are compared
WAYS, ROUGH, STEPS, KEPT = (
    12,
    60,
    260,
    2,
)  # ways tried around, steps for each, for the best
# In meters, for a person of 1.7 m: how close skin has to be, at first and at last; how deep
# it may be; past which it is something else
LOOSE, CLOSE, DEEP, PAST = 0.05, 0.012, 0.004, 0.05
OPEN = np.radians(
    20
)  # how much more open the fingers of the hand that holds are at first
# Radians that the joints of a finger bend, from the palm on, at least and at most
LEAST, MOST = (-0.2, 0.0, 0.0), (1.55, 1.8, 1.2)
LIKE = 0.25  # radians that a finger bends more than the next one
# How far the hand that shows may be from where it was told: across the view, along it, as it
# turns; and the wrist of the hidden one
ACROSS, ALONG, TURN = 0.07, 0.08, np.radians(12)
ASIDE, AWAY = 0.04, 0.1
EASY, BEND = np.radians(25), np.radians(
    20
)  # that a wrist bends; how much more, for a cost
SLIDE, SPIN = 0.012, np.radians(4)  # from one frame that is looked at to the next one
OFF, AROUND = 0.02, 0.17  # from the skin that a picture shows; around the hand
INSIDE = 0.35  # cosine, from which skin is on the inside of a hand
TOUCHES, ENOUGH = (
    0.01,
    0.35,
)  # skin that touches; share of both palms, for it to be a hold


@dataclass
class HeldHand:
    """A hand of a hold, at some frames.

    Attributes:
        points: (T, N, 3) those of the arm.
        fingers: Its fingers.
        elbows: (T, 3) where its forearm starts.
        masks: (T,) (H, W) booleans, where the pictures show the person.
        bare: (T,) those of its hand, where its color tells it.
    """

    points: np.ndarray
    fingers: Fingers
    elbows: np.ndarray
    masks: list[np.ndarray]
    bare: list[np.ndarray | None] | None = None


@dataclass
class Hold:
    """How two hands hold each other, the hidden one first.

    Attributes:
        moves, turns: (2, T, 3) how each wrist moves, and the rotation vectors of the turn of
            each hand about it.
        bones: For each hand, (B, 3, 3) how each of its bones is turned from its palm, and
            (B, 3) where it is then, from the wrist, for a hand of the size of its asset.
        palms: The share of each palm that touches the other hand.
    """

    moves: np.ndarray
    turns: np.ndarray
    bones: list[tuple[np.ndarray, np.ndarray]]
    palms: tuple[float, float]


def find_hold(
    hidden: HeldHand, shown: HeldHand, cameras: Cameras, unit: float
) -> Hold | None:
    """The hold of two hands, the same in all these frames; None if they do not look like it.

    Args:
        cameras: That of each of these frames.
        unit: A meter, for a person of 1.7 m.
    """
    fit = _Fit(hidden, shown, cameras, unit)
    rough = [
        fit.run(way, ROUGH, STEPS) for way in np.linspace(0, 2 * np.pi, WAYS, False)
    ]
    rough.sort(key=lambda found: found[0])
    found = min(
        (fit.run(way, STEPS, STEPS) for _, way, _ in rough[:KEPT]), key=lambda x: x[0]
    )
    hold = fit.hold(found[2])
    logger.info(
        f"One hold for {len(cameras.viewmats)} frames: {100 * hold.palms[0]:.0f}% and "
        f"{100 * hold.palms[1]:.0f}% of the palms touch"
    )
    return hold if min(hold.palms) > ENOUGH else None


class _Hand:
    """A hand that bends, in the frame of its palm, the wrist at the origin."""

    def __init__(self, hand: HeldHand, unit: float):
        fingers = hand.fingers
        self.fingers, self.unit = fingers, unit
        turns, wrists, sizes = bone_turns(hand.points, fingers)
        self.palms, self.wrists = turns[:, 0], wrists / unit
        self.size = float(np.median(sizes)) / unit
        self.elbows = hand.elbows / unit
        count = turns.shape[1]
        self.usual = np.stack(
            [Rotation.from_matrix(turns[:, c]).mean().as_matrix() for c in range(count)]
        )
        self.usual[0] = np.eye(3)
        skin = (fingers.skin - fingers.wrist) * self.size
        tied = fingers.tied / fingers.tied.sum(axis=1, keepdims=True)
        # Each bone, the one before, and where it turns.
        self.before, self.joints, columns = (
            np.zeros(count, int),
            np.zeros((count, 3)),
            [],
        )
        column = 1
        for finger in fingers.bones:
            last, own = 0, []
            for _, joint in finger:
                self.before[column] = last
                self.joints[column] = (joint - fingers.wrist) * self.size
                own.append(column)
                last = column
                column += 1
            columns.append(own)
        # The bones that bend: three for each finger, neither those in the palm nor the tip.
        self.bending = [own[-4:-1] if len(own) > 3 else own[-3:] for own in columns]
        starts = [np.linalg.norm(self.joints[own[0]]) for own in columns]
        self.thumb = int(np.argmin(starts))
        self.four = [f for f in range(len(columns)) if f != self.thumb]
        knuckles = np.mean([self.joints[self.bending[f][0]] for f in self.four], axis=0)
        self.along = knuckles / np.linalg.norm(knuckles)
        ways = [
            self._ways(bending, skin, tied, own[-1] if len(own) > 3 else None)
            for bending, own in zip(self.bending, columns, strict=True)
        ]
        curl = sum(
            np.cross(ways[f][0], ways[f][1]) + np.cross(ways[f][1], ways[f][2])
            for f in self.four
        )
        inside = np.cross(curl, self.along)
        self.inside = inside / np.linalg.norm(inside)
        axes = np.array([np.cross(way[0], self.inside) for way in ways])
        self.axes = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        bent = np.zeros((len(ways), 3))
        inner = np.tile(self.inside, (len(skin), 1))
        palm = tied[:, 0] > 0.5
        self.finger = np.full(len(skin), -1)
        for f, (way, own) in enumerate(zip(ways, self.bending, strict=True)):
            chain = [way[0] if f == self.thumb else self.along, *way]
            for j in range(3):
                turned = np.cross(chain[j], chain[j + 1]) @ self.axes[f]
                bent[f, j] = np.arctan2(turned, chain[j] @ chain[j + 1])
                on = tied[:, own[j]] > 0.5
                inner[on] = np.cross(self.axes[f], way[j])
                self.finger[on] = f
            for c in columns[f][: columns[f].index(own[0])]:
                palm |= tied[:, c] > 0.5
        self.inner = (fingers.out * inner).sum(axis=1) > INSIDE
        self.face = palm & self.inner
        self.middle = skin[self.face].mean(axis=0)
        self.wraps = (self.finger >= 0) & (self.finger != self.thumb) & self.inner
        some = np.random.default_rng(0).permutation(len(skin))[:LOOKED]
        self.some = torch.from_numpy(some)
        self.data = [_tensor(x) for x in (skin, fingers.out, tied)]
        self.bent = _tensor(bent)

    def _ways(
        self, own: list[int], skin: np.ndarray, tied: np.ndarray, tip: int | None
    ) -> np.ndarray:
        """(3, 3) the ways of the bones of a finger that bend: from joint to joint."""
        places = [self.joints[c] for c in own]
        if tip is None:
            middle = np.average(skin, axis=0, weights=tied[:, own[-1]] + 1e-9)
            places.append(2 * middle - places[-1])
        else:
            places.append(self.joints[tip])
        ways = np.diff(np.array(places), axis=0)
        return ways / np.linalg.norm(ways, axis=1, keepdims=True)

    def placed(self, bends: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, 3, 3) and (B, 3) how each bone turns from the asset and moves, the wrist at the
        origin, with (F, 3) more radians at the joints of each finger."""
        usual, joints = _tensor(self.usual), _tensor(self.joints)
        spins = _turned(bends[..., None] * _tensor(self.axes)[:, None])
        more = {
            c: spins[f, j]
            for f, own in enumerate(self.bending)
            for j, c in enumerate(own)
        }
        turns, moves = [torch.eye(3)], [torch.zeros(3)]
        for c in range(1, len(usual)):
            b = self.before[c]
            turn = turns[b] @ usual[c]
            turn = turn @ more[c] if c in more else turn
            moves.append(turns[b] @ joints[c] + moves[b] - turn @ joints[c])
            turns.append(turn)
        return torch.stack(turns), torch.stack(moves)

    def skin(
        self, bends: torch.Tensor, every: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Points of the skin, and the way out there."""
        turns, moves = self.placed(bends)
        skin, out, tied = self.data if every else [x[self.some] for x in self.data]
        places = torch.einsum("nb,bij,nj->ni", tied, turns, skin) + tied @ moves
        ways = torch.einsum("nb,bij,nj->ni", tied, turns, out)
        return places, ways / ways.norm(dim=1, keepdim=True)

    def odd(self, bends: torch.Tensor) -> torch.Tensor:
        """How little fingers bend like this."""
        bent = (self.bent + bends)[self.four]
        more = bends[self.four]
        out = (_tensor(LEAST) - bent).clamp(min=0) + (bent - _tensor(MOST)).clamp(min=0)
        cost = 20 * (out**2).sum() + 0.2 * ((bends / 0.5) ** 2).mean()
        cost = cost + 4 * (((bent[1:] - bent[:-1]) / LIKE) ** 2).mean()
        cost = cost + (((more[:, 2] - 0.6 * more[:, 1]) / 0.3) ** 2).mean()
        return cost + 2 * ((bends[self.thumb] / 0.4) ** 2).sum()


class _Fit:
    def __init__(
        self, hidden: HeldHand, shown: HeldHand, cameras: Cameras, unit: float
    ):
        self.hands = [_Hand(hidden, unit), _Hand(shown, unit)]
        self.count, self.unit = len(shown.points), unit
        wrists = self.hands[1].wrists
        some = np.arange(0, self.count, max(1, round(self.count / FRAMES)))
        self.some = (
            some if some[-1] == self.count - 1 else np.append(some, self.count - 1)
        )
        some = self.some
        rays = wrists - cameras.eyes / unit
        far = np.linalg.norm(rays, axis=1)
        self.rays = _tensor((rays / far[:, None])[some])
        self.palms = [_tensor(hand.palms[some]) for hand in self.hands]
        self.wrists = [_tensor(hand.wrists[some]) for hand in self.hands]
        self.elbows = [_tensor(hand.elbows[some]) for hand in self.hands]
        self.views = _tensor(cameras.viewmats[some, :3, :3])
        self.places = _tensor(cameras.viewmats[some, :3, 3] / unit)
        inner = cameras.intrinsics
        self.lens = [float(x) for x in (inner[0, 0], inner[0, 2], inner[1, 2])]
        self.scale = float(np.median(inner[0, 0] / far))  # pixels in a meter
        # Around the hand, how far each pixel is from skin, and some that show it.
        size = self.size = int(np.ceil(4 * AROUND * self.scale / 2)) * 2
        pixels, _ = cameras.project(wrists[some] * unit, some)
        lows = np.floor(pixels).astype(int) - size // 2
        rng, away, targets = np.random.default_rng(0), [], []
        for t, low in zip(some, lows, strict=True):
            bare = None if shown.bare is None else shown.bare[t]
            bare = shown.masks[t] if bare is None else bare
            bare, both = (_cut(m, low, size) for m in (bare, bare | hidden.masks[t]))
            gone = both.any()
            away.append(distance_transform_edt(~both) if gone else np.zeros(both.shape))
            rows, columns = np.nonzero(bare)
            near = np.hypot(columns - size / 2, rows - size / 2) < AROUND * self.scale
            spots = np.stack([columns[near], rows[near]], axis=1) + 0.5
            # Without any, nothing to cover: far away from all.
            spots = spots if len(spots) else np.full((1, 2), np.nan)
            targets.append(spots[rng.integers(0, len(spots), PIXELS)])
        self.lows = _tensor(lows)
        self.away = _tensor(np.array(away) / self.scale)[:, None]
        self.told = _tensor(np.isfinite(np.array(targets)[:, 0, 0]))
        self.targets = _tensor(np.nan_to_num(np.array(targets)))

    def _pixels(self, points: torch.Tensor) -> torch.Tensor:
        seen = torch.einsum("tij,tnj->tni", self.views, points) + self.places[:, None]
        focal, x, y = self.lens
        flat = focal * seen[..., :2] / seen[..., 2:]
        return flat + torch.tensor([x, y]) - self.lows[:, None]

    def _start(self, way: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The palms on each other, the hidden hand turned by an angle on the other one."""
        hidden, shown = self.hands
        side = np.cross(shown.inside, shown.along)
        along = np.cos(way) * shown.along + np.sin(way) * side
        frames = []
        for one, out in ((hidden.along, hidden.inside), (along, -shown.inside)):
            one = one - (one @ out) * out
            one = one / np.linalg.norm(one)
            frames.append(np.stack([one, out, np.cross(one, out)], axis=1))
        turn = frames[1] @ frames[0].T
        move = shown.middle + CLOSE * shown.inside - turn @ hidden.middle
        return _tensor(turn), _tensor(move)

    def run(
        self, way: float, steps: int, planned: int
    ) -> tuple[float, float, dict[str, torch.Tensor]]:
        """The cost of the best hold from a start, that start, and what it is."""
        turn, move = self._start(way)
        fingers, count = len(self.hands[0].axes), len(self.some)
        rates = {"turn": 0.02, "move": 0.003, "hidden": 0.02, "shown": 0.03}
        rates |= {"spins": 0.01, "shifts": 0.003}
        shapes = {"hidden": (fingers, 3), "shown": (len(self.hands[1].axes), 3)}
        shapes |= {"spins": (count, 3), "shifts": (count, 3)}
        free = {name: torch.zeros(shapes.get(name, (3,))) for name in rates}
        free["shown"][self.hands[1].four] -= OPEN
        for value in free.values():
            value.requires_grad_()
        adam = torch.optim.Adam(
            [{"params": [free[name]], "lr": rate} for name, rate in rates.items()]
        )
        for step in range(steps):
            if step == int(0.6 * planned):
                for group in adam.param_groups:
                    group["lr"] *= 0.3
            now = self._now(free, turn, move)
            # All starts are compared as they are at the end.
            cost = self._cost(free, now, step / planned)
            adam.zero_grad()
            cost.backward()
            adam.step()
        with torch.no_grad():
            now = self._now(free, turn, move)
            cost = float(self._cost(free, now, 1.0))
        free = {name: value.detach() for name, value in free.items()}
        return cost, way, free | {"turn": now[0].detach(), "move": now[1].detach()}

    @staticmethod
    def _now(free, turn, move) -> tuple[torch.Tensor, torch.Tensor]:
        return turn @ _turned(free["turn"]), move + free["move"]

    def _cost(
        self,
        free: dict[str, torch.Tensor],
        now: tuple[torch.Tensor, torch.Tensor],
        done: float,
    ) -> torch.Tensor:
        turn, move = now
        hidden, shown = self.hands
        soft = LOOSE + (CLOSE - LOOSE) * done
        skins = [hidden.skin(free["hidden"]), shown.skin(free["shown"])]
        # The hidden one in the palm of the other.
        laid = [(skins[0][0] @ turn.T + move, skins[0][1] @ turn.T), skins[1]]
        cost = hidden.odd(free["hidden"]) + shown.odd(free["shown"])
        for i, hand in enumerate(self.hands):
            gaps, deep = _touching(laid[i][0], *laid[1 - i])
            near = gaps**2 / (gaps**2 + soft**2)
            face, wraps = (
                torch.from_numpy(x)[hand.some] for x in (hand.face, hand.wraps)
            )
            cost = cost + 3 * near[face].mean() + (1 + i) * near[wraps].mean()
            inside = (deep * (gaps < PAST)).clamp(min=0) / DEEP
            cost = cost + (4 + 16 * done) * (inside**2).clamp(max=60).mean()

        # Where both are in each frame, against what was told.
        palms = _turned(free["spins"]) @ self.palms[1]
        wrists = [self.wrists[1] + torch.einsum("tij,j->ti", palms, move)]
        wrists[0] = wrists[0] + free["shifts"]
        wrists.append(self.wrists[1] + free["shifts"])
        turns = [palms @ turn, palms]
        along, across = self._split(free["shifts"])
        cost = cost + ((along / ALONG) ** 2 + (across / ACROSS) ** 2).mean()
        cost = cost + ((free["spins"] / TURN) ** 2).sum(dim=1).mean()
        along, across = self._split(wrists[0] - self.wrists[0])
        cost = cost + ((along / AWAY) ** 2).clamp(max=9).mean()
        across = (across / ASIDE) ** 2
        cost = cost + 2 * (across / (1 + across / 9)).mean()
        for wrist, palm, elbow, hand in zip(
            wrists, turns, self.elbows, self.hands, strict=True
        ):
            arm = wrist - elbow
            arm = arm / arm.norm(dim=1, keepdim=True)
            cosine = (
                (arm * (palm @ _tensor(hand.along))).sum(dim=1).clamp(-0.999, 0.999)
            )
            cost = (
                cost + ((torch.acos(cosine) - EASY).clamp(min=0) / BEND).pow(2).mean()
            )
        if len(self.some) > 1:
            for name, most in (("spins", SPIN), ("shifts", SLIDE)):
                jumps = free[name].diff(dim=0) / most
                cost = cost + 0.7 * (jumps**2).sum(dim=1).mean()

        # On the skin that the pictures show, and all over it.
        covers = []
        for (skin, _), palm, wrist in zip(skins, turns, wrists, strict=True):
            places = torch.einsum("tij,nj->tni", palm, skin[::3]) + wrist[:, None]
            pixels = self._pixels(places)
            off = torch.nn.functional.grid_sample(
                self.away,
                (pixels / self.size * 2 - 1)[:, None],
                align_corners=False,
                padding_mode="border",
            )
            cost = cost + 6 * (off**2 / (off**2 + OFF**2)).mean()
            covers.append(pixels)
        left = torch.cdist(self.targets, torch.cat(covers, dim=1)).min(dim=2).values
        left = (left / self.scale) ** 2
        left = (left / (left + OFF**2)).mean(dim=1)
        return cost + 5 * (left * self.told).mean()

    def _split(self, moves: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        along = (moves * self.rays).sum(dim=1)
        across = moves - along[:, None] * self.rays
        return along, (across**2).sum(dim=1).add(1e-12).sqrt()

    @torch.no_grad()
    def hold(self, found: dict[str, torch.Tensor]) -> Hold:
        turn, move = found["turn"], found["move"]
        skins = [
            hand.skin(found[name], True)
            for hand, name in zip(self.hands, ("hidden", "shown"), strict=True)
        ]
        laid = [(skins[0][0] @ turn.T + move, skins[0][1] @ turn.T), skins[1]]
        palms = []
        for i, hand in enumerate(self.hands):
            gaps = _touching(laid[i][0], *laid[1 - i])[0].numpy()
            palms.append(float((gaps[hand.face] < TOUCHES).mean()))
        every = np.arange(self.count)
        spins, shifts = (
            np.stack([np.interp(every, self.some, x) for x in found[name].numpy().T], 1)
            for name in ("spins", "shifts")
        )
        hidden, shown = self.hands
        after = Rotation.from_rotvec(spins).as_matrix() @ shown.palms
        there = after @ turn.numpy().astype(float)
        moves = np.stack(
            [
                shown.wrists + shifts + after @ move.numpy() - hidden.wrists,
                shifts,
            ]
        )
        more = there @ hidden.palms.transpose(0, 2, 1)
        turns = np.stack([Rotation.from_matrix(more).as_rotvec(), spins])
        bones = []
        for hand, name in zip(self.hands, ("hidden", "shown"), strict=True):
            turned, moved = (x.numpy().astype(float) for x in hand.placed(found[name]))
            bones.append((turned, moved / hand.size))
        return Hold(moves * self.unit, turns, bones, (palms[0], palms[1]))


def _touching(
    points: torch.Tensor, skin: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """How far each point is from some skin, and how deep in it."""
    near = torch.cdist(points.detach(), skin.detach()).argmin(dim=1)
    away = points - skin[near]
    return (away**2).sum(dim=1).add(1e-12).sqrt(), -(away * out[near]).sum(dim=1)


def _cut(mask: np.ndarray, low: np.ndarray, size: int) -> np.ndarray:
    """(size, size) the pixels from ``low`` on, those out of the picture too."""
    out = np.zeros((size, size), bool)
    height, width = mask.shape
    x0, y0 = np.maximum(low, 0)
    x1, y1 = np.minimum(low + size, (width, height))
    if x0 < x1 and y0 < y1:
        out[y0 - low[1] : y1 - low[1], x0 - low[0] : x1 - low[0]] = mask[y0:y1, x0:x1]
    return out


def _turned(spins: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) matrices of (..., 3) rotation vectors."""
    angles = (spins**2).sum(dim=-1, keepdim=True).add(1e-12).sqrt()
    x, y, z = (spins / angles).unbind(dim=-1)
    none = torch.zeros_like(x)
    cross = torch.stack([none, -z, y, z, none, -x, -y, x, none], dim=-1)
    cross, angles = cross.reshape(*spins.shape, 3), angles[..., None]
    turned = torch.sin(angles) * cross + (1 - torch.cos(angles)) * (cross @ cross)
    return torch.eye(3) + turned


def _tensor(values) -> torch.Tensor:
    return torch.as_tensor(np.asarray(values), dtype=torch.float32)
