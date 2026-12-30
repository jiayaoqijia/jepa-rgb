"""Annotated equivalent of the hand-shortened controller in policy_src.py.

No scene, seed, task label, calibration file, depth, joint feedback or score
is passed in. In the horizontal plane a point is x + 1j*y in millimetres.
Heights are also millimetres and angles are radians.
"""

import numpy as np


def policy(choose_slot=None):
    """With no argument, run the original five-task controller unchanged.

    The optional research hook sees an RGB head frame and the index of the
    letter the controller chose to pick. It returns a destination column.
    """
    half = np.pi / 2
    angle = np.angle

    def rot(yaw):
        return np.exp(1j * yaw)

    home = np.array([[i * 0.55, 0.28, -0.5, 0, 0.35, 0, 0.035] for i in (1, -1)])
    state = home.copy()  # The last command to each arm, kept by the controller.

    def move(target=None, speed=2):
        start = state[arm].copy()
        delta = (target or home[arm]) - start
        ticks = int(np.max([80, *np.abs(delta) * 500 / speed]))
        for t in np.linspace(0, 1, ticks):
            state[arm] = start + delta * t * t * (3 - 2 * t)
            yield state.ravel()
        yield from [state.ravel()] * 55

    def radial(point):
        return point + 220 - 440 * arm + 260j

    def go(point, height, yaw, gap, pitch=half, speed=2):
        # Inverse kinematics for the fixed rig. A yaw of 9 parks the roll joint.
        ray = radial(point)
        base = angle(-1j * ray) - 1.4 / np.abs(ray)
        wrist = np.abs(ray) + 1j * (height - 123) - 219 * rot(-pitch)
        bend = np.arccos((144603 - np.abs(wrist) ** 2) / 143493)
        shoulder = angle((251.7 * rot(bend) - 285) / wrist) - 0.101
        elbow = 0.276 - bend
        return move(
            [
                base,
                shoulder,
                elbow,
                0,
                pitch + 0.087 - shoulder - elbow,
                angle(rot(base - yaw)) if yaw < 9 else 0,
                gap / 1000,
            ],
            speed,
        )

    def pinch(
        point, yaw, height, before, after, speed=2, lift=80, tilt=1.1, pitch=half
    ):
        # Approach, descend, change finger spacing, withdraw.
        for z, gap, angle_down in (
            (lift, before, tilt),
            (height, before, pitch),
            (height, after, pitch),
            (lift, after, tilt),
        ):
            yield from go(point, z, yaw, gap, angle_down, speed)

    def observe(view):
        raw = yield view
        image = (raw / np.median(raw, (0, 1))).T
        red, green, blue = image
        if view == 0:
            image[:, :, :60] = 1
        elif job > 3:
            image[:, :, 175:] = 1
        masks = (
            blue - red > 0.4,
            green - red > 0.4,
            red - green > 0.4,
            green - blue > 0.52,
            red > 4.2,
            red > 4.2,
            red - green > 0.5,
            image.max(0) < 0.25,
        )
        return red, green, blue, masks, raw

    def project(
        mask, z=12, origin=-420j, cam_z=650, direction=1, focal=305, axis=rot(half / 2)
    ):
        # Pixel rays intersect a plane at the assumed feature height.
        x, y = np.where(mask)
        v = (focal + 1j * (119.5 - y)) * axis
        return origin + (cam_z - z) * direction * (x - 159.5 + 1j * v.imag) / v.real

    def locate(points, sign=-1):
        center = points.mean()
        return center, angle(sign * ((points - center) ** 2).mean()) / 2

    # Only letters require rescans. The third pass can see a second relocation
    # that happens after a failed first grasp and a successful second grasp.
    for _ in (0, 1, 2):
        red, green, blue, masks, head = yield from observe(0)
        cup = project((green - red > 0.2) & (green > blue) & (blue > 0.5), 43)
        colored = project(np.ptp([red, green, blue], 0) > 0.35)
        if not len(colored):
            return
        if masks[4].any():
            jobs = (4, 5)  # Open case and loose earbud
        elif len(cup) > 250:
            jobs = (6, 7)  # Red and black markers
        elif colored.real.std() < 40:
            jobs = (8,)  # Cube
        else:
            jobs = (0, 1, 3, 2)  # Pick J, E, A, P. The destinations still spell JEPA.

        for job in jobs:
            arm = 0
            if job < 4:
                point = project(masks[job]).mean()
                arm = int(point.real > 0)
                if point.imag < -35:
                    continue
            elif job < 8:
                arm = 1 - job % 2
                points = project(masks[job], 16)
                point = points[np.abs(points + radial(0) - 240j) < 180].mean()
            else:
                point = colored.mean()

            ray = radial(point)
            look = point - 45 * ray / np.abs(ray)
            yield from go(look, 145, 9, 30, 1.29)
            direction = rot(angle(-1j * ray) - 1.4 / np.abs(ray))

            def wrist(mask, z=12):
                return project(
                    mask, z, look + 33j * direction, 254.4, direction, 246, rot(0.0713)
                )

            if job < 4:
                yield from [state.ravel()] * 315
            r, g, b, local, _ = yield from observe(arm + 1)
            if job < 4:
                if not local[job].any():
                    return  # Stale or occluded. Never command a non-finite target.
                point, yaw = locate(wrist(local[job]))
                pick, place, roll = [
                    (16 + 20j, 25 + 10j, 0),
                    (17, 10, half),
                    (-18 - 36j, -25 - 26j, 0),
                    (21 - 26j, 21 - 26j, 0.25),
                ][job]
                slot = job if choose_slot is None else choose_slot(head, job)
                if type(slot) is not int or not 0 <= slot < 4:
                    raise ValueError("Expected a destination column in 0..3")
                yaw += 0.63 * (1 - job % 2)
                yield from pinch(point + pick * rot(yaw), yaw + roll, 6, 11, 4)
                yield from pinch(place + 90 * slot - 135 - 75j, roll, 6, 4, 11)
            elif job == 4:
                # Estimate case yaw and find the open seat from the wrist view.
                points = wrist(r > 1.5, 2)
                center, case_yaw = locate(points[points.real > 0], 1)
                dark = wrist(g < 0.5, 30)
                seat = dark[np.abs(dark - center) < 24].mean()
            elif job == 5:
                bright = wrist(local[job], 10)
                point, yaw = locate(bright[bright.real < 0])
                yield from pinch(point - 12j * rot(yaw), yaw, 7, 16, 2, 1)
                # Hand off to the right gripper. Insert, release, then press the lid.
                handoff = [-0.09, 1.74, -0.77, 1.27, -1.13, 0.11]
                yield from move(handoff + [0.002], 1)
                arm = 1
                for z, gap in (235, 20), (196, 20), (196, 6):
                    yield from go(10 + 65j, z, 0.36, gap, half / 2, 1)
                arm = 0
                yield from move(handoff + [0.028])
                yield from move()
                arm = 1
                yield from pinch(
                    seat - (4.4 + 5.5j) * rot(case_yaw),
                    case_yaw,
                    39,
                    6,
                    10,
                    0.7,
                    115,
                    half - 0.1,
                    half - 0.1,
                )
                for offset, z in (36, 80), (36, 62), (-12, 56):
                    yield from go(center + offset * 1j * rot(case_yaw), z, case_yaw, 2)
            elif job < 8:
                point, yaw = locate(wrist(local[job], 16))
                yield from pinch(
                    point + 30j * rot(yaw), yaw, 10, 24, 6, pitch=half + 0.08
                )
                for step in (0, 1, 2, 5, 4, 3):
                    yield from go(
                        cup.mean() + (2 * arm - 1) * (12 - 5j),
                        (255, 186, 124)[step % 3],
                        9,
                        6 + 8 * (step > 2),
                        0.065,
                        1,
                    )
            else:
                # Fourth moment for a square. Hold the body while turning the face.
                points = wrist(r + g - b > 1.8, 57)
                point = points.mean()
                yaw = angle(-((points - point) ** 4).mean()) / 4 + np.pi
                point += 11j * rot(yaw)
                pitch = half - np.max([0, np.abs(radial(point)) - 452]) * 0.002
                yield from pinch(point, yaw, 29, 35, 24, 2, 84, 1.3, pitch)
                yield from move([-0.22, 1.6, -1, -1.02, 0.86, -0.38, 0.024])
                arm = 1
                for step in range(6):
                    yield from go(
                        *[(50 - 29j, 190), (11 + 24j, 166)][0 < step < 5],
                        -0.17 + half * (step > 2),
                        35 - 10 * (1 < step < 4),
                        0.35,
                        1,
                    )
                yield from move()
                arm = 0
                yield from pinch(point, yaw, 29, 24, 35, 2, 84, 1.3, pitch)
            yield from move()
            if choose_slot is not None and job < 4:
                head = yield 0  # Aligned post-action image, both arms parked.
        yield from [state.ravel()] * 465
        if job > 3:
            break
