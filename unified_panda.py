import math
import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mujoco
import numpy as np

from protocol import Watchdog, pack_cmd, unpack_cmd

SCENE_XML_CONTENT = """<mujoco model="panda_pick_place">
  <include file="panda.xml"/>

  <statistic center="0.45 0 0.2" extent="0.9"/>

  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.35 0.35 0.35" specular="0.15 0.15 0.15"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="135" elevation="-25" offwidth="1280" offheight="720"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.25 0.38 0.55" rgb2="0.05 0.08 0.12" width="512" height="3072"/>
    <texture type="2d" name="groundplane" builtin="checker" mark="edge"
             rgb1="0.2 0.28 0.36" rgb2="0.12 0.18 0.25" markrgb="0.75 0.75 0.75" width="300" height="300"/>
    <material name="groundplane" texture="groundplane" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="table_mat" rgba="0.82 0.82 0.82 1"/>
    <material name="cube_mat" rgba="0.9 0.15 0.15 1"/>
    <material name="bin_mat" rgba="0.15 0.35 0.9 1"/>
  </asset>

  <worldbody>
    <light pos="0 0 2.0" dir="0 0 -1" directional="true"/>
    <geom name="floor" size="0 0 0.05" type="plane" material="groundplane"/>

    <body name="table" pos="0.5 0 0.0">
      <geom name="table_top" type="box" size="0.35 0.45 0.02" pos="0 0 0.02" material="table_mat" friction="1.0 0.05 0.01"/>
    </body>

    <body name="cube" pos="0.45 -0.15 0.065">
      <freejoint/>
      <geom name="cube_geom" type="box" size="0.022 0.022 0.022" mass="0.08"
            material="cube_mat" friction="2.0 0.05 0.01" solimp="0.95 0.99 0.001" solref="0.01 1"/>
    </body>

    <body name="target_bin" pos="0.45 0.18 0.04">
      <geom name="bin_base" type="box" size="0.09 0.09 0.008" pos="0 0 0.008" material="bin_mat"/>
      <geom name="bin_w1" type="box" size="0.09 0.008 0.035" pos="0 0.082 0.035" material="bin_mat"/>
      <geom name="bin_w2" type="box" size="0.09 0.008 0.035" pos="0 -0.082 0.035" material="bin_mat"/>
      <geom name="bin_w3" type="box" size="0.008 0.09 0.035" pos="0.082 0 0.035" material="bin_mat"/>
      <geom name="bin_w4" type="box" size="0.008 0.09 0.035" pos="-0.082 0 0.035" material="bin_mat"/>
    </body>
  </worldbody>
</mujoco>
"""

mouse_state = {"dragging": False, "last_x": 0, "last_y": 0, "cam": None}


def on_mouse(event, x, y, flags, param):
    cam = mouse_state["cam"]
    if cam is None:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_state["dragging"] = True
        mouse_state["last_x"], mouse_state["last_y"] = x, y
    elif event == cv2.EVENT_LBUTTONUP:
        mouse_state["dragging"] = False
    elif event == cv2.EVENT_MOUSEMOVE and mouse_state["dragging"]:
        dx = x - mouse_state["last_x"]
        dy = y - mouse_state["last_y"]
        cam.azimuth -= dx * 0.4
        cam.elevation = float(np.clip(cam.elevation - dy * 0.4, -85, 5))
        mouse_state["last_x"], mouse_state["last_y"] = x, y
    elif event == cv2.EVENT_MOUSEWHEEL:
        delta = -0.12 if flags > 0 else 0.12
        cam.distance = float(np.clip(cam.distance + delta, 0.5, 3.5))


class OneEuroFilter:
    def __init__(self, freq=30.0, min_cutoff=1.0, beta=0.05, d_cutoff=1.0):
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, cutoff):
        te = 1.0 / max(self.freq, 1e-6)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / te)

    def filter(self, x, t):
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x
        dt = t - self.t_prev
        if dt > 1e-6:
            self.freq = 1.0 / dt
        dx = (x - self.x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        self.t_prev = t
        return x_hat


def solve_ik_6d(model, data, ee_id, target_pos, target_mat, damping=0.08, max_step=0.06):
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacBody(model, data, jacp, jacr, ee_id)
    J = np.vstack([jacp[:, :7], jacr[:, :7]])

    pos_err = target_pos - data.xpos[ee_id]
    pos_norm = np.linalg.norm(pos_err)
    if pos_norm > 0.15:
        pos_err = pos_err * (0.15 / pos_norm)

    cur_mat = data.xmat[ee_id].reshape(3, 3)
    err_quat = np.zeros(4)
    err_rot_mat = target_mat @ cur_mat.T
    mujoco.mju_mat2Quat(err_quat, err_rot_mat.flatten())
    rot_err = np.zeros(3)
    mujoco.mju_quat2Vel(rot_err, err_quat, 1.0)

    err = np.concatenate([pos_err, 0.35 * rot_err])
    dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), err)
    dq_norm = np.linalg.norm(dq)
    if dq_norm > max_step:
        dq = dq * (max_step / dq_norm)
    return dq


def main():
    panda_dir = os.path.join("mujoco_menagerie", "franka_emika_panda")
    scene_path = os.path.join(panda_dir, "pick_place_scene.xml")
    with open(scene_path, "w", encoding="utf-8") as f:
        f.write(SCENE_XML_CONTENT)

    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    home_qpos = np.array([0.0, -0.5, 0.0, -2.2, 0.0, 1.7, 0.785])
    data.qpos[:7] = home_qpos
    data.ctrl[:7] = home_qpos
    data.ctrl[7] = 255.0
    mujoco.mj_forward(model, data)

    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
    target_pos = np.array([0.45, -0.15, 0.25])
    target_mat = np.array([
        [1.0,  0.0,  0.0],
        [0.0, -1.0,  0.0],
        [0.0,  0.0, -1.0],
    ])

    sim_w, sim_h = 1280, 720
    renderer = mujoco.Renderer(model, height=sim_h, width=sim_w)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.45, 0.0, 0.22]
    cam.distance = 1.35
    cam.azimuth = 135
    cam.elevation = -22

    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.65,
        min_hand_presence_confidence=0.65,
        min_tracking_confidence=0.65,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam open kaledu.")
        return

    fx = OneEuroFilter(min_cutoff=1.0, beta=0.06)
    fy = OneEuroFilter(min_cutoff=1.0, beta=0.06)
    fz = OneEuroFilter(min_cutoff=0.8, beta=0.04)
    fg = OneEuroFilter(min_cutoff=1.5, beta=0.1)

    wdt = Watchdog(timeout_s=0.15)
    seq = 0
    rx_status = "WAIT"
    t_start = time.perf_counter()
    prev_t = t_start
    grip = 1.0

    win_name = "Sim2Real Panda Teleop (Q / ESC to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    mouse_state["cam"] = cam
    cv2.setMouseCallback(win_name, on_mouse)

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            loop_start = time.perf_counter()
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((loop_start - t_start) * 1000)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            state = "HOLD / E-STOP"
            state_color = (0, 0, 255)

            if result.hand_landmarks:
                lm = result.hand_landmarks[0]
                state = "TELEOP ACTIVE"
                state_color = (0, 255, 0)

                wrist = lm[0]
                thumb = lm[4]
                index = lm[8]
                mid_mcp = lm[9]

                palm_size = math.hypot(mid_mcp.x - wrist.x, mid_mcp.y - wrist.y)
                raw_depth = (palm_size - 0.18) * 6.0
                raw_x = (mid_mcp.x - 0.5) * 2.0
                raw_y = (0.5 - mid_mcp.y) * 2.0

                now = time.perf_counter()
                flt_x = fx.filter(raw_x, now)
                flt_y = fy.filter(raw_y, now)
                flt_d = fz.filter(raw_depth, now)

                pinch = math.hypot(thumb.x - index.x, thumb.y - index.y)
                raw_grip = max(0.0, min(1.0, (pinch - 0.03) / 0.13))
                grip = fg.filter(raw_grip, now)

                tx = np.clip(0.45 + flt_d * 0.20, 0.28, 0.68)
                ty = np.clip(-flt_x * 0.35, -0.35, 0.35)
                tz = np.clip(0.28 + flt_y * 0.24, 0.11, 0.55)
                target_pos = np.array([tx, ty, tz])

                dq = solve_ik_6d(model, data, ee_id, target_pos, target_mat)
                q_cmd = np.clip(data.qpos[:7] + dq, model.jnt_range[:7, 0], model.jnt_range[:7, 1])

                seq = (seq + 1) & 0xFFFF
                tx_pkt = pack_cmd(seq, q_cmd, int(grip * 255.0))
                parsed, rx_status = unpack_cmd(tx_pkt)
                if rx_status == "OK":
                    _, rx_q, rx_g = parsed
                    data.ctrl[:7] = rx_q
                    data.ctrl[7] = rx_g
                    wdt.kick()

                for pt in lm:
                    cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 2, (255, 255, 255), -1)
                cv2.line(
                    frame,
                    (int(thumb.x * w), int(thumb.y * h)),
                    (int(index.x * w), int(index.y * h)),
                    (0, 255, 255),
                    2,
                )

            wdt_state = "TRIPPED (HOLD)" if wdt.is_expired() else "ARMED"
            wdt_color = (0, 100, 255) if wdt.is_expired() else (0, 255, 0)

            for _ in range(5):
                mujoco.mj_step(model, data)

            renderer.update_scene(data, camera=cam)
            sim_rgb = renderer.render()
            canvas = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)

            # Webcam PiP in top-right
            pip_w, pip_h = 320, 240
            cam_pip = cv2.resize(frame, (pip_w, pip_h))
            x1, y1 = sim_w - pip_w - 20, 20
            cv2.rectangle(canvas, (x1 - 3, y1 - 3), (x1 + pip_w + 3, y1 + pip_h + 3), state_color, 2)
            canvas[y1:y1 + pip_h, x1:x1 + pip_w] = cam_pip

            # Telemetry HUD in top-left
            loop_end = time.perf_counter()
            fps = 1.0 / max(loop_end - prev_t, 1e-6)
            lat_ms = (loop_end - loop_start) * 1000.0
            prev_t = loop_end

            cv2.rectangle(canvas, (20, 20), (380, 200), (15, 15, 15), -1)
            cv2.putText(canvas, f"STATE: {state}", (32, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)
            cv2.putText(canvas, f"FPS: {fps:.1f} | LAT: {lat_ms:.1f} ms", (32, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)
            cv2.putText(canvas, f"TGT XYZ: {target_pos[0]:.2f}, {target_pos[1]:.2f}, {target_pos[2]:.2f} m", (32, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
            cv2.putText(canvas, f"GRIPPER: {'OPEN' if grip > 0.4 else 'CLOSED'} ({int(grip * 100)}%)", (32, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)
            cv2.putText(canvas, f"PKT SEQ: {seq} | CRC16: {rx_status}", (32, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 220, 100), 1)
            cv2.putText(canvas, f"WATCHDOG: {wdt_state}", (32, 188), cv2.FONT_HERSHEY_SIMPLEX, 0.5, wdt_color, 1)

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    renderer.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()