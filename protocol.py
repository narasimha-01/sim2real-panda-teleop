import struct
import time

HEADER = b"\xAA\x55"
PACKET_FMT = "<2sH7hBH"
PACKET_SIZE = struct.calcsize(PACKET_FMT)


def crc16_ccitt(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


def pack_cmd(seq: int, joints_rad, grip_byte: int) -> bytes:
    j_mrad = [max(-32767, min(32767, int(round(j * 1000.0)))) for j in joints_rad]
    g_u8 = max(0, min(255, int(grip_byte)))
    payload = struct.pack("<2sH7hB", HEADER, seq & 0xFFFF, *j_mrad, g_u8)
    crc = crc16_ccitt(payload)
    return payload + struct.pack("<H", crc)


def unpack_cmd(frame: bytes):
    if len(frame) != PACKET_SIZE:
        return None, "BAD_LEN"
    if frame[:2] != HEADER:
        return None, "BAD_HEADER"
    payload = frame[:-2]
    (rx_crc,) = struct.unpack("<H", frame[-2:])
    if crc16_ccitt(payload) != rx_crc:
        return None, "BAD_CRC"
    _, seq, *j_mrad, grip = struct.unpack("<2sH7hB", payload)
    joints_rad = [j / 1000.0 for j in j_mrad]
    return (seq, joints_rad, grip), "OK"


class Watchdog:
    def __init__(self, timeout_s: float = 0.12):
        self.timeout_s = timeout_s
        self.last_kick = time.perf_counter()

    def kick(self):
        self.last_kick = time.perf_counter()

    def is_expired(self) -> bool:
        return (time.perf_counter() - self.last_kick) > self.timeout_s