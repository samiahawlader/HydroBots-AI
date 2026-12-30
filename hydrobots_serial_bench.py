"""Disarmed USB serial link test for the HydroBots ESP32-S3 bench firmware."""
import argparse
import csv
import json
from pathlib import Path
import re
import time

from hydrobots_pi_esp32_bridge import CommandPacket, decode, encode


ACK = re.compile(rb'ACK seq=(-?\d+) status=([A-Z_]+) left=(-?\d+) right=(-?\d+) net_window=([01])\r?\n')


class SerialBenchTransport:
    """One bounded, sequence-matched request at a time; every packet is disarmed."""

    def __init__(self, serial_port, acknowledgement_timeout=2.0):
        self.port = serial_port
        self.timeout = acknowledgement_timeout

    def exchange(self, wire):
        packet = decode(wire)
        if packet.armed or packet.left or packet.right or packet.net_window:
            raise ValueError('The serial bench accepts only disarmed neutral commands')
        started = time.monotonic()
        if self.port.write(wire) != len(wire):
            raise IOError('Incomplete serial write')
        self.port.flush()
        deadline = started + self.timeout
        while time.monotonic() < deadline:
            line = self.port.read_until(b'\n', size=512)
            if not line:
                continue
            if line.startswith(b'FAIL ') or line.startswith(b'BENCH_RESULTS ') and line.strip() != b'BENCH_RESULTS 21/21':
                raise RuntimeError(f'ESP32 firmware self-test failure: {line!r}')
            if not line.startswith(b'ACK '):
                continue  # Boot and diagnostic output can precede the first acknowledgement.
            match = ACK.fullmatch(line)
            if match is None:
                raise RuntimeError(f'Malformed ESP32 acknowledgement: {line!r}')
            seq, status, left, right, net = match.groups()
            if int(seq) != packet.seq or status != b'PHYSICALLY_DISARMED' or any(int(v) for v in (left, right, net)):
                raise RuntimeError(f'Unexpected or unsafe ESP32 acknowledgement: {line!r}')
            return {'seq': packet.seq, 'status': status.decode(), 'ack_ms': round((time.monotonic() - started) * 1000, 3)}
        raise TimeoutError(f'No ESP32 acknowledgement for sequence {packet.seq}')


def open_serial(port):
    import serial
    return serial.Serial(port, baudrate=115200, timeout=.1, write_timeout=.5)


def run(port, output, samples=20):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    with open_serial(port) as device:
        # USB connection may reset the board. Allow its startup checks to finish.
        time.sleep(2)
        transport = SerialBenchTransport(device)
        for seq in range(1, samples + 1):
            packet = CommandPacket(seq, 150, False, False, 0, 0, False)
            records.append(transport.exchange(encode(packet)))
    with (output / 'serial_bench_frames.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {'port': port, 'samples': samples, 'acknowledged': len(records), 'motion_frames': 0,
               'maximum_ack_ms': max(row['ack_ms'] for row in records)}
    (output / 'serial_bench_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


def self_test():
    class FakePort:
        def __init__(self, reply):
            self.reply = reply

        def write(self, data):
            return len(data)

        def flush(self):
            pass

        def read_until(self, expected, size):
            return self.reply

    neutral = encode(CommandPacket(5, 150, False, False, 0, 0, False))
    good = b'ACK seq=5 status=PHYSICALLY_DISARMED left=0 right=0 net_window=0\n'
    assert SerialBenchTransport(FakePort(good)).exchange(neutral)['seq'] == 5
    bad_cases = [
        (neutral, good.replace(b'seq=5', b'seq=4')),
        (neutral, good.replace(b'left=0', b'left=1')),
        (neutral, good.replace(b'net_window=0', b'net_window=1')),
        (neutral, good.replace(b'PHYSICALLY_DISARMED', b'ACCEPTED')),
        (neutral, b'ACK invalid\n'),
        (neutral, b'BENCH_RESULTS 20/21\n'),
        (neutral, b''),
        (encode(CommandPacket(5, 150, True, False, 0, 0, False)), good),
    ]
    for wire, reply in bad_cases:
        try:
            SerialBenchTransport(FakePort(reply), .01).exchange(wire)
        except (ValueError, RuntimeError, TimeoutError):
            continue
        raise AssertionError(f'Unexpected acceptance: {reply!r}')
    print('PASS 9 serial bench tests (simulated transport)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port')
    parser.add_argument('--output', type=Path, default=Path('runs/serial_bench'))
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not args.port or args.samples < 1:
            parser.error('--port and positive --samples are required')
        run(args.port, args.output, args.samples)
