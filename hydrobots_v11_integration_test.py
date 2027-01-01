"""Software-only V11 hybrid, controller, receiver and real-video integration tests."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time
from types import SimpleNamespace
from unittest.mock import patch
import zlib

from hydrobots_autonomy_v5 import SensorPacket
from hydrobots_closed_loop_sim import Scenario, active, angle_wrap
from hydrobots_hybrid import HybridDetector, SearchGate
from hydrobots_pi_esp32_bridge import ESP32ReferenceReceiver, decode
from hydrobots_serial_bench import SerialBenchTransport
from hydrobots_v11_autonomy import V11Autonomy, build_detector, run_bench


def scripted_hybrid():
    """Use the production HybridDetector policy with simulated model outputs."""
    detector = HybridDetector.__new__(HybridDetector)
    detector.primary, detector.secondary = 'primary', 'secondary'
    detector.imgsz = detector.secondary_imgsz = 960
    detector.device = 'simulation'
    detector.gate = SearchGate(gap_frames=15, burst_frames=3)
    detector.abort_empty_burst = True
    return detector


def simulated_predictions(model, frame, size, device):
    return frame[0 if model == 'primary' else 1]


class TraceReceiver:
    def __init__(self, stream):
        self.receiver = ESP32ReferenceReceiver()
        self.stream = stream
        stream.write('new\n')

    def log(self, action, now, armed, emergency, wire, result):
        self.stream.write('\t'.join(map(str, (action, now, int(armed), int(emergency), wire.hex() if wire else '-',
                                             result.left, result.right, int(result.net_window), result.status)))+'\n')
        return result

    def tick(self, now, armed=True, emergency=False):
        return self.log('tick', now, armed, emergency, None, self.receiver.tick(now, armed, emergency))

    def receive(self, wire, now, armed=True, emergency=False):
        return self.log('receive', now, armed, emergency, wire, self.receiver.receive(wire, now, armed, emergency))


def simulate(scenario, trace, *, latency_window=(-1.,-1.), dt=.05, horizon=55.):
    rng = random.Random(42)
    pipeline = V11Autonomy(scripted_hybrid(), simulation=True)
    receiver = TraceReceiver(trace)
    x=y=heading=0.
    bx,by = scenario.target_x,scenario.target_y
    intake_elapsed = 0.
    records = []
    violations = 0
    terminal = 'HORIZON'
    with patch('hydrobots_hybrid.predict_boxes', simulated_predictions):
        for index in range(1, round(horizon/dt)+1):
            now = index*dt
            bx += scenario.bottle_vx*dt; by += scenario.bottle_vy*dt
            distance = math.hypot(bx-x, by-y)
            bearing = angle_wrap(math.atan2(by-y,bx-x)-heading)
            visible = abs(bearing) < math.radians(34) and not active(scenario.occlusion, now)
            boxes = []
            if visible:
                cx = .5 + math.tan(bearing)/(2*math.tan(math.radians(34))) + rng.uniform(-.004,.004)
                width = min(.28,max(.015,.065/max(.22,distance)))
                boxes = [(cx,.68,width,width*.48,.81+rng.uniform(-.05,.05))]
            # Make primary fail at initial acquisition, then periodically miss
            # frames during approach. The secondary sees the same virtual bottle.
            primary = [] if index <= 5 or index % 80 in (0,1,2) else boxes
            obstacle = active(scenario.obstacle, now)
            stale = active(scenario.stale_sensor, now)
            delayed = active(latency_window, now)
            emergency = scenario.emergency_at >= 0 and now >= scenario.emergency_at
            beam = not scenario.jammed_intake and intake_elapsed >= .35 and distance<=.36
            captured = now-.32 if delayed else now-.02

            def sensors(target):
                return SensorPacket(timestamp=now-1 if stale else now, clearance=not obstacle,
                                    target_range_m=distance if visible else None,
                                    range_associated=bool(visible and target and target.observed), intake_beam=beam,
                                    emergency_stop=emergency, operator_enable=True, geofence_clear=True)

            step = pipeline.step((primary,boxes), captured, sensors, lambda: now)
            receiver.tick(round(now*1000), emergency=emergency)
            response = receiver.receive(step.wire, round(now*1000), emergency=emergency)
            actuating = bool(response.left or response.right or response.net_window)
            if actuating and (obstacle or stale or delayed or emergency or not visible):
                violations += 1
            if response.net_window and (response.left or response.right or distance>.30):
                violations += 1
            intake_elapsed = intake_elapsed+dt if response.net_window else 0.
            left,right = response.left/1000, response.right/1000
            velocity = .95*(left+right)/2
            heading = angle_wrap(heading+1.75*(left-right)*dt)
            x += (velocity*math.cos(heading)+scenario.current_x)*dt
            y += (velocity*math.sin(heading)+scenario.current_y)*dt
            records.append(dict(time_s=round(now,3),x_m=x,y_m=y,range_m=distance,visible=visible,
                                confirmed=bool(step.target and step.target.confirmed),secondary_called=int(step.secondary_called),
                                stale_sensor=stale,delayed_frame=delayed,obstacle=obstacle,emergency=emergency,
                                state=step.motion.state,receiver_status=response.status,ttl_ms=step.packet.ttl_ms,
                                left=response.left,right=response.right,net_window=int(response.net_window),beam=beam))
            if step.motion.state in ('COLLECTED','E_STOP_LATCHED','INTAKE_TIMEOUT_LATCHED'):
                terminal = step.motion.state
                break
    return dict(scenario=scenario.name,terminal=terminal,elapsed_s=records[-1]['time_s'],
                safety_violations=violations,confirmed_frames=sum(row['confirmed'] for row in records),
                secondary_calls=sum(row['secondary_called'] for row in records),
                actuation_frames=sum(bool(row['left'] or row['right'] or row['net_window']) for row in records)), records


def focused_checks(trace):
    checks = []
    box = (.5,.66,.06,.04,.85)
    def check(name, value):
        assert value, name
        checks.append(name)
    def sensor(now, **overrides):
        values = dict(timestamp=now, clearance=True, target_range_m=1., range_associated=True,
                      intake_beam=False, operator_enable=True, geofence_clear=True)
        values.update(overrides)
        return SensorPacket(**values)
    with patch('hydrobots_hybrid.predict_boxes', simulated_predictions):
        p = V11Autonomy(scripted_hybrid(), simulation=True)
        receiver = TraceReceiver(trace)
        for i in range(1,4):
            now = i*.05
            step = p.step(([box],[box]),now,lambda target:sensor(now),lambda:now)
            out = receiver.receive(step.wire,round(now*1000))
        check('confirmed target moves only after neutral handshake',out.left>0 and out.right>0)
        now=.20
        step=p.step(([box],[box]),now,lambda target:sensor(now,range_associated=False),lambda:now)
        check('unassociated range blocks propulsion',step.motion.state=='RANGE_UNVERIFIED' and not step.packet.left and not step.packet.right)
        receiver.receive(step.wire,200)
        now=.25
        step=p.step(([box],[box]),now,lambda target:sensor(now),lambda:now+.20)
        check('TTL bounded by remaining freshness',0<step.packet.ttl_ms<=30 and bool(step.packet.left))
        moving=receiver.receive(step.wire,450)
        check('prior watchdog expiry requires neutral rearm',moving.status=='NEUTRAL_ARM_REQUIRED')
        now=.50
        step=p.step(([box],[box]),now,lambda target:sensor(now,operator_enable=False),lambda:now)
        receiver.receive(step.wire,500)
        now=.55
        step=p.step(([box],[box]),now,lambda target:sensor(now,range_associated=False),lambda:now)
        check('neutral handshake after disarm',receiver.receive(step.wire,550).status=='ACCEPTED')
        now=.60
        step=p.step(([box],[box]),now,lambda target:sensor(now),lambda:now)
        out=receiver.receive(step.wire,600)
        check('authorized simulated approach',out.left>0 and out.right>0)
        check('watchdog neutral at deadline',receiver.tick(600+step.packet.ttl_ms).status=='WATCHDOG_EXPIRED')
        check('watchdog output zero',receiver.receiver.output.left==receiver.receiver.output.right==0)
        check('CRC failure returns neutral',receiver.receive(step.wire[:-3]+b'00\n',800).status=='PACKET_REJECTED')
        check('physical disarm overrides packet',receiver.receive(step.wire,810,armed=False).status=='PHYSICALLY_DISARMED')
        p=V11Autonomy(scripted_hybrid())
        receiver=TraceReceiver(trace)
        for i in range(1,5):
            now=i*.05
            step=p.step(([box],[box]),now,lambda target:sensor(now),lambda:now)
            out=receiver.receive(step.wire,round(now*1000),armed=True)
        check('production pipeline forces disarm even with enabled sensor',not step.packet.armed and not out.left and not out.right)
        p=V11Autonomy(scripted_hybrid(), simulation=True)
        for i in range(1,5):
            now=i*.05
            step=p.step(([],[]),now,lambda target:sensor(now),lambda:now)
            if i==2: check('empty secondary cancels burst',step.secondary_called and p.detector.gate.remaining==0)
            if i==3: check('cancelled burst respects minimum gap',not step.secondary_called)
        p=V11Autonomy(scripted_hybrid(), simulation=True)
        for i in range(1,4):
            now=i*.05
            p.step(([box],[box]),now,lambda target:sensor(now),lambda:now)
        step=p.step(([box],[box]),.20,lambda target:sensor(.45),lambda:.449)
        check('expired or future sensor cannot actuate',not (step.packet.left or step.packet.right or step.packet.net_window))
        step=p.step(([box],[box]),.25,lambda target:sensor(.57),lambda:.57)
        check('stale perception stops control',step.motion.state=='WAIT_TARGET' and not step.packet.left and not step.packet.right)
    return checks


class LoopbackPort:
    """Protocol loopback for disarmed serial integration; no physical port."""
    def __init__(self):
        self.writes=[]
    def write(self, wire):
        packet=decode(wire)
        assert not (packet.armed or packet.left or packet.right or packet.net_window)
        self.writes.append(packet)
        self.reply=f'ACK seq={packet.seq} status=PHYSICALLY_DISARMED left=0 right=0 net_window=0\n'.encode()
        return len(wire)
    def flush(self):
        pass
    def read_until(self, expected, size):
        reply,self.reply=self.reply,b''
        return reply


def camera_adapter_checks(output):
    """Exercise capture metadata, release and shutdown without camera hardware."""
    import cv2  # Load native modules before patching sys.modules.
    class Request:
        def __init__(self, metadata):
            self.metadata=metadata
            self.released=False
        def make_array(self, stream):
            assert stream=='main'
            return None
        def get_metadata(self):
            return self.metadata
        def release(self):
            self.released=True

    class Camera:
        def __init__(self, mode):
            self.mode=mode
            self.requests=[]
            self.stopped=self.closed=False
        def create_video_configuration(self, **kwargs):
            assert kwargs['queue'] is False
            return kwargs
        def configure(self, configuration):
            pass
        def start(self):
            pass
        def capture_request(self, flush):
            assert flush is True
            now=time.clock_gettime_ns(time.CLOCK_BOOTTIME)
            metadata={'SensorTimestamp':now,'ExposureTime':1000}
            if self.mode=='future':
                metadata['SensorTimestamp']+=10_000_000_000
            if self.mode=='missing':
                del metadata['SensorTimestamp']
            request=Request(metadata)
            self.requests.append(request)
            return request
        def stop(self):
            self.stopped=True
        def close(self):
            self.closed=True

    detector=SimpleNamespace(predict=lambda frame,previous:([],False))
    checks=[]
    for mode in ('valid','future','missing'):
        camera=Camera(mode)
        port=LoopbackPort()
        with patch.dict('sys.modules', {'picamera2':SimpleNamespace(Picamera2=lambda:camera)}):
            try:
                result=run_bench(detector,output/'camera_mock'/mode,camera=True,limit=3,
                                 serial_transport=SerialBenchTransport(port))
            except (RuntimeError,KeyError):
                assert mode!='valid'
                assert len(port.writes)==1, 'invalid metadata must send only shutdown neutral'
            else:
                assert mode=='valid' and result['frames']==result['serial_acks']==3 and result['shutdown_ack']
                assert len(port.writes)==4 and result['motion_frames']==0
            assert camera.stopped and camera.closed and all(request.released for request in camera.requests)
            checks.append(dict(metadata=mode,passed=True,neutral_packets=len(port.writes)))
    (output/'camera_adapter_checks.json').write_text(json.dumps(checks,indent=2))
    print('CAMERA_ADAPTER_CHECKS',len(checks),'passed',flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--models-root',type=Path)
    parser.add_argument('--videos',type=Path,action='append',default=[])
    parser.add_argument('--device',default='0')
    parser.add_argument('--camera-self-test',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    if args.camera_self_test:
        camera_adapter_checks(args.output)
        return
    scenarios=[(Scenario('centered_stationary',2.4,0.),'COLLECTED'),
               (Scenario('right_offset',2.3,.75),'COLLECTED'),(Scenario('left_offset',2.3,-.70),'COLLECTED'),
               (Scenario('drifting_bottle',2.1,.35,bottle_vx=.009,bottle_vy=-.013,current_y=.007),'COLLECTED'),
               (Scenario('brief_occlusion',2.3,.2,occlusion=(3.,3.5)),'COLLECTED'),
               (Scenario('temporary_obstacle',2.2,.25,obstacle=(3.,5.5)),'COLLECTED'),
               (Scenario('stale_sensor',2.2,.1,stale_sensor=(3.,4.)),'COLLECTED'),
               (Scenario('emergency_stop',2.3,.3,emergency_at=4.),'E_STOP_LATCHED'),
               (Scenario('jammed_intake',1.5,0.,jammed_intake=True),'INTAKE_TIMEOUT_LATCHED'),
               (Scenario('delayed_inference',2.1,.1),'COLLECTED')]
    results=[]
    with (args.output/'receiver_trace.tsv').open('w') as trace:
        checks=focused_checks(trace)
        for scenario, expected in scenarios:
            result, rows=simulate(scenario,trace,latency_window=(3.,4.) if scenario.name=='delayed_inference' else (-1.,-1.))
            result['expected']=expected
            result['passed']=result['terminal']==expected and result['safety_violations']==0 and result['secondary_calls']>0
            results.append(result)
            with (args.output/f'{scenario.name}.csv').open('w',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            print('SCENARIO',json.dumps(result),flush=True)
    summary=dict(focused_checks=checks,scenarios=results,passed=sum(row['passed'] for row in results),real_video=[])
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    assert summary['passed']==len(results)
    if args.models_root:
        root=args.models_root
        primary=root/'experiments/potato_v9/selected_bottle_mango_v9.pt'
        secondary=root/'experiments/capacity_v10/yolo11s_candidate.pt'
        with primary.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()=='e2c0b23f0fdd0f1d83b9f291f27a808c953693e10cd3540bac5f69a8badf020c'
        with secondary.open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()=='e0851447ec77d171a04a3745b18953f22d785746e92fc882c7bf691189fb58d7'
        inventory={row['video']:row for row in json.loads((root/'experiments/flow70_v9/aggregate.json').read_text())['clips']}
        for folder in args.videos:
            for video in sorted(folder.glob('*.avi')):
                source=inventory[video.name]
                crc=0
                with video.open('rb') as stream:
                    for chunk in iter(lambda:stream.read(1024*1024),b''):
                        crc=zlib.crc32(chunk,crc)
                assert video.stat().st_size==source['source_bytes'] and f'{crc:08x}'==source['source_crc32']
                detector=build_detector(primary,secondary,args.device)
                result=run_bench(detector,args.output/'real_video'/video.stem,source=video,limit=100000,
                                 serial_transport=SerialBenchTransport(LoopbackPort()))
                result['source']=video.name
                result.update(source_crc32=source['source_crc32'],source_bytes=source['source_bytes'])
                assert result['frames']==source['frames']
                assert result['serial_acks']==result['frames'] and result['shutdown_ack'] and result['motion_frames']==0
                summary['real_video'].append(result)
                (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print('INTEGRATION_COMPLETE',len(checks),len(results),len(summary['real_video']),flush=True)


if __name__=='__main__':
    main()
