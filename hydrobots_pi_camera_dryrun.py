"""Raspberry Pi camera or recorded-video perception bench test; always disarmed."""
from pathlib import Path
import argparse
import csv
import json
import statistics
import time
import math

from hydrobots_autonomy_v5 import TargetLock, Detection, CollectionController, SensorPacket
from hydrobots_pi_esp32_bridge import PiCommandBridge, ESP32ReferenceReceiver, encode


def run(model_path,output,source=None,camera=False,imgsz=960,limit=100,device='cpu',serial_transport=None,secondary_model_path=None,gap_frames=15,secondary_imgsz=None,burst_frames=3,abort_empty_burst=False):
    import cv2
    from ultralytics import YOLO
    if secondary_model_path is None:
        model=YOLO(str(model_path),task='detect')
    else:
        from hydrobots_hybrid import HybridDetector
        model=HybridDetector(model_path,secondary_model_path,device,imgsz,gap_frames,secondary_imgsz,burst_frames,abort_empty_burst)
    output.mkdir(parents=True,exist_ok=True)
    tracker=TargetLock()
    controller=CollectionController()
    bridge=PiCommandBridge()
    receiver=ESP32ReferenceReceiver()
    cam=None
    cap=None
    if camera:
        from picamera2 import Picamera2
        cam=Picamera2()
        # Picamera2 RGB888 arrays are ordered BGR for OpenCV compatibility.
        cam.configure(cam.create_video_configuration(main={'size':(1280,720),'format':'RGB888'},buffer_count=4))
        cam.start()
        fps=None
    else:
        cap=cv2.VideoCapture(str(source))
        if not cap.isOpened(): raise RuntimeError(f'Cannot open {source}')
        fps=cap.get(cv2.CAP_PROP_FPS) or 10.
        tracker.max_gap=max(.4,2/fps)
    records=[]
    target=None
    start=time.monotonic()
    try:
        while len(records)<limit:
            tic=time.monotonic()
            if camera:
                frame=cam.capture_array()
                timestamp=time.monotonic()-start
            else:
                ok,frame=cap.read()
                if not ok: break
                timestamp=(len(records)+1)/fps
            secondary_called=False
            if secondary_model_path is None:
                result=model.predict(frame,imgsz=imgsz,conf=.10,iou=.5,device=device,verbose=False)[0]
                detections=[Detection(*box,conf) for box,conf in zip(result.boxes.xywhn.cpu().tolist(),result.boxes.conf.cpu().tolist())]
            else:
                boxes,secondary_called=model.predict(frame,target)
                detections=[Detection(*box) for box in boxes]
            now=(time.monotonic()-start) if camera else timestamp
            target=tracker.update(detections,timestamp)
            # No range/obstacle/arm telemetry on this bench test. Frames from a
            # real camera keep their capture timestamps so stale frames are rejected.
            motion=controller.update(target,SensorPacket(timestamp=now),now)
            wire=bridge.command(motion,operator_enable=False)
            response=receiver.receive(encode(wire),round(now*1000),physical_arm=False,physical_estop=False)
            assert not (response.left or response.right or response.net_window), 'dry-run must remain neutral'
            acknowledgement=serial_transport.exchange(encode(wire)) if serial_transport else None
            elapsed=(time.monotonic()-tic)*1000
            records.append(dict(frame=len(records),timestamp=timestamp,detections=len(detections),
                                observed=bool(target and target.observed),confirmed=bool(target and target.confirmed),
                                processing_ms=round(elapsed,3),state=motion.state,receiver_state=response.status,
                                left=response.left,right=response.right,
                                serial_status=acknowledgement['status'] if acknowledgement else '',
                                serial_ack_ms=acknowledgement['ack_ms'] if acknowledgement else ''))
            if secondary_model_path is not None:
                records[-1]['secondary_called']=int(secondary_called)
    finally:
        if cap is not None: cap.release()
        if cam is not None: cam.stop();cam.close()
    assert records,'no frames captured'
    with (output/'camera_dryrun_frames.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
    measured=[r['processing_ms'] for r in records[1:]] or [records[0]['processing_ms']]
    summary=dict(model=str(model_path),source='Camera Module 3' if camera else str(source),device=device,imgsz=imgsz,
                 frames=len(records),observed_frames=sum(r['observed'] for r in records),
                 confirmed_frames=sum(r['confirmed'] for r in records),median_processing_ms=statistics.median(measured),
                 p95_processing_ms=sorted(measured)[math.ceil(.95*len(measured))-1],
                 serial_acknowledged_frames=sum(bool(r['serial_status']) for r in records),
                 approximate_fps=1000/statistics.mean(measured),motion_frames=sum(bool(r['left'] or r['right']) for r in records))
    if secondary_model_path is not None:
        summary.update(secondary_model=str(secondary_model_path),gap_frames=gap_frames,
                       secondary_imgsz=imgsz if secondary_imgsz is None else secondary_imgsz, burst_frames=burst_frames, abort_empty_burst=abort_empty_burst,
                       secondary_inference_frames=sum(r['secondary_called'] for r in records))
    (output/'camera_dryrun_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    src=p.add_mutually_exclusive_group(required=True)
    src.add_argument('--source',type=Path)
    src.add_argument('--camera',action='store_true')
    p.add_argument('--imgsz',type=int,default=960)
    p.add_argument('--limit',type=int,default=100)
    p.add_argument('--device',default='cpu')
    p.add_argument('--secondary-model',type=Path,help='Optional YOLO11s search-assistance model')
    p.add_argument('--gap-frames',type=int,default=15,help='Minimum frame interval between search bursts')
    p.add_argument('--secondary-imgsz',type=int,help='Inference size for optional search-assistance model')
    p.add_argument('--burst-frames',type=int,default=3,help='Maximum consecutive search-assistance frames')
    p.add_argument('--abort-empty-burst',action='store_true',help='Stop a search burst when the secondary has no strong detection')
    p.add_argument('--serial-port',help='USB port of flashed disarmed ESP32 bench firmware')
    a=p.parse_args()
    if a.limit<1: p.error('--limit must be positive')
    if a.serial_port:
        from hydrobots_serial_bench import SerialBenchTransport, open_serial
        with open_serial(a.serial_port) as serial:
            time.sleep(2)
            run(a.model,a.output,a.source,a.camera,a.imgsz,a.limit,a.device,SerialBenchTransport(serial),a.secondary_model,a.gap_frames,a.secondary_imgsz,a.burst_frames,a.abort_empty_burst)
    else:
        run(a.model,a.output,a.source,a.camera,a.imgsz,a.limit,a.device,secondary_model_path=a.secondary_model,gap_frames=a.gap_frames,secondary_imgsz=a.secondary_imgsz,burst_frames=a.burst_frames,abort_empty_burst=a.abort_empty_burst)
