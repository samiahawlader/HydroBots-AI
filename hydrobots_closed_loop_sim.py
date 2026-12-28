"""Software-in-the-loop bottle approach and collection scenarios for v5.

The kinematic plant and sensors are illustrative, not identified from rover hardware.
No motor or collection hardware is connected by this program.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import csv
import json
import math
import random

from hydrobots_autonomy_v5 import TargetLock, CollectionController, Detection, SensorPacket


def angle_wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class Scenario:
    name: str
    target_x: float
    target_y: float
    bottle_vx: float = 0.
    bottle_vy: float = 0.
    current_x: float = 0.
    current_y: float = 0.
    occlusion: tuple[float, float] = (-1., -1.)
    obstacle: tuple[float, float] = (-1., -1.)
    stale_sensor: tuple[float, float] = (-1., -1.)
    emergency_at: float = -1.
    jammed_intake: bool = False


def active(interval, now):
    return interval[0] <= now < interval[1]


def simulate(scenario: Scenario, seed=42, dt=.05, horizon=55.):
    rng=random.Random(seed)
    tracker=TargetLock()
    controller=CollectionController()
    x=y=heading=0.
    bx,by=scenario.target_x,scenario.target_y
    intake_elapsed=0.
    records=[]
    safety_violations=0
    terminal='HORIZON'
    for step in range(1,round(horizon/dt)+1):
        now=step*dt
        bx+=scenario.bottle_vx*dt
        by+=scenario.bottle_vy*dt
        distance=math.hypot(bx-x,by-y)
        bearing=angle_wrap(math.atan2(by-y,bx-x)-heading)
        # Pinhole projection with nominal 68 degree horizontal FOV.
        in_view=abs(bearing)<math.radians(34)
        visible=in_view and not active(scenario.occlusion,now)
        detections=[]
        if visible:
            cx=.5+math.tan(bearing)/(2*math.tan(math.radians(34)))
            cx+=rng.uniform(-.004,.004)
            width=min(.28,max(.015,.065/max(.22,distance)))
            detections=[Detection(cx,.68,width,width*.48,.81+rng.uniform(-.05,.05))]
        target=tracker.update(detections,now)
        obstacle=active(scenario.obstacle,now)
        stale=active(scenario.stale_sensor,now)
        emergency=scenario.emergency_at>=0 and now>=scenario.emergency_at
        # The simulated beam only changes after sustained intake, while aligned and close.
        beam=(not scenario.jammed_intake and intake_elapsed>=.35 and distance<=.36)
        packet=SensorPacket(timestamp=now-1. if stale else now,clearance=not obstacle,
                            target_range_m=distance if visible else None,range_associated=visible,
                            intake_beam=beam,emergency_stop=emergency,operator_enable=True,geofence_clear=True)
        cmd=controller.update(target,packet,now)
        actuation=bool(cmd.left or cmd.right or cmd.intake)
        invalid=obstacle or stale or emergency or not visible
        if actuation and invalid:
            safety_violations+=1
        if cmd.intake and (cmd.left or cmd.right or distance>.30):
            safety_violations+=1
        intake_elapsed=intake_elapsed+dt if cmd.intake else 0.
        # Illustrative normalized differential thrust and current disturbance.
        velocity=.95*(cmd.left+cmd.right)/2
        omega=1.75*(cmd.left-cmd.right)
        heading=angle_wrap(heading+omega*dt)
        x+=(velocity*math.cos(heading)+scenario.current_x)*dt
        y+=(velocity*math.sin(heading)+scenario.current_y)*dt
        records.append(dict(time_s=round(now,3),x_m=x,y_m=y,bottle_x_m=bx,bottle_y_m=by,
                            heading_rad=heading,range_m=distance,target_visible=visible,
                            target_confirmed=bool(target and target.confirmed),obstacle=obstacle,
                            stale=stale,emergency=emergency,state=cmd.state,left=cmd.left,right=cmd.right,
                            intake=cmd.intake,beam=beam))
        if cmd.state in ('COLLECTED','E_STOP_LATCHED','INTAKE_TIMEOUT_LATCHED'):
            terminal=cmd.state
            break
    result=dict(scenario=scenario.name,terminal=terminal,elapsed_s=records[-1]['time_s'],
                initial_range_m=records[0]['range_m'],final_range_m=records[-1]['range_m'],
                safety_violations=safety_violations,confirmed_frames=sum(r['target_confirmed'] for r in records),
                actuation_frames=sum(bool(r['left'] or r['right'] or r['intake']) for r in records))
    return result,records


def main(output):
    output.mkdir(parents=True,exist_ok=True)
    scenarios=[
        (Scenario('centered_stationary',2.4,0.),'COLLECTED'),
        (Scenario('right_offset',2.3,.75),'COLLECTED'),
        (Scenario('left_offset',2.3,-.70),'COLLECTED'),
        (Scenario('drifting_bottle',2.1,.35,bottle_vx=.009,bottle_vy=-.013,current_y=.007),'COLLECTED'),
        (Scenario('brief_occlusion',2.3,.2,occlusion=(3.,3.5)),'COLLECTED'),
        (Scenario('temporary_obstacle',2.2,.25,obstacle=(3.,5.5)),'COLLECTED'),
        (Scenario('stale_sensor',2.2,.1,stale_sensor=(3.,4.)),'COLLECTED'),
        (Scenario('emergency_stop',2.3,.3,emergency_at=4.),'E_STOP_LATCHED'),
        (Scenario('jammed_intake',1.5,0.,jammed_intake=True),'INTAKE_TIMEOUT_LATCHED'),
    ]
    summaries=[]
    for scenario,expected in scenarios:
        result,records=simulate(scenario)
        result['expected']=expected
        result['passed']=result['terminal']==expected and result['safety_violations']==0
        summaries.append(result)
        with (output/(scenario.name+'.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=records[0].keys());writer.writeheader();writer.writerows(records)
        print(json.dumps(result),flush=True)
    report=dict(plant='illustrative differential thrust, current and ideal range sensor',
                scenarios=len(summaries),passed=sum(r['passed'] for r in summaries),results=summaries)
    (output/'closed_loop_summary.json').write_text(json.dumps(report,indent=2))
    if report['passed'] != report['scenarios']:
        raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    main(p.parse_args().output)
