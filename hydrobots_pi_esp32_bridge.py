"""HydroBots Pi-to-ESP32 command protocol and dry-run hardware boundary.

The Pi runs perception and autonomous control. The ESP32 receiver must enforce
neutral output and a local watchdog independently. The passive net has no motor;
the controller intake flag requests a collection-confirmation window only.

No actual GPIO, PWM, serial port or hardware is opened by this reference.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import json
import math
import zlib

from hydrobots_autonomy_v5 import Motion

VERSION = 1
MAX_THRUST = 230  # normalized thousandths; final ESC mapping requires calibration
MAX_TTL_MS = 250


@dataclass(frozen=True)
class CommandPacket:
    seq: int
    ttl_ms: int
    armed: bool
    emergency_stop: bool
    left: int
    right: int
    net_window: bool
    version: int = VERSION


def encode(packet: CommandPacket):
    payload = json.dumps(asdict(packet),sort_keys=True,separators=(',',':')).encode('ascii')
    return payload+b'*'+f'{zlib.crc32(payload)&0xffffffff:08x}'.encode('ascii')+b'\n'


def decode(line: bytes):
    if not isinstance(line,bytes) or len(line)>512 or not line.endswith(b'\n'):
        raise ValueError('invalid framing')
    payload,separator,crc=line[:-1].rpartition(b'*')
    if not separator or len(crc)!=8 or crc!=f'{zlib.crc32(payload)&0xffffffff:08x}'.encode('ascii'):
        raise ValueError('CRC error')
    data=json.loads(payload)
    fields=set(CommandPacket.__dataclass_fields__)
    if not isinstance(data,dict) or set(data)!=fields:
        raise ValueError('unknown/missing fields')
    for name in ('seq','ttl_ms','left','right','version'):
        if type(data[name]) is not int:
            raise ValueError('integer field type')
    for name in ('armed','emergency_stop','net_window'):
        if type(data[name]) is not bool:
            raise ValueError('boolean field type')
    packet=CommandPacket(**data)
    if packet.version!=VERSION or not 0<=packet.seq<2**31 or not 1<=packet.ttl_ms<=MAX_TTL_MS:
        raise ValueError('unsupported version, sequence, or TTL')
    if abs(packet.left)>MAX_THRUST or abs(packet.right)>MAX_THRUST:
        raise ValueError('command exceeds limit')
    if (not packet.armed or packet.emergency_stop or packet.net_window) and (packet.left or packet.right):
        raise ValueError('non-neutral command in stopped state')
    if packet.net_window and (not packet.armed or packet.emergency_stop):
        raise ValueError('invalid collection window')
    return packet


class PiCommandBridge:
    def __init__(self):
        self.seq=0

    def command(self,motion:Motion,operator_enable:bool,physical_estop:bool=False):
        self.seq+=1
        if self.seq>=2**31:
            raise OverflowError('re-arm the serial session before sequence wrap')
        stop=physical_estop or 'LATCHED' in motion.state or 'FAULT' in motion.state
        armed=bool(operator_enable and not stop)
        moving=armed and motion.state in ('ALIGN','APPROACH') and not motion.intake
        if moving and (not math.isfinite(motion.left) or not math.isfinite(motion.right)):
            raise ValueError('non-finite motor command')
        normalize=lambda value: max(-MAX_THRUST,min(MAX_THRUST,round(value*1000)))
        return CommandPacket(seq=self.seq,ttl_ms=150,armed=armed,emergency_stop=bool(stop),
                             left=normalize(motion.left) if moving else 0,
                             right=normalize(motion.right) if moving else 0,
                             net_window=bool(armed and motion.intake and motion.state=='INTAKE_ACTIVE'))


@dataclass(frozen=True)
class Output:
    left: int=0
    right: int=0
    net_window: bool=False
    status: str='NEUTRAL'


class ESP32ReferenceReceiver:
    """Host-side model of receiver logic for firmware bench testing.

    An actual ESP32 must implement the same checks in its own timer context,
    with physical arming and emergency-stop signals overriding serial input.
    """
    def __init__(self):
        self.last_seq=-1
        self.deadline=None
        self.latched=False
        self.session_armed=False
        self.last_now=None
        self.output=Output()

    def neutral(self,status):
        self.output=Output(status=status)
        self.deadline=None
        return self.output

    def reset(self,physical_arm,physical_estop):
        if physical_arm or physical_estop:
            return False
        self.last_seq=-1
        self.last_now=None
        self.latched=False
        self.session_armed=False
        self.neutral('RESET')
        return True

    def tick(self,now_ms,physical_arm,physical_estop):
        if physical_estop:
            self.latched=True
        if self.latched:
            return self.neutral('E_STOP_LATCHED')
        if type(now_ms) is not int or (self.last_now is not None and now_ms<self.last_now):
            self.session_armed=False
            return self.neutral('CLOCK_FAULT')
        self.last_now=now_ms
        if not physical_arm:
            self.session_armed=False
            return self.neutral('PHYSICALLY_DISARMED')
        if self.deadline is not None and now_ms>=self.deadline:
            self.session_armed=False
            return self.neutral('WATCHDOG_EXPIRED')
        return self.output

    def receive(self,line,now_ms,physical_arm,physical_estop):
        self.tick(now_ms,physical_arm,physical_estop)
        if self.latched or not physical_arm:
            return self.output
        if self.output.status=='CLOCK_FAULT':
            return self.output
        try:
            packet=decode(line)
        except (ValueError,TypeError,UnicodeDecodeError,KeyError):
            self.session_armed=False
            return self.neutral('PACKET_REJECTED')
        if packet.emergency_stop:
            self.latched=True
            return self.neutral('E_STOP_LATCHED')
        if packet.seq<=self.last_seq:
            self.session_armed=False
            return self.neutral('REPLAY_REJECTED')
        self.last_seq=packet.seq
        if not packet.armed:
            self.session_armed=False
            return self.neutral('PI_DISARMED')
        # The initial armed frame after startup/timeout/fault must be neutral.
        if not self.session_armed:
            if packet.left or packet.right or packet.net_window:
                return self.neutral('NEUTRAL_ARM_REQUIRED')
            self.session_armed=True
        self.deadline=now_ms+packet.ttl_ms
        self.output=Output(packet.left,packet.right,packet.net_window,'ACCEPTED')
        return self.output


def self_test():
    checked=[]
    def check(name,condition):
        assert condition,name
        checked.append({'name':name,'passed':True})
    bridge=PiCommandBridge()
    receiver=ESP32ReferenceReceiver()
    motion=Motion('APPROACH',.15,.12,target_id=7)
    neutral=Motion('WAIT_TARGET')
    send=lambda motion,now,enabled=True,arm=True,stop=False: receiver.receive(encode(bridge.command(motion,enabled,stop)),now,arm,False)
    check('physical arm overrides Pi enable',send(motion,0,arm=False).status=='PHYSICALLY_DISARMED')
    check('non-neutral startup rejected',send(motion,10).status=='NEUTRAL_ARM_REQUIRED')
    check('neutral startup handshake',send(neutral,20).status=='ACCEPTED')
    check('valid differential command accepted',send(motion,30).left==150 and receiver.output.right==120)
    check('watchdog retains command only before expiry',receiver.tick(179,True,False).left==150)
    check('watchdog expiry forces neutral',receiver.tick(180,True,False)==Output(status='WATCHDOG_EXPIRED'))
    check('watchdog recovery requires neutral',send(motion,190).status=='NEUTRAL_ARM_REQUIRED')
    check('neutral rearm',send(neutral,200).status=='ACCEPTED')
    command=encode(bridge.command(motion,True))
    check('fresh sequence accepted',receiver.receive(command,210,True,False).status=='ACCEPTED')
    check('duplicate sequence immediately stops',receiver.receive(command,220,True,False).status=='REPLAY_REJECTED')
    check('CRC corruption rejects',receiver.receive(command[:-3]+b'00\n',230,True,False).status=='PACKET_REJECTED')
    check('arming handshake after malformed packet',send(neutral,240).status=='ACCEPTED')
    check('net confirmation window has no motor output',send(Motion('INTAKE_ACTIVE',intake=True),250).net_window and receiver.output.left==receiver.output.right==0)
    check('Pi disarm makes output neutral',send(motion,260,enabled=False).status=='PI_DISARMED')
    check('physical e-stop latches',receiver.tick(270,True,True).status=='E_STOP_LATCHED')
    check('released e-stop stays latched',receiver.tick(280,True,False).status=='E_STOP_LATCHED')
    check('reset while armed denied',not receiver.reset(True,False))
    check('disarmed reset permitted',receiver.reset(False,False))
    check('explicit neutral required on reset',send(motion,290).status=='NEUTRAL_ARM_REQUIRED')
    check('neutral handshake after reset',send(neutral,300).status=='ACCEPTED')
    check('Pi fault propagates stop',send(Motion('INTAKE_TIMEOUT_LATCHED'),310).status=='E_STOP_LATCHED')
    return checked


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    checks=self_test()
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'bridge_checks.json').write_text(json.dumps(checks,indent=2))
    print(f'PASS {len(checks)} Pi–ESP32 dry-run checks')
