// HydroBots ESP32-S3 protocol bench. No PWM, GPIO motor or intake outputs.
// This build only exercises the receiver and reports logical neutral states.
#include "receiver_core.hpp"

using namespace hydrobots;

Receiver receiver;
char lineBuffer[512];
size_t lineLength=0;
bool overflow=false;

void printOutput(const Output& result, bool valid, uint32_t sequence) {
    if (!valid) {
        Serial.println("ACK seq=-1 status=PACKET_REJECTED left=0 right=0 net_window=0");
        return;
    }
    Serial.printf("ACK seq=%lu status=%s left=%d right=%d net_window=%d\n",
                  static_cast<unsigned long>(sequence),result.status,result.left,result.right,result.netWindow);
}

void runBenchChecks() {
    Receiver bench;
    int passed=0;
    int total=0;
    auto check=[&](const char* name,bool condition) {
        total++;
        passed+=condition?1:0;
        Serial.printf("%s %s\n",condition?"PASS":"FAIL",name);
    };
    auto send=[&](Packet p,uint32_t now,bool arm=true,bool emergency=false) {
        std::string frame=encode(p);
        return bench.receive(frame.data(),frame.size(),now,arm,emergency);
    };
    Packet off{1,150,true,false,150,120,false};
    check("physical arm overrides command",send(off,10,false).left==0);
    off.seq=2;
    check("startup requires neutral",strcmp(send(off,20).status,"NEUTRAL_ARM_REQUIRED")==0);
    Packet neutral{3,150,true,false,0,0,false};
    check("neutral handshake",strcmp(send(neutral,30).status,"ACCEPTED")==0);
    off.seq=4;
    check("accepted bounded command",send(off,40).left==150);
    check("watchdog before expiry",bench.tick(189,true,false).left==150);
    check("watchdog at expiry",strcmp(bench.tick(190,true,false).status,"WATCHDOG_EXPIRED")==0);
    off.seq=5;
    check("requires neutral after expiry",strcmp(send(off,200).status,"NEUTRAL_ARM_REQUIRED")==0);
    neutral.seq=6;
    check("neutral rearm",strcmp(send(neutral,210).status,"ACCEPTED")==0);
    off.seq=7;
    check("fresh sequence",send(off,220).right==120);
    check("duplicate sequence neutral",strcmp(send(off,230).status,"REPLAY_REJECTED")==0);
    std::string bad=encode(off); bad[1]='X';
    check("bad CRC neutral",strcmp(bench.receive(bad.data(),bad.size(),240,true,false).status,"PACKET_REJECTED")==0);
    neutral.seq=8;
    check("neutral after fault",strcmp(send(neutral,250).status,"ACCEPTED")==0);
    Packet net{9,150,true,false,0,0,true};
    Output netOut=send(net,260);
    check("net flag without thrust",netOut.netWindow && !netOut.left && !netOut.right);
    check("emergency latch",strcmp(bench.tick(270,true,true).status,"E_STOP_LATCHED")==0);
    check("latch persists",strcmp(bench.tick(280,true,false).status,"E_STOP_LATCHED")==0);
    check("reset while armed denied",!bench.reset(true,false));
    check("disarmed reset",bench.reset(false,false));
    neutral.seq=1;
    check("reset allows neutral",strcmp(send(neutral,290).status,"ACCEPTED")==0);
    check("CRC32 known vector",crc32("123456789",9)==0xcbf43926u);
    // Produced by hydrobots_pi_esp32_bridge.encode(CommandPacket(...)).
    const char pythonFrame[]="{\"armed\":true,\"emergency_stop\":false,\"left\":150,\"net_window\":false,\"right\":-120,\"seq\":42,\"ttl_ms\":150,\"version\":1}*6e86a902\n";
    Packet decoded{};
    check("Python encoder interoperability",decode(pythonFrame,sizeof(pythonFrame)-1,decoded) && decoded.seq==42 && decoded.left==150 && decoded.right==-120);
    Receiver wrap;
    std::string frame=encode(Packet{1,150,true,false,0,0,false});
    wrap.receive(frame.data(),frame.size(),0xfffffff0u,true,false);
    check("watchdog handles millis rollover",strcmp(wrap.tick(0x86u,true,false).status,"WATCHDOG_EXPIRED")==0);
    Serial.printf("BENCH_RESULTS %d/%d\n",passed,total);
}

void setup() {
    Serial.begin(115200);
    delay(1500);
    Serial.println("HydroBots ESP32-S3 DISARMED BENCH; no motor pins initialized");
    runBenchChecks();
}

void loop() {
    // Physical arming is deliberately false in this firmware. The final
    // hardware adapter and local stop circuit require supervised calibration.
    const bool physicalArm=false;
    const bool physicalEstop=false;
    receiver.tick(millis(),physicalArm,physicalEstop);
    while (Serial.available()) {
        const char c=char(Serial.read());
        if (!overflow && lineLength<sizeof(lineBuffer)) lineBuffer[lineLength++]=c;
        else overflow=true;
        if (c=='\n') {
            Packet packet{};
            const bool valid=!overflow && decode(lineBuffer,lineLength,packet);
            const Output result=receiver.receive(valid?lineBuffer:nullptr,valid?lineLength:0,millis(),physicalArm,physicalEstop);
            printOutput(result,valid,packet.seq);
            lineLength=0; overflow=false;
        }
    }
    delay(1);
}
