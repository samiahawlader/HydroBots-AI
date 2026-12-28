#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace hydrobots {
constexpr int maxThrust=230;
constexpr int maxTtl=250;
struct Packet { uint32_t seq; int ttl; bool armed; bool emergency; int left; int right; bool netWindow; };
struct Output { int left=0; int right=0; bool netWindow=false; const char* status="NEUTRAL"; };

inline uint32_t crc32(const char* data,size_t len) {
    uint32_t crc=0xffffffffu;
    for(size_t i=0;i<len;i++) {
        crc^=static_cast<uint8_t>(data[i]);
        for(int bit=0;bit<8;bit++) crc=(crc>>1)^((crc&1u)?0xedb88320u:0u);
    }
    return crc^0xffffffffu;
}

inline std::string encode(const Packet& p) {
    char payload[256];
    snprintf(payload,sizeof(payload),"{\"armed\":%s,\"emergency_stop\":%s,\"left\":%d,\"net_window\":%s,\"right\":%d,\"seq\":%lu,\"ttl_ms\":%d,\"version\":1}",
             p.armed?"true":"false",p.emergency?"true":"false",p.left,p.netWindow?"true":"false",p.right,
             static_cast<unsigned long>(p.seq),p.ttl);
    char trailer[12];
    snprintf(trailer,sizeof(trailer),"*%08lx\n",static_cast<unsigned long>(crc32(payload,strlen(payload))));
    return std::string(payload)+trailer;
}

struct Cursor {
    const char* current;
    const char* end;
    bool match(const char* text) {
        size_t n=strlen(text);
        if(size_t(end-current)<n || memcmp(current,text,n)!=0) return false;
        current+=n; return true;
    }
    bool boolean(bool& value) {
        if(match("true")) {value=true; return true;}
        if(match("false")) {value=false; return true;}
        return false;
    }
    bool integer(int64_t& value,bool allowNegative) {
        bool negative=false;
        if(allowNegative && current<end && *current=='-') {negative=true;current++;}
        if(current==end || *current<'0' || *current>'9') return false;
        const char* first=current;
        uint64_t magnitude=0;
        while(current<end && *current>='0' && *current<='9') {
            magnitude=magnitude*10+uint64_t(*current-'0');
            if(magnitude>2147483647ull) return false;
            current++;
        }
        if(current-first>1 && *first=='0') return false;
        value=negative?-static_cast<int64_t>(magnitude):static_cast<int64_t>(magnitude);
        return true;
    }
};

inline bool decode(const char* line,size_t len,Packet& result) {
    if(!line || len<12 || len>512 || line[len-1]!='\n' || line[len-10]!='*') return false;
    const size_t payloadLen=len-10;
    uint32_t expected=0;
    for(size_t i=payloadLen+1;i<len-1;i++) {
        char c=line[i];
        uint32_t digit;
        if(c>='0' && c<='9') digit=uint32_t(c-'0');
        else if(c>='a' && c<='f') digit=uint32_t(c-'a'+10);
        else return false;
        expected=(expected<<4)|digit;
    }
    if(crc32(line,payloadLen)!=expected) return false;
    Cursor cursor{line,line+payloadLen};
    bool armed,emergency,net;
    int64_t left,right,seq,ttl,version;
    if(!cursor.match("{\"armed\":") || !cursor.boolean(armed) ||
       !cursor.match(",\"emergency_stop\":") || !cursor.boolean(emergency) ||
       !cursor.match(",\"left\":") || !cursor.integer(left,true) ||
       !cursor.match(",\"net_window\":") || !cursor.boolean(net) ||
       !cursor.match(",\"right\":") || !cursor.integer(right,true) ||
       !cursor.match(",\"seq\":") || !cursor.integer(seq,false) ||
       !cursor.match(",\"ttl_ms\":") || !cursor.integer(ttl,false) ||
       !cursor.match(",\"version\":") || !cursor.integer(version,false) ||
       !cursor.match("}") || cursor.current!=cursor.end) return false;
    if(version!=1 || ttl<1 || ttl>maxTtl || left<-maxThrust || left>maxThrust || right<-maxThrust || right>maxThrust) return false;
    if((!armed || emergency || net) && (left || right)) return false;
    if(net && (!armed || emergency)) return false;
    result=Packet{uint32_t(seq),int(ttl),armed,emergency,int(left),int(right),net};
    return true;
}

class Receiver {
    bool haveSeq=false,haveTime=false,haveCommand=false,latched=false,sessionArmed=false;
    uint32_t lastSeq=0,lastNow=0,lastCommand=0,ttl=0;
    Output output{};
    Output neutral(const char* status) {output=Output{0,0,false,status};haveCommand=false;return output;}
public:
    bool reset(bool physicalArm,bool physicalEstop) {
        if(physicalArm || physicalEstop) return false;
        haveSeq=haveTime=latched=sessionArmed=false;neutral("RESET");return true;
    }
    Output tick(uint32_t now,bool physicalArm,bool physicalEstop) {
        if(physicalEstop) latched=true;
        if(latched) return neutral("E_STOP_LATCHED");
        if(haveTime && uint32_t(now-lastNow)>0x7fffffffu) {sessionArmed=false;return neutral("CLOCK_FAULT");}
        haveTime=true;lastNow=now;
        if(!physicalArm) {sessionArmed=false;return neutral("PHYSICALLY_DISARMED");}
        if(haveCommand && uint32_t(now-lastCommand)>=ttl) {sessionArmed=false;return neutral("WATCHDOG_EXPIRED");}
        return output;
    }
    Output receive(const char* frame,size_t len,uint32_t now,bool physicalArm,bool physicalEstop) {
        tick(now,physicalArm,physicalEstop);
        if(latched || !physicalArm || strcmp(output.status,"CLOCK_FAULT")==0) return output;
        Packet packet{};
        if(!decode(frame,len,packet)) {sessionArmed=false;return neutral("PACKET_REJECTED");}
        if(packet.emergency) {latched=true;return neutral("E_STOP_LATCHED");}
        if(haveSeq && packet.seq<=lastSeq) {sessionArmed=false;return neutral("REPLAY_REJECTED");}
        haveSeq=true;lastSeq=packet.seq;
        if(!packet.armed) {sessionArmed=false;return neutral("PI_DISARMED");}
        if(!sessionArmed) {
            if(packet.left || packet.right || packet.netWindow) return neutral("NEUTRAL_ARM_REQUIRED");
            sessionArmed=true;
        }
        haveCommand=true;lastCommand=now;ttl=uint32_t(packet.ttl);
        output=Output{packet.left,packet.right,packet.netWindow,"ACCEPTED"};
        return output;
    }
};
}
