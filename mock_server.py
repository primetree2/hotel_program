"""Tiny fake hotel for offline testing. Hotel time advances 1 min per request."""
import json, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
T=[360]
rooms={}
for f in range(1,5):
    for i in range(1,6):
        n=f*100+i
        rooms[n]={"room":n,"floor":f,"type":"single" if i<3 else "double" if i<5 else "family","occupied_by":None,"clean":True,"cleaner_inside":False}
rooms[101]["clean"]=False; rooms[102]["occupied_by"]="B0"; 
bookings=[
 {"booking_id":"B1","guest":"Ann","room_type":"single","children":0,"step_free":True,"nights":2,"status":"confirmed","room":None,"comment":"","arrival_time":"07:00"},
 {"booking_id":"B2","guest":"Bob","room_type":"double","children":0,"step_free":False,"nights":1,"status":"confirmed","room":None,"comment":"light sleeper, high floor please","arrival_time":"07:30"},
 {"booking_id":"B3","guest":"Cy","room_type":"single","children":0,"step_free":False,"nights":1,"status":"confirmed","room":None,"comment":"bad knee, can't climb stairs","arrival_time":"08:00"},
 {"booking_id":"B0","guest":"Old","room_type":"single","children":0,"step_free":False,"nights":1,"status":"arrived","room":102,"comment":"","checkout_due":"09:00"}]
events=[]
def ev(t,d): events.append({"event_id":len(events)+1,"type":t,"occurred_at":"%02d:%02d"%divmod(T[0],60),"data":d})
log=[]
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def send(self,o,c=200):
        o["hotel_time"]="%02d:%02d"%divmod(T[0],60); b=json.dumps(o).encode()
        self.send_response(c); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        T[0]+=1
        if T[0]==420: ev("guest.arrived",{"booking_id":"B1"}); 
        if T[0]==450: ev("message.received",{"message_id":"m1","booking_id":"B0","text":"There are sparks coming from the socket!"})
        if T[0]==470: ev("message.received",{"message_id":"m2","booking_id":"B0","text":"The shower is broken and I want my money back"})
        if T[0]==500: ev("notice",{"text":"Water leak on floor 2: rooms 201 to 205 are out of service. Fix before 14:00."})
        p=self.path
        if p.startswith("/rooms"): self.send({"rooms":list(rooms.values())})
        elif p.startswith("/bookings"): self.send({"bookings":bookings})
        elif p.startswith("/status"): self.send({"finished":T[0]>700})
        elif p.startswith("/events"):
            after=int(p.split("after=")[1]); out=[e for e in events if e["event_id"]>after][:50]
            self.send({"events":out,"next":out[-1]["event_id"] if out else after})
        else: self.send({"error":"nf"},404)
    def do_POST(self):
        T[0]+=1
        b=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        log.append((self.path,b)); print("POST",self.path,b,flush=True)
        self.send({"ok":True})
HTTPServer(("127.0.0.1",8099),H).serve_forever()
