"""Check what a Foxglove client would receive from the bridge (no extra packages).
    python3 foxcheck.py [port] [topic]"""
import base64, json, os, socket, struct, sys, time
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
topic = sys.argv[2] if len(sys.argv) > 2 else "/gz_lidar_points"
s = socket.create_connection(("127.0.0.1", port), timeout=10)
key = base64.b64encode(os.urandom(16)).decode()
s.sendall((f"GET / HTTP/1.1\r\nHost: localhost:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
           f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
           f"Sec-WebSocket-Protocol: foxglove.sdk.v1, foxglove.websocket.v1\r\n\r\n").encode())
buf = b""
while b"\r\n\r\n" not in buf:
    buf += s.recv(4096)
head, buf = buf.split(b"\r\n\r\n", 1)
print(head.decode().splitlines()[0], [l for l in head.decode().splitlines() if "Protocol" in l])
def frame():
    global buf
    def need(n):
        global buf
        while len(buf) < n:
            buf += s.recv(65536)
    need(2); op, ln = buf[0] & 15, buf[1] & 127; off = 2
    if ln == 126: need(4); ln = struct.unpack(">H", buf[2:4])[0]; off = 4
    elif ln == 127: need(10); ln = struct.unpack(">Q", buf[2:10])[0]; off = 10
    need(off + ln); data, buf = buf[off:off + ln], buf[off + ln:]
    return op, data
def send(text):
    p = text.encode(); m = os.urandom(4)
    hdr = bytes([0x81]) + (bytes([0x80 | len(p)]) if len(p) < 126 else bytes([0x80 | 126]) + struct.pack(">H", len(p)))
    s.sendall(hdr + m + bytes(b ^ m[i % 4] for i, b in enumerate(p)))
chan, t0, nbin, nbytes, subbed = None, time.time(), 0, 0, False
while time.time() - t0 < 12:
    op, data = frame()
    if op == 1:
        msg = json.loads(data)
        if msg.get("op") == "advertise":
            names = [c["topic"] for c in msg["channels"]]
            print("advertised:", sorted(names))
            for c in msg["channels"]:
                if c["topic"] == topic:
                    chan = c
            if chan and not subbed:
                send(json.dumps({"op": "subscribe", "subscriptions": [{"id": 1, "channelId": chan["id"]}]}))
                subbed = True
                print("subscribed to", topic, chan.get("schemaName"), chan.get("encoding"))
    elif op == 2 and data[:1] == b"\x01":
        nbin += 1; nbytes += len(data)
print(f"{topic}: {nbin} messages in {time.time() - t0:.0f} s, {nbytes // max(nbin, 1)} bytes each")
