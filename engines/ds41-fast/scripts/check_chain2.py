"""Sent over SSH before a TP3 chain launch. Check only the links and TCP ports the engine will use."""

import socket
import sys
import time
from pathlib import Path


def check_chain(rank, peers, verbs, timeout=12):
    ips = [p.split(":")[0] for p in peers.split(",")]
    base = int(peers.split(",")[0].split(":")[1])
    rails = verbs.split(",")
    for rail in (rails[:2], rails, rails[2:])[rank]:
        dev = rail.split(":")[0]
        state = (Path("/sys/class/infiniband") / dev / "ports/1/state").read_text().strip()
        if state.split()[-1:] != ["ACTIVE"]:
            sys.exit(f"{dev} is not ACTIVE ({state}). Check cable order and put the two-cable hub at rank 1")

    # Control sockets first, then the two QP setup sockets. Close every listener before launch.
    deadline = time.monotonic() + timeout
    for src, dst, offset in ((1, 0, 101), (2, 0, 102), (1, 0, 1), (2, 1, 6)):
        addr = ips[dst], base + offset
        try:
            if rank == dst:
                with socket.create_server(addr) as listener:
                    listener.settimeout(max(0.1, deadline - time.monotonic()))
                    conn, peer = listener.accept()
                    with conn:
                        if peer[0] != ips[src]:
                            raise OSError(f"unexpected source {peer[0]}, expected {ips[src]}")
                        conn.sendall(b"C")
            elif rank == src:
                while True:
                    try:
                        conn = socket.create_connection(addr, timeout=1, source_address=(ips[src], 0))
                        break
                    except (ConnectionRefusedError, socket.timeout):
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.1)
                with conn:
                    if conn.recv(1) != b"C":
                        raise OSError("wrong listener")
        except OSError as exc:
            sys.exit(f"DS41_PEERS TCP {src}->{dst} ({addr[0]}:{addr[1]}) failed: {exc}")


if __name__ == "__main__":
    try:
        check_chain(int(sys.argv[1]), sys.argv[2], sys.argv[3])
    except OSError as exc:
        sys.exit(f"check DS41_VERBS and rank order: {exc}")
