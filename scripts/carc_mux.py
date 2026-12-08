"""Run a noninteractive command through an existing OpenSSH v4 control socket.

Protocol reference: https://github.com/openssh/openssh-portable/blob/master/PROTOCOL.mux
This client cannot authenticate or create a connection; the user starts the SSH master.
"""
from __future__ import annotations

import argparse
import array
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import stat
import struct
import sys


def integer(value):
    return struct.pack("!I", value)


def string(value):
    encoded = value.encode()
    return integer(len(encoded)) + encoded


def read_exact(connection, size, allow_eof=False):
    data = bytearray()
    while len(data) < size:
        chunk = connection.recv(size - len(data))
        if not chunk:
            if allow_eof and not data:
                return None
            raise RuntimeError("SSH master disconnected during a message")
        data.extend(chunk)
    return bytes(data)


def receive(connection):
    header = read_exact(connection, 4, allow_eof=True)
    if header is None:
        return None
    length = struct.unpack("!I", header)[0]
    if not 4 <= length <= 1048576:
        raise RuntimeError("Invalid SSH control message length")
    return read_exact(connection, length)


def send(connection, payload):
    connection.sendall(integer(len(payload)) + payload)


def execute(path, command, input_fd, output_fd, error_fd, timeout=60):
    info = Path(path).stat()
    if not stat.S_ISSOCK(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Expected an owner-only SSH control socket belonging to the current UID")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(path))
        send(connection, integer(1) + integer(4))
        hello = receive(connection)
        if hello is None or len(hello) < 8 or struct.unpack("!II", hello[:8]) != (1, 4):
            raise RuntimeError("Unsupported SSH control protocol; version 4 is required")
        request = (integer(0x10000002) + integer(1) + string("")
                   + struct.pack("!5I", 0, 0, 0, 0, 0xffffffff) + string("") + string(command))
        send(connection, request)
        for descriptor in (input_fd, output_fd, error_fd):
            rights = array.array("i", [descriptor])
            if connection.sendmsg([b"\0"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, rights)]) != 1:
                raise RuntimeError("Could not pass command streams to the SSH master")
        opened = receive(connection)
        if opened is None or len(opened) < 8:
            raise RuntimeError("SSH master did not acknowledge the command")
        kind, request_id = struct.unpack("!II", opened[:8])
        if request_id != 1:
            raise RuntimeError("Unexpected SSH request ID")
        if kind in (0x80000002, 0x80000003):
            reason = opened[12:].decode(errors="replace") if len(opened) >= 12 else "unknown reason"
            raise RuntimeError(f"SSH master refused the command: {reason}")
        if kind != 0x80000006 or len(opened) != 12:
            raise RuntimeError("Unexpected SSH command acknowledgement")
        session_id = struct.unpack("!I", opened[8:])[0]
        exit_code = None
        while True:
            message = receive(connection)
            if message is None:
                if exit_code is None:
                    raise RuntimeError("SSH session closed without a remote exit status")
                return exit_code
            if len(message) != 12:
                raise RuntimeError("Unexpected SSH session message")
            kind, returned_session, returned_code = struct.unpack("!III", message)
            if kind != 0x80000004 or returned_session != session_id or exit_code is not None:
                raise RuntimeError("Unexpected or duplicate SSH exit message")
            exit_code = returned_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", required=True, type=Path)
    parser.add_argument("--input", type=Path, help="File to send as remote stdin (default: /dev/null)")
    parser.add_argument("--output", type=Path, help="New file to receive remote stdout")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("command", help="Remote shell command, quoted as one argument")
    args = parser.parse_args(argv)
    try:
        with ExitStack() as stack:
            input_file = stack.enter_context((args.input or Path(os.devnull)).open("rb"))
            output_fd = sys.stdout.fileno()
            if args.output:
                output_fd = stack.enter_context(args.output.open("xb")).fileno()
            return execute(args.socket.expanduser(), args.command, input_file.fileno(),
                           output_fd, sys.stderr.fileno(), args.timeout)
    except (OSError, ValueError, RuntimeError) as error:
        print(str(error), file=sys.stderr)
        return 255


if __name__ == "__main__":
    sys.exit(main())
