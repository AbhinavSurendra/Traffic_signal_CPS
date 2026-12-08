"""Check control-socket framing and FD passing against a local fake SSH master."""
import array
from contextlib import ExitStack
import os
from pathlib import Path
import socket
import struct
from tempfile import TemporaryDirectory
import threading
import unittest

from scripts import carc_mux


class CarcMuxTests(unittest.TestCase):
    def exercise(self, version=4, refuse=False, missing_exit=False):
        with TemporaryDirectory(prefix="carc-mux-", dir="/tmp") as directory, ExitStack() as stack:
            root = Path(directory)
            path = root / "control"
            listener = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_STREAM))
            listener.bind(str(path))
            path.chmod(0o600)
            listener.listen(1)
            listener.settimeout(2)
            errors = []

            def server():
                try:
                    connection, _ = listener.accept()
                    with connection, ExitStack() as descriptors:
                        connection.settimeout(2)
                        self.assertEqual(carc_mux.receive(connection), struct.pack("!II", 1, 4))
                        carc_mux.send(connection, struct.pack("!II", 1, version))
                        if version != 4:
                            return
                        request = carc_mux.receive(connection)
                        self.assertEqual(struct.unpack("!III5I", request[:32]),
                                         (0x10000002, 1, 0, 0, 0, 0, 0, 0xffffffff))
                        self.assertEqual(request[32:], carc_mux.string("") + carc_mux.string("test command"))
                        received = []
                        for _ in range(3):
                            data, controls, _, _ = connection.recvmsg(1, socket.CMSG_SPACE(array.array("i").itemsize))
                            self.assertEqual(data, b"\0")
                            level, kind, payload = controls[0]
                            self.assertEqual((level, kind), (socket.SOL_SOCKET, socket.SCM_RIGHTS))
                            descriptor = array.array("i")
                            descriptor.frombytes(payload)
                            received.append(descriptor[0])
                            descriptors.callback(os.close, descriptor[0])
                        if refuse:
                            carc_mux.send(connection, struct.pack("!II", 0x80000003, 1)
                                          + carc_mux.string("test rejection"))
                            return
                        self.assertEqual(os.read(received[0], 32), b"input bytes")
                        os.write(received[1], b"output bytes")
                        os.write(received[2], b"error bytes")
                        carc_mux.send(connection, struct.pack("!III", 0x80000006, 1, 42))
                        if not missing_exit:
                            carc_mux.send(connection, struct.pack("!III", 0x80000004, 42, 7))
                except Exception as error:
                    errors.append(error)

            worker = threading.Thread(target=server, daemon=True)
            worker.start()
            (root / "input").write_bytes(b"input bytes")
            input_file = stack.enter_context((root / "input").open("rb"))
            output_file = stack.enter_context((root / "output").open("wb"))
            error_file = stack.enter_context((root / "error").open("wb"))
            try:
                result = carc_mux.execute(path, "test command", input_file.fileno(),
                                          output_file.fileno(), error_file.fileno(), timeout=2)
            finally:
                worker.join(3)
                self.assertFalse(worker.is_alive())
                if errors:
                    raise errors[0]
            self.assertEqual((root / "output").read_bytes(), b"output bytes")
            self.assertEqual((root / "error").read_bytes(), b"error bytes")
            return result

    def test_streams_and_remote_exit_code(self):
        self.assertEqual(self.exercise(), 7)

    def test_unsupported_protocol_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "version 4"):
            self.exercise(version=3)

    def test_server_rejection_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, "test rejection"):
            self.exercise(refuse=True)

    def test_disconnection_without_exit_is_failure(self):
        with self.assertRaisesRegex(RuntimeError, "without a remote exit"):
            self.exercise(missing_exit=True)


if __name__ == "__main__":
    unittest.main()
