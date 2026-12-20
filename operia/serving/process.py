"""Supervise a bounded worker process group and recover failed slots."""
import asyncio
import json
import os
import signal
import sys
from tempfile import TemporaryDirectory

from operia.serving.registry import ROOT


class WorkerError(Exception):
    pass


class Slot:
    def __init__(self, role, version):
        self.role = role
        self.version = version
        self.process = None
        self.directory = None

    async def start(self):
        self.directory = TemporaryDirectory(prefix="operia-worker-")
        env = {
            key: os.environ[key] for key in (
                "PATH", "LD_LIBRARY_PATH", "TESSDATA_PREFIX", "LANG", "OPERIA_REVIEW_DATE_REREAD",
                "OPERIA_REVIEW_NUMBER_AGREEMENT", "OPERIA_REVIEW_NUMBER_LABEL", "OPERIA_REVIEW_NUMBER_HEADER",
                "OPERIA_REVIEW_NUMBER_BRAZIL",
                "OPERIA_REVIEW_NUMBER_BRAZIL_JPEG",
            )
            if key in os.environ
        }
        env.update(TMPDIR=self.directory.name, HOME=self.directory.name, PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1", OMP_THREAD_LIMIT="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
        try:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "operia.serving.worker", self.role, self.version,
                cwd=ROOT, env=env, start_new_session=True, stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                limit=6 * 1024 * 1024,
            )
            async with asyncio.timeout(20):
                if await self.receive() != {"status": "ready"}:
                    raise WorkerError("Worker did not initialize")
        except BaseException:
            await self.close()
            raise

    async def receive(self):
        line = await self.process.stdout.readline()
        if not line:
            raise WorkerError("Worker exited")
        return json.loads(line)

    async def call(self, mode, content, timeout):
        async with asyncio.timeout(timeout):
            if self.process is None:
                await self.start()
            pipe = self.process.stdin
            pipe.write(f"{mode} {len(content)}\n".encode())
            for offset in range(0, len(content), 65536):
                pipe.write(content[offset:offset+65536])
                await pipe.drain()
            return await self.receive()

    async def close(self):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await self.process.wait()
            self.process = None
        if self.directory is not None:
            self.directory.cleanup()
            self.directory = None

    @property
    def ready(self):
        return self.process is not None and self.process.returncode is None
