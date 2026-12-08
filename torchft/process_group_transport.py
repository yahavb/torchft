# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
ProcessGroupTransport: torchft's Gloo process group with device-tensor allreduce
over a one-sided transport from ``torch.distributed._transport`` (NIXL by default).

Gloo stays the control plane (CPU collectives, send/recv, the rendezvous). An
allreduce of a device tensor moves the bytes with one-sided WRITEs, device to
device: NIXL over UCX on CUDA, or over LIBFABRIC (EFA) on AWS Neuron.

Each rank registers, once at construction, an arena of one send slot and two
receive slots per possible peer (``2 * max_world_size``). A tensor goes in
slot-sized chunks: copy into the send slot, synchronize the device, WRITE into
slot ``[my_rank][seq % 2]`` of every peer with a notification, wait for every
peer's notification, then sum in rank order, so every replica gets a
bit-identical result. Two slots per peer suffice: a peer writes chunk ``seq + 1``
only after it received this rank's chunk ``seq``.

Peers are never disconnected: a reconfigure connects new peers and keeps the
old ones (NIXL LIBFABRIC cannot reconnect to an agent it removed).
"""

import base64
import json
import logging
import threading
import time
import uuid
from datetime import timedelta
from typing import Any, Optional, Union

import torch
from torch.distributed import PrefixStore
from torch.distributed.distributed_c10d import AllreduceOptions, ReduceOp, Work

from torchft.process_group import (
    _rendezvous,
    create_store_client,
    ProcessGroupGloo,
    ReconfigureOptions,
)
from torchft.work import _DummyWork

logger: logging.Logger = logging.getLogger(__name__)

_ALIGN = 64


def _synchronize(device: torch.device) -> None:
    if device.type != "cpu":
        torch.accelerator.synchronize(device)


class _Link:
    """One rank's endpoint: a registered arena of a send slot and receive slots."""

    def __init__(
        self,
        device: torch.device,
        slot_bytes: int,
        max_world: int,
        backend: str,
        remote_buffer_cls: Any,
        transport_options: dict[str, Any],
    ) -> None:
        from torch.distributed._transport import new_transport

        self.slot_bytes = slot_bytes
        self.max_world = max_world
        self.remote_buffer_cls = remote_buffer_cls
        total = slot_bytes * (1 + 2 * max_world)
        # Zeroed on the host, then copied: some device compilers (neuronx-cc)
        # cannot compile an on-device fill of a uint8 tensor this large.
        self.arena: torch.Tensor = torch.zeros(total, dtype=torch.uint8).to(device)
        _synchronize(device)
        options = dict(transport_options)
        options.setdefault("agent_name", f"torchft-{uuid.uuid4().hex[:12]}")
        self.transport: Any = new_transport(backend, **options)
        self.memory: Any = self.transport.register_memory(self.arena)
        self.view: Any = self.memory.to_view()
        self.url: bytes = self.transport.bind()
        self.known: set[bytes] = set()
        self.seen: set[bytes] = set()
        logger.info(
            "ProcessGroupTransport: %s, %d B registered on %s (%d slots of %d B)",
            self.transport.peer_id,
            total,
            device,
            2 * max_world,
            slot_bytes,
        )

    def slot_off(self, writer: int, parity: int) -> int:
        return self.slot_bytes * (1 + 2 * writer + parity)

    def info(self) -> dict[str, Any]:
        return {
            "url": base64.b64encode(self.url).decode(),
            "buffer": base64.b64encode(
                self.memory.to_remote_buffer().serialize()
            ).decode(),
            "slot_bytes": self.slot_bytes,
            "max_world": self.max_world,
        }

    def connect(self, info: dict[str, Any], timeout: float) -> Any:
        if info["slot_bytes"] != self.slot_bytes or info["max_world"] != self.max_world:
            raise RuntimeError("ProcessGroupTransport peers disagree on slot settings")
        url = base64.b64decode(info["url"])
        if url not in self.known:
            self.transport.connect(url, timeout=timeout)
            self.known.add(url)
        return self.remote_buffer_cls.deserialize(base64.b64decode(info["buffer"]))

    def stage(self, x: torch.Tensor) -> int:
        n = x.numel() * x.element_size()
        # Same-dtype copy: copying through a uint8 view of x is much slower.
        self.arena[:n].view(x.dtype).copy_(x.reshape(-1))
        return n

    def write(self, remote: Any, offset: int, nbytes: int, tag: bytes) -> Any:
        return self.transport.write(
            self.view[0:nbytes],
            remote[offset : offset + nbytes],
            async_op=True,
            notification=tag,
        )

    def finish(self, works: list[Any], deadline: float) -> None:
        for work in works:
            work.wait(timedelta(seconds=max(deadline - time.monotonic(), 1e-3)))

    def wait(self, tags: set[bytes], deadline: float, retired: threading.Event) -> None:
        while not tags <= self.seen:
            if retired.is_set():
                raise RuntimeError("wait abandoned: process group reconfigured")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{len(tags - self.seen)} notification(s) missing")
            for n in self.transport.wait_notifications(timeout=min(remaining, 0.1)):
                self.seen.add(n.payload)
        self.seen -= tags


class ProcessGroupTransport(ProcessGroupGloo):
    """
    torchft's Gloo process group; device-tensor allreduce over a one-sided
    transport from ``torch.distributed._transport``.

    Args:
        timeout: the Gloo timeout, and the default for transport operations
        device: device of the gradients (and the registered arena)
        max_world_size: largest number of replicas in a quorum
        slot_bytes: bytes per chunk (one slot); the arena holds
            ``1 + 2 * max_world_size`` slots
        backend: ``torch.distributed._transport`` backend name
        remote_buffer_cls: the backend's remote buffer class, for backends other
            than ``nixl`` and ``mooncake``
        transport_options: keyword arguments for ``new_transport`` (for NIXL,
            for example ``plugin="LIBFABRIC"``)
        first_op_timeout: budget for a generation's first allreduce, which waits
            for its slowest member (first-step compile, a rejoiner's warm-up)
        op_timeout: budget for later allreduces, so a dead peer costs one step
    """

    def __init__(
        self,
        timeout: timedelta = timedelta(seconds=60),
        device: Optional[torch.device] = None,
        max_world_size: int = 4,
        slot_bytes: int = 64 << 20,
        backend: str = "nixl",
        remote_buffer_cls: Optional[Any] = None,
        transport_options: Optional[dict[str, Any]] = None,
        first_op_timeout: timedelta = timedelta(seconds=300),
        op_timeout: timedelta = timedelta(seconds=30),
    ) -> None:
        from torchft.checkpointing.dist_transport import _remote_buffer_cls

        super().__init__(timeout=timeout)
        if device is None:
            accelerator = torch.accelerator.current_accelerator()
            device = accelerator if accelerator is not None else torch.device("cpu")
            if device.type != "cpu" and device.index is None:
                device = torch.device(
                    device.type, torch.accelerator.current_device_index()
                )
        self._device: torch.device = device
        self._transport_timeout = timeout
        self._first_op_timeout = first_op_timeout
        self._op_timeout = op_timeout
        slot = -(-slot_bytes // _ALIGN) * _ALIGN
        # Created at construction, on the caller's thread: creating it during a
        # reconfigure stalls the quorum while the backend initializes.
        self._link = _Link(
            device,
            slot,
            max_world_size,
            backend,
            remote_buffer_cls or _remote_buffer_cls(backend),
            transport_options or {},
        )
        self._op_lock = threading.Lock()
        self._generation: Optional[dict[str, Any]] = None

    def reconfigure(self, opts: ReconfigureOptions) -> Work:
        self._retire()
        work = super().reconfigure(opts)
        rendezvous = _rendezvous(opts, self._handle_id())
        if rendezvous.world_size > self._link.max_world:
            raise RuntimeError(
                f"{rendezvous.world_size} replicas > max_world_size="
                f"{self._link.max_world}"
            )
        timeout = opts.timeout or self._transport_timeout
        store = PrefixStore(
            f"transport/{rendezvous.uuid}",
            create_store_client(rendezvous.store_addr, timeout=timeout),
        )
        store.set(str(rendezvous.rank), json.dumps(self._link.info()))
        store.wait([str(r) for r in range(rendezvous.world_size)], timeout)
        peers = {
            r: self._link.connect(
                json.loads(bytes(store.get(str(r))).decode()),
                timeout.total_seconds(),
            )
            for r in range(rendezvous.world_size)
            if r != rendezvous.rank
        }
        self._generation = {
            "tag": str(rendezvous.uuid & 0xFFFFFFFF),
            "rank": rendezvous.rank,
            "world": rendezvous.world_size,
            "peers": peers,
            "seq": 0,
            "retired": threading.Event(),
            "warm": False,
        }
        return work

    def _retire(self) -> None:
        generation, self._generation = self._generation, None
        if generation is not None:
            generation["retired"].set()
            dead = f"g{generation['tag']}:".encode()
            self._link.seen = {m for m in self._link.seen if not m.startswith(dead)}

    def abort(self, errored: bool = True) -> None:
        self._retire()
        super().abort(errored)

    def shutdown(self) -> None:
        self._retire()
        super().shutdown()

    def allreduce(
        self, tensors: list[torch.Tensor], opts: Union[AllreduceOptions, ReduceOp]
    ) -> Work:
        if not any(t.device.type != "cpu" for t in tensors):
            return super().allreduce(tensors, opts)
        if len(tensors) != 1:
            raise RuntimeError("ProcessGroupTransport allreduce takes one device tensor")
        reduce_op = opts.reduceOp if isinstance(opts, AllreduceOptions) else opts
        reduce_op = getattr(reduce_op, "op", reduce_op)
        if reduce_op not in (ReduceOp.SUM, ReduceOp.AVG, ReduceOp.MAX):
            raise RuntimeError(f"ProcessGroupTransport does not support {reduce_op}")
        generation = self._generation
        if generation is None:
            raise RuntimeError("ProcessGroupTransport is not configured")
        tensor = tensors[0]
        if generation["world"] > 1:
            budget = self._op_timeout if generation["warm"] else self._first_op_timeout
            deadline = time.monotonic() + budget.total_seconds()
            with self._op_lock:
                self._allreduce(generation, tensor, reduce_op, deadline)
            generation["warm"] = True
        return _DummyWork(tensor)

    def _allreduce(
        self, g: dict[str, Any], tensor: torch.Tensor, op: Any, deadline: float
    ) -> None:
        link = self._link
        flat = tensor.reshape(-1)
        if not flat.is_contiguous():
            raise RuntimeError("ProcessGroupTransport allreduce needs a contiguous tensor")
        per_chunk = link.slot_bytes // tensor.element_size()
        rank, world = g["rank"], g["world"]
        for start in range(0, flat.numel(), per_chunk):
            part = flat[start : start + per_chunk]
            seq = g["seq"]
            g["seq"] += 1
            parity = seq % 2
            nbytes = link.stage(part)
            _synchronize(tensor.device)
            tag = f"g{g['tag']}:{seq}:".encode()
            works = [
                link.write(
                    remote, link.slot_off(rank, parity), nbytes, tag + str(rank).encode()
                )
                for remote in g["peers"].values()
            ]
            link.finish(works, deadline)
            link.wait(
                {tag + str(p).encode() for p in g["peers"]}, deadline, g["retired"]
            )
            # Same rank order on every replica: bit-identical results.
            parts = [
                (
                    link.arena[:nbytes]
                    if r == rank
                    else link.arena[
                        link.slot_off(r, parity) : link.slot_off(r, parity) + nbytes
                    ]
                ).view(tensor.dtype)
                for r in range(world)
            ]
            part.copy_(parts[0])
            for x in parts[1:]:
                if op == ReduceOp.MAX:
                    torch.maximum(part, x, out=part)
                else:
                    part.add_(x)
            # No sync: the next chunk's stage and synchronize order these reads
            # before any peer can reuse this parity slot.
        if op == ReduceOp.AVG:
            tensor.div_(world)

    def getBackendName(self) -> str:
        return "torchft-transport-gloo"
