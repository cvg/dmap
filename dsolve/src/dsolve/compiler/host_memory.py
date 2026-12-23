# Copyright (c) 2026 ETH Zurich Computer Vision and Geometry Lab, DMap Team and contributors
# SPDX-License-Identifier: Apache-2.0
# Source: https://github.com/cvg/dmap  (keep NOTICE, cite CITATION.cff)
"""Live Linux host headroom, capped by the cgroup v2 limits that can be read."""

import re
from pathlib import Path

from dsolve.errors import Refusal, Refused


def _unavailable(name, reason):
    return Refused(
        [
            Refusal(
                "not_built",
                "host memory availability",
                name,
                reason,
                "provide readable cgroup v2 memory accounting",
            )
        ]
    )


def _read(path):
    try:
        return path.read_text()
    except OSError as error:
        raise _unavailable(str(path), str(error)) from error


def _int(text, path):
    try:
        value = int(text)
    except ValueError as error:
        raise _unavailable(str(path), f"invalid integer {text!r}") from error
    if value < 0:
        raise _unavailable(str(path), f"negative byte count {text!r}")
    return value


def mem_available(meminfo=Path("/proc/meminfo")):
    """MemAvailable alone, in bytes: no cgroup is read."""
    for line in _read(meminfo).splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) != 3 or fields[2] != "kB":
                raise _unavailable(str(meminfo), "malformed MemAvailable record")
            return _int(fields[1], meminfo) * 1024
    raise _unavailable(str(meminfo), "MemAvailable is unavailable")


def host_available(
    meminfo=Path("/proc/meminfo"),
    membership=Path("/proc/self/cgroup"),
    mounts=Path("/proc/self/mountinfo"),
):
    """MemAvailable, capped by the working sets of the process's cgroup v2 ancestors.

    A container may show no place in cgroup v2 (older cgroups), or one outside its
    namespace (0::/../x). Then the limits at the cgroup2 mounts are the only ones in
    sight, and without any MemAvailable stands alone. Malformed or partial accounting is
    refused.

    Levels without memory.max and memory.current impose no cap. Only the true
    hierarchy root may omit memory.max alone (Linux has no root limit).
    A cgroup namespace root is indistinguishable from the true root in mountinfo.
    A mounted subtree root still needs accounting. memory.high is a reclaim/throttle
    threshold, not an allocation cap; admission uses the hard memory.max limit.
    """
    available = mem_available(meminfo)
    paths = [
        Path(line[3:])
        for line in (_read(membership).splitlines() if membership.exists() else ())
        if line.startswith("0::")
    ]
    placed = bool(paths) and not any(".." in path.parts for path in paths)
    for line in _read(mounts).splitlines():
        try:
            before, after = line.split(" - ", 1)
        except ValueError as error:
            raise _unavailable(str(mounts), "missing mountinfo separator") from error
        fields, filesystem = before.split(), after.split()
        if len(fields) < 6 or len(filesystem) < 3:
            raise _unavailable(str(mounts), "malformed mountinfo record")
        if filesystem[0] != "cgroup2":
            continue
        root, mount = (
            Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), x))
            for x in fields[3:5]
        )
        if not placed:  # (the mount's own limit, when it has one)
            if not (mount / "memory.max").exists():
                continue
            root = current = mount
        elif paths[0].is_relative_to(root):
            current = mount / paths[0].relative_to(root)
        else:
            continue
        while True:
            limit = current / "memory.max"
            hierarchy_root = current == mount and root == Path("/")
            usage = current / "memory.current"
            has_limit, has_usage = limit.exists(), usage.exists()
            if (not hierarchy_root or has_limit) and (
                current == mount or has_limit or has_usage
            ):
                # A missing controller contributes no cap; partial accounting fails.
                if not has_limit:
                    _read(limit)
                if not has_usage:
                    _read(usage)
            if has_limit:
                value = _read(limit).strip()
                used = _int(_read(usage), usage)
                if value != "max":
                    cap = _int(value, limit)
                    stat = current / "memory.stat"
                    inactive = None
                    for entry in _read(stat).splitlines():
                        fields = entry.split()
                        if len(fields) != 2:
                            raise _unavailable(
                                str(stat), "malformed memory.stat record"
                            )
                        key, count = fields
                        count = _int(count, stat)
                        if key == "inactive_file":
                            inactive = count
                    if inactive is None:
                        raise _unavailable(str(stat), "inactive_file is unavailable")
                    # Reclaimable inactive file cache is outside the working set.
                    working_set = max(0, used - inactive)
                    available = min(available, max(0, cap - working_set))
            if current == mount:
                break
            current = current.parent
        if placed:
            break
    return available
