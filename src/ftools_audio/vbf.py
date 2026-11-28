# SPDX-License-Identifier: GPL-3.0-only
"""Reading and writing VBF firmware container files.

A VBF file is an ASCII header followed by binary data blocks:

    vbf_version = 2.4;
    header { ... file_checksum = 0x........; }
    <block>*      block = start_addr (u32 BE) | length (u32 BE) | data | crc16 (u16 BE)

* Block CRC: CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF) over the block data.
* ``file_checksum``: CRC-32 (zlib) over the whole binary section, i.e. every
  block including its address, length and CRC-16 fields.
"""
from __future__ import annotations

import binascii
import re
import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["VbfError", "VbfBlock", "Vbf", "crc16_ccitt_false"]


class VbfError(Exception):
    """Raised when a VBF file is malformed or fails a checksum."""


def crc16_ccitt_false(data: bytes) -> int:
    return binascii.crc_hqx(data, 0xFFFF) & 0xFFFF


@dataclass
class VbfBlock:
    start: int
    data: bytearray

    @property
    def end(self) -> int:
        return self.start + len(self.data)

    def contains(self, addr: int, length: int = 1) -> bool:
        return self.start <= addr and addr + length <= self.end


_RE_CHECKSUM = re.compile(rb"file_checksum\s*=\s*0x([0-9A-Fa-f]+)\s*;")


def _find_header_end(raw: bytes) -> int:
    """Return the index just past the closing brace of ``header { ... }``."""
    start = raw.find(b"header")
    if start < 0:
        raise VbfError("no 'header' section found")
    brace = raw.find(b"{", start)
    if brace < 0:
        raise VbfError("header has no opening brace")
    depth = 0
    i = brace
    in_comment = False
    while i < len(raw):
        c = raw[i:i + 1]
        if in_comment:
            if c == b"\n":
                in_comment = False
        elif raw[i:i + 2] == b"//":
            in_comment = True
            i += 1
        elif c == b"{":
            depth += 1
        elif c == b"}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise VbfError("header is not terminated")


def _header_field(header: str, name: str) -> str | None:
    m = re.search(rf"\b{name}\s*=\s*(.*?);", header, re.S)
    if not m:
        return None
    return m.group(1).strip()


@dataclass
class Vbf:
    header: str
    blocks: list[VbfBlock] = field(default_factory=list)

    # ------------------------------------------------------------------ io
    @classmethod
    def read(cls, path: str | Path, verify: bool = True) -> "Vbf":
        return cls.from_bytes(Path(path).read_bytes(), verify=verify)

    @classmethod
    def from_bytes(cls, raw: bytes, verify: bool = True) -> "Vbf":
        end = _find_header_end(raw)
        header = raw[:end].decode("latin-1")
        pos = end
        blocks: list[VbfBlock] = []
        while pos < len(raw):
            if len(raw) - pos < 10:
                raise VbfError(f"truncated block at offset {pos:#x}")
            start, length = struct.unpack_from(">II", raw, pos)
            pos += 8
            if pos + length + 2 > len(raw):
                raise VbfError(f"block at {start:#x} claims {length} bytes past end of file")
            data = bytearray(raw[pos:pos + length])
            pos += length
            (crc,) = struct.unpack_from(">H", raw, pos)
            pos += 2
            if verify and crc16_ccitt_false(bytes(data)) != crc:
                raise VbfError(f"block at {start:#x}: CRC-16 mismatch")
            blocks.append(VbfBlock(start, data))
        vbf = cls(header, blocks)
        if verify:
            stored = vbf.stored_file_checksum
            if stored is not None and stored != vbf.compute_file_checksum():
                raise VbfError("file_checksum (CRC-32) mismatch")
        return vbf

    def _body(self) -> bytes:
        body = bytearray()
        for b in self.blocks:
            body += struct.pack(">II", b.start, len(b.data))
            body += b.data
            body += struct.pack(">H", crc16_ccitt_false(bytes(b.data)))
        return bytes(body)

    def to_bytes(self) -> bytes:
        """Serialise, recomputing every block CRC and the header file_checksum."""
        body = self._body()
        checksum = zlib.crc32(body) & 0xFFFFFFFF
        header = self.header.encode("latin-1")
        new_header, n = _RE_CHECKSUM.subn(
            lambda m: b"file_checksum = 0x%08X;" % checksum, header, count=1)
        if n != 1:
            raise VbfError("header has no file_checksum field to update")
        return bytes(new_header) + bytes(body)

    def write(self, path: str | Path) -> None:
        data = self.to_bytes()
        Vbf.from_bytes(data, verify=True)  # self-check before touching disk
        Path(path).write_bytes(data)

    # ------------------------------------------------------------ metadata
    @property
    def stored_file_checksum(self) -> int | None:
        m = _RE_CHECKSUM.search(self.header.encode("latin-1"))
        return int(m.group(1), 16) if m else None

    def compute_file_checksum(self) -> int:
        return zlib.crc32(self._body()) & 0xFFFFFFFF

    @property
    def sw_part_number(self) -> str | None:
        v = _header_field(self.header, "sw_part_number")
        return v.strip('"') if v else None

    @property
    def sw_part_type(self) -> str | None:
        return _header_field(self.header, "sw_part_type")

    @property
    def ecu_address(self) -> int | None:
        v = _header_field(self.header, "ecu_address")
        return int(v, 0) if v else None

    @property
    def description(self) -> str | None:
        v = _header_field(self.header, "description")
        if not v:
            return None
        m = re.findall(r'"(.*?)"', v, re.S)
        return " ".join(s.strip() for s in m) if m else v

    # -------------------------------------------------------- memory access
    def block_at(self, addr: int, length: int = 1) -> VbfBlock:
        for b in self.blocks:
            if b.contains(addr, length):
                return b
        raise VbfError(f"address range {addr:#x}+{length} is not inside any block")

    def read_mem(self, addr: int, length: int) -> bytes:
        b = self.block_at(addr, length)
        o = addr - b.start
        return bytes(b.data[o:o + length])

    def write_mem(self, addr: int, data: bytes) -> None:
        b = self.block_at(addr, len(data))
        o = addr - b.start
        b.data[o:o + len(data)] = data

    def copy(self) -> "Vbf":
        return Vbf(self.header, [VbfBlock(b.start, bytearray(b.data)) for b in self.blocks])
